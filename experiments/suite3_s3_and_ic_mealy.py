"""
Benchmarks comparing KLH-EA against a 2-layer Pre-LN Looped Transformer
(Zhou et al., arXiv:2610.19768, App. A.2) without positional or loop embeddings:
  1. Non-Abelian Mealy S_3 (H=16): clean accuracy, loop extrapolation (R=32/64/500),
     cache control, label-free Freeze@k, counterfactual AgedSwap, and length OOD.
  2. In-Context Mealy (H=32, |Q|=4, |Sigma|=2, |Gamma|=2): factorized embeddings,
     curriculum training, loop extrapolation, Freeze@k, and counterfactual AgedSwap.
  3. Automated invariance audit: no positional/loop parameters, causal masking,
     label-free bit-exact freezing, and zero-reset counterfactual state swapping.
"""
import inspect
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cayley_lowner(Z: torch.Tensor) -> torch.Tensor:
    m = Z.shape[-1]
    eye = torch.eye(m, device=Z.device, dtype=Z.dtype)
    return torch.linalg.solve(eye + Z, Z)


def mcweeny(X: torch.Tensor, damp: float = 1.0) -> torch.Tensor:
    if damp <= 0.0:
        return X
    X2 = X @ X
    M = 3.0 * X2 - 2.0 * (X2 @ X)
    return M if damp >= 1.0 else (1.0 - damp) * X + damp * M


def klh_graph_aggregate(Q, K, V, mask, use_maxmin=True, sharp_pow=1.0, chunk_size=16, eps=1e-6):
    """Two-hop max-min redundancy suppression and normalized aggregation.

    Q, K, V: (B, N, H, m, m); mask: (N, N) bool where mask[j, i] allows j to read i.
    """
    m = Q.shape[-1]
    N = Q.shape[1]
    A = (torch.einsum("njhpq,nihpq->nhji", Q, K) / float(m)).clamp(0.0, 1.0)
    M = mask.unsqueeze(0).unsqueeze(0).to(A.dtype)
    A = A * M
    if use_maxmin:
        if chunk_size > 0 and N > chunk_size:
            med = torch.empty_like(A)
            for j0 in range(0, N, chunk_size):
                j1 = min(N, j0 + chunk_size)
                med[:, :, j0:j1, :] = torch.minimum(
                    A[:, :, j0:j1, :].unsqueeze(-1), A.unsqueeze(-3)
                ).max(dim=-2).values
        else:
            med = torch.minimum(A.unsqueeze(-1), A.unsqueeze(-3)).max(dim=-2).values
        At = F.relu(A - med) * M
    else:
        At = A
    if sharp_pow != 1.0:
        At = At.clamp_min(0.0).pow(sharp_pow)
    w = At / (At.sum(dim=-1, keepdim=True) + eps)
    U = torch.einsum("nhji,nihpq->njhpq", w, V)
    return U, At


def _apply_freeze_and_swap(
    state: torch.Tensor,
    state_new: torch.Tensor,
    frozen: torch.Tensor,
    r: int,
    seq_len: int,
    freeze_fn,
    swap,
    freeze_err: float,
    swap_other_err: float,
):
    """Apply optional schedule-based freezing and single-position counterfactual swap."""
    if freeze_fn is not None:
        state_prev = state.clone()
        mask_shape = frozen.shape + (1,) * (state.ndim - 2)
        state = torch.where(frozen.view(mask_shape), state, state_new)
        if frozen.any():
            err = (state[frozen] - state_prev[frozen]).abs().max().item()
            freeze_err = max(freeze_err, err)
        frozen = frozen | freeze_fn(r, seq_len, state.device)
    else:
        state = state_new

    if swap is not None and r == swap["loop"]:
        state_before = state.clone()
        state = state.clone()
        state[:, swap["pos"]] = swap["state"]
        # Verify non-target positions remain untouched (no receiver reset).
        m_other = torch.ones(seq_len, dtype=torch.bool, device=state.device)
        m_other[swap["pos"]] = False
        err_sw = (state[:, m_other] - state_before[:, m_other]).abs().max().item()
        swap_other_err = max(swap_other_err, err_sw)

    return state, frozen, freeze_err, swap_other_err


def _assert_no_pos_or_loop_params(model: nn.Module, name: str) -> None:
    bad_params = [
        pn for pn, _ in model.named_parameters()
        if any(w in pn.lower() for w in ("pos", "loop", "time", "step"))
    ]
    assert len(bad_params) == 0, f"Forbidden pos/loop params found in {name}: {bad_params}"


def _make_warmup_cosine_scheduler(opt: torch.optim.Optimizer, total_steps: int, warmup: int = 150):
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


class PreLNTransformerLayer(nn.Module):
    """Pre-LN Transformer block following Zhou et al. (arXiv:2610.19768, App. A.2)."""

    def __init__(self, d_model=128, n_heads=4, ffn_dim=512):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x, attn_mask_bool):
        # attn_mask_bool: (T, T) True = allowed
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, Dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_bool)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out_proj(attn)
        h2 = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class ZhouLoopedTF_S3(nn.Module):
    """2-layer Pre-LN Looped Transformer (no positional or loop embeddings) for S_3."""

    def __init__(self, vocab_size=3, out_classes=6, d_model=128, n_heads=4, ffn_dim=512, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([PreLNTransformerLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)

    def forward(self, x, R, mask_bool, freeze_fn=None, swap=None, record_all_loops=False):
        B, N = x.shape
        E = self.emb(x)
        h = torch.zeros_like(E)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        all_logits = [] if record_all_loops else None
        audit_freeze_err = 0.0
        audit_swap_other_err = 0.0

        for r in range(1, R + 1):
            cur = h + E
            for layer in self.layers:
                cur = layer(cur, mask_bool)
            h, frozen, audit_freeze_err, audit_swap_other_err = _apply_freeze_and_swap(
                h, cur, frozen, r, N, freeze_fn, swap, audit_freeze_err, audit_swap_other_err
            )
            if record_all_loops:
                all_logits.append(self.head(self.final_ln(h)))

        logits = self.head(self.final_ln(h))
        if record_all_loops:
            return logits, h, all_logits, {"freeze_err": audit_freeze_err, "swap_other_err": audit_swap_other_err}
        return logits, h


class KLHMealy_S3(nn.Module):
    """KLH-EA model for S_3 Mealy tracking without positional embeddings."""

    def __init__(self, vocab_size=3, out_classes=6, H=2, m=8, L=2,
                 mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=1.0):
        super().__init__()
        self.H, self.m, self.L = H, m, L
        self.mcweeny_damp = mcweeny_damp
        self.use_self_kraus = use_self_kraus
        self.sharp_pow = sharp_pow
        d_in = H * m * m
        B_init = torch.randn(vocab_size, H, m, max(1, m // 4))
        B_init, _ = torch.linalg.qr(B_init)
        self.U_tok = nn.Parameter(B_init * 2.0)
        self.proj_Q = nn.Linear(d_in, d_in)
        self.W_key = nn.Parameter(torch.randn(H, 2, m, m) * (0.5 / math.sqrt(m)))
        self.proj_C = nn.Linear(d_in, H * L * m * m)
        self.proj_A = nn.Linear(d_in, H * L * m * m)
        nn.init.normal_(self.proj_A.weight, std=0.15 / math.sqrt(d_in))
        if use_self_kraus:
            self.proj_K = nn.Linear(d_in, H * L * m * m)
            nn.init.normal_(self.proj_K.weight, std=0.05 / math.sqrt(d_in))
        self.head = nn.Linear(d_in, out_classes)

    def forward(self, x, R, mask_strict, freeze_fn=None, swap=None, record_all_loops=False):
        B, N = x.shape
        H, m, L = self.H, self.m, self.L
        E = mcweeny(cayley_lowner(self.U_tok @ self.U_tok.transpose(-1, -2)))[x]
        Ef = E.reshape(B, N, -1)
        Qr = self.proj_Q(Ef).view(B, N, H, m, m)
        Q = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        Cr = self.proj_C(Ef).view(B, N, H, L, m, m)
        C = torch.einsum("nthlpq,nthlrq->nthpr", Cr, Cr) * 0.25
        A_ops = self.proj_A(Ef).view(B, N, H, L, m, m)
        K_ops = self.proj_K(Ef).view(B, N, H, L, m, m) if self.use_self_kraus else None
        P = torch.zeros(B, N, H, m, m, device=x.device, dtype=C.dtype)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        all_logits = [] if record_all_loops else None
        audit_freeze_err = 0.0
        audit_swap_other_err = 0.0

        for r in range(1, R + 1):
            Kz = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key, P, self.W_key)
            K = cayley_lowner(Kz)
            U, _ = klh_graph_aggregate(Q, K, P, mask_strict, use_maxmin=True, sharp_pow=self.sharp_pow)
            Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
            if K_ops is not None:
                Z = Z + torch.einsum("nthlpq,nthqr,nthlsr->nthps", K_ops, P, K_ops)
            P_new = mcweeny(cayley_lowner(Z), damp=self.mcweeny_damp)
            P, frozen, audit_freeze_err, audit_swap_other_err = _apply_freeze_and_swap(
                P, P_new, frozen, r, N, freeze_fn, swap, audit_freeze_err, audit_swap_other_err
            )
            if record_all_loops:
                all_logits.append(self.head(P.reshape(B, N, -1)))

        logits = self.head(P.reshape(B, N, -1))
        if record_all_loops:
            return logits, P, all_logits, {"freeze_err": audit_freeze_err, "swap_other_err": audit_swap_other_err}
        return logits, P


def make_label_free_freeze_fn(delay: int, action_offset: int = 0):
    """Label-free per-position freezing schedule at frontier r = k + delay (1-indexed k)."""
    def freeze_fn(r: int, T: int, device):
        f = torch.zeros(1, T, dtype=torch.bool, device=device)
        k_act = r - delay  # 1-indexed action position to freeze at loop r
        if 1 <= k_act <= (T - action_offset):
            f[0, action_offset + k_act - 1] = True
        return f
    return freeze_fn


def run_test_3_1_s3_fair_baseline():
    print("\nTest 3.1: S_3 Mealy (H=16) - Zhou L=2 Pre-LN baseline vs KLH-EA", flush=True)

    perms = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
    p2i = {p: i for i, p in enumerate(perms)}
    gens = [(1, 0, 2), (1, 2, 0), (0, 2, 1)]
    trans_t = torch.tensor(
        [[p2i[tuple(perms[q][g[j]] for j in range(3))] for g in gens] for q in range(6)],
        dtype=torch.long,
    )
    trans_gpu = trans_t.to(DEVICE)

    def sample_s3(B, H):
        x = torch.randint(0, 3, (B, H))
        y = torch.zeros(B, H, dtype=torch.long)
        q = torch.zeros(B, dtype=torch.long)
        for t in range(H):
            q = trans_t[q, x[:, t]]
            y[:, t] = q
        return x.to(DEVICE), y.to(DEVICE)

    H_tr = 16
    seed_all(123)
    x_te16, y_te16 = sample_s3(256, 16)
    x_te32, y_te32 = sample_s3(256, 32)
    x_te48, y_te48 = sample_s3(256, 48)

    # Counterfactual swap at c_pos = 6 (1-indexed k = 7); source and base share suffix actions.
    x_A, y_A = sample_s3(256, H_tr)
    x_B, y_B = sample_s3(256, H_tr)
    c_pos = 6
    c_loop = c_pos + 1
    x_A[:, c_pos + 1:] = x_B[:, c_pos + 1:]
    q_a = y_A[:, c_pos].clone()
    for t in range(c_pos + 1, H_tr):
        q_a = trans_gpu[q_a, x_A[:, t]]
        y_A[:, t] = q_a
    y_cf = y_B.clone()
    y_cf[:, c_pos:] = y_A[:, c_pos:]
    # Eligible pairs: counterfactual suffix strictly differs from factual base suffix.
    elig_mask = (y_cf[:, c_pos + 1:] != y_B[:, c_pos + 1:]).any(dim=1)
    n_elig = int(elig_mask.sum().item())
    print(f"  Swap audit: c_pos={c_pos} (1-idx {c_loop}), eligible pairs={n_elig}/256", flush=True)

    masks_tf = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=0) for L in [16, 32, 48]}
    masks_klh = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=-1) for L in [16, 32, 48]}

    configs = [
        ("Baseline_L2_AllPrefix",  "tf",  "all-prefix",  3200, 1.5e-3, dict(d_model=128, n_heads=4, ffn_dim=512, n_layers=2)),
        ("Baseline_L2_FinalOnly",  "tf",  "final-only",  3200, 1.5e-3, dict(d_model=128, n_heads=4, ffn_dim=512, n_layers=2)),
        ("KLH_EA_Full_KopsOFF",    "klh", "all-prefix",  1200, 6.0e-3, dict(H=2, m=8, L=2, mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=1.0)),
        ("KLH_EA_Sharp3_KopsOFF",  "klh", "all-prefix",  1200, 6.0e-3, dict(H=2, m=8, L=2, mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=3.0)),
        ("KLH_EA_Full_KopsON",     "klh", "all-prefix",  1200, 6.0e-3, dict(H=2, m=8, L=2, mcweeny_damp=1.0, use_self_kraus=True,  sharp_pow=1.0)),
        ("KLH_EA_NoMcWeeny",       "klh", "all-prefix",  1200, 6.0e-3, dict(H=2, m=8, L=2, mcweeny_damp=0.0, use_self_kraus=False, sharp_pow=1.0)),
    ]

    results = {}
    audit_models = {}

    for name, kind, obj, steps, lr, kw in configs:
        seed_all(42)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        if kind == "tf":
            model = ZhouLoopedTF_S3(**kw).to(DEVICE)
        else:
            model = KLHMealy_S3(**kw).to(DEVICE)

        _assert_no_pos_or_loop_params(model, name)
        n_params = count_params(model)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
        sched = _make_warmup_cosine_scheduler(opt, steps, warmup=150)

        t0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            if obj == "final-only":
                # Ramp max horizon from 2 to H_tr over first 65% of steps; sample max_H with p=0.5.
                stage_H = min(H_tr, max(2, int(2 + (H_tr - 1) * min(1.0, step / (0.65 * steps)))))
                if random.random() < 0.5:
                    h_cur = stage_H
                else:
                    h_cur = random.randint(1, stage_H - 1)
                xb, yb = sample_s3(256, h_cur)
                mask_cur = torch.tril(torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE), diagonal=0 if kind == "tf" else -1)
                lg, _ = model(xb, R=h_cur, mask_bool=mask_cur) if kind == "tf" else model(xb, R=h_cur, mask_strict=mask_cur)
                loss = F.cross_entropy(lg[:, -1], yb[:, -1])
            else:
                # Horizon curriculum over the first 25% of steps for L=2 Transformer convergence.
                if kind == "tf" and step <= int(0.25 * steps):
                    h_cur = random.choice([4, 8, 12, 16])
                else:
                    h_cur = H_tr
                xb, yb = sample_s3(256 if kind == "tf" else 128, h_cur)
                mask_cur = torch.tril(torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE), diagonal=0 if kind == "tf" else -1)
                lg, _ = model(xb, R=h_cur, mask_bool=mask_cur) if kind == "tf" else model(xb, R=h_cur, mask_strict=mask_cur)
                loss = F.cross_entropy(lg.reshape(-1, 6), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.time() - t0
        peak_vram_train = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        with torch.no_grad():
            def run_m(x_in, R_in, L_key, freeze_fn=None, swap=None, rec=False):
                if kind == "tf":
                    return model(x_in, R_in, masks_tf[L_key], freeze_fn=freeze_fn, swap=swap, record_all_loops=rec)
                return model(x_in, R_in, masks_klh[L_key], freeze_fn=freeze_fn, swap=swap, record_all_loops=rec)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            ti0 = time.time()
            l16, s16, all_l16, _ = run_m(x_te16, 16, 16, rec=True)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.time() - ti0) * 1000.0

            clean_ep = (l16[:, -1].argmax(-1) == y_te16[:, -1]).float().mean().item() * 100
            clean_traj = (l16.argmax(-1) == y_te16).all(dim=1).float().mean().item() * 100

            # Cache@k (d=0): read position k at loop r = k + 1 from clean trajectory.
            cached_preds = torch.stack([all_l16[k][:, k].argmax(-1) for k in range(16)], dim=1)
            cache_ep = (cached_preds[:, -1] == y_te16[:, -1]).float().mean().item() * 100
            cache_traj = (cached_preds == y_te16).all(dim=1).float().mean().item() * 100

            l32, _ = run_m(x_te16, 32, 16)
            l64, _ = run_m(x_te16, 64, 16)
            l500, s500 = run_m(x_te16, 500, 16)
            r32_ep = (l32[:, -1].argmax(-1) == y_te16[:, -1]).float().mean().item() * 100
            r64_ep = (l64[:, -1].argmax(-1) == y_te16[:, -1]).float().mean().item() * 100
            r64_traj = (l64.argmax(-1) == y_te16).all(dim=1).float().mean().item() * 100
            r500_ep = (l500[:, -1].argmax(-1) == y_te16[:, -1]).float().mean().item() * 100
            r500_traj = (l500.argmax(-1) == y_te16).all(dim=1).float().mean().item() * 100
            drift500 = ((s500 - s16).norm() / (s16.norm() + 1e-8)).item()

            # Freeze@k (d in {0, 1, 2, 4}) with bit-exact invariance check.
            frz_ep, frz_traj, max_frz_err = {}, {}, 0.0
            for d in [0, 1, 2, 4]:
                lf, _, _, aud = run_m(x_te16, 16 + d, 16, freeze_fn=make_label_free_freeze_fn(d), rec=True)
                frz_ep[d] = round((lf[:, -1].argmax(-1) == y_te16[:, -1]).float().mean().item() * 100, 2)
                frz_traj[d] = round((lf.argmax(-1) == y_te16).all(dim=1).float().mean().item() * 100, 2)
                max_frz_err = max(max_frz_err, aud["freeze_err"])

            # AgedSwap (age in {0, 4, 20, 100}) without receiver reset.
            aged_ep, aged_front_suf, aged_exit_suf, max_sw_err = {}, {}, {}, 0.0
            for age in [0, 4, 20, 100]:
                _, s_src = run_m(x_A, c_loop + age, 16)
                ls, _, all_ls, aud_s = run_m(
                    x_B, 16, 16,
                    swap={"loop": c_loop, "pos": c_pos, "state": s_src[:, c_pos].clone()},
                    rec=True,
                )
                max_sw_err = max(max_sw_err, aud_s["swap_other_err"])
                ep_acc = (ls[elig_mask, -1].argmax(-1) == y_cf[elig_mask, -1]).float().mean().item() * 100
                exit_suf = (ls[elig_mask, c_pos + 1:].argmax(-1) == y_cf[elig_mask, c_pos + 1:]).all(dim=1).float().mean().item() * 100
                # Whole-suffix exactness along diagonal frontier s(k) = k (Zhou et al., Sec. 4).
                front_preds = torch.stack([all_ls[k][elig_mask, k].argmax(-1) for k in range(c_pos + 1, 16)], dim=1)
                front_suf = (front_preds == y_cf[elig_mask, c_pos + 1:]).all(dim=1).float().mean().item() * 100
                aged_ep[age] = round(ep_acc, 2)
                aged_exit_suf[age] = round(exit_suf, 2)
                aged_front_suf[age] = round(front_suf, 2)

            l_len32, _ = run_m(x_te32, 32, 32)
            l_len48, _ = run_m(x_te48, 48, 48)
            len32 = (l_len32[:, -1].argmax(-1) == y_te32[:, -1]).float().mean().item() * 100
            len48 = (l_len48[:, -1].argmax(-1) == y_te48[:, -1]).float().mean().item() * 100
            peak_vram_eval = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        rec = {
            "params": n_params, "train_s": round(train_s, 1), "infer_ms": round(infer_ms, 2),
            "peak_vram_train_mb": round(peak_vram_train, 1), "peak_vram_eval_mb": round(peak_vram_eval, 1),
            "clean_ep": round(clean_ep, 2), "clean_traj": round(clean_traj, 2),
            "cache_ep": round(cache_ep, 2), "cache_traj": round(cache_traj, 2),
            "r32_ep": round(r32_ep, 2), "r64_ep": round(r64_ep, 2), "r64_traj": round(r64_traj, 2),
            "r500_ep": round(r500_ep, 2), "r500_traj": round(r500_traj, 2),
            "freeze_ep": frz_ep, "freeze_traj": frz_traj,
            "aged_ep": aged_ep, "aged_front_suf": aged_front_suf, "aged_exit_suf": aged_exit_suf,
            "n_elig_swap": n_elig, "len32": round(len32, 2), "len48": round(len48, 2),
            "drift500": f"{drift500:.2e}",
        }
        results[name] = rec
        audit_models[name] = {
            "no_pos_or_loop_emb": True,
            "freeze_bit_exact_max_err": max_frz_err,
            "swap_zero_reset_max_err": max_sw_err,
        }
        print(
            f"[{name:22s}] {train_s:5.1f}s {peak_vram_train:5.0f}MB | "
            f"R16={clean_ep:5.1f}% (tr={clean_traj:5.1f}%, cache={cache_traj:5.1f}%) | "
            f"R64={r64_ep:5.1f}% R500={r500_ep:5.1f}% | "
            f"Frz@0={frz_ep[0]:5.1f}% (tr={frz_traj[0]:5.1f}%) @2={frz_ep[2]:5.1f}% | "
            f"Aged(+0/+4/+20/+100)={aged_ep[0]:5.1f}/{aged_ep[4]:5.1f}/{aged_ep[20]:5.1f}/{aged_ep[100]:5.1f}% "
            f"(front+0/+100={aged_front_suf[0]:5.1f}/{aged_front_suf[100]:5.1f}%) | dr={drift500:.1e}",
            flush=True,
        )
    return results, audit_models


def generate_minimal_mealy(n_states=4, n_inputs=2, n_outputs=2, rng=None):
    """Generate a reachable, behaviorally minimal Mealy machine (Zhou et al., App. A.1)."""
    if rng is None:
        rng = random
    while True:
        delta = [[-1] * n_inputs for _ in range(n_states)]
        lam = [[0] * n_inputs for _ in range(n_states)]
        # Build a random spanning tree from state 0 so every state is reachable.
        others = list(range(1, n_states))
        rng.shuffle(others)
        unused = [(0, a) for a in range(n_inputs)]
        for s in others:
            idx = rng.randrange(len(unused))
            u, a = unused.pop(idx)
            delta[u][a] = s
            for aa in range(n_inputs):
                unused.append((s, aa))
        for u, a in unused:
            delta[u][a] = rng.randrange(n_states)

        outs_seen = set()
        for u in range(n_states):
            for a in range(n_inputs):
                y = rng.randrange(n_outputs)
                lam[u][a] = y
                outs_seen.add(y)
        if len(outs_seen) < n_outputs:
            continue

        # Moore partition refinement to check behavioral minimality.
        part = [tuple(lam[u]) for u in range(n_states)]
        for _ in range(n_states):
            new_part = [
                (part[u], tuple(part[delta[u][a]] for a in range(n_inputs)))
                for u in range(n_states)
            ]
            if len(set(new_part)) == len(set(part)):
                break
            part = new_part
        if len(set(part)) == n_states:
            return delta, lam


def sample_incontext_mealy_batch(B, H, n_states=4, n_inputs=2, n_outputs=2,
                                 ns_states=16, ns_inputs=8, ns_outputs=4, rng=None):
    """Sample factorized token sequences and targets for In-Context Mealy (Zhou et al., App. A.1).

    Prefix: [INIT(q0)] + [TRANS(q, a, q', y) for shuffled rows] (P = 1 + n_states * n_inputs).
    Actions: [ACT(a_1), ..., ACT(a_H)].
    """
    if rng is None:
        rng = random
    P = 1 + n_states * n_inputs
    T = P + H
    kind = torch.zeros(B, T, dtype=torch.long)
    f_qsrc = torch.full((B, T), ns_states, dtype=torch.long)
    f_a = torch.full((B, T), ns_inputs, dtype=torch.long)
    f_qdst = torch.full((B, T), ns_states, dtype=torch.long)
    f_y = torch.full((B, T), ns_outputs, dtype=torch.long)
    tgt_q = torch.zeros(B, H, dtype=torch.long)
    tgt_y = torch.zeros(B, H, dtype=torch.long)

    # Sample B//8 machines per batch (8 traces per machine with fresh namespace maps).
    n_machines = max(1, B // 8)
    machines = [generate_minimal_mealy(n_states, n_inputs, n_outputs, rng) for _ in range(n_machines)]

    for i in range(B):
        delta, lam = machines[i % n_machines]
        s_map = rng.sample(range(ns_states), n_states)
        a_map = rng.sample(range(ns_inputs), n_inputs)
        y_map = rng.sample(range(ns_outputs), n_outputs)

        kind[i, 0] = 0
        f_qsrc[i, 0] = s_map[0]

        rows = [(q, a, delta[q][a], lam[q][a]) for q in range(n_states) for a in range(n_inputs)]
        rng.shuffle(rows)
        for idx, (q, a, q2, y) in enumerate(rows, start=1):
            kind[i, idx] = 1
            f_qsrc[i, idx] = s_map[q]
            f_a[i, idx] = a_map[a]
            f_qdst[i, idx] = s_map[q2]
            f_y[i, idx] = y_map[y]

        cur_q = 0
        for k in range(H):
            a = rng.randrange(n_inputs)
            y = lam[cur_q][a]
            cur_q = delta[cur_q][a]
            kind[i, P + k] = 2
            f_a[i, P + k] = a_map[a]
            tgt_q[i, k] = s_map[cur_q]
            tgt_y[i, k] = y_map[y]

    return (
        (kind.to(DEVICE), f_qsrc.to(DEVICE), f_a.to(DEVICE), f_qdst.to(DEVICE), f_y.to(DEVICE)),
        tgt_q.to(DEVICE),
        tgt_y.to(DEVICE),
    )


def sample_incontext_swap_pairs(B, H, c_pos_act=7, n_states=4, n_inputs=2, n_outputs=2,
                                ns_states=16, ns_inputs=8, ns_outputs=4, rng=None):
    """Sample counterfactual swap pairs (Zhou et al., Sec. 4).

    Source S and Base B share the same machine, namespace mapping, transition row order,
    and suffix actions (c_pos_act + 1 .. H - 1), differing on prefix actions (0 .. c_pos_act)
    so that q_c^S != q_c^B.
    """
    if rng is None:
        rng = random
    P = 1 + n_states * n_inputs
    T = P + H

    def alloc():
        return (
            torch.zeros(B, T, dtype=torch.long),
            torch.full((B, T), ns_states, dtype=torch.long),
            torch.full((B, T), ns_inputs, dtype=torch.long),
            torch.full((B, T), ns_states, dtype=torch.long),
            torch.full((B, T), ns_outputs, dtype=torch.long),
            torch.zeros(B, H, dtype=torch.long),
            torch.zeros(B, H, dtype=torch.long),
        )

    S_dat = alloc()
    B_dat = alloc()

    for i in range(B):
        delta, lam = generate_minimal_mealy(n_states, n_inputs, n_outputs, rng)
        s_map = rng.sample(range(ns_states), n_states)
        a_map = rng.sample(range(ns_inputs), n_inputs)
        y_map = rng.sample(range(ns_outputs), n_outputs)
        rows = [(q, a, delta[q][a], lam[q][a]) for q in range(n_states) for a in range(n_inputs)]
        rng.shuffle(rows)

        for _ in range(50):
            acts_S = [rng.randrange(n_inputs) for _ in range(c_pos_act + 1)]
            acts_B = [rng.randrange(n_inputs) for _ in range(c_pos_act + 1)]
            qS, qB = 0, 0
            for a in acts_S:
                qS = delta[qS][a]
            for a in acts_B:
                qB = delta[qB][a]
            if qS != qB:
                break
        suffix_acts = [rng.randrange(n_inputs) for _ in range(H - c_pos_act - 1)]
        full_S = acts_S + suffix_acts
        full_B = acts_B + suffix_acts

        for dat, full_acts in [(S_dat, full_S), (B_dat, full_B)]:
            kind, f_qsrc, f_a, f_qdst, f_y, tq, ty = dat
            kind[i, 0] = 0
            f_qsrc[i, 0] = s_map[0]
            for idx, (q, a, q2, y) in enumerate(rows, start=1):
                kind[i, idx] = 1
                f_qsrc[i, idx] = s_map[q]
                f_a[i, idx] = a_map[a]
                f_qdst[i, idx] = s_map[q2]
                f_y[i, idx] = y_map[y]
            cur_q = 0
            for k in range(H):
                a = full_acts[k]
                y = lam[cur_q][a]
                cur_q = delta[cur_q][a]
                kind[i, P + k] = 2
                f_a[i, P + k] = a_map[a]
                tq[i, k] = s_map[cur_q]
                ty[i, k] = y_map[y]

    def to_dev(dat):
        return (tuple(t.to(DEVICE) for t in dat[:5]), dat[5].to(DEVICE), dat[6].to(DEVICE))

    S_x, S_q, S_y = to_dev(S_dat)
    B_x, B_q, B_y = to_dev(B_dat)
    # Eligible pairs: counterfactual suffix (S_q, S_y after c_pos_act) differs from base.
    elig = ((S_q[:, c_pos_act + 1:] != B_q[:, c_pos_act + 1:]) |
            (S_y[:, c_pos_act + 1:] != B_y[:, c_pos_act + 1:])).any(dim=1)
    return S_x, S_q, S_y, B_x, B_q, B_y, elig


def make_zhou_incontext_mask(P: int, H: int, include_self: bool, device):
    """Prefix attends within prefix; action k attends to prefix and actions 1..k."""
    T = P + H
    mask = torch.zeros(T, T, dtype=torch.bool, device=device)
    mask[:P, :P] = True
    mask[P:, :P] = True
    diag = 0 if include_self else -1
    mask[P:, P:] = torch.tril(torch.ones(H, H, dtype=torch.bool, device=device), diagonal=diag)
    if not include_self:
        mask[:P, :P].fill_diagonal_(False)
    return mask


class FactorizedEmbedding(nn.Module):
    def __init__(self, d_out, ns_states=16, ns_inputs=8, ns_outputs=4):
        super().__init__()
        self.e_kind = nn.Embedding(3, d_out)
        self.e_qsrc = nn.Embedding(ns_states + 1, d_out, padding_idx=ns_states)
        self.e_a = nn.Embedding(ns_inputs + 1, d_out, padding_idx=ns_inputs)
        self.e_qdst = nn.Embedding(ns_states + 1, d_out, padding_idx=ns_states)
        self.e_y = nn.Embedding(ns_outputs + 1, d_out, padding_idx=ns_outputs)

    def forward(self, x_tuple):
        kind, f_qsrc, f_a, f_qdst, f_y = x_tuple
        return self.e_kind(kind) + self.e_qsrc(f_qsrc) + self.e_a(f_a) + self.e_qdst(f_qdst) + self.e_y(f_y)


class ZhouLoopedTF_InContext(nn.Module):
    """2-layer Pre-LN Looped Transformer for In-Context Mealy (Zhou et al., App. A.2)."""

    def __init__(self, d_model=128, n_heads=4, ffn_dim=512, n_layers=2, ns_states=16, ns_outputs=4):
        super().__init__()
        self.emb = FactorizedEmbedding(d_model, ns_states=ns_states, ns_outputs=ns_outputs)
        self.layers = nn.ModuleList([PreLNTransformerLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.head_q = nn.Linear(d_model, ns_states)
        self.head_y = nn.Linear(d_model, ns_outputs)

    def forward(self, x_tuple, R, mask_bool, P_len, freeze_fn=None, swap=None, record_all_loops=False):
        E = self.emb(x_tuple)
        B, T, _ = E.shape
        h = torch.zeros_like(E)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E.device)
        all_q, all_y = ([], []) if record_all_loops else (None, None)
        audit_freeze_err = 0.0
        audit_swap_other_err = 0.0

        for r in range(1, R + 1):
            cur = h + E
            for layer in self.layers:
                cur = layer(cur, mask_bool)
            h, frozen, audit_freeze_err, audit_swap_other_err = _apply_freeze_and_swap(
                h, cur, frozen, r, T, freeze_fn, swap, audit_freeze_err, audit_swap_other_err
            )
            if record_all_loops:
                hn = self.final_ln(h[:, P_len:])
                all_q.append(self.head_q(hn))
                all_y.append(self.head_y(hn))

        hn = self.final_ln(h[:, P_len:])
        lq, ly = self.head_q(hn), self.head_y(hn)
        if record_all_loops:
            return lq, ly, h, all_q, all_y, {"freeze_err": audit_freeze_err, "swap_other_err": audit_swap_other_err}
        return lq, ly, h


class KLHEASublayer(nn.Module):
    """Single KLH-EA sublayer (K_ops disabled for DAG fixed-point convergence)."""

    def __init__(self, H=4, m=5, L=2, use_maxmin=True, sharp_pow=2.0, q_uses_p=False, k_uses_p=True):
        super().__init__()
        self.H, self.m, self.L = H, m, L
        self.use_maxmin = use_maxmin
        self.sharp_pow = sharp_pow
        self.q_uses_p = q_uses_p
        self.k_uses_p = k_uses_p
        d_eff = H * m * m
        q_in = 2 * d_eff if q_uses_p else d_eff
        k_in = 2 * d_eff if k_uses_p else d_eff
        self.proj_Q = nn.Sequential(nn.Linear(q_in, d_eff), nn.SiLU(), nn.Linear(d_eff, d_eff))
        self.proj_K = nn.Sequential(nn.Linear(k_in, d_eff), nn.SiLU(), nn.Linear(d_eff, d_eff))
        self.proj_C = nn.Linear(d_eff, H * L * m * m)
        a_in = 2 * d_eff if q_uses_p else d_eff
        self.proj_A = nn.Sequential(nn.Linear(a_in, d_eff), nn.SiLU(), nn.Linear(d_eff, H * L * m * m))
        nn.init.normal_(self.proj_A[-1].weight, std=0.15 / math.sqrt(d_eff))
        nn.init.zeros_(self.proj_A[-1].bias)

    def forward(self, E, Ef, P, mask_strict, mcweeny_damp=1.0):
        B, T = E.shape[0], E.shape[1]
        H, m, L = self.H, self.m, self.L
        Pf = P.reshape(B, T, -1)
        q_feat = torch.cat([Ef, Pf], dim=-1) if self.q_uses_p else Ef
        k_feat = torch.cat([Ef, Pf], dim=-1) if self.k_uses_p else Ef
        Qr = self.proj_Q(q_feat).view(B, T, H, m, m)
        Kr = self.proj_K(k_feat).view(B, T, H, m, m)
        Q = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        K = cayley_lowner(Kr @ Kr.transpose(-1, -2))
        # Convex combination in [0, I] so prefix exposes E from iteration 1.
        V_eff = 0.5 * (E + P)
        U, _ = klh_graph_aggregate(Q, K, V_eff, mask_strict, use_maxmin=self.use_maxmin,
                                   sharp_pow=self.sharp_pow, chunk_size=16)
        Cr = self.proj_C(Ef).view(B, T, H, L, m, m)
        C = torch.einsum("nthlpq,nthlrq->nthpr", Cr, Cr) * 0.25
        A_ops = self.proj_A(q_feat).view(B, T, H, L, m, m)
        Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
        return mcweeny(cayley_lowner(Z), damp=mcweeny_damp)


class KLHInContextMealy(nn.Module):
    """2-sublayer KLH-EA for In-Context Mealy without positional embeddings.

    Sublayer 1 retrieves predecessor state via two-hop max-min suppression
    (q_uses_p=False, k_uses_p=True); Sublayer 2 performs content-addressed
    transition table lookup (q_uses_p=True, k_uses_p=False).
    """

    def __init__(self, H=4, m=5, L=2, mcweeny_damp=1.0, ns_states=16, ns_outputs=4):
        super().__init__()
        self.H, self.m, self.L = H, m, L
        self.mcweeny_damp = mcweeny_damp
        d_eff = H * m * m
        self.emb = FactorizedEmbedding(H * m * 2, ns_states=ns_states, ns_outputs=ns_outputs)
        self.sub1 = KLHEASublayer(H=H, m=m, L=L, use_maxmin=True, sharp_pow=2.0, q_uses_p=False, k_uses_p=True)
        self.sub2 = KLHEASublayer(H=H, m=m, L=L, use_maxmin=True, sharp_pow=3.0, q_uses_p=True, k_uses_p=False)
        self.head_q = nn.Linear(d_eff, ns_states)
        self.head_y = nn.Linear(d_eff, ns_outputs)

    def forward(self, x_tuple, R, mask_strict, P_len, freeze_fn=None, swap=None, record_all_loops=False):
        B, T = x_tuple[0].shape
        H, m = self.H, self.m
        U_tok = self.emb(x_tuple).view(B, T, H, m, 2)
        E = mcweeny(cayley_lowner(U_tok @ U_tok.transpose(-1, -2)))
        Ef = E.reshape(B, T, -1)

        P = torch.zeros(B, T, H, m, m, device=E.device, dtype=E.dtype)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E.device)
        all_q, all_y = ([], []) if record_all_loops else (None, None)
        audit_freeze_err = 0.0
        audit_swap_other_err = 0.0

        for r in range(1, R + 1):
            P_mid = self.sub1(E, Ef, P, mask_strict, mcweeny_damp=self.mcweeny_damp)
            P_new = self.sub2(E, Ef, P_mid, mask_strict, mcweeny_damp=self.mcweeny_damp)
            P, frozen, audit_freeze_err, audit_swap_other_err = _apply_freeze_and_swap(
                P, P_new, frozen, r, T, freeze_fn, swap, audit_freeze_err, audit_swap_other_err
            )
            if record_all_loops:
                Pf = P[:, P_len:].reshape(B, T - P_len, -1)
                all_q.append(self.head_q(Pf))
                all_y.append(self.head_y(Pf))

        Pf = P[:, P_len:].reshape(B, T - P_len, -1)
        lq, ly = self.head_q(Pf), self.head_y(Pf)
        if record_all_loops:
            return lq, ly, P, all_q, all_y, {"freeze_err": audit_freeze_err, "swap_other_err": audit_swap_other_err}
        return lq, ly, P


def run_test_3_2_incontext_mealy():
    print("\nTest 3.2: In-Context Mealy (Zhou et al., App. A, H=32)", flush=True)

    P_len = 9  # 1 INIT + 4*2 TRANS
    H_eval = 32
    eval_rng = random.Random(20260923)
    te_x, te_q, te_y = sample_incontext_mealy_batch(256, H_eval, rng=eval_rng)

    c_pos_act = 7  # 1-indexed action position 8 (Zhou et al., Sec. 4)
    c_pos_tok = P_len + c_pos_act
    c_loop = c_pos_act + 1
    swap_rng = random.Random(20260924)
    S_x, S_q, S_y, B_x, B_q, B_y, elig = sample_incontext_swap_pairs(256, H_eval, c_pos_act=c_pos_act, rng=swap_rng)
    n_elig = int(elig.sum().item())
    print(f"  In-Context setup: |Q|=4,|Sig|=2,|Gam|=2 (NS 16/8/4), P={P_len}, H={H_eval}, T={P_len+H_eval}, elig_swap={n_elig}/256", flush=True)

    # Curriculum schedule: (H_max, n_steps, batch_size)
    curriculum = [
        (1,  300, 128),
        (2,  400, 128),
        (4,  500, 128),
        (8,  700, 128),
        (16, 800, 128),
        (32, 1300, 96),
    ]
    total_steps = sum(s for _, s, _ in curriculum)

    configs = [
        ("IC_Baseline_L2_AllPrefix", "tf",  dict(d_model=128, n_heads=4, ffn_dim=512, n_layers=2), 8e-4),
        ("IC_KLH_EA_Full",           "klh", dict(H=4, m=5, L=2, mcweeny_damp=1.0),                 3e-3),
        ("IC_KLH_EA_NoMcWeeny",      "klh", dict(H=4, m=5, L=2, mcweeny_damp=0.0),                 3e-3),
    ]

    results = {}
    audit_models = {}

    for name, kind, kw, lr in configs:
        seed_all(42)
        tr_rng = random.Random(20260901)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = ZhouLoopedTF_InContext(**kw).to(DEVICE) if kind == "tf" else KLHInContextMealy(**kw).to(DEVICE)

        _assert_no_pos_or_loop_params(model, name)
        n_params = count_params(model)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
        sched = _make_warmup_cosine_scheduler(opt, total_steps, warmup=150)

        mask_cache = {}
        def get_mask(H_cur):
            key = (H_cur, kind == "tf")
            if key not in mask_cache:
                mask_cache[key] = make_zhou_incontext_mask(P_len, H_cur, include_self=(kind == "tf"), device=DEVICE)
            return mask_cache[key]

        t0 = time.time()
        model.train()
        for H_max, n_st, bs in curriculum:
            for _ in range(n_st):
                if H_max == 1 or tr_rng.random() < 0.65:
                    h_cur = H_max
                else:
                    h_cur = tr_rng.randint(1, H_max - 1)
                bx, bq, by = sample_incontext_mealy_batch(bs, h_cur, rng=tr_rng)
                mk = get_mask(h_cur)
                lq, ly, _ = model(bx, R=h_cur, mask_bool=mk, P_len=P_len) if kind == "tf" else model(bx, R=h_cur, mask_strict=mk, P_len=P_len)
                loss = F.cross_entropy(lq.reshape(-1, 16), bq.reshape(-1)) + F.cross_entropy(ly.reshape(-1, 4), by.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                mk_d = get_mask(H_max)
                dx, dq, dy = sample_incontext_mealy_batch(128, H_max, rng=random.Random(999 + H_max))
                dlq, dly, _ = model(dx, R=H_max, mask_bool=mk_d, P_len=P_len) if kind == "tf" else model(dx, R=H_max, mask_strict=mk_d, P_len=P_len)
                ep_ok = ((dlq[:, -1].argmax(-1) == dq[:, -1]) & (dly[:, -1].argmax(-1) == dy[:, -1])).float().mean().item() * 100
                print(f"    [{name:24s}] stage H={H_max:2d} done ({time.time()-t0:5.1f}s) | stage_ep={ep_ok:5.1f}%", flush=True)
            model.train()

        train_s = time.time() - t0
        peak_vram_train = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        mk32 = get_mask(H_eval)
        with torch.no_grad():
            def run_ic(x_in, R_in, freeze_fn=None, swap=None, rec=False):
                return model(x_in, R_in, mk32, P_len, freeze_fn=freeze_fn, swap=swap, record_all_loops=rec)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            ti0 = time.time()
            lq32, ly32, s32, all_q32, all_y32, _ = run_ic(te_x, 32, rec=True)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.time() - ti0) * 1000.0

            ok32 = (lq32.argmax(-1) == te_q) & (ly32.argmax(-1) == te_y)
            clean_ep = ok32[:, -1].float().mean().item() * 100
            clean_traj = ok32.all(dim=1).float().mean().item() * 100

            cq = torch.stack([all_q32[k][:, k].argmax(-1) for k in range(H_eval)], dim=1)
            cy = torch.stack([all_y32[k][:, k].argmax(-1) for k in range(H_eval)], dim=1)
            cok = (cq == te_q) & (cy == te_y)
            cache_ep = cok[:, -1].float().mean().item() * 100
            cache_traj = cok.all(dim=1).float().mean().item() * 100

            lq64, ly64, s64 = run_ic(te_x, 64)
            ok64 = (lq64.argmax(-1) == te_q) & (ly64.argmax(-1) == te_y)
            r64_ep = ok64[:, -1].float().mean().item() * 100
            r64_traj = ok64.all(dim=1).float().mean().item() * 100

            lq128, ly128, s128 = run_ic(te_x, 128)
            ok128 = (lq128.argmax(-1) == te_q) & (ly128.argmax(-1) == te_y)
            r128_ep = ok128[:, -1].float().mean().item() * 100
            r128_traj = ok128.all(dim=1).float().mean().item() * 100
            drift128 = ((s128[:, P_len:] - s32[:, P_len:]).norm() / (s32[:, P_len:].norm() + 1e-8)).item()

            # Freeze@k (d in {0, 1, 2, 4}), freezing only action tokens.
            frz_ep, frz_traj, max_frz_err = {}, {}, 0.0
            for d in [0, 1, 2, 4]:
                lfq, lfy, _, _, _, aud = run_ic(te_x, H_eval + d, freeze_fn=make_label_free_freeze_fn(d, action_offset=P_len), rec=True)
                okf = (lfq.argmax(-1) == te_q) & (lfy.argmax(-1) == te_y)
                frz_ep[d] = round(okf[:, -1].float().mean().item() * 100, 2)
                frz_traj[d] = round(okf.all(dim=1).float().mean().item() * 100, 2)
                max_frz_err = max(max_frz_err, aud["freeze_err"])

            # AgedSwap at action position 8 (1-indexed) for ages {0, 4, 20}, without receiver reset.
            aged_ep, aged_front_suf, aged_exit_suf, max_sw_err = {}, {}, {}, 0.0
            for age in [0, 4, 20]:
                _, _, s_src = run_ic(S_x, c_loop + age)
                lsq, lsy, _, all_sq, all_sy, aud_s = run_ic(
                    B_x, H_eval,
                    swap={"loop": c_loop, "pos": c_pos_tok, "state": s_src[:, c_pos_tok].clone()},
                    rec=True,
                )
                max_sw_err = max(max_sw_err, aud_s["swap_other_err"])
                oks = (lsq[elig].argmax(-1) == S_q[elig]) & (lsy[elig].argmax(-1) == S_y[elig])
                aged_ep[age] = round(oks[:, -1].float().mean().item() * 100, 2)
                aged_exit_suf[age] = round(oks[:, c_pos_act + 1:].all(dim=1).float().mean().item() * 100, 2)
                fq = torch.stack([all_sq[k][elig, k].argmax(-1) for k in range(c_pos_act + 1, H_eval)], dim=1)
                fy = torch.stack([all_sy[k][elig, k].argmax(-1) for k in range(c_pos_act + 1, H_eval)], dim=1)
                fok = (fq == S_q[elig, c_pos_act + 1:]) & (fy == S_y[elig, c_pos_act + 1:])
                aged_front_suf[age] = round(fok.all(dim=1).float().mean().item() * 100, 2)

            peak_vram_eval = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        rec = {
            "params": n_params, "train_s": round(train_s, 1), "infer_ms": round(infer_ms, 2),
            "peak_vram_train_mb": round(peak_vram_train, 1), "peak_vram_eval_mb": round(peak_vram_eval, 1),
            "clean_ep": round(clean_ep, 2), "clean_traj": round(clean_traj, 2),
            "cache_ep": round(cache_ep, 2), "cache_traj": round(cache_traj, 2),
            "r64_ep": round(r64_ep, 2), "r64_traj": round(r64_traj, 2),
            "r128_ep": round(r128_ep, 2), "r128_traj": round(r128_traj, 2),
            "freeze_ep": frz_ep, "freeze_traj": frz_traj,
            "aged_ep": aged_ep, "aged_front_suf": aged_front_suf, "aged_exit_suf": aged_exit_suf,
            "n_elig_swap": n_elig, "drift128": f"{drift128:.2e}",
        }
        results[name] = rec
        audit_models[name] = {
            "no_pos_or_loop_emb": True,
            "freeze_bit_exact_max_err": max_frz_err,
            "swap_zero_reset_max_err": max_sw_err,
        }
        print(
            f"[{name:24s}] {train_s:5.1f}s {peak_vram_train:5.0f}MB | "
            f"R32={clean_ep:5.1f}% (tr={clean_traj:5.1f}%, cache={cache_traj:5.1f}%) | "
            f"R64={r64_ep:5.1f}% (tr={r64_traj:5.1f}%) R128={r128_ep:5.1f}% | "
            f"Frz@0={frz_ep[0]:5.1f}% (tr={frz_traj[0]:5.1f}%) @2={frz_ep[2]:5.1f}% | "
            f"Aged(+0/+4/+20)={aged_ep[0]:5.1f}/{aged_ep[4]:5.1f}/{aged_ep[20]:5.1f}% "
            f"(front={aged_front_suf[0]:5.1f}/{aged_front_suf[4]:5.1f}/{aged_front_suf[20]:5.1f}%) | dr={drift128:.1e}",
            flush=True,
        )
    return results, audit_models


def run_test_3_3_code_audit(audit_s3, audit_ic):
    print("\nTest 3.3: Invariance and leakage audit", flush=True)

    # Mask future-token leakage checks.
    m_tf_16 = torch.tril(torch.ones(16, 16, dtype=torch.bool), diagonal=0)
    m_klh_16 = torch.tril(torch.ones(16, 16, dtype=torch.bool), diagonal=-1)
    assert not torch.triu(m_tf_16, diagonal=1).any(), "S3 TF mask leaks future"
    assert not torch.triu(m_klh_16, diagonal=0).any(), "S3 KLH mask leaks self/future"

    m_ic_tf = make_zhou_incontext_mask(9, 32, include_self=True, device="cpu")
    m_ic_klh = make_zhou_incontext_mask(9, 32, include_self=False, device="cpu")
    assert not m_ic_tf[:9, 9:].any(), "IC TF prefix sees future actions"
    assert not torch.triu(m_ic_tf[9:, 9:], diagonal=1).any(), "IC TF action sees future actions"
    assert not m_ic_klh[:9, 9:].any(), "IC KLH prefix sees future actions"
    assert not torch.triu(m_ic_klh[9:, 9:], diagonal=0).any(), "IC KLH action sees self/future"

    # Label-free freeze_fn signature check.
    fn = make_label_free_freeze_fn(0, action_offset=9)
    sig = list(inspect.signature(fn).parameters.keys())
    assert sig == ["r", "T", "device"], f"Unexpected freeze_fn signature: {sig}"

    # Runtime freeze and swap invariants across all evaluated models.
    all_aud = {**audit_s3, **audit_ic}
    for mn, d in all_aud.items():
        assert d["no_pos_or_loop_emb"] is True
        assert d["freeze_bit_exact_max_err"] == 0.0, f"Freeze not bit-exact in {mn}: {d['freeze_bit_exact_max_err']}"
        assert d["swap_zero_reset_max_err"] == 0.0, f"Swap modified non-target pos in {mn}: {d['swap_zero_reset_max_err']}"

    audit_report = {
        "mask_no_future_leakage": True,
        "klh_no_self_attention_bypass": True,
        "freeze_fn_signature": sig,
        "freeze_fn_label_free": True,
        "all_models_zero_pos_or_loop_emb": True,
        "all_models_freeze_bit_exact_err_zero": True,
        "all_models_swap_zero_receiver_reset": True,
        "per_model_audit": all_aud,
        "maze_freeze_note": (
            "On 2D Mazes (Rounds 1 & Boundaries EXP 3), Freeze@arrival follows Zhou et al. Sec. 5 "
            "(freezing each pixel at the last iteration its clean prediction changes), which uses clean "
            "rollout dynamics (zero ground-truth labels) but requires knowing the clean arrival step. "
            "Mealy Freeze@k (Tests 3.1 & 3.2) is strictly schedule-only f(r, T) with zero labels or readout."
        ),
    }
    print("  [PASS] Zero positional/loop embeddings across all models", flush=True)
    print("  [PASS] Zero future-token leakage in S3 & In-Context masks", flush=True)
    print("  [PASS] Freeze@k label-free (sig=['r', 'T', 'device']) & bit-exact (max_err=0.0)", flush=True)
    print("  [PASS] AgedSwap zero receiver reset (max_other_err=0.0) & exact eligibility filter", flush=True)
    return audit_report


def main():
    t_all = time.time()
    print(f"GPU: {(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)
    res_s3, aud_s3 = run_test_3_1_s3_fair_baseline()
    res_ic, aud_ic = run_test_3_2_incontext_mealy()
    aud = run_test_3_3_code_audit(aud_s3, aud_ic)

    out = {
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'),
        "pytorch": torch.__version__,
        "total_wall_s": round(time.time() - t_all, 1),
        "test_3_1_s3_fair_baseline": res_s3,
        "test_3_2_incontext_mealy_zhou": res_ic,
        "test_3_3_strict_audit": aud,
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "klh_5090_round3_iclr.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted in {out['total_wall_s']}s; saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
