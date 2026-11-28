"""Stress-test benchmarks comparing KLH-EA against a Pre-LN looped transformer (NoPE).

Benchmarks included:
  - Stress 0: S_3 looped-transformer baselines (sampled-prefix, random-exit,
    all-prefix) and empirical frontier tau(k) freeze/swap diagnostics.
  - Stress 1: Non-solvable groups S_4 (order 24) and A_5 (order 60).
  - Stress 2: Context-free Dyck-2 stack tracking (depth 0..8 and top-of-stack).
  - Stress 3: Directed cyclic graphs (shortest-path distance and OOD node counts).
  - Stress 4: Adversarial state noise perturbation on S_3 across 3 seeds.
  - Stress 5: In-context multi-hop graph composition (train 1-2 hops, eval 3-6 hops).

Results are written to results/klh_5090_round4_stress.json.
"""
from collections import deque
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
    """Two-hop max-min redundancy suppression. mask: (N, N) or (B, N, N) bool."""
    m = Q.shape[-1]
    N = Q.shape[1]
    A = (torch.einsum("njhpq,nihpq->nhji", Q, K) / float(m)).clamp(0.0, 1.0)
    if mask.dim() == 2:
        M = mask.unsqueeze(0).unsqueeze(0).to(A.dtype)
    else:
        M = mask.unsqueeze(1).to(A.dtype)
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


def endpoint_acc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits[:, -1].argmax(-1) == targets[:, -1]).float().mean().item() * 100


def traj_acc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(-1) == targets).all(1).float().mean().item() * 100


def token_acc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(-1) == targets).float().mean().item() * 100


def rel_drift(s_long: torch.Tensor, s_ref: torch.Tensor) -> float:
    return ((s_long - s_ref).norm() / (s_ref.norm() + 1e-8)).item()


class PreLNLayer(nn.Module):
    """Pre-LN Transformer block without positional encodings."""

    def __init__(self, d_model=128, n_heads=4, ffn_dim=512):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x, mask_bool):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        am = mask_bool.unsqueeze(1) if mask_bool.dim() == 3 else mask_bool
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class LoopedTF1D(nn.Module):
    """Looped Pre-LN Transformer for 1D sequences and graphs (NoPE)."""

    def __init__(self, vocab_size, out_classes, d_model=128, n_heads=4, ffn_dim=512, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([PreLNLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)

    def forward(self, x, R, mask, freeze_fn=None, swap=None, noise=None):
        B, N = x.shape
        E = self.emb(x)
        h = torch.zeros_like(E)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        for r in range(1, R + 1):
            cur = h + E
            for layer in self.layers:
                cur = layer(cur, mask)
            if freeze_fn is not None:
                h = torch.where(frozen.unsqueeze(-1), h, cur)
                frozen = frozen | freeze_fn(r, N, x.device)
            else:
                h = cur
            if swap is not None and r == swap["loop"]:
                h = h.clone()
                h[:, swap["pos"]] = swap["state"]
            if noise is not None and r == noise["loop"]:
                h = h.clone()
                h[:, noise["pos"]] = h[:, noise["pos"]] + noise["eps"]
        return self.head(self.ln(h)), h


class KLH1D(nn.Module):
    """KLH-EA looped model over PSD effect matrices for 1D sequences."""

    def __init__(self, vocab_size, out_classes, H=2, m=10, L=2, mcweeny_damp=1.0, sharp_pow=3.0):
        super().__init__()
        self.H = H
        self.m = m
        self.L = L
        self.mcweeny_damp = mcweeny_damp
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
        self.head = nn.Linear(d_in, out_classes)

    def forward(self, x, R, mask, freeze_fn=None, swap=None, noise=None):
        B, N = x.shape
        H, m, L = self.H, self.m, self.L
        E = mcweeny(cayley_lowner(self.U_tok @ self.U_tok.transpose(-1, -2)))[x]
        Ef = E.reshape(B, N, -1)
        Qr = self.proj_Q(Ef).view(B, N, H, m, m)
        Q = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        Cr = self.proj_C(Ef).view(B, N, H, L, m, m)
        C = torch.einsum("nthlpq,nthlrq->nthpr", Cr, Cr) * 0.25
        A_ops = self.proj_A(Ef).view(B, N, H, L, m, m)
        P = torch.zeros(B, N, H, m, m, device=x.device, dtype=C.dtype)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        for r in range(1, R + 1):
            Kz = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key, P, self.W_key)
            K = cayley_lowner(Kz)
            U, _ = klh_graph_aggregate(Q, K, P, mask, use_maxmin=True, sharp_pow=self.sharp_pow, chunk_size=16)
            Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
            P_new = mcweeny(cayley_lowner(Z), damp=self.mcweeny_damp)
            if freeze_fn is not None:
                P = torch.where(frozen.view(B, N, 1, 1, 1), P, P_new)
                frozen = frozen | freeze_fn(r, N, x.device)
            else:
                P = P_new
            if swap is not None and r == swap["loop"]:
                P = P.clone()
                P[:, swap["pos"]] = swap["state"]
            if noise is not None and r == noise["loop"]:
                P = P.clone()
                # Keep perturbed effect matrix symmetric.
                eps = noise["eps"]
                eps_sym = 0.5 * (eps + eps.transpose(-1, -2))
                P[:, noise["pos"]] = P[:, noise["pos"]] + eps_sym
        return self.head(P.reshape(B, N, -1)), P


def make_freeze_fn(delay=0, offset=0):
    """Return a schedule function freezing position k at loop k + delay."""

    def fn(r, T, device):
        f = torch.zeros(1, T, dtype=torch.bool, device=device)
        k = r - delay
        if 1 <= k <= (T - offset):
            f[0, offset + k - 1] = True
        return f

    return fn


def build_s3_table():
    perms = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
    p2i = {p: i for i, p in enumerate(perms)}
    gens = [(1, 0, 2), (1, 2, 0), (0, 2, 1)]
    return torch.tensor(
        [[p2i[tuple(perms[q][g[j]] for j in range(3))] for g in gens] for q in range(6)],
        dtype=torch.long,
    )


def sample_group_words(trans, n_gens, batch_size, seq_len):
    x = torch.randint(0, n_gens, (batch_size, seq_len))
    y = torch.zeros(batch_size, seq_len, dtype=torch.long)
    q = torch.zeros(batch_size, dtype=torch.long)
    for t in range(seq_len):
        q = trans[q, x[:, t]]
        y[:, t] = q
    return x.to(DEVICE), y.to(DEVICE)


def make_counterfactual_swap_batch(trans, trans_gpu, n_gens, batch_size, seq_len, c_pos):
    xA, yA = sample_group_words(trans, n_gens, batch_size, seq_len)
    xB, yB = sample_group_words(trans, n_gens, batch_size, seq_len)
    xA[:, c_pos + 1:] = xB[:, c_pos + 1:]
    qa = yA[:, c_pos].clone()
    for t in range(c_pos + 1, seq_len):
        qa = trans_gpu[qa, xA[:, t]]
        yA[:, t] = qa
    elig = (yA[:, c_pos + 1:] != yB[:, c_pos + 1:]).any(dim=1)
    return xA, yA, xB, elig


def build_group_table(group_name: str):
    def compose(p, g):
        return tuple(p[g[i]] for i in range(len(p)))

    if group_name == "S4":
        n = 4
        gens = [(1, 0, 2, 3), (1, 2, 3, 0), (0, 2, 1, 3)]
    elif group_name == "A5":
        n = 5
        gens = [(1, 2, 3, 4, 0), (1, 0, 3, 2, 4), (2, 0, 1, 3, 4)]
    else:
        raise ValueError(group_name)

    id_p = tuple(range(n))
    visited = {id_p: 0}
    elems = [id_p]
    q = deque([id_p])
    while q:
        cur = q.popleft()
        for g in gens:
            nxt = compose(cur, g)
            if nxt not in visited:
                visited[nxt] = len(elems)
                elems.append(nxt)
                q.append(nxt)
    G = len(elems)
    trans = torch.zeros(G, len(gens), dtype=torch.long)
    for i, p in enumerate(elems):
        for gi, g in enumerate(gens):
            trans[i, gi] = visited[compose(p, g)]
    return trans, G, len(gens)


def run_stress_0_zhou_baselines():
    print("\n[Stress 0] S_3 looped-transformer baselines and tau(k) frontier audit", flush=True)
    trans = build_s3_table()
    trans_gpu = trans.to(DEVICE)

    seed_all(123)
    x16, y16 = sample_group_words(trans, 3, 256, 16)
    c_pos = 6
    xA, yA, xB, elig = make_counterfactual_swap_batch(trans, trans_gpu, 3, 256, 16, c_pos)
    mk_tf = torch.tril(torch.ones(16, 16, dtype=torch.bool, device=DEVICE), diagonal=0)

    def find_true_frontier(model, x_in, y_in, max_R=24):
        """Find first loop r in 1..max_R where position k reaches >=95% accuracy on clean run."""
        N = x_in.shape[1]
        tau = [k + 1 for k in range(N)]
        found = [False] * N
        for r in range(1, max_R + 1):
            lg, _ = model(x_in, r, mk_tf)
            accs = (lg.argmax(-1) == y_in).float().mean(0)
            for k in range(N):
                if not found[k] and accs[k].item() >= 0.95:
                    tau[k] = r
                    found[k] = True
        return tau

    def make_tau_freeze_fn(tau_list, delay=0):
        def fn(r, T, device):
            f = torch.zeros(1, T, dtype=torch.bool, device=device)
            for k, tk in enumerate(tau_list):
                if r == tk + delay:
                    f[0, k] = True
            return f
        return fn

    res = {}
    for label, mode, steps, lr in [
        ("Baseline_L2_SampledPrefix", "sampled-prefix", 4500, 1.5e-3),
        ("Baseline_L2_PonderLM_RandEx", "random-exit", 3800, 1.5e-3),
        ("Baseline_L2_AllPrefix_TauAud", "all-prefix", 3200, 1.5e-3),
    ]:
        seed_all(42)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = LoopedTF1D(3, 6, d_model=128, n_heads=4, ffn_dim=512, n_layers=2).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
        t0 = time.time()
        model.train()
        for st in range(1, steps + 1):
            h_cur = random.choice([4, 8, 12, 16]) if st <= int(0.25 * steps) else 16
            xb, yb = sample_group_words(trans, 3, 256, h_cur)
            mk = torch.tril(torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE), diagonal=0)
            if mode == "sampled-prefix":
                # Sample one random prefix position per example (Zhou et al. Eq. 3).
                lg, _ = model(xb, h_cur, mk)
                ki = torch.randint(0, h_cur, (xb.size(0),), device=DEVICE)
                ar = torch.arange(xb.size(0), device=DEVICE)
                loss = F.cross_entropy(lg[ar, ki], yb[ar, ki])
            elif mode == "random-exit":
                # Random exit horizon R = H + U{0..8} with all-prefix supervision.
                r_ex = h_cur + random.randint(0, 8)
                lg, _ = model(xb, r_ex, mk)
                loss = F.cross_entropy(lg.reshape(-1, 6), yb.reshape(-1))
            else:
                lg, _ = model(xb, h_cur, mk)
                loss = F.cross_entropy(lg.reshape(-1, 6), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.time() - t0
        vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        with torch.no_grad():
            tau = find_true_frontier(model, x16, y16, max_R=20)
            l16, s16 = model(x16, 16, mk_tf)
            l64, _ = model(x16, 64, mk_tf)
            l500, s500 = model(x16, 500, mk_tf)
            # Evaluate both standard Freeze@k and empirical-frontier Freeze@tau(k).
            lf0_k, _ = model(x16, 16, mk_tf, freeze_fn=make_freeze_fn(0))
            lf0_tau, _ = model(x16, max(16, max(tau)), mk_tf, freeze_fn=make_tau_freeze_fn(tau, 0))
            lf2_tau, _ = model(x16, max(18, max(tau) + 2), mk_tf, freeze_fn=make_tau_freeze_fn(tau, 2))
            # AgedSwap at empirical frontier tau[c_pos] without receiver reset.
            tc = tau[c_pos]
            aged_tau = {}
            for age in [0, 4, 100]:
                _, s_src = model(xA, tc + age, mk_tf)
                ls, _ = model(xB, 16, mk_tf, swap={"loop": tc, "pos": c_pos, "state": s_src[:, c_pos].clone()})
                aged_tau[age] = round(endpoint_acc(ls[elig], yA[elig]), 2)

            r16_ep = endpoint_acc(l16, y16)
            r16_tr = traj_acc(l16, y16)
            r64_ep = endpoint_acc(l64, y16)
            r500_ep = endpoint_acc(l500, y16)
            f0_k = endpoint_acc(lf0_k, y16)
            f0_tau = endpoint_acc(lf0_tau, y16)
            f0_tau_tr = traj_acc(lf0_tau, y16)
            f2_tau = endpoint_acc(lf2_tau, y16)
            dr = rel_drift(s500, s16)

        res[label] = {
            "params": count_params(model),
            "train_s": round(train_s, 1),
            "vram_mb": round(vram, 1),
            "tau_frontier": tau,
            "r16_ep": round(r16_ep, 2),
            "r16_tr": round(r16_tr, 2),
            "r64_ep": round(r64_ep, 2),
            "r500_ep": round(r500_ep, 2),
            "frz0_at_k": round(f0_k, 2),
            "frz0_at_tau": round(f0_tau, 2),
            "frz0_at_tau_tr": round(f0_tau_tr, 2),
            "frz2_at_tau": round(f2_tau, 2),
            "aged_at_tau_0_4_100": aged_tau,
            "drift500": f"{dr:.2e}",
        }
        print(
            f"  [{label:27s}] {train_s:5.1f}s {vram:5.0f}MB | R16={r16_ep:5.1f}%(tr={r16_tr:5.1f}%) "
            f"R64={r64_ep:5.1f}% R500={r500_ep:5.1f}% | tau[6]={tc} | "
            f"Frz@k={f0_k:5.1f}% Frz@tau={f0_tau:5.1f}%(tr={f0_tau_tr:5.1f}%) @tau+2={f2_tau:5.1f}% | "
            f"Aged@tau(+0/+4/+100)={aged_tau[0]:4.1f}/{aged_tau[4]:4.1f}/{aged_tau[100]:4.1f}% | dr={dr:.1e}",
            flush=True,
        )
    return res


def run_stress_1_groups():
    print("\n[Stress 1] Non-solvable groups: S_4 (24 states) and A_5 (60 states)", flush=True)
    out = {}

    for gname, m_klh, H_klh, d_tf, steps_tf, steps_klh in [
        ("S4", 10, 2, 128, 3000, 2000),
        ("A5", 12, 3, 192, 4000, 2600),
    ]:
        trans, G, V = build_group_table(gname)
        trans_gpu = trans.to(DEVICE)
        print(f"\nGroup {gname}: |G|={G} states, |gens|={V}, H_train=16 (NoPE)", flush=True)

        seed_all(777)
        x16, y16 = sample_group_words(trans, V, 256, 16)
        x32, y32 = sample_group_words(trans, V, 256, 32)
        x48, y48 = sample_group_words(trans, V, 256, 48)
        x64, y64 = sample_group_words(trans, V, 256, 64)

        c_pos, c_loop = 6, 7
        xA, yA, xB, elig = make_counterfactual_swap_batch(trans, trans_gpu, V, 256, 16, c_pos)

        masks_tf = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=0) for L in [16, 32, 48, 64]}
        masks_klh = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=-1) for L in [16, 32, 48, 64]}

        g_res = {}
        for label, kind, steps, lr, kw in [
            (f"{gname}_Baseline_L2_TF", "tf", steps_tf, 1.2e-3, dict(vocab_size=V, out_classes=G, d_model=d_tf, n_heads=4, ffn_dim=4 * d_tf, n_layers=2)),
            (f"{gname}_KLH_Full", "klh", steps_klh, 4.5e-3, dict(vocab_size=V, out_classes=G, H=H_klh, m=m_klh, L=2, mcweeny_damp=1.0, sharp_pow=3.0)),
            (f"{gname}_KLH_NoMcWeeny", "klh", steps_klh, 4.5e-3, dict(vocab_size=V, out_classes=G, H=H_klh, m=m_klh, L=2, mcweeny_damp=0.0, sharp_pow=3.0)),
        ]:
            seed_all(42)
            if DEVICE.type == "cuda":
                torch.cuda.reset_peak_memory_stats(DEVICE)
            model = LoopedTF1D(**kw).to(DEVICE) if kind == "tf" else KLH1D(**kw).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
            t0 = time.time()
            model.train()
            for st in range(1, steps + 1):
                h_cur = random.choice([4, 8, 12, 16]) if (st <= int(0.2 * steps)) else 16
                xb, yb = sample_group_words(trans, V, 256 if kind == "tf" else 128, h_cur)
                mk = torch.tril(torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE), diagonal=0 if kind == "tf" else -1)
                lg, _ = model(xb, R=h_cur, mask=mk)
                loss = F.cross_entropy(lg.reshape(-1, G), yb.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            train_s = time.time() - t0
            vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

            model.eval()
            with torch.no_grad():
                mk = masks_tf if kind == "tf" else masks_klh
                l16, s16 = model(x16, 16, mk[16])
                l64, _ = model(x16, 64, mk[16])
                l500, s500 = model(x16, 500, mk[16])
                lf0, _ = model(x16, 16, mk[16], freeze_fn=make_freeze_fn(0))
                lf2, _ = model(x16, 18, mk[16], freeze_fn=make_freeze_fn(2))
                _, s_src = model(xA, c_loop + 100, mk[16])
                ls100, _ = model(xB, 16, mk[16], swap={"loop": c_loop, "pos": c_pos, "state": s_src[:, c_pos].clone()})
                llen32, _ = model(x32, 32, mk[32])
                llen48, _ = model(x48, 48, mk[48])
                llen64, _ = model(x64, 64, mk[64])

                r16_ep = endpoint_acc(l16, y16)
                r16_tr = traj_acc(l16, y16)
                r64_ep = endpoint_acc(l64, y16)
                r500_ep = endpoint_acc(l500, y16)
                frz0 = endpoint_acc(lf0, y16)
                frz0_tr = traj_acc(lf0, y16)
                frz2 = endpoint_acc(lf2, y16)
                ag100 = endpoint_acc(ls100[elig], yA[elig])
                len32 = endpoint_acc(llen32, y32)
                len48 = endpoint_acc(llen48, y48)
                len64 = endpoint_acc(llen64, y64)
                dr = rel_drift(s500, s16)

            g_res[label] = {
                "params": count_params(model),
                "train_s": round(train_s, 1),
                "vram_mb": round(vram, 1),
                "r16_ep": round(r16_ep, 2),
                "r16_tr": round(r16_tr, 2),
                "r64_ep": round(r64_ep, 2),
                "r500_ep": round(r500_ep, 2),
                "frz0": round(frz0, 2),
                "frz0_tr": round(frz0_tr, 2),
                "frz2": round(frz2, 2),
                "aged100": round(ag100, 2),
                "len32": round(len32, 2),
                "len48": round(len48, 2),
                "len64": round(len64, 2),
                "drift500": f"{dr:.2e}",
            }
            print(
                f"  [{label:22s}] {train_s:5.1f}s {vram:5.0f}MB | R16={r16_ep:5.1f}%(tr={r16_tr:5.1f}%) "
                f"R64={r64_ep:5.1f}% R500={r500_ep:5.1f}% | Frz@0={frz0:5.1f}%(tr={frz0_tr:5.1f}%) @2={frz2:5.1f}% | "
                f"Aged+100={ag100:5.1f}% | Len[32/48/64]={len32:4.1f}/{len48:4.1f}/{len64:4.1f}% | dr={dr:.1e}",
                flush=True,
            )
        out[gname] = g_res
    return out


def sample_dyck2(B, H, max_depth=8):
    """Sample valid Dyck-2 prefixes with bounded stack depth <= max_depth.

    Tokens: 0='(', 1=')', 2='[', 3=']'.
    Targets:
      y_depth: stack depth in 0..max_depth (9 classes)
      y_top:   0=EMPTY, 1='(', 2='[' (3 classes)
      combined class = y_depth * 3 + y_top (27 classes; 1 + 2 * max_depth = 17 reachable)
    """
    x = torch.zeros(B, H, dtype=torch.long)
    y_dep = torch.zeros(B, H, dtype=torch.long)
    y_top = torch.zeros(B, H, dtype=torch.long)
    for b in range(B):
        stack = []
        for t in range(H):
            can_push = len(stack) < max_depth
            can_pop = len(stack) > 0
            if can_push and can_pop:
                push = random.random() < 0.52
            elif can_push:
                push = True
            else:
                push = False
            if push:
                br = random.choice([0, 2])
                stack.append(br)
                tok = br
            else:
                top = stack.pop()
                tok = top + 1  # 1=')' or 3=']'
            x[b, t] = tok
            y_dep[b, t] = len(stack)
            y_top[b, t] = 0 if not stack else (1 if stack[-1] == 0 else 2)
    y_comb = y_dep * 3 + y_top
    return x.to(DEVICE), y_comb.to(DEVICE), y_dep.to(DEVICE), y_top.to(DEVICE)


def run_stress_2_dyck2():
    print("\n[Stress 2] Context-free Dyck-2 stack tracking (depth 0..8 + top-of-stack, H=24->48)", flush=True)
    max_d = 8
    n_cls = (max_d + 1) * 3
    H_tr = 24
    seed_all(101)
    x24, y24, _, _ = sample_dyck2(256, 24, max_depth=max_d)
    x36, y36, _, _ = sample_dyck2(256, 36, max_depth=max_d)
    x48, y48, _, _ = sample_dyck2(256, 48, max_depth=max_d)
    masks_tf = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=0) for L in [24, 36, 48]}
    masks_klh = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=-1) for L in [24, 36, 48]}

    res = {}
    for label, kind, steps, lr, kw in [
        ("Dyck2_Baseline_L2_TF", "tf", 2600, 1.5e-3, dict(vocab_size=4, out_classes=n_cls, d_model=128, n_heads=4, ffn_dim=512, n_layers=2)),
        ("Dyck2_KLH_Full", "klh", 1800, 5.0e-3, dict(vocab_size=4, out_classes=n_cls, H=2, m=10, L=2, mcweeny_damp=1.0, sharp_pow=3.0)),
        ("Dyck2_KLH_NoMcWeeny", "klh", 1800, 5.0e-3, dict(vocab_size=4, out_classes=n_cls, H=2, m=10, L=2, mcweeny_damp=0.0, sharp_pow=3.0)),
    ]:
        seed_all(42)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = LoopedTF1D(**kw).to(DEVICE) if kind == "tf" else KLH1D(**kw).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
        t0 = time.time()
        model.train()
        for st in range(1, steps + 1):
            h_cur = random.choice([8, 16, 24]) if st <= int(0.2 * steps) else H_tr
            xb, yb, _, _ = sample_dyck2(192 if kind == "tf" else 128, h_cur, max_depth=max_d)
            mk = torch.tril(torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE), diagonal=0 if kind == "tf" else -1)
            lg, _ = model(xb, R=h_cur, mask=mk)
            loss = F.cross_entropy(lg.reshape(-1, n_cls), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.time() - t0
        vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        with torch.no_grad():
            mk = masks_tf if kind == "tf" else masks_klh
            l24, s24 = model(x24, 24, mk[24])
            l64, _ = model(x24, 64, mk[24])
            l500, s500 = model(x24, 500, mk[24])
            lf0, _ = model(x24, 24, mk[24], freeze_fn=make_freeze_fn(0))
            lf2, _ = model(x24, 26, mk[24], freeze_fn=make_freeze_fn(2))
            l36, _ = model(x36, 36, mk[36])
            l48, _ = model(x48, 48, mk[48])

            r24_tok = token_acc(l24, y24)
            r24_ep = endpoint_acc(l24, y24)
            r24_tr = traj_acc(l24, y24)
            r64_ep = endpoint_acc(l64, y24)
            r500_ep = endpoint_acc(l500, y24)
            frz0_ep = endpoint_acc(lf0, y24)
            frz0_tr = traj_acc(lf0, y24)
            frz2_ep = endpoint_acc(lf2, y24)
            len36_ep = endpoint_acc(l36, y36)
            len48_ep = endpoint_acc(l48, y48)
            dr = rel_drift(s500, s24)

        res[label] = {
            "params": count_params(model),
            "train_s": round(train_s, 1),
            "vram_mb": round(vram, 1),
            "r24_tok": round(r24_tok, 2),
            "r24_ep": round(r24_ep, 2),
            "r24_tr": round(r24_tr, 2),
            "r64_ep": round(r64_ep, 2),
            "r500_ep": round(r500_ep, 2),
            "frz0_ep": round(frz0_ep, 2),
            "frz0_tr": round(frz0_tr, 2),
            "frz2_ep": round(frz2_ep, 2),
            "len36_ep": round(len36_ep, 2),
            "len48_ep": round(len48_ep, 2),
            "drift500": f"{dr:.2e}",
        }
        print(
            f"  [{label:22s}] {train_s:5.1f}s {vram:5.0f}MB | R24 tok={r24_tok:5.1f}% ep={r24_ep:5.1f}%(tr={r24_tr:5.1f}%) | "
            f"R64={r64_ep:5.1f}% R500={r500_ep:5.1f}% | Frz@0={frz0_ep:5.1f}%(tr={frz0_tr:5.1f}%) @2={frz2_ep:5.1f}% | "
            f"Len[36/48]={len36_ep:4.1f}/{len48_ep:4.1f}% | dr={dr:.1e}",
            flush=True,
        )
    return res


def sample_cyclic_graphs(B, N, p_edge=0.18, max_dist=8):
    """Sample random directed cyclic graphs with N nodes.

    Node features: 0=normal, 1=source.
    Target per node: shortest directed distance from source clipped to 0..max_dist,
    or max_dist + 1 when unreachable.
    """
    adj = torch.zeros(B, N, N, dtype=torch.bool)
    x = torch.zeros(B, N, dtype=torch.long)
    y = torch.full((B, N), max_dist + 1, dtype=torch.long)
    for b in range(B):
        perm = list(range(N))
        random.shuffle(perm)
        src = perm[0]
        x[b, src] = 1
        nbrs = [[] for _ in range(N)]
        for i in range(N):
            for j in range(N):
                if i != j and random.random() < p_edge:
                    adj[b, j, i] = True  # adj[b, j, i] encodes directed edge i -> j
                    nbrs[i].append(j)
        # Backbone path plus back-edge to guarantee cycles and non-trivial reachability.
        for k in range(min(N - 1, 6)):
            u, v = perm[k], perm[k + 1]
            if not adj[b, v, u]:
                adj[b, v, u] = True
                nbrs[u].append(v)
        u_back, v_back = perm[min(N - 1, 5)], perm[1]
        if not adj[b, v_back, u_back]:
            adj[b, v_back, u_back] = True
            nbrs[u_back].append(v_back)

        dist = [-1] * N
        dist[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for u in range(N):
            if dist[u] == -1:
                y[b, u] = max_dist + 1
            else:
                y[b, u] = min(dist[u], max_dist)
    return x.to(DEVICE), adj.to(DEVICE), y.to(DEVICE)


class KLHGraphCyclic(nn.Module):
    """KLH-EA for directed cyclic graphs with optional max-min shortcut suppression."""

    def __init__(self, out_classes=10, H=2, m=6, L=2, mcweeny_damp=0.0, use_maxmin=False):
        super().__init__()
        self.H = H
        self.m = m
        self.L = L
        self.mcweeny_damp = mcweeny_damp
        self.use_maxmin = use_maxmin
        d_in = H * m * m
        B_init = torch.randn(2, H, m, 2)
        B_init, _ = torch.linalg.qr(B_init)
        self.U_tok = nn.Parameter(B_init * 2.0)
        self.proj_Q = nn.Linear(d_in, d_in)
        self.W_key = nn.Parameter(torch.randn(H, 2, m, m) * (0.5 / math.sqrt(m)))
        self.proj_C = nn.Linear(d_in, H * L * m * m)
        self.proj_A = nn.Linear(d_in, H * L * m * m)
        self.proj_K = nn.Linear(d_in, H * L * m * m)
        self.head = nn.Linear(d_in, out_classes)

    def forward(self, x, R, adj_mask):
        B, N = x.shape
        H, m, L = self.H, self.m, self.L
        E = mcweeny(cayley_lowner(self.U_tok @ self.U_tok.transpose(-1, -2)))[x]
        Ef = E.reshape(B, N, -1)
        Qr = self.proj_Q(Ef).view(B, N, H, m, m)
        Q = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        Cr = self.proj_C(Ef).view(B, N, H, L, m, m)
        C = torch.einsum("nthlpq,nthlrq->nthpr", Cr, Cr) * 0.25
        A_ops = self.proj_A(Ef).view(B, N, H, L, m, m)
        K_ops = self.proj_K(Ef).view(B, N, H, L, m, m)
        P = torch.zeros(B, N, H, m, m, device=x.device, dtype=C.dtype)
        for _ in range(R):
            Kz = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key, P, self.W_key)
            K = cayley_lowner(Kz)
            U, _ = klh_graph_aggregate(Q, K, P, adj_mask, use_maxmin=self.use_maxmin, sharp_pow=1.0, chunk_size=16)
            Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops) + torch.einsum("nthlpq,nthqr,nthlsr->nthps", K_ops, P, K_ops)
            P = mcweeny(cayley_lowner(Z), damp=self.mcweeny_damp)
        return self.head(P.reshape(B, N, -1)), P


def run_stress_3_cyclic_graphs():
    print("\n[Stress 3] Directed cyclic graphs: shortest path (N=16 -> OOD N=24, 32 and R=500)", flush=True)
    max_d = 8
    n_cls = max_d + 2  # 0..max_dist plus unreachable
    seed_all(303)
    x16, a16, y16 = sample_cyclic_graphs(256, 16, p_edge=0.16, max_dist=max_d)
    x24, a24, y24 = sample_cyclic_graphs(256, 24, p_edge=0.11, max_dist=max_d)
    x32, a32, y32 = sample_cyclic_graphs(256, 32, p_edge=0.08, max_dist=max_d)
    eye16 = torch.eye(16, dtype=torch.bool, device=DEVICE).unsqueeze(0)
    eye24 = torch.eye(24, dtype=torch.bool, device=DEVICE).unsqueeze(0)
    eye32 = torch.eye(32, dtype=torch.bool, device=DEVICE).unsqueeze(0)

    res = {}
    for label, kind, steps, lr, kw in [
        ("Graph_Baseline_L2_TF", "tf", 1200, 1.5e-3, dict(vocab_size=2, out_classes=n_cls, d_model=128, n_heads=4, ffn_dim=256, n_layers=2)),
        ("Graph_KLH_FullMcW", "klh", 1000, 5.0e-3, dict(out_classes=n_cls, H=2, m=6, L=2, mcweeny_damp=1.0, use_maxmin=False)),
        ("Graph_KLH_NoMcW_Lowner", "klh", 1000, 5.0e-3, dict(out_classes=n_cls, H=2, m=6, L=2, mcweeny_damp=0.0, use_maxmin=False)),
        ("Graph_KLH_NoMcW_MaxMin", "klh", 1000, 5.0e-3, dict(out_classes=n_cls, H=2, m=6, L=2, mcweeny_damp=0.0, use_maxmin=True)),
    ]:
        seed_all(42)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = LoopedTF1D(**kw).to(DEVICE) if kind == "tf" else KLHGraphCyclic(**kw).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
        t0 = time.time()
        model.train()
        for _ in range(steps):
            xb, ab, yb = sample_cyclic_graphs(128, 16, p_edge=0.16, max_dist=max_d)
            mk = (ab | eye16) if kind == "tf" else ab
            lg, _ = model(xb, 12, mk)
            loss = F.cross_entropy(lg.reshape(-1, n_cls), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.time() - t0
        vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        with torch.no_grad():
            mk16 = (a16 | eye16) if kind == "tf" else a16
            mk24 = (a24 | eye24) if kind == "tf" else a24
            mk32 = (a32 | eye32) if kind == "tf" else a32
            l12, s12 = model(x16, 12, mk16)
            l200, _ = model(x16, 200, mk16)
            l500, s500 = model(x16, 500, mk16)
            lo24, _ = model(x24, 24, mk24)
            lo32, _ = model(x32, 32, mk32)

            acc12 = token_acc(l12, y16)
            g12 = traj_acc(l12, y16)
            acc200 = token_acc(l200, y16)
            acc500 = token_acc(l500, y16)
            g500 = traj_acc(l500, y16)
            acc24 = token_acc(lo24, y24)
            acc32 = token_acc(lo32, y32)
            dr = rel_drift(s500, s12)

        res[label] = {
            "params": count_params(model),
            "train_s": round(train_s, 1),
            "vram_mb": round(vram, 1),
            "r12_node": round(acc12, 2),
            "r12_graph": round(g12, 2),
            "r200_node": round(acc200, 2),
            "r500_node": round(acc500, 2),
            "r500_graph": round(g500, 2),
            "ood_n24": round(acc24, 2),
            "ood_n32": round(acc32, 2),
            "drift500": f"{dr:.2e}",
        }
        print(
            f"  [{label:23s}] {train_s:5.1f}s {vram:5.0f}MB | R12={acc12:5.1f}%(gr={g12:5.1f}%) | "
            f"R200={acc200:5.1f}% R500={acc500:5.1f}%(gr={g500:5.1f}%) | "
            f"OOD N24={acc24:5.1f}% N32={acc32:5.1f}% | dr={dr:.1e}",
            flush=True,
        )
    return res


def run_stress_4_noise_and_seeds():
    print("\n[Stress 4] State noise perturbation and 3-seed statistics (Mealy S_3)", flush=True)
    trans = build_s3_table()

    seed_all(555)
    x16, y16 = sample_group_words(trans, 3, 256, 16)
    x32, y32 = sample_group_words(trans, 3, 256, 32)
    x64, y64 = sample_group_words(trans, 3, 256, 64)
    mk_tf = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=0) for L in [16, 32, 64]}
    mk_klh = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=-1) for L in [16, 32, 64]}
    sigmas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]
    seeds = [42, 137, 2026]

    def ms(vals):
        m = sum(vals) / len(vals)
        s = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
        return round(m, 2), round(s, 2)

    res = {}
    for label, kind, steps, lr, kw in [
        ("S3_Baseline_L2_TF", "tf", 2800, 1.5e-3, dict(vocab_size=3, out_classes=6, d_model=128, n_heads=4, ffn_dim=512, n_layers=2)),
        ("S3_KLH_FullMcW", "klh", 1200, 6.0e-3, dict(vocab_size=3, out_classes=6, H=2, m=8, L=2, mcweeny_damp=1.0, sharp_pow=3.0)),
        ("S3_KLH_NoMcW", "klh", 1200, 6.0e-3, dict(vocab_size=3, out_classes=6, H=2, m=8, L=2, mcweeny_damp=0.0, sharp_pow=3.0)),
    ]:
        seed_runs = []
        for sd in seeds:
            seed_all(sd)
            model = LoopedTF1D(**kw).to(DEVICE) if kind == "tf" else KLH1D(**kw).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
            model.train()
            for st in range(1, steps + 1):
                h_cur = random.choice([4, 8, 12, 16]) if (kind == "tf" and st <= int(0.25 * steps)) else 16
                xb, yb = sample_group_words(trans, 3, 256 if kind == "tf" else 128, h_cur)
                mk = torch.tril(torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE), diagonal=0 if kind == "tf" else -1)
                lg, _ = model(xb, h_cur, mk)
                loss = F.cross_entropy(lg.reshape(-1, 6), yb.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                mk = mk_tf if kind == "tf" else mk_klh
                l16, s16 = model(x16, 16, mk[16])
                l500, _ = model(x16, 500, mk[16])
                lf0, _ = model(x16, 16, mk[16], freeze_fn=make_freeze_fn(0))
                l32, _ = model(x32, 32, mk[32])
                l64, _ = model(x64, 64, mk[64])
                # Scale perturbation by state RMS at pos 6 for fair TF vs KLH comparison.
                state_rms = s16[:, 6].pow(2).mean().sqrt().item() + 1e-8
                noise_acc = {}
                for sig in sigmas:
                    g_rng = torch.Generator(device=DEVICE).manual_seed(9999 + sd)
                    eps = torch.randn(s16[:, 6].shape, generator=g_rng, device=DEVICE, dtype=s16.dtype) * (sig * state_rms)
                    ln, _ = model(x16, 16, mk[16], noise={"loop": 7, "pos": 6, "eps": eps})
                    noise_acc[str(sig)] = round(endpoint_acc(ln, y16), 2)
                seed_runs.append({
                    "seed": sd,
                    "r16": round(endpoint_acc(l16, y16), 2),
                    "r500": round(endpoint_acc(l500, y16), 2),
                    "frz0": round(endpoint_acc(lf0, y16), 2),
                    "len32": round(endpoint_acc(l32, y32), 2),
                    "len64": round(endpoint_acc(l64, y64), 2),
                    "noise": noise_acc,
                })

        agg = {
            "r16": ms([r["r16"] for r in seed_runs]),
            "r500": ms([r["r500"] for r in seed_runs]),
            "frz0": ms([r["frz0"] for r in seed_runs]),
            "len32": ms([r["len32"] for r in seed_runs]),
            "len64": ms([r["len64"] for r in seed_runs]),
            "noise_mean": {str(sig): ms([r["noise"][str(sig)] for r in seed_runs]) for sig in sigmas},
            "seeds": seed_runs,
        }
        res[label] = agg
        n_str = " / ".join(f"{agg['noise_mean'][str(s)][0]:4.1f}" for s in sigmas)
        print(
            f"  [{label:18s}] 3-seed | R16={agg['r16'][0]:5.1f}+/-{agg['r16'][1]:3.1f}% "
            f"R500={agg['r500'][0]:5.1f}+/-{agg['r500'][1]:3.1f}% Frz@0={agg['frz0'][0]:5.1f}+/-{agg['frz0'][1]:3.1f}% "
            f"Len64={agg['len64'][0]:4.1f}% | Noise[0/.05/.1/.2/.35/.5]={n_str}%",
            flush=True,
        )
    return res


def sample_ic_multihop(B, n_hops, n_ent=6, n_rel=2, ns_ent=8, ns_rel=4, rng=None):
    """Sample in-context multi-hop graph composition instances.

    Prefix has P = 1 + n_ent * n_rel tokens: [START(e0)] followed by shuffled
    [EDGE(u, r, v)] rows. Query has n_hops tokens [HOP(r_1), ..., HOP(r_k)],
    with target equal to the entity reached after k hops.
    """
    if rng is None:
        rng = random
    P = 1 + n_ent * n_rel
    T = P + n_hops
    kind = torch.zeros(B, T, dtype=torch.long)
    f_u = torch.full((B, T), ns_ent, dtype=torch.long)
    f_r = torch.full((B, T), ns_rel, dtype=torch.long)
    f_v = torch.full((B, T), ns_ent, dtype=torch.long)
    tgt = torch.zeros(B, n_hops, dtype=torch.long)

    for i in range(B):
        e_map = rng.sample(range(ns_ent), n_ent)
        r_map = rng.sample(range(ns_rel), n_rel)
        # Random functional graph per relation
        adj = [[rng.randrange(n_ent) for _ in range(n_rel)] for _ in range(n_ent)]
        start = rng.randrange(n_ent)
        kind[i, 0] = 0
        f_u[i, 0] = e_map[start]
        rows = [(u, r, adj[u][r]) for u in range(n_ent) for r in range(n_rel)]
        rng.shuffle(rows)
        for idx, (u, r, v) in enumerate(rows, start=1):
            kind[i, idx] = 1
            f_u[i, idx] = e_map[u]
            f_r[i, idx] = r_map[r]
            f_v[i, idx] = e_map[v]
        cur = start
        for k in range(n_hops):
            r = rng.randrange(n_rel)
            cur = adj[cur][r]
            kind[i, P + k] = 2
            f_r[i, P + k] = r_map[r]
            tgt[i, k] = e_map[cur]
    return (kind.to(DEVICE), f_u.to(DEVICE), f_r.to(DEVICE), f_v.to(DEVICE)), tgt.to(DEVICE)


class MHFactorEmb(nn.Module):
    def __init__(self, d, ns_ent=8, ns_rel=4):
        super().__init__()
        self.ek = nn.Embedding(3, d)
        self.eu = nn.Embedding(ns_ent + 1, d, padding_idx=ns_ent)
        self.er = nn.Embedding(ns_rel + 1, d, padding_idx=ns_rel)
        self.ev = nn.Embedding(ns_ent + 1, d, padding_idx=ns_ent)

    def forward(self, xt):
        k, u, r, v = xt
        return self.ek(k) + self.eu(u) + self.er(r) + self.ev(v)


class MHBaselineTF(nn.Module):
    def __init__(self, d_model=128, n_heads=4, ffn_dim=512, n_layers=2, ns_ent=8):
        super().__init__()
        self.emb = MHFactorEmb(d_model)
        self.layers = nn.ModuleList([PreLNLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, ns_ent)

    def forward(self, xt, R, mask, P_len, freeze_fn=None):
        E = self.emb(xt)
        B, T, _ = E.shape
        h = torch.zeros_like(E)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E.device)
        for r in range(1, R + 1):
            cur = h + E
            for layer in self.layers:
                cur = layer(cur, mask)
            if freeze_fn is not None:
                h = torch.where(frozen.unsqueeze(-1), h, cur)
                frozen = frozen | freeze_fn(r, T, E.device)
            else:
                h = cur
        return self.head(self.ln(h[:, P_len:])), h


class MHKLHSublayer(nn.Module):
    def __init__(self, H=4, m=5, L=2, sharp_pow=2.0, q_p=False, k_p=True):
        super().__init__()
        self.H = H
        self.m = m
        self.L = L
        self.sharp_pow = sharp_pow
        self.q_p = q_p
        self.k_p = k_p
        d = H * m * m
        self.proj_Q = nn.Sequential(nn.Linear(2 * d if q_p else d, d), nn.SiLU(), nn.Linear(d, d))
        self.proj_K = nn.Sequential(nn.Linear(2 * d if k_p else d, d), nn.SiLU(), nn.Linear(d, d))
        self.proj_C = nn.Linear(d, H * L * m * m)
        self.proj_A = nn.Sequential(nn.Linear(2 * d if q_p else d, d), nn.SiLU(), nn.Linear(d, H * L * m * m))
        nn.init.normal_(self.proj_A[-1].weight, std=0.15 / math.sqrt(d))
        nn.init.zeros_(self.proj_A[-1].bias)

    def forward(self, E, Ef, P, mask, damp=1.0):
        B, T = E.shape[0], E.shape[1]
        H, m, L = self.H, self.m, self.L
        Pf = P.reshape(B, T, -1)
        qf = torch.cat([Ef, Pf], -1) if self.q_p else Ef
        kf = torch.cat([Ef, Pf], -1) if self.k_p else Ef
        Qr = self.proj_Q(qf).view(B, T, H, m, m)
        Kr = self.proj_K(kf).view(B, T, H, m, m)
        Q = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        K = cayley_lowner(Kr @ Kr.transpose(-1, -2))
        U, _ = klh_graph_aggregate(Q, K, 0.5 * (E + P), mask, use_maxmin=True, sharp_pow=self.sharp_pow, chunk_size=16)
        Cr = self.proj_C(Ef).view(B, T, H, L, m, m)
        C = torch.einsum("nthlpq,nthlrq->nthpr", Cr, Cr) * 0.25
        Ao = self.proj_A(qf).view(B, T, H, L, m, m)
        Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", Ao, U, Ao)
        return mcweeny(cayley_lowner(Z), damp=damp)


class MHKLH(nn.Module):
    def __init__(self, H=4, m=5, L=2, mcweeny_damp=1.0, ns_ent=8):
        super().__init__()
        self.H = H
        self.m = m
        self.mcweeny_damp = mcweeny_damp
        self.emb = MHFactorEmb(H * m * 2)
        self.sub1 = MHKLHSublayer(H=H, m=m, L=L, sharp_pow=2.0, q_p=False, k_p=True)
        self.sub2 = MHKLHSublayer(H=H, m=m, L=L, sharp_pow=3.0, q_p=True, k_p=False)
        self.head = nn.Linear(H * m * m, ns_ent)

    def forward(self, xt, R, mask, P_len, freeze_fn=None):
        B, T = xt[0].shape
        U_tok = self.emb(xt).view(B, T, self.H, self.m, 2)
        E = mcweeny(cayley_lowner(U_tok @ U_tok.transpose(-1, -2)))
        Ef = E.reshape(B, T, -1)
        P = torch.zeros(B, T, self.H, self.m, self.m, device=E.device, dtype=E.dtype)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E.device)
        for r in range(1, R + 1):
            Pm = self.sub1(E, Ef, P, mask, damp=self.mcweeny_damp)
            Pn = self.sub2(E, Ef, Pm, mask, damp=self.mcweeny_damp)
            if freeze_fn is not None:
                P = torch.where(frozen.view(B, T, 1, 1, 1), P, Pn)
                frozen = frozen | freeze_fn(r, T, E.device)
            else:
                P = Pn
        return self.head(P[:, P_len:].reshape(B, T - P_len, -1)), P


def make_ic_mask(P, H, inc_self):
    T = P + H
    m = torch.zeros(T, T, dtype=torch.bool, device=DEVICE)
    m[:P, :P] = True
    m[P:, :P] = True
    m[P:, P:] = torch.tril(torch.ones(H, H, dtype=torch.bool, device=DEVICE), diagonal=0 if inc_self else -1)
    if not inc_self:
        m[:P, :P].fill_diagonal_(False)
    return m


def run_stress_5_ic_multihop():
    print("\n[Stress 5] In-context multi-hop graph composition (train 1-2 hops -> eval 3, 4, 6 hops)", flush=True)
    P_len = 13
    ev_rng = random.Random(20261128)
    te = {k: sample_ic_multihop(256, k, rng=ev_rng) for k in [1, 2, 3, 4, 6]}

    res = {}
    for label, kind, steps, lr, kw in [
        ("MH_Baseline_L2_TF", "tf", 3500, 1.0e-3, dict(d_model=128, n_heads=4, ffn_dim=512, n_layers=2)),
        ("MH_KLH_Full", "klh", 3200, 3.5e-3, dict(H=4, m=5, L=2, mcweeny_damp=1.0)),
        ("MH_KLH_NoMcWeeny", "klh", 3200, 3.5e-3, dict(H=4, m=5, L=2, mcweeny_damp=0.0)),
    ]:
        seed_all(42)
        tr_rng = random.Random(77)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = MHBaselineTF(**kw).to(DEVICE) if kind == "tf" else MHKLH(**kw).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
        masks = {k: make_ic_mask(P_len, k, inc_self=(kind == "tf")) for k in [1, 2, 3, 4, 6]}
        t0 = time.time()
        model.train()
        for st in range(1, steps + 1):
            k_tr = 1 if (st <= 900 or tr_rng.random() < 0.35) else 2
            bx, by = sample_ic_multihop(128, k_tr, rng=tr_rng)
            lg, _ = model(bx, k_tr, masks[k_tr], P_len)
            loss = F.cross_entropy(lg.reshape(-1, 8), by.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.time() - t0
        vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        with torch.no_grad():
            accs = {}
            for k in [1, 2, 3, 4, 6]:
                bx, by = te[k]
                lg, _ = model(bx, k, masks[k], P_len)
                accs[f"h{k}"] = round(endpoint_acc(lg, by), 2)
            # Retention at R=64 and Freeze@0 on 4-hop OOD.
            bx4, by4 = te[4]
            lg4_64, _ = model(bx4, 64, masks[4], P_len)
            lg4_f0, _ = model(bx4, 4, masks[4], P_len, freeze_fn=make_freeze_fn(0, offset=P_len))
            h4_r64 = round(endpoint_acc(lg4_64, by4), 2)
            h4_f0 = round(endpoint_acc(lg4_f0, by4), 2)
        res[label] = {
            "params": count_params(model),
            "train_s": round(train_s, 1),
            "vram_mb": round(vram, 1),
            **accs,
            "h4_r64": h4_r64,
            "h4_frz0": h4_f0,
        }
        print(
            f"  [{label:19s}] {train_s:5.1f}s {vram:5.0f}MB | ID[1H/2H]={accs['h1']:5.1f}/{accs['h2']:5.1f}% | "
            f"OOD[3H/4H/6H]={accs['h3']:5.1f}/{accs['h4']:5.1f}/{accs['h6']:5.1f}% | 4H@R64={h4_r64:5.1f}% 4H@Frz0={h4_f0:5.1f}%",
            flush=True,
        )
    return res


def main():
    t0 = time.time()
    print(f"GPU: {(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)
    out = {
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'),
        "stress_0_zhou_baselines_tau": run_stress_0_zhou_baselines(),
        "stress_1_groups_s4_a5": run_stress_1_groups(),
        "stress_2_dyck2_stack": run_stress_2_dyck2(),
        "stress_3_cyclic_graphs": run_stress_3_cyclic_graphs(),
        "stress_4_noise_3seeds": run_stress_4_noise_and_seeds(),
        "stress_5_ic_multihop_ood": run_stress_5_ic_multihop(),
        "total_wall_s": round(time.time() - t0, 1),
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "klh_5090_round4_stress.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted in {out['total_wall_s']}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
