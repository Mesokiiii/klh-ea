"""In-context Mealy composition and S_5 word-problem experiments.

Evaluates HybridKLHMealy vs. BossBaselineTF on random minimal Mealy machines
(in-context transition tables, length generalization up to 4x, state freezing,
and aged state swaps) and KLH1D vs. LoopedTF1D on the 120-state S_5 automaton.
"""

import json
import math
import random
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def cayley_lowner(Z):
    """Operator-monotone resolvent Z (I + Z)^{-1} mapping PSD Z into [0, I)."""
    m = Z.shape[-1]
    eye = torch.eye(m, device=Z.device, dtype=Z.dtype)
    return torch.linalg.solve(eye + Z, Z)


def mcweeny(X, damp=1.0):
    if damp <= 0.0:
        return X
    X2 = X @ X
    M = 3.0 * X2 - 2.0 * (X2 @ X)
    return M if damp >= 1.0 else (1.0 - damp) * X + damp * M


def klh_graph_aggregate(Q, K, V, mask, use_maxmin=True, sharp_pow=3.0, chunk_size=16, eps=1e-6):
    """Aggregate neighbor states with optional two-hop max-min suppression."""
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


def make_freeze_fn(delay=0, offset=0):
    def fn(r, T, device):
        f = torch.zeros(1, T, dtype=torch.bool, device=device)
        k = r - delay
        if 1 <= k <= (T - offset):
            f[0, offset + k - 1] = True
        return f

    return fn


class PreLNLayer(nn.Module):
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
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_bool)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


def gen_minimal_mealy(n_states=4, n_inputs=2, n_outputs=2, rng=None):
    """Sample a random reachable, minimal Mealy machine."""
    if rng is None:
        rng = random
    while True:
        delta = [[-1] * n_inputs for _ in range(n_states)]
        lam = [[0] * n_inputs for _ in range(n_states)]
        others = list(range(1, n_states))
        rng.shuffle(others)
        unused = [(0, a) for a in range(n_inputs)]
        for s in others:
            u, a = unused.pop(rng.randrange(len(unused)))
            delta[u][a] = s
            for aa in range(n_inputs):
                unused.append((s, aa))
        for u, a in unused:
            delta[u][a] = rng.randrange(n_states)
        outs = set()
        for u in range(n_states):
            for a in range(n_inputs):
                y = rng.randrange(n_outputs)
                lam[u][a] = y
                outs.add(y)
        if len(outs) < n_outputs:
            continue
        # Partition refinement to verify state minimality.
        part = [tuple(lam[u]) for u in range(n_states)]
        for _ in range(n_states):
            nxt_part = [
                (part[u], tuple(part[delta[u][a]] for a in range(n_inputs)))
                for u in range(n_states)
            ]
            if len(set(nxt_part)) == len(set(part)):
                break
            part = nxt_part
        if len(set(part)) == n_states:
            return delta, lam


def sample_ic_boss_batch(B, H, n_states=4, n_inputs=2, n_outputs=2, ns_q=8, ns_a=4, ns_y=2, rng=None):
    if rng is None:
        rng = random
    P = 1 + n_states * n_inputs
    T = P + H
    kind = torch.zeros(B, T, dtype=torch.long)
    fq = torch.full((B, T), ns_q, dtype=torch.long)
    fa = torch.full((B, T), ns_a, dtype=torch.long)
    fq2 = torch.full((B, T), ns_q, dtype=torch.long)
    fy = torch.full((B, T), ns_y, dtype=torch.long)
    tq = torch.zeros(B, H, dtype=torch.long)
    ty = torch.zeros(B, H, dtype=torch.long)

    n_m = max(1, B // 8)
    machines = [gen_minimal_mealy(n_states, n_inputs, n_outputs, rng) for _ in range(n_m)]
    for i in range(B):
        delta, lam = machines[i % n_m]
        sm = rng.sample(range(ns_q), n_states)
        am = rng.sample(range(ns_a), n_inputs)
        ym = rng.sample(range(ns_y), n_outputs)
        kind[i, 0] = 0
        fq[i, 0] = sm[0]
        rows = [(q, a, delta[q][a], lam[q][a]) for q in range(n_states) for a in range(n_inputs)]
        rng.shuffle(rows)
        for idx, (q, a, q2, y) in enumerate(rows, 1):
            kind[i, idx] = 1
            fq[i, idx] = sm[q]
            fa[i, idx] = am[a]
            fq2[i, idx] = sm[q2]
            fy[i, idx] = ym[y]
        cur = 0
        for k in range(H):
            a = rng.randrange(n_inputs)
            y = lam[cur][a]
            cur = delta[cur][a]
            kind[i, P + k] = 2
            fa[i, P + k] = am[a]
            tq[i, k] = sm[cur]
            ty[i, k] = ym[y]
    return (
        (kind.to(DEVICE), fq.to(DEVICE), fa.to(DEVICE), fq2.to(DEVICE), fy.to(DEVICE)),
        tq.to(DEVICE),
        ty.to(DEVICE),
    )


def sample_ic_boss_swaps(
    B, H, c_act=3, n_states=4, n_inputs=2, n_outputs=2, ns_q=8, ns_a=4, ns_y=2, rng=None
):
    if rng is None:
        rng = random
    P = 1 + n_states * n_inputs
    T = P + H

    def alloc():
        return (
            torch.zeros(B, T, dtype=torch.long),
            torch.full((B, T), ns_q, dtype=torch.long),
            torch.full((B, T), ns_a, dtype=torch.long),
            torch.full((B, T), ns_q, dtype=torch.long),
            torch.full((B, T), ns_y, dtype=torch.long),
            torch.zeros(B, H, dtype=torch.long),
            torch.zeros(B, H, dtype=torch.long),
        )

    S_d = alloc()
    B_d = alloc()
    for i in range(B):
        delta, lam = gen_minimal_mealy(n_states, n_inputs, n_outputs, rng)
        sm = rng.sample(range(ns_q), n_states)
        am = rng.sample(range(ns_a), n_inputs)
        ym = rng.sample(range(ns_y), n_outputs)
        rows = [(q, a, delta[q][a], lam[q][a]) for q in range(n_states) for a in range(n_inputs)]
        rng.shuffle(rows)
        for _ in range(50):
            aS = [rng.randrange(n_inputs) for _ in range(c_act + 1)]
            aB = [rng.randrange(n_inputs) for _ in range(c_act + 1)]
            qS, qB = 0, 0
            for a in aS:
                qS = delta[qS][a]
            for a in aB:
                qB = delta[qB][a]
            if qS != qB:
                break
        suf = [rng.randrange(n_inputs) for _ in range(H - c_act - 1)]
        for dat, full in [(S_d, aS + suf), (B_d, aB + suf)]:
            kind, fq, fa, fq2, fy, tq, ty = dat
            kind[i, 0] = 0
            fq[i, 0] = sm[0]
            for idx, (q, a, q2, y) in enumerate(rows, 1):
                kind[i, idx] = 1
                fq[i, idx] = sm[q]
                fa[i, idx] = am[a]
                fq2[i, idx] = sm[q2]
                fy[i, idx] = ym[y]
            cur = 0
            for k in range(H):
                a = full[k]
                y = lam[cur][a]
                cur = delta[cur][a]
                kind[i, P + k] = 2
                fa[i, P + k] = am[a]
                tq[i, k] = sm[cur]
                ty[i, k] = ym[y]

    def to_device(d):
        return (tuple(t.to(DEVICE) for t in d[:5]), d[5].to(DEVICE), d[6].to(DEVICE))

    Sx, Sq, Sy = to_device(S_d)
    Bx, Bq, By = to_device(B_d)
    elig = ((Sq[:, c_act + 1 :] != Bq[:, c_act + 1 :]) | (Sy[:, c_act + 1 :] != By[:, c_act + 1 :])).any(1)
    return Sx, Sq, Sy, Bx, Bq, By, elig


class BossFactEmb(nn.Module):
    def __init__(self, d, ns_q=8, ns_a=4, ns_y=2):
        super().__init__()
        self.ek = nn.Embedding(3, d)
        self.eq = nn.Embedding(ns_q + 1, d, padding_idx=ns_q)
        self.ea = nn.Embedding(ns_a + 1, d, padding_idx=ns_a)
        self.eq2 = nn.Embedding(ns_q + 1, d, padding_idx=ns_q)
        self.ey = nn.Embedding(ns_y + 1, d, padding_idx=ns_y)

    def forward(self, xt):
        k, q, a, q2, y = xt
        return self.ek(k) + self.eq(q) + self.ea(a) + self.eq2(q2) + self.ey(y)


class BossBaselineTF(nn.Module):
    def __init__(self, d_model=128, n_heads=4, ffn_dim=512, n_layers=2, ns_q=8, ns_y=2):
        super().__init__()
        self.emb = BossFactEmb(d_model, ns_q, 4, ns_y)
        self.layers = nn.ModuleList([PreLNLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.hq = nn.Linear(d_model, ns_q)
        self.hy = nn.Linear(d_model, ns_y)

    def forward(self, xt, R, mask, P_len, freeze_fn=None, swap=None):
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
            if swap is not None and r == swap["loop"]:
                h = h.clone()
                h[:, swap["pos"]] = swap["state"]
        hn = self.ln(h[:, P_len:])
        return self.hq(hn), self.hy(hn), h


class HybridKLHMealy(nn.Module):
    """Dual-stream Mealy model with KLH causal transport and prefix cross-attention.

    1. Causal predecessor transport over {INIT, ACT_1..ACT_{k-1}} via KLH-EA
       graph aggregation (two-hop max-min suppression, sharp_pow=3).
    2. Associative softmax cross-attention from (E_k, U_prev_k) into static
       prefix transition-table tokens (1..P-1).
    3. PSD Kraus-Cayley-McWeeny projection into effect matrices P_k in [0, I].
    """

    def __init__(self, H=2, m=8, L=2, d_attn=128, n_attn_heads=4, mcweeny_damp=1.0, ns_q=8, ns_y=2):
        super().__init__()
        self.H = H
        self.m = m
        self.L = L
        self.mcweeny_damp = mcweeny_damp
        self.d_eff = H * m * m
        self.d_attn = d_attn
        self.n_attn_heads = n_attn_heads
        self.hd = d_attn // n_attn_heads

        self.emb_vec = BossFactEmb(d_attn, ns_q, 4, ns_y)
        self.emb_u = BossFactEmb(H * m * 2, ns_q, 4, ns_y)

        # KLH causal predecessor transport over the INIT + action chain.
        self.proj_Q_klh = nn.Linear(self.d_eff, self.d_eff)
        self.W_key_klh = nn.Parameter(torch.randn(H, 2, m, m) * (0.5 / math.sqrt(m)))
        self.init_proj = nn.Linear(d_attn, H * L * m * m)

        # Softmax cross-attention into static prefix transition table (tokens 1..P-1).
        self.ln_q = nn.LayerNorm(d_attn + self.d_eff)
        self.q_tab = nn.Sequential(
            nn.Linear(d_attn + self.d_eff, 2 * d_attn),
            nn.GELU(),
            nn.Linear(2 * d_attn, d_attn),
        )
        self.k_tab = nn.Linear(d_attn, d_attn)
        self.v_tab = nn.Linear(d_attn, d_attn)
        self.o_tab = nn.Linear(d_attn, d_attn)

        self.to_kraus = nn.Sequential(
            nn.LayerNorm(d_attn),
            nn.Linear(d_attn, 2 * d_attn),
            nn.GELU(),
            nn.Linear(2 * d_attn, H * L * m * m),
        )
        self.hq = nn.Linear(self.d_eff, ns_q)
        self.hy = nn.Linear(self.d_eff, ns_y)

    def forward(self, xt, R, P_len, freeze_fn=None, swap=None):
        B, T = xt[0].shape
        H_act = T - P_len
        H, m, L = self.H, self.m, self.L

        E_vec = self.emb_vec(xt)
        U_tok = self.emb_u(xt).view(B, T, H, m, 2)
        E_eff = mcweeny(cayley_lowner(U_tok @ U_tok.transpose(-1, -2)), damp=self.mcweeny_damp)

        # Causal chain tokens: [INIT (idx 0)] + [ACT_1 .. ACT_H (idx P_len .. T-1)].
        N_ch = 1 + H_act
        E_ch = torch.cat([E_eff[:, :1], E_eff[:, P_len:]], dim=1)
        Ev_act = E_vec[:, P_len:]
        Ef_ch = E_ch.reshape(B, N_ch, -1)

        Qr = self.proj_Q_klh(Ef_ch).view(B, N_ch, H, m, m)
        Q_ch = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        mask_ch = torch.tril(torch.ones(N_ch, N_ch, dtype=torch.bool, device=E_vec.device), diagonal=-1)

        I_ops = self.init_proj(E_vec[:, :1]).view(B, 1, H, L, m, m)
        P_init = mcweeny(
            cayley_lowner(torch.einsum("nthlpq,nthlrq->nthpr", I_ops, I_ops) * 0.25),
            damp=self.mcweeny_damp,
        )

        E_tab = E_vec[:, 1:P_len]
        K_tab = self.k_tab(E_tab).view(B, P_len - 1, self.n_attn_heads, self.hd).transpose(1, 2)
        V_tab = self.v_tab(E_tab).view(B, P_len - 1, self.n_attn_heads, self.hd).transpose(1, 2)

        P_act = torch.zeros(B, H_act, H, m, m, device=E_vec.device, dtype=E_vec.dtype)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E_vec.device)

        for r in range(1, R + 1):
            P_ch = torch.cat([P_init, P_act], dim=1)
            Kz = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key_klh, P_ch, self.W_key_klh)
            K_ch = cayley_lowner(Kz)
            U_ch, _ = klh_graph_aggregate(Q_ch, K_ch, P_ch, mask_ch, use_maxmin=True, sharp_pow=3.0, chunk_size=16)
            U_act = U_ch[:, 1:].reshape(B, H_act, -1)

            q_in = self.ln_q(torch.cat([Ev_act, U_act], dim=-1))
            Q_tab = self.q_tab(q_in).view(B, H_act, self.n_attn_heads, self.hd).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(Q_tab, K_tab, V_tab)
            ctx = self.o_tab(ctx.transpose(1, 2).contiguous().view(B, H_act, self.d_attn))

            # Project retrieved table context into [0, I] without self-loop K_ops.
            Kr = self.to_kraus(ctx).view(B, H_act, H, L, m, m)
            Z = torch.einsum("nthlpq,nthlrq->nthpr", Kr, Kr) * 0.25
            P_new = mcweeny(cayley_lowner(Z), damp=self.mcweeny_damp)

            if freeze_fn is not None:
                fr_act = frozen[:, P_len:]
                P_act = torch.where(fr_act.view(B, H_act, 1, 1, 1), P_act, P_new)
                frozen = frozen | freeze_fn(r, T, E_vec.device)
            else:
                P_act = P_new

            if swap is not None and r == swap["loop"]:
                P_act = P_act.clone()
                P_act[:, swap["pos"] - P_len] = swap["state"]

        Pf = P_act.reshape(B, H_act, -1)
        return self.hq(Pf), self.hy(Pf), P_act


def make_zhou_mask(P, H):
    T = P + H
    m = torch.zeros(T, T, dtype=torch.bool, device=DEVICE)
    m[:P, :P] = True
    m[P:, :P] = True
    m[P:, P:] = torch.tril(torch.ones(H, H, dtype=torch.bool, device=DEVICE), diagonal=0)
    return m


def run_boss_1_hybrid_incontext():
    print("\n[Experiment 1] In-context Mealy composition (train H<=8, eval H in [8, 16, 24, 32])", flush=True)
    P_len = 9
    ev_rng = random.Random(202699)
    tests = {H: sample_ic_boss_batch(256, H, rng=ev_rng) for H in [8, 16, 24, 32]}
    sw_rng = random.Random(202688)
    c_act = 3  # 1-indexed pos 4 -> loop 4
    Sx, Sq, Sy, Bx, Bq, By, elig = sample_ic_boss_swaps(256, 8, c_act=c_act, rng=sw_rng)
    print(
        f"  Setup: |Q|=4, |Sigma|=2, |Gamma|=2 (NS 8/4/2), train H<=8, "
        f"eval H in [8, 16, 24, 32], elig_swap={int(elig.sum())}/256",
        flush=True,
    )

    curriculum = [(1, 600, 128), (2, 800, 128), (4, 1000, 128), (8, 1800, 128)]
    total_st = sum(s for _, s, _ in curriculum)

    res = {}
    for label, kind, lr, kw in [
        ("Boss1_Baseline_L2_TF", "tf", 1.0e-3, dict(d_model=128, n_heads=4, ffn_dim=512, n_layers=2)),
        ("Boss1_Hybrid_KLH_Full", "hyb", 2.5e-3, dict(H=2, m=8, L=2, d_attn=128, n_attn_heads=4, mcweeny_damp=1.0)),
        ("Boss1_Hybrid_KLH_NoMcW", "hyb", 2.5e-3, dict(H=2, m=8, L=2, d_attn=128, n_attn_heads=4, mcweeny_damp=0.0)),
    ]:
        seed_all(42)
        tr_rng = random.Random(20260901)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = BossBaselineTF(**kw).to(DEVICE) if kind == "tf" else HybridKLHMealy(**kw).to(DEVICE)
        # Verify no positional or loop-step parameters.
        assert not any(w in n.lower() for n, _ in model.named_parameters() for w in ["pos", "loop", "time", "step"])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if kind == "tf" else 1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_st, eta_min=lr * 0.05)
        masks = {H: make_zhou_mask(P_len, H) for H in range(1, 33)}

        t0 = time.time()
        model.train()
        for H_max, n_st, bs in curriculum:
            for _ in range(n_st):
                h_cur = H_max if (H_max == 1 or tr_rng.random() < 0.65) else tr_rng.randint(1, H_max - 1)
                bx, bq, by = sample_ic_boss_batch(bs, h_cur, rng=tr_rng)
                if kind == "tf":
                    lq, ly, _ = model(bx, h_cur, masks[h_cur], P_len)
                else:
                    lq, ly, _ = model(bx, h_cur, P_len)
                loss = F.cross_entropy(lq.reshape(-1, 8), bq.reshape(-1)) + F.cross_entropy(
                    ly.reshape(-1, 2), by.reshape(-1)
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
        train_s = time.time() - t0
        vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        with torch.no_grad():
            def run_b(xin, Rin, Hin, freeze_fn=None, swap=None):
                if kind == "tf":
                    return model(xin, Rin, masks[Hin], P_len, freeze_fn=freeze_fn, swap=swap)
                return model(xin, Rin, P_len, freeze_fn=freeze_fn, swap=swap)

            # In-distribution H=8 metrics: clean, R=64, R=500, Freeze@0.
            x8, q8, y8 = tests[8]
            lq8, ly8, s8 = run_b(x8, 8, 8)
            lq64, ly64, _ = run_b(x8, 64, 8)
            lq500, ly500, s500 = run_b(x8, 500, 8)
            lqf0, lyf0, _ = run_b(x8, 8, 8, freeze_fn=make_freeze_fn(0, offset=P_len))
            ok8 = (lq8.argmax(-1) == q8) & (ly8.argmax(-1) == y8)
            ok64 = (lq64.argmax(-1) == q8) & (ly64.argmax(-1) == y8)
            ok500 = (lq500.argmax(-1) == q8) & (ly500.argmax(-1) == y8)
            okf0 = (lqf0.argmax(-1) == q8) & (lyf0.argmax(-1) == y8)
            dr = ((s500 - s8).norm() / (s8.norm() + 1e-8)).item()

            # AgedSwap (+0 and +100 without receiver reset).
            aged = {}
            for age in [0, 100]:
                _, _, s_src = run_b(Sx, (c_act + 1) + age, 8)
                st_slice = s_src[:, P_len + c_act].clone() if kind == "tf" else s_src[:, c_act].clone()
                lsq, lsy, _ = run_b(Bx, 8, 8, swap={"loop": c_act + 1, "pos": P_len + c_act, "state": st_slice})
                oks = (lsq[elig, -1].argmax(-1) == Sq[elig, -1]) & (lsy[elig, -1].argmax(-1) == Sy[elig, -1])
                aged[age] = round(oks.float().mean().item() * 100, 2)

            # Length OOD evaluation: H = 16, 24, 32 (plus H=32 at R=128 and Freeze@0).
            len_ep, len_tr = {}, {}
            for H_t in [16, 24, 32]:
                xh, qh, yh = tests[H_t]
                lqh, lyh, _ = run_b(xh, H_t, H_t)
                okh = (lqh.argmax(-1) == qh) & (lyh.argmax(-1) == yh)
                len_ep[H_t] = round(okh[:, -1].float().mean().item() * 100, 2)
                len_tr[H_t] = round(okh.all(1).float().mean().item() * 100, 2)
            x32, q32, y32 = tests[32]
            lq32_r128, ly32_r128, _ = run_b(x32, 128, 32)
            lq32_f0, ly32_f0, _ = run_b(x32, 32, 32, freeze_fn=make_freeze_fn(0, offset=P_len))
            h32_r128 = round(
                ((lq32_r128[:, -1].argmax(-1) == q32[:, -1]) & (ly32_r128[:, -1].argmax(-1) == y32[:, -1]))
                .float()
                .mean()
                .item()
                * 100,
                2,
            )
            h32_f0 = round(
                ((lq32_f0[:, -1].argmax(-1) == q32[:, -1]) & (ly32_f0[:, -1].argmax(-1) == y32[:, -1]))
                .float()
                .mean()
                .item()
                * 100,
                2,
            )

        res[label] = {
            "params": count_params(model),
            "train_s": round(train_s, 1),
            "vram_mb": round(vram, 1),
            "h8_ep": round(ok8[:, -1].float().mean().item() * 100, 2),
            "h8_tr": round(ok8.all(1).float().mean().item() * 100, 2),
            "h8_r64": round(ok64[:, -1].float().mean().item() * 100, 2),
            "h8_r500": round(ok500[:, -1].float().mean().item() * 100, 2),
            "h8_frz0_ep": round(okf0[:, -1].float().mean().item() * 100, 2),
            "h8_frz0_tr": round(okf0.all(1).float().mean().item() * 100, 2),
            "aged_0": aged[0],
            "aged_100": aged[100],
            "drift500": f"{dr:.2e}",
            "ood_len_ep": len_ep,
            "ood_len_tr": len_tr,
            "h32_r128": h32_r128,
            "h32_frz0": h32_f0,
        }
        r = res[label]
        print(
            f"  [{label:23s}] {r['train_s']:5.1f}s {r['vram_mb']:5.0f}MB | "
            f"H8={r['h8_ep']:5.1f}%(tr={r['h8_tr']:5.1f}%) R64={r['h8_r64']:5.1f}% R500={r['h8_r500']:5.1f}% | "
            f"Frz@0={r['h8_frz0_ep']:5.1f}%(tr={r['h8_frz0_tr']:5.1f}%) Aged+100={r['aged_100']:5.1f}% | "
            f"OOD Len[16/24/32]={len_ep[16]:5.1f}/{len_ep[24]:5.1f}/{len_ep[32]:5.1f}% "
            f"(H32@R128={h32_r128:5.1f}%, Frz0={h32_f0:5.1f}%) | dr={dr:.1e}",
            flush=True,
        )
    return res


class LoopedTF1D(nn.Module):
    def __init__(self, vocab_size, out_classes, d_model=256, n_heads=4, ffn_dim=1024, n_layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([PreLNLayer(d_model, n_heads, ffn_dim) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)

    def forward(self, x, R, mask, freeze_fn=None, swap=None):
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
        return self.head(self.ln(h)), h


class KLH1D(nn.Module):
    def __init__(self, vocab_size, out_classes, H=4, m=12, L=2, mcweeny_damp=1.0, sharp_pow=3.0):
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

    def forward(self, x, R, mask, freeze_fn=None, swap=None):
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
        return self.head(P.reshape(B, N, -1)), P


def run_boss_2_s5_120states():
    print("\n[Experiment 2] S_5 group word problem (120 states)", flush=True)
    # S_5 generated by 5-cycle (12345), (12), and (23), order 120.
    gens = [(1, 2, 3, 4, 0), (1, 0, 2, 3, 4), (0, 2, 1, 3, 4)]
    id_p = (0, 1, 2, 3, 4)
    vis = {id_p: 0}
    elems = [id_p]
    q = deque([id_p])
    while q:
        cur = q.popleft()
        for g in gens:
            nxt = tuple(cur[g[i]] for i in range(5))
            if nxt not in vis:
                vis[nxt] = len(elems)
                elems.append(nxt)
                q.append(nxt)
    G = len(elems)
    assert G == 120, f"Expected 120, got {G}"
    trans = torch.tensor([[vis[tuple(p[g[i]] for i in range(5))] for g in gens] for p in elems], dtype=torch.long)
    trans_gpu = trans.to(DEVICE)

    def sample_s5(B, H):
        x = torch.randint(0, 3, (B, H))
        y = torch.zeros(B, H, dtype=torch.long)
        st = torch.zeros(B, dtype=torch.long)
        for t in range(H):
            st = trans[st, x[:, t]]
            y[:, t] = st
        return x.to(DEVICE), y.to(DEVICE)

    seed_all(555)
    x16, y16 = sample_s5(256, 16)
    x32, y32 = sample_s5(256, 32)
    x48, y48 = sample_s5(256, 48)
    x64, y64 = sample_s5(256, 64)
    xA, yA = sample_s5(256, 16)
    xB, yB = sample_s5(256, 16)
    c_pos, c_loop = 6, 7
    xA[:, c_pos + 1 :] = xB[:, c_pos + 1 :]
    qa = yA[:, c_pos].clone()
    for t in range(c_pos + 1, 16):
        qa = trans_gpu[qa, xA[:, t]]
        yA[:, t] = qa
    elig = (yA[:, c_pos + 1 :] != yB[:, c_pos + 1 :]).any(1)

    mk_tf = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=0) for L in [16, 32, 48, 64]}
    mk_klh = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=-1) for L in [16, 32, 48, 64]}

    res = {}
    for label, kind, steps, lr, kw in [
        (
            "S5_Baseline_L2_TF_d256",
            "tf",
            4500,
            1.0e-3,
            dict(vocab_size=3, out_classes=120, d_model=256, n_heads=4, ffn_dim=1024, n_layers=2),
        ),
        (
            "S5_KLH_Full_H4_m12",
            "klh",
            3000,
            4.0e-3,
            dict(vocab_size=3, out_classes=120, H=4, m=12, L=2, mcweeny_damp=1.0, sharp_pow=3.0),
        ),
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
            h_cur = random.choice([4, 8, 12, 16]) if st <= int(0.2 * steps) else 16
            xb, yb = sample_s5(256 if kind == "tf" else 128, h_cur)
            mk = torch.tril(
                torch.ones(h_cur, h_cur, dtype=torch.bool, device=DEVICE),
                diagonal=0 if kind == "tf" else -1,
            )
            lg, _ = model(xb, h_cur, mk)
            loss = F.cross_entropy(lg.reshape(-1, 120), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        train_s = time.time() - t0
        vram = (torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type == "cuda" else 0.0) / (1024.0 ** 2)

        model.eval()
        with torch.no_grad():
            mk = mk_tf if kind == "tf" else mk_klh
            l16, s16 = model(x16, 16, mk[16])
            l64, _ = model(x16, 64, mk[16])
            l500, s500 = model(x16, 500, mk[16])
            lf0, _ = model(x16, 16, mk[16], freeze_fn=make_freeze_fn(0))
            _, s_src = model(xA, c_loop + 100, mk[16])
            ls100, _ = model(xB, 16, mk[16], swap={"loop": c_loop, "pos": c_pos, "state": s_src[:, c_pos].clone()})
            l32, _ = model(x32, 32, mk[32])
            l48, _ = model(x48, 48, mk[48])
            l64l, _ = model(x64, 64, mk[64])
            dr = ((s500 - s16).norm() / (s16.norm() + 1e-8)).item()

        res[label] = {
            "params": count_params(model),
            "train_s": round(train_s, 1),
            "vram_mb": round(vram, 1),
            "r16_ep": round((l16[:, -1].argmax(-1) == y16[:, -1]).float().mean().item() * 100, 2),
            "r16_tr": round((l16.argmax(-1) == y16).all(1).float().mean().item() * 100, 2),
            "r64_ep": round((l64[:, -1].argmax(-1) == y16[:, -1]).float().mean().item() * 100, 2),
            "r500_ep": round((l500[:, -1].argmax(-1) == y16[:, -1]).float().mean().item() * 100, 2),
            "frz0_ep": round((lf0[:, -1].argmax(-1) == y16[:, -1]).float().mean().item() * 100, 2),
            "frz0_tr": round((lf0.argmax(-1) == y16).all(1).float().mean().item() * 100, 2),
            "aged100": round((ls100[elig, -1].argmax(-1) == yA[elig, -1]).float().mean().item() * 100, 2),
            "len32": round((l32[:, -1].argmax(-1) == y32[:, -1]).float().mean().item() * 100, 2),
            "len48": round((l48[:, -1].argmax(-1) == y48[:, -1]).float().mean().item() * 100, 2),
            "len64": round((l64l[:, -1].argmax(-1) == y64[:, -1]).float().mean().item() * 100, 2),
            "drift500": f"{dr:.2e}",
        }
        r = res[label]
        print(
            f"  [{label:23s}] {r['train_s']:5.1f}s {r['vram_mb']:5.0f}MB | "
            f"R16={r['r16_ep']:5.1f}%(tr={r['r16_tr']:5.1f}%) R64={r['r64_ep']:5.1f}% R500={r['r500_ep']:5.1f}% | "
            f"Frz@0={r['frz0_ep']:5.1f}%(tr={r['frz0_tr']:5.1f}%) Aged+100={r['aged100']:5.1f}% | "
            f"Len[32/48/64]={r['len32']:4.1f}/{r['len48']:4.1f}/{r['len64']:4.1f}% | dr={dr:.1e}",
            flush=True,
        )
    return res


def main():
    t0 = time.time()
    gpu_name = (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)
    out = {
        "gpu": gpu_name,
        "boss_1_hybrid_incontext_4x_ood": run_boss_1_hybrid_incontext(),
        "boss_2_s5_120states": run_boss_2_s5_120states(),
        "total_wall_s": round(time.time() - t0, 1),
    }
    out_path = Path(__file__).resolve().parent.parent / "results" / "klh_5090_round5_boss.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted in {out['total_wall_s']}s -> saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
