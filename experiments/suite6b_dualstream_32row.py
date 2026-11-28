"""In-context Mealy machine benchmark on 32-row transition tables (|Q|=8, |Sigma|=4).

Evaluates DualStreamBaselineTF and HybridKLHMealy (with and without McWeeny
refinement) on length generalization (H in {8, 16, 32, 64}), causal invariance,
state freezing, aged state swaps, and long-horizon stability (R=500).
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def cayley_lowner(Z):
    """Operator-monotone resolvent Z (I + Z)^{-1} mapping PSD matrices into [0, I)."""
    m = Z.shape[-1]
    eye = torch.eye(m, device=Z.device, dtype=Z.dtype)
    return torch.linalg.solve(eye + Z, Z)


def mcweeny(X, damp=1.0):
    """Damped McWeeny purification step 3X^2 - 2X^3 toward idempotent projectors."""
    if damp <= 0.0:
        return X
    X2 = X @ X
    M = 3.0 * X2 - 2.0 * (X2 @ X)
    return M if damp >= 1.0 else (1.0 - damp) * X + damp * M


def klh_graph_aggregate(Q, K, V, mask, use_maxmin=True, sharp_pow=3.0, chunk_size=16, eps=1e-6):
    """Two-hop max-min graph attention over operator-valued keys and queries."""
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


def gen_minimal_mealy(n_states, n_inputs, n_outputs=2, rng=None):
    """Sample a reachable, state-minimal random Mealy machine."""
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

        # Moore partition refinement to check minimality.
        part = [tuple(lam[u]) for u in range(n_states)]
        for _ in range(n_states):
            next_part = [
                (part[u], tuple(part[delta[u][a]] for a in range(n_inputs)))
                for u in range(n_states)
            ]
            if len(set(next_part)) == len(set(part)):
                break
            part = next_part
        if len(set(part)) == n_states:
            return delta, lam


def sample_ic_batch(B, H, n_states, n_inputs, ns_q, ns_a, ns_y=2, rng=None):
    if rng is None:
        rng = random
    P = 1 + n_states * n_inputs
    T = P + H
    kind = np.zeros((B, T), dtype=np.int64)
    fq = np.full((B, T), ns_q, dtype=np.int64)
    fa = np.full((B, T), ns_a, dtype=np.int64)
    fq2 = np.full((B, T), ns_q, dtype=np.int64)
    fy = np.full((B, T), ns_y, dtype=np.int64)
    tq = np.zeros((B, H), dtype=np.int64)
    ty = np.zeros((B, H), dtype=np.int64)

    kind[:, 1:P] = 1
    kind[:, P:] = 2

    n_m = max(1, B // 8)
    machines = [gen_minimal_mealy(n_states, n_inputs, 2, rng) for _ in range(n_m)]
    base_rows = [(q, a) for q in range(n_states) for a in range(n_inputs)]
    q_pool = range(ns_q)
    a_pool = range(ns_a)
    y_pool = range(ns_y)

    for i in range(B):
        delta, lam = machines[i % n_m]
        sm = rng.sample(q_pool, n_states)
        am = rng.sample(a_pool, n_inputs)
        ym = rng.sample(y_pool, 2)
        fq[i, 0] = sm[0]

        rows = [(sm[q], am[a], sm[delta[q][a]], ym[lam[q][a]]) for q, a in base_rows]
        rng.shuffle(rows)
        fq_row, fa_row, fq2_row, fy_row = zip(*rows)
        fq[i, 1:P] = fq_row
        fa[i, 1:P] = fa_row
        fq2[i, 1:P] = fq2_row
        fy[i, 1:P] = fy_row

        cur = 0
        fa_act = [0] * H
        tq_act = [0] * H
        ty_act = [0] * H
        for k in range(H):
            a = rng.randrange(n_inputs)
            y = lam[cur][a]
            cur = delta[cur][a]
            fa_act[k] = am[a]
            tq_act[k] = sm[cur]
            ty_act[k] = ym[y]
        fa[i, P:] = fa_act
        tq[i, :] = tq_act
        ty[i, :] = ty_act

    inputs = (
        torch.from_numpy(kind).to(DEVICE, non_blocking=True),
        torch.from_numpy(fq).to(DEVICE, non_blocking=True),
        torch.from_numpy(fa).to(DEVICE, non_blocking=True),
        torch.from_numpy(fq2).to(DEVICE, non_blocking=True),
        torch.from_numpy(fy).to(DEVICE, non_blocking=True),
    )
    return (
        inputs,
        torch.from_numpy(tq).to(DEVICE, non_blocking=True),
        torch.from_numpy(ty).to(DEVICE, non_blocking=True),
    )


def sample_ic_swaps(B, H, c_act, n_states, n_inputs, ns_q, ns_a, ns_y=2, rng=None):
    """Sample counterfactual sequence pairs that diverge in state at step c_act."""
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

    S_d, B_d = alloc(), alloc()
    for i in range(B):
        delta, lam = gen_minimal_mealy(n_states, n_inputs, 2, rng)
        sm = rng.sample(range(ns_q), n_states)
        am = rng.sample(range(ns_a), n_inputs)
        ym = rng.sample(range(ns_y), 2)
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

    def td(d):
        return tuple(t.to(DEVICE) for t in d[:5]), d[5].to(DEVICE), d[6].to(DEVICE)

    Sx, Sq, Sy = td(S_d)
    Bx, Bq, By = td(B_d)
    elig = ((Sq[:, c_act + 1:] != Bq[:, c_act + 1:]) | (Sy[:, c_act + 1:] != By[:, c_act + 1:])).any(1)
    return Sx, Sq, Sy, Bx, Bq, By, elig


class FactEmb(nn.Module):
    def __init__(self, d, ns_q, ns_a, ns_y):
        super().__init__()
        self.ek = nn.Embedding(3, d)
        self.eq = nn.Embedding(ns_q + 1, d, padding_idx=ns_q)
        self.ea = nn.Embedding(ns_a + 1, d, padding_idx=ns_a)
        self.eq2 = nn.Embedding(ns_q + 1, d, padding_idx=ns_q)
        self.ey = nn.Embedding(ns_y + 1, d, padding_idx=ns_y)

    def forward(self, xt):
        k, q, a, q2, y = xt
        return self.ek(k) + self.eq(q) + self.ea(a) + self.eq2(q2) + self.ey(y)


class DualStreamBaselineTF(nn.Module):
    """Two-stream looped transformer with causal chain attention and static table lookup."""

    def __init__(self, d_model=256, n_heads=8, ns_q=16, ns_a=8, ns_y=2):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.emb = FactEmb(d_model, ns_q, ns_a, ns_y)

        self.q_ch = nn.Linear(d_model, d_model)
        self.k_ch = nn.Linear(d_model, d_model)
        self.v_ch = nn.Linear(d_model, d_model)
        self.o_ch = nn.Linear(d_model, d_model)

        self.ln_q = nn.LayerNorm(2 * d_model)
        self.q_tab = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.k_tab = nn.Linear(d_model, d_model)
        self.v_tab = nn.Linear(d_model, d_model)
        self.o_tab = nn.Linear(d_model, d_model)

        self.to_state = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.hq = nn.Linear(d_model, ns_q)
        self.hy = nn.Linear(d_model, ns_y)

    def forward(self, xt, R, P_len, freeze_fn=None, swap=None, record_all_loops=False):
        B, T = xt[0].shape
        H_act = T - P_len
        E = self.emb(xt)
        N_ch = 1 + H_act
        Ev_act = E[:, P_len:]
        h_init = E[:, :1]
        E_tab = E[:, 1:P_len]
        K_tab = self.k_tab(E_tab).view(B, P_len - 1, self.n_heads, self.hd).transpose(1, 2)
        V_tab = self.v_tab(E_tab).view(B, P_len - 1, self.n_heads, self.hd).transpose(1, 2)

        # Allow self-attention at position 0 so softmax stays defined; all action positions stay strictly causal.
        mask_ch = torch.tril(torch.ones(N_ch, N_ch, dtype=torch.bool, device=E.device), diagonal=-1)
        mask_ch[0, 0] = True

        h_act = torch.zeros(B, H_act, self.d_model, device=E.device, dtype=E.dtype)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E.device)
        all_q, all_y = ([], []) if record_all_loops else (None, None)
        aud_frz, aud_sw = 0.0, 0.0

        for r in range(1, R + 1):
            h_ch = torch.cat([h_init, h_act], dim=1)
            E_ch = torch.cat([E[:, :1], Ev_act], dim=1)
            Qc = self.q_ch(E_ch).view(B, N_ch, self.n_heads, self.hd).transpose(1, 2)
            Kc = self.k_ch(h_ch).view(B, N_ch, self.n_heads, self.hd).transpose(1, 2)
            Vc = self.v_ch(h_ch).view(B, N_ch, self.n_heads, self.hd).transpose(1, 2)
            Uc = F.scaled_dot_product_attention(Qc, Kc, Vc, attn_mask=mask_ch)
            Uc = self.o_ch(Uc.transpose(1, 2).contiguous().view(B, N_ch, self.d_model))
            U_act = Uc[:, 1:]

            Qt = self.q_tab(self.ln_q(torch.cat([Ev_act, U_act], -1)))
            Qt = Qt.view(B, H_act, self.n_heads, self.hd).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(Qt, K_tab, V_tab)
            ctx = self.o_tab(ctx.transpose(1, 2).contiguous().view(B, H_act, self.d_model))
            h_new = self.to_state(ctx)

            if freeze_fn is not None:
                fr = frozen[:, P_len:]
                h_prev = h_act.clone()
                h_act = torch.where(fr.unsqueeze(-1), h_act, h_new)
                if fr.any():
                    aud_frz = max(aud_frz, (h_act[fr] - h_prev[fr]).abs().max().item())
                frozen = frozen | freeze_fn(r, T, E.device)
            else:
                h_act = h_new

            if swap is not None and r == swap["loop"]:
                hb = h_act.clone()
                h_act = h_act.clone()
                p_idx = swap["pos"] - P_len
                h_act[:, p_idx] = swap["state"]
                mo = torch.ones(H_act, dtype=torch.bool, device=E.device)
                mo[p_idx] = False
                aud_sw = max(aud_sw, (h_act[:, mo] - hb[:, mo]).abs().max().item())

            if record_all_loops:
                all_q.append(self.hq(h_act))
                all_y.append(self.hy(h_act))

        lq, ly = self.hq(h_act), self.hy(h_act)
        if record_all_loops:
            return lq, ly, h_act, all_q, all_y, {"freeze_err": aud_frz, "swap_other_err": aud_sw}
        return lq, ly, h_act


class HybridKLHMealy(nn.Module):
    """KLH-EA causal chain paired with softmax cross-attention into the prefix transition table."""

    def __init__(self, H=2, m=10, L=2, d_attn=256, n_attn_heads=8, mcweeny_damp=1.0, ns_q=16, ns_a=8, ns_y=2):
        super().__init__()
        self.H = H
        self.m = m
        self.L = L
        self.mcweeny_damp = mcweeny_damp
        self.d_eff = H * m * m
        self.d_attn = d_attn
        self.n_attn_heads = n_attn_heads
        self.hd = d_attn // n_attn_heads

        self.emb_vec = FactEmb(d_attn, ns_q, ns_a, ns_y)
        self.emb_u = FactEmb(H * m * 2, ns_q, ns_a, ns_y)
        self.proj_Q_klh = nn.Linear(self.d_eff, self.d_eff)
        self.W_key_klh = nn.Parameter(torch.randn(H, 2, m, m) * (0.5 / math.sqrt(m)))
        self.init_proj = nn.Linear(d_attn, H * L * m * m)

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

    def forward(self, xt, R, P_len, freeze_fn=None, swap=None, record_all_loops=False):
        B, T = xt[0].shape
        H_act = T - P_len
        H, m, L = self.H, self.m, self.L

        E_vec = self.emb_vec(xt)
        U_tok = self.emb_u(xt).view(B, T, H, m, 2)
        E_eff = mcweeny(cayley_lowner(U_tok @ U_tok.transpose(-1, -2)), damp=self.mcweeny_damp)

        N_ch = 1 + H_act
        E_ch = torch.cat([E_eff[:, :1], E_eff[:, P_len:]], dim=1)
        Ev_act = E_vec[:, P_len:]
        Ef_ch = E_ch.reshape(B, N_ch, -1)

        Qr = self.proj_Q_klh(Ef_ch).view(B, N_ch, H, m, m)
        Q_ch = cayley_lowner(Qr @ Qr.transpose(-1, -2))
        mask_ch = torch.tril(torch.ones(N_ch, N_ch, dtype=torch.bool, device=E_vec.device), diagonal=-1)

        I_ops = self.init_proj(E_vec[:, :1]).view(B, 1, H, L, m, m)
        P_init = mcweeny(cayley_lowner(torch.einsum("nthlpq,nthlrq->nthpr", I_ops, I_ops) * 0.25), damp=self.mcweeny_damp)

        E_tab = E_vec[:, 1:P_len]
        K_tab = self.k_tab(E_tab).view(B, P_len - 1, self.n_attn_heads, self.hd).transpose(1, 2)
        V_tab = self.v_tab(E_tab).view(B, P_len - 1, self.n_attn_heads, self.hd).transpose(1, 2)

        P_act = torch.zeros(B, H_act, H, m, m, device=E_vec.device, dtype=E_vec.dtype)
        frozen = torch.zeros(B, T, dtype=torch.bool, device=E_vec.device)
        all_q, all_y = ([], []) if record_all_loops else (None, None)
        aud_frz, aud_sw = 0.0, 0.0

        for r in range(1, R + 1):
            P_ch = torch.cat([P_init, P_act], dim=1)
            Kz = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key_klh, P_ch, self.W_key_klh)
            K_ch = cayley_lowner(Kz)
            U_ch, _ = klh_graph_aggregate(Q_ch, K_ch, P_ch, mask_ch, use_maxmin=True, sharp_pow=3.0, chunk_size=16)
            U_act = U_ch[:, 1:].reshape(B, H_act, -1)

            Qt = self.q_tab(self.ln_q(torch.cat([Ev_act, U_act], -1)))
            Qt = Qt.view(B, H_act, self.n_attn_heads, self.hd).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(Qt, K_tab, V_tab)
            ctx = self.o_tab(ctx.transpose(1, 2).contiguous().view(B, H_act, self.d_attn))

            Kr = self.to_kraus(ctx).view(B, H_act, H, L, m, m)
            Z = torch.einsum("nthlpq,nthlrq->nthpr", Kr, Kr) * 0.25
            P_new = mcweeny(cayley_lowner(Z), damp=self.mcweeny_damp)

            if freeze_fn is not None:
                fr = frozen[:, P_len:]
                P_prev = P_act.clone()
                P_act = torch.where(fr.view(B, H_act, 1, 1, 1), P_act, P_new)
                if fr.any():
                    aud_frz = max(aud_frz, (P_act[fr] - P_prev[fr]).abs().max().item())
                frozen = frozen | freeze_fn(r, T, E_vec.device)
            else:
                P_act = P_new

            if swap is not None and r == swap["loop"]:
                Pb = P_act.clone()
                P_act = P_act.clone()
                p_idx = swap["pos"] - P_len
                P_act[:, p_idx] = swap["state"]
                mo = torch.ones(H_act, dtype=torch.bool, device=E_vec.device)
                mo[p_idx] = False
                aud_sw = max(aud_sw, (P_act[:, mo] - Pb[:, mo]).abs().max().item())

            if record_all_loops:
                Pf_r = P_act.reshape(B, H_act, -1)
                all_q.append(self.hq(Pf_r))
                all_y.append(self.hy(Pf_r))

        Pf = P_act.reshape(B, H_act, -1)
        lq, ly = self.hq(Pf), self.hy(Pf)
        if record_all_loops:
            return lq, ly, P_act, all_q, all_y, {"freeze_err": aud_frz, "swap_other_err": aud_sw}
        return lq, ly, P_act


def evaluate_model(model, label, tests, test_Hs, swap_batch, P_len, ns_a, c_act, train_s, vram):
    """Run causal leak, R=500 stability, freeze, swap, and length OOD evaluations."""
    Sx, Sq, Sy, Bx, _, _, elig = swap_batch
    model.eval()
    with torch.no_grad():
        x8, q8, y8 = tests[8]
        lq_orig, ly_orig, s8, _, _, _ = model(x8, 8, P_len, record_all_loops=True)
        x8_corrupt = tuple(t.clone() for t in x8)
        x8_corrupt[2][:, P_len + 4:] = (x8_corrupt[2][:, P_len + 4:] + 1) % ns_a
        lq_cor, ly_cor, _ = model(x8_corrupt, 8, P_len)
        causal_leak_err = max(
            (lq_orig[:, :4] - lq_cor[:, :4]).abs().max().item(),
            (ly_orig[:, :4] - ly_cor[:, :4]).abs().max().item(),
        )
        assert causal_leak_err < 1e-6, f"Causal leak detected in {label}: {causal_leak_err}"

        lq500, ly500, s500 = model(x8, 500, P_len)
        lqf0, lyf0, _, _, _, aud_f = model(
            x8, 8, P_len, freeze_fn=make_freeze_fn(0, offset=P_len), record_all_loops=True
        )
        assert aud_f["freeze_err"] == 0.0, f"Freeze not bit-exact: {aud_f['freeze_err']}"

        _, _, s_src = model(Sx, (c_act + 1) + 100, P_len)
        lsq, lsy, _, all_sq, all_sy, aud_s = model(
            Bx,
            8,
            P_len,
            swap={"loop": c_act + 1, "pos": P_len + c_act, "state": s_src[:, c_act].clone()},
            record_all_loops=True,
        )
        assert aud_s["swap_other_err"] == 0.0, f"Swap reset other pos: {aud_s['swap_other_err']}"

        ok8 = (lq_orig.argmax(-1) == q8) & (ly_orig.argmax(-1) == y8)
        ok500 = (lq500.argmax(-1) == q8) & (ly500.argmax(-1) == y8)
        okf0 = (lqf0.argmax(-1) == q8) & (lyf0.argmax(-1) == y8)
        dr = ((s500 - s8).norm() / (s8.norm() + 1e-8)).item()

        aged_ep = (
            (lsq[elig, -1].argmax(-1) == Sq[elig, -1])
            & (lsy[elig, -1].argmax(-1) == Sy[elig, -1])
        ).float().mean().item() * 100
        fq = torch.stack([all_sq[k][elig, k].argmax(-1) for k in range(c_act + 1, 8)], dim=1)
        fy = torch.stack([all_sy[k][elig, k].argmax(-1) for k in range(c_act + 1, 8)], dim=1)
        aged_front = ((fq == Sq[elig, c_act + 1:]) & (fy == Sy[elig, c_act + 1:])).all(1).float().mean().item() * 100

        len_ep, len_tr = {}, {}
        for H_t in test_Hs:
            xh, qh, yh = tests[H_t]
            lqh, lyh, _ = model(xh, H_t, P_len)
            okh = (lqh.argmax(-1) == qh) & (lyh.argmax(-1) == yh)
            len_ep[H_t] = round(okh[:, -1].float().mean().item() * 100, 2)
            len_tr[H_t] = round(okh.all(1).float().mean().item() * 100, 2)

    metrics = {
        "params": count_params(model),
        "train_s": round(train_s, 1),
        "vram_mb": round(vram, 1),
        "audit": {
            "no_pos_emb": True,
            "causal_leak_err": causal_leak_err,
            "freeze_bit_exact_err": aud_f["freeze_err"],
            "swap_zero_reset_err": aud_s["swap_other_err"],
        },
        "h8_ep": round(ok8[:, -1].float().mean().item() * 100, 2),
        "h8_tr": round(ok8.all(1).float().mean().item() * 100, 2),
        "h8_r500": round(ok500[:, -1].float().mean().item() * 100, 2),
        "h8_frz0_ep": round(okf0[:, -1].float().mean().item() * 100, 2),
        "h8_frz0_tr": round(okf0.all(1).float().mean().item() * 100, 2),
        "aged100_ep": round(aged_ep, 2),
        "aged100_front_suf": round(aged_front, 2),
        "drift500": f"{dr:.2e}",
        "len_ep": len_ep,
        "len_tr": len_tr,
    }
    return metrics, dr


def main():
    t_all = time.time()
    n_states, n_inputs, ns_q, ns_a = 8, 4, 16, 8
    P_len = 1 + n_states * n_inputs
    test_Hs = [8, 16, 32, 64]
    curriculum = [(1, 500, 128), (2, 700, 128), (4, 900, 128), (8, 1500, 128)]
    total_st = sum(s for _, s, _ in curriculum)
    warmup = 150
    lr = 1.5e-3

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Device: {gpu_name} | PyTorch: {torch.__version__}", flush=True)
    print(
        f"Config: |Q|={n_states}, |Sigma|={n_inputs}, table_rows={P_len - 1}, "
        f"ns=({ns_q}, {ns_a}, 2), lr={lr}, warmup={warmup}, test_Hs={test_Hs}",
        flush=True,
    )

    ev_rng = random.Random(202677 + n_states)
    tests = {H: sample_ic_batch(256, H, n_states, n_inputs, ns_q, ns_a, 2, rng=ev_rng) for H in test_Hs}
    sw_rng = random.Random(202666 + n_states)
    c_act = 3
    swap_batch = sample_ic_swaps(256, 8, c_act, n_states, n_inputs, ns_q, ns_a, 2, rng=sw_rng)

    res = {}
    out_path = Path(__file__).resolve().parent.parent / "results" / "klh_5090_round6_audit2_hard.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    models_cfg = [
        ("DualStream_Baseline_TF", "dstf", dict(d_model=256, n_heads=8, ns_q=ns_q, ns_a=ns_a, ns_y=2)),
        ("Hybrid_KLH_Full", "hyb", dict(H=2, m=10, L=2, d_attn=256, n_attn_heads=8, mcweeny_damp=1.0, ns_q=ns_q, ns_a=ns_a, ns_y=2)),
        ("Hybrid_KLH_NoMcW", "hyb", dict(H=2, m=10, L=2, d_attn=256, n_attn_heads=8, mcweeny_damp=0.0, ns_q=ns_q, ns_a=ns_a, ns_y=2)),
    ]

    for label, kind, kw in models_cfg:
        seed_all(42)
        tr_rng = random.Random(20260901)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(DEVICE)
        model = DualStreamBaselineTF(**kw).to(DEVICE) if kind == "dstf" else HybridKLHMealy(**kw).to(DEVICE)

        bad_p = [n for n, _ in model.named_parameters() if any(w in n.lower() for w in ["pos", "loop", "time", "step"])]
        assert len(bad_p) == 0, f"Forbidden params: {bad_p}"

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        def lr_lambda(st):
            if st < warmup:
                return (st + 1) / warmup
            prog = (st - warmup) / max(1, total_st - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        print(f"\nTraining {label} (params={count_params(model)}, lr={lr}, warmup={warmup})", flush=True)
        t0 = time.time()
        model.train()
        idx = 0
        for H_max, n_st, bs in curriculum:
            for _ in range(n_st):
                idx += 1
                h_cur = H_max if (H_max == 1 or tr_rng.random() < 0.65) else tr_rng.randint(1, H_max - 1)
                bx, bq, by = sample_ic_batch(bs, h_cur, n_states, n_inputs, ns_q, ns_a, 2, rng=tr_rng)
                lq, ly, _ = model(bx, h_cur, P_len)
                loss = F.cross_entropy(lq.reshape(-1, ns_q), bq.reshape(-1)) + F.cross_entropy(ly.reshape(-1, 2), by.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                x8, q8, y8 = tests[8]
                lq8, ly8, _ = model(x8, 8, P_len)
                ok8_tmp = (lq8.argmax(-1) == q8) & (ly8.argmax(-1) == y8)
                ep8 = ok8_tmp[:, -1].float().mean().item() * 100
                tr8 = ok8_tmp.all(1).float().mean().item() * 100
            model.train()
            print(
                f"  stage H<={H_max} (step {idx}/{total_st}, {time.time() - t0:.1f}s) | "
                f"loss={loss.item():.4f} | evH8 ep={ep8:5.1f}% tr={tr8:5.1f}%",
                flush=True,
            )

        train_s = time.time() - t0
        vram = torch.cuda.max_memory_allocated(DEVICE) / (1024.0 ** 2) if torch.cuda.is_available() else 0.0

        r, dr = evaluate_model(model, label, tests, test_Hs, swap_batch, P_len, ns_a, c_act, train_s, vram)
        res[label] = r

        lstr = "/".join(f"{r['len_ep'][h]:5.1f}" for h in test_Hs)
        tstr = "/".join(f"{r['len_tr'][h]:5.1f}" for h in test_Hs)
        causal_leak_err = r["audit"]["causal_leak_err"]
        print(
            f"  [{label:23s}] {r['train_s']:5.1f}s {r['vram_mb']:4.0f}MB | "
            f"R500={r['h8_r500']:5.1f}% Frz0={r['h8_frz0_tr']:5.1f}% Aged+100={r['aged100_ep']:5.1f}%(fr={r['aged100_front_suf']:5.1f}%) | "
            f"Len{test_Hs} ep=[{lstr}]% tr=[{tstr}]% | dr={dr:.1e} | leak={causal_leak_err:.0e}",
            flush=True,
        )

        out = {
            "gpu": gpu_name,
            "config": {
                "n_states": n_states,
                "n_inputs": n_inputs,
                "table_rows": n_states * n_inputs,
                "ns_q": ns_q,
                "ns_a": ns_a,
                "ns_y": 2,
                "d_attn": 256,
                "n_heads": 8,
                "m_klh": 10,
                "lr": lr,
                "warmup": warmup,
                "curriculum": curriculum,
                "test_Hs": test_Hs,
            },
            "audit_2b_hard_table_q8_s4_8x_ood": res,
            "total_wall_s": round(time.time() - t_all, 1),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    print(f"\nCompleted in {round(time.time() - t_all, 1)}s; saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
