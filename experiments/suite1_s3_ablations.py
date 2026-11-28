"""Verification and ablation suite for KLH-EA and baseline recurrent models.

Benchmarks:
  1. 1D non-Abelian Mealy automaton (S_3, NoPE, sampled-prefix CE) and ablations.
  2. 2D cyclic maze Voronoi race (9x9) with acyclic-to-cyclic OOD evaluation.
  3. Deep self-refinement (R > N, N=4 tokens, R=16 to R=200).
  4. Two-graph 2-hop and 3-hop OOD composition under full NTP with p_ref.
  5. Forward latency and peak memory profiling across sequence lengths.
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
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def cayley_lowner(Z: torch.Tensor) -> torch.Tensor:
    """Operator-monotone resolvent Z(I + Z)^{-1} in [0, I)."""
    m = Z.shape[-1]
    eye = torch.eye(m, device=Z.device, dtype=Z.dtype)
    return torch.linalg.solve(eye + Z, Z)


def mcweeny(X: torch.Tensor) -> torch.Tensor:
    X2 = X @ X
    return 3.0 * X2 - 2.0 * (X2 @ X)


def klh_graph_aggregate(Q, K, P, mask, use_maxmin=True, eps=1e-6):
    """Two-hop max-min redundancy suppression over normalized effect trace."""
    m = Q.shape[-1]
    A = (torch.einsum("njhpq,nihpq->nhji", Q, K) / float(m)).clamp(0.0, 1.0)
    M = mask.unsqueeze(0).unsqueeze(0).to(A.dtype)
    A = A * M
    if use_maxmin:
        med = torch.minimum(A.unsqueeze(-1), A.unsqueeze(-3)).max(dim=-2).values
        At = F.relu(A - med) * M
    else:
        At = A
    w = At / (At.sum(dim=-1, keepdim=True) + eps)
    U = torch.einsum("nhji,nihpq->njhpq", w, P)
    return U, At


class KLHEAModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        H: int = 2,
        m: int = 8,
        L: int = 2,
        use_mcweeny: bool = True,
        use_maxmin: bool = True,
        use_resolvent: bool = True,
        use_self_kraus: bool = True,
    ):
        super().__init__()
        self.H = H
        self.m = m
        self.L = L
        self.use_mcweeny = use_mcweeny
        self.use_maxmin = use_maxmin
        self.use_resolvent = use_resolvent
        self.use_self_kraus = use_self_kraus
        d_in = H * m * m

        B_init = torch.randn(vocab_size, H, m, max(1, m // 4))
        B_init, _ = torch.linalg.qr(B_init)
        self.U_tok = nn.Parameter(B_init * 2.0)

        self.proj_Q = nn.Linear(d_in, H * m * m)
        # Bias-free key map preserves K(0) = 0.
        self.W_key = nn.Parameter(torch.randn(H, 2, m, m) * (0.5 / math.sqrt(m)))

        self.proj_C = nn.Linear(d_in, H * L * m * m)
        self.proj_A = nn.Linear(d_in, H * L * m * m)
        nn.init.normal_(self.proj_A.weight, std=0.15 / math.sqrt(d_in))
        if use_self_kraus:
            self.proj_K = nn.Linear(d_in, H * L * m * m)
            nn.init.normal_(self.proj_K.weight, std=0.05 / math.sqrt(d_in))
        self.head = nn.Linear(d_in, out_classes)

    def get_token_effects(self):
        Z = self.U_tok @ self.U_tok.transpose(-1, -2)
        return mcweeny(cayley_lowner(Z))

    def _spectral_map(self, Z):
        if self.use_resolvent:
            Ph = cayley_lowner(Z)
        else:
            eigvals, eigvecs = torch.linalg.eigh(0.5 * (Z + Z.transpose(-1, -2)))
            s = torch.sigmoid(eigvals)
            Ph = eigvecs @ (s.unsqueeze(-1) * eigvecs.transpose(-1, -2))
        return mcweeny(Ph) if self.use_mcweeny else Ph

    def step(self, P, C, A_ops, K_ops, Q, mask):
        K_z = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key, P, self.W_key)
        K = cayley_lowner(K_z)
        U, _ = klh_graph_aggregate(Q, K, P, mask, use_maxmin=self.use_maxmin)
        Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
        if K_ops is not None:
            Z = Z + torch.einsum("nthlpq,nthqr,nthlsr->nthps", K_ops, P, K_ops)
        return self._spectral_map(Z)

    def prepare(self, x):
        B, N = x.shape
        H, m, L = self.H, self.m, self.L
        E = self.get_token_effects()[x]
        Ef = E.reshape(B, N, -1)
        Q_raw = self.proj_Q(Ef).view(B, N, H, m, m)
        Q = cayley_lowner(Q_raw @ Q_raw.transpose(-1, -2))
        C_raw = self.proj_C(Ef).view(B, N, H, L, m, m)
        C = torch.einsum("nthlpq,nthlrq->nthpr", C_raw, C_raw) * 0.25
        A_ops = self.proj_A(Ef).view(B, N, H, L, m, m)
        K_ops = self.proj_K(Ef).view(B, N, H, L, m, m) if self.use_self_kraus else None
        return C, A_ops, K_ops, Q

    def readout(self, P):
        B, N = P.shape[:2]
        return self.head(P.reshape(B, N, -1))

    def forward(self, x, R, mask, freeze_fn=None, swap=None):
        B, N = x.shape
        C, A_ops, K_ops, Q = self.prepare(x)
        P = torch.zeros(B, N, self.H, self.m, self.m, device=x.device, dtype=C.dtype)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        for r in range(1, R + 1):
            P_new = self.step(P, C, A_ops, K_ops, Q, mask)
            if freeze_fn is not None:
                P = torch.where(frozen.view(B, N, 1, 1, 1), P, P_new)
                frozen = frozen | freeze_fn(r, P, self.readout(P))
            else:
                P = P_new
            if swap is not None and r == swap["loop"]:
                P[:, swap["pos"]] = swap["state"]
        return self.readout(P), P


class BaselineLoopedTF(nn.Module):
    """Pre-LN looped Transformer baseline."""

    def __init__(self, vocab_size, out_classes, d=128, n_heads=4, max_len=128, use_pos=False):
        super().__init__()
        self.d = d
        self.nh = n_heads
        self.dh = d // n_heads
        self.use_pos = use_pos
        self.emb = nn.Embedding(vocab_size, d)
        if use_pos:
            self.pos = nn.Embedding(max_len, d)
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, out_classes)

    def block(self, x, mask):
        B, N, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, N, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, N, self.nh, self.dh).transpose(1, 2)
        sc = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        sc = sc.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        y = (F.softmax(sc, dim=-1) @ v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.proj(y)
        x = x + self.ffn(self.ln2(x))
        return x

    def forward(self, idx, R, mask, freeze_fn=None, swap=None):
        B, N = idx.shape
        e = self.emb(idx)
        if self.use_pos:
            e = e + self.pos(torch.arange(N, device=idx.device))
        h = torch.zeros_like(e)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=idx.device)
        for r in range(1, R + 1):
            h_new = self.block(h + e, mask)
            if freeze_fn is not None:
                h = torch.where(frozen.unsqueeze(-1), h, h_new)
                frozen = frozen | freeze_fn(r, h, self.head(self.ln_f(h)))
            else:
                h = h_new
            if swap is not None and r == swap["loop"]:
                h[:, swap["pos"]] = swap["state"]
        return self.head(self.ln_f(h)), h


class UnitalKLHZeroHolonomy(nn.Module):
    """Unital zero-holonomy KLH-EA with gauge-locked Born trace readout.

    Update:
        Z_k = gamma(E_k) * E_k + a_pass(E_k) * U_k + a_mp(E_k) * sum_l A_l(E_k) U_k A_l(E_k)^T
        P_k = McWeeny(Cayley(Z_k))

    Readout:
        P_out = (1 - g(E_k)) * P_k + g(E_k) * (Cayley(sum_l R_l(E_k) P_k R_l(E_k)^T) + S_tok(E_k))
        logits(v) = scale * tr(E_v * P_out) + b_v
    """

    def __init__(self, vocab_size: int, m: int = 16, rank_kraus: int = 4, use_maxmin: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.m = m
        self.L = rank_kraus
        self.use_maxmin = use_maxmin
        d_eff = m * m

        # Rank-2 orthogonal frames in R^m.
        B_init = torch.randn(vocab_size, 1, m, 2)
        B_init, _ = torch.linalg.qr(B_init)
        self.U_tok = nn.Parameter(B_init * 2.5)

        self.proj_gamma = nn.Linear(d_eff, 1)
        self.proj_pass = nn.Linear(d_eff, 1)
        self.proj_mp = nn.Linear(d_eff, 1)
        nn.init.constant_(self.proj_pass.bias, 1.0)
        nn.init.constant_(self.proj_mp.bias, -0.5)

        self.proj_Q = nn.Linear(d_eff, d_eff)
        # Bias-free K preserves K(0) = 0.
        self.proj_K = nn.Linear(d_eff, d_eff, bias=False)

        self.proj_A = nn.Linear(d_eff, rank_kraus * m * m, bias=False)
        nn.init.normal_(self.proj_A.weight, std=0.15 / math.sqrt(d_eff))

        self.proj_g = nn.Linear(d_eff, 1)
        nn.init.constant_(self.proj_g.bias, -1.0)
        self.proj_R = nn.Linear(d_eff, rank_kraus * m * m, bias=False)
        nn.init.normal_(self.proj_R.weight, std=0.1 / math.sqrt(d_eff))
        self.proj_S = nn.Linear(d_eff, d_eff, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(8.0))
        self.logit_bias = nn.Parameter(torch.zeros(vocab_size))

    def get_token_effects(self):
        Z = self.U_tok @ self.U_tok.transpose(-1, -2)
        return mcweeny(cayley_lowner(Z))  # (V, 1, m, m)

    def _to_eff(self, B_mat):
        return cayley_lowner(B_mat @ B_mat.transpose(-1, -2))

    def forward(self, x, R=6):
        B, N = x.shape
        m, L = self.m, self.L
        mask = torch.tril(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=-1)

        E_all = self.get_token_effects()
        E = E_all[x]
        Ef = E.reshape(B, N, -1)

        gamma = F.softplus(self.proj_gamma(Ef)).view(B, N, 1, 1, 1) * 4.0
        a_pass = F.softplus(self.proj_pass(Ef)).view(B, N, 1, 1, 1) * 4.0
        a_mp = torch.sigmoid(self.proj_mp(Ef)).view(B, N, 1, 1, 1)

        Q = self._to_eff(self.proj_Q(Ef).view(B, N, 1, m, m))
        A_ops = self.proj_A(Ef).view(B, N, 1, L, m, m)

        P = torch.zeros(B, N, 1, m, m, device=x.device, dtype=E.dtype)
        for _ in range(R):
            K_raw = self.proj_K(P.reshape(B, N, -1)).view(B, N, 1, m, m)
            K = cayley_lowner(K_raw @ K_raw.transpose(-1, -2))
            U, _ = klh_graph_aggregate(Q, K, P, mask, use_maxmin=self.use_maxmin)
            Z_mp = torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
            Z = gamma * E + a_pass * U + a_mp * Z_mp
            P = mcweeny(cayley_lowner(Z))

        g = torch.sigmoid(self.proj_g(Ef)).view(B, N, 1, 1, 1)
        R_ops = self.proj_R(Ef).view(B, N, 1, L, m, m)
        S_tok = self.proj_S(Ef).view(B, N, 1, m, m)
        P_ctx = cayley_lowner(torch.einsum("nthlpq,nthqr,nthlsr->nthps", R_ops, P, R_ops)) + S_tok
        P_out = (1.0 - g) * P + g * P_ctx
        logits = self.logit_scale * torch.einsum("bnhpq,vhpq->bnv", P_out, E_all) + self.logit_bias
        return logits, P, g.squeeze(-1).squeeze(-1).squeeze(-1)


def run_bench1_mealy():
    print("\n[Benchmark 1] 1D Non-Abelian Mealy (S_3, H=16, NoPE)", flush=True)
    perms = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
    p2i = {p: i for i, p in enumerate(perms)}
    gens = [(1, 0, 2), (1, 2, 0), (0, 2, 1)]
    trans = [[p2i[tuple(perms[q][g[j]] for j in range(3))] for g in gens] for q in range(6)]
    trans_t = torch.tensor(trans, dtype=torch.long)

    def sample_mealy(B, H):
        x = torch.randint(0, 3, (B, H))
        y = torch.zeros(B, H, dtype=torch.long)
        q = torch.zeros(B, dtype=torch.long)
        for t in range(H):
            q = trans_t[q, x[:, t]]
            y[:, t] = q
        return x.to(DEVICE), y.to(DEVICE)

    H_tr, R_tr = 16, 16
    mask_tr = torch.tril(torch.ones(H_tr, H_tr, dtype=torch.bool, device=DEVICE), diagonal=-1)
    mask_tf = torch.tril(torch.ones(H_tr, H_tr, dtype=torch.bool, device=DEVICE))
    mask_64 = torch.tril(torch.ones(48, 48, dtype=torch.bool, device=DEVICE), diagonal=-1)
    mask_tf64 = torch.tril(torch.ones(48, 48, dtype=torch.bool, device=DEVICE))

    configs = [
        ("Baseline Looped-TF (NoPE)", lambda: BaselineLoopedTF(3, 6, d=128, n_heads=4, use_pos=False), True),
        ("KLH-EA (Full)", lambda: KLHEAModel(3, 6, 2, 8, 2, True, True, True, True), False),
        ("KLH-EA (no McWeeny)", lambda: KLHEAModel(3, 6, 2, 8, 2, False, True, True, True), False),
        ("KLH-EA (no Max-Min)", lambda: KLHEAModel(3, 6, 2, 8, 2, True, False, True, True), False),
        ("KLH-EA (Sigmoid no Resolv)", lambda: KLHEAModel(3, 6, 2, 8, 2, True, True, False, True), False),
    ]

    results = {}
    x_te, y_te = sample_mealy(256, H_tr)
    x_64, y_64 = sample_mealy(128, 48)
    x_A, y_A = sample_mealy(256, H_tr)
    x_B, y_B = sample_mealy(256, H_tr)

    # Counterfactual continuation after swapping position c_pos from trajectory A into B.
    c_pos = 6
    y_cf = y_B.clone()
    q_cf = y_A[:, c_pos].clone()
    y_cf[:, c_pos] = q_cf
    for t in range(c_pos + 1, H_tr):
        q_cf = trans_t.to(DEVICE)[q_cf, x_B[:, t]]
        y_cf[:, t] = q_cf
    diff_m = y_A[:, c_pos] != y_B[:, c_pos]

    for name, ctor, is_tf in configs:
        seed_all(42)
        model = ctor().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
        steps = 800
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        m_cur = mask_tf if is_tf else mask_tr
        m_len = mask_tf64 if is_tf else mask_64
        t0 = time.time()
        for _ in range(1, steps + 1):
            xb, yb = sample_mealy(128, H_tr)
            logits, _ = model(xb, R_tr, m_cur)
            # Sampled-prefix supervision (1 position per sequence).
            pos_s = torch.randint(0, H_tr, (xb.size(0),), device=DEVICE)
            row_idx = torch.arange(xb.size(0), device=DEVICE)
            loss = F.cross_entropy(logits[row_idx, pos_s], yb[row_idx, pos_s])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        elapsed = time.time() - t0
        model.eval()
        with torch.no_grad():
            l32, P32 = model(x_te, H_tr, m_cur)
            l64, _ = model(x_te, 64, m_cur)
            l500, P500 = model(x_te, 500, m_cur)
            acc32 = (l32[:, -1].argmax(-1) == y_te[:, -1]).float().mean().item() * 100
            acc64 = (l64[:, -1].argmax(-1) == y_te[:, -1]).float().mean().item() * 100
            acc500 = (l500[:, -1].argmax(-1) == y_te[:, -1]).float().mean().item() * 100
            drift500 = ((P500 - P32).norm() / (P32.norm() + 1e-8)).item()

            # Freeze position k starting at loop r = k + 1 + d_lag.
            f_accs = {}
            pos_idx = torch.arange(H_tr, device=DEVICE).unsqueeze(0)
            for d_lag in [0, 1, 2, 4]:
                def mk_fn(dl):
                    return lambda r, st, lg: (pos_idx + 1 + dl <= r).expand(st.size(0), -1)

                lf, _ = model(x_te, H_tr, m_cur, freeze_fn=mk_fn(d_lag))
                f_accs[d_lag] = (lf[:, -1].argmax(-1) == y_te[:, -1]).float().mean().item() * 100

            # Inject aged state from A without resetting the receiver.
            aged_accs = {}
            for age in [4, 20, 100]:
                _, PA = model(x_A, c_pos + 1 + age, m_cur)
                src_state = PA[:, c_pos].clone()
                l_sw, _ = model(x_B, H_tr, m_cur, swap={"loop": c_pos + 1, "pos": c_pos, "state": src_state})
                aged_accs[age] = (l_sw[diff_m, -1].argmax(-1) == y_cf[diff_m, -1]).float().mean().item() * 100

            l_ood, _ = model(x_64, 48, m_len)
            acc_len64 = (l_ood[:, -1].argmax(-1) == y_64[:, -1]).float().mean().item() * 100

        res = {
            "time_s": round(elapsed, 1),
            "clean16": round(acc32, 2),
            "r64": round(acc64, 2),
            "r500": round(acc500, 2),
            "drift500": f"{drift500:.2e}",
            "freeze_d0": round(f_accs[0], 2),
            "freeze_d1": round(f_accs[1], 2),
            "freeze_d2": round(f_accs[2], 2),
            "freeze_d4": round(f_accs[4], 2),
            "aged_a4": round(aged_accs[4], 2),
            "aged_a20": round(aged_accs[20], 2),
            "aged_a100": round(aged_accs[100], 2),
            "len48": round(acc_len64, 2),
        }
        results[name] = res
        print(
            f"[{name:26s}] ({elapsed:4.1f}s) | R16={acc32:6.2f}% R64={acc64:6.2f}% R500={acc500:6.2f}% "
            f"| Frz@0={f_accs[0]:6.2f}% @2={f_accs[2]:6.2f}% @4={f_accs[4]:6.2f}% "
            f"| Aged+4={aged_accs[4]:5.1f}% +100={aged_accs[100]:5.1f}% | Len48={acc_len64:5.1f}% | drift={drift500:.1e}",
            flush=True,
        )
    return results


def gen_maze_batch(B, G=9, cyclic=True):
    """Generate 2-source Voronoi race grids on a GxG 4-neighbor lattice.

    Tokens: 0=wall, 1=open, 2=sourceA, 3=sourceB.
    Targets: 0=wall/unreachable, 1=closerA, 2=closerB.
    """
    xs = torch.ones(B, G, G, dtype=torch.long)
    ys = torch.zeros(B, G, G, dtype=torch.long)
    for b in range(B):
        if cyclic:
            walls = torch.rand(G, G) < 0.28
            xs[b][walls] = 0
        else:
            xs[b].fill_(0)
            vis = [[False] * G for _ in range(G)]
            st = [(0, 0)]
            vis[0][0] = True
            xs[b, 0, 0] = 1
            while st:
                r, c = st[-1]
                nbrs = []
                for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < G and 0 <= nc < G and not vis[nr][nc]:
                        nbrs.append((nr, nc, r + dr // 2, c + dc // 2))
                if nbrs:
                    nr, nc, mr, mc = random.choice(nbrs)
                    vis[nr][nc] = True
                    xs[b, mr, mc] = 1
                    xs[b, nr, nc] = 1
                    st.append((nr, nc))
                else:
                    st.pop()
        opens = (xs[b] == 1).nonzero(as_tuple=False)
        if len(opens) < 2:
            xs[b, 0, 0] = 1
            xs[b, G - 1, G - 1] = 1
            opens = (xs[b] == 1).nonzero(as_tuple=False)
        p = torch.randperm(len(opens))[:2]
        a = tuple(opens[p[0]].tolist())
        bb = tuple(opens[p[1]].tolist())
        xs[b, a[0], a[1]] = 2
        xs[b, bb[0], bb[1]] = 3

        def bfs(src):
            dist = [[999] * G for _ in range(G)]
            dist[src[0]][src[1]] = 0
            q = deque([src])
            while q:
                r, c = q.popleft()
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < G and 0 <= nc < G and xs[b, nr, nc] != 0 and dist[nr][nc] == 999:
                        dist[nr][nc] = dist[r][c] + 1
                        q.append((nr, nc))
            return dist

        dA, dB = bfs(a), bfs(bb)
        for r in range(G):
            for c in range(G):
                if xs[b, r, c] == 0 or (dA[r][c] == 999 and dB[r][c] == 999):
                    ys[b, r, c] = 0
                elif dA[r][c] <= dB[r][c]:
                    ys[b, r, c] = 1
                else:
                    ys[b, r, c] = 2
    return xs.view(B, G * G).to(DEVICE), ys.view(B, G * G).to(DEVICE)


def grid_mask(G):
    N = G * G
    M = torch.zeros(N, N, dtype=torch.bool, device=DEVICE)
    for r in range(G):
        for c in range(G):
            u = r * G + c
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < G and 0 <= nc < G:
                    M[u, nr * G + nc] = True
    return M


class BaselineRecallCNN(nn.Module):
    """Recurrent 2D CNN baseline (dt_net_recall_2d style)."""

    def __init__(self, d=64):
        super().__init__()
        self.emb = nn.Embedding(4, d)
        self.c1 = nn.Conv2d(2 * d, d, 3, padding=1)
        self.c2 = nn.Conv2d(d, d, 3, padding=1)
        self.head = nn.Conv2d(d, 3, 1)

    def forward(self, x, R, G=9, freeze_fn=None):
        B, N = x.shape
        e = self.emb(x).view(B, G, G, -1).permute(0, 3, 1, 2)
        h = torch.zeros_like(e)
        frozen = torch.zeros(B, G * G, dtype=torch.bool, device=x.device)
        for r in range(1, R + 1):
            h_new = h + self.c2(F.relu(self.c1(torch.cat([h, e], dim=1))))
            if freeze_fn is not None:
                fm = frozen.view(B, 1, G, G)
                h = torch.where(fm, h, h_new)
                lg = self.head(h).permute(0, 2, 3, 1).reshape(B, N, 3)
                frozen = frozen | freeze_fn(r, h, lg)
            else:
                h = h_new
        return self.head(h).permute(0, 2, 3, 1).reshape(B, N, 3), h


def run_bench2_maze():
    print("\n[Benchmark 2] 2D Cyclic Maze (9x9, acyclic->cyclic OOD)", flush=True)
    G, R_tr = 9, 18
    M9 = grid_mask(G)
    x_cyc_te, y_cyc_te = gen_maze_batch(128, G, cyclic=True)

    results = {}
    for name, mode in [
        ("Baseline Recall-CNN (dt_net)", "cnn"),
        ("KLH-EA (Full)", "full"),
        ("KLH-EA (no McWeeny)", "nomcw"),
        ("KLH-EA (Train Acyclic->Test Cyclic OOD)", "ood"),
    ]:
        seed_all(42)
        if mode == "cnn":
            model = BaselineRecallCNN(d=64).to(DEVICE)
        else:
            model = KLHEAModel(4, 3, H=2, m=8, L=2, use_mcweeny=(mode != "nomcw"), use_maxmin=True).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
        steps = 300
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        t0 = time.time()
        train_cyclic = mode != "ood"
        for _ in range(steps):
            xb, yb = gen_maze_batch(32, G, cyclic=train_cyclic)
            lg, _ = model(xb, R_tr, G) if mode == "cnn" else model(xb, R_tr, M9)
            loss = F.cross_entropy(lg.reshape(-1, 3), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        elapsed = time.time() - t0
        model.eval()
        with torch.no_grad():
            def eval_r(R):
                lg, _ = model(x_cyc_te, R, G) if mode == "cnn" else model(x_cyc_te, R, M9)
                pred = lg.argmax(-1)
                return (pred == y_cyc_te).float().mean().item() * 100, (pred == y_cyc_te).all(-1).float().mean().item() * 100

            c18, g18 = eval_r(18)
            c200, g200 = eval_r(200)

            def fn_arr(r, st, lg):
                return lg.argmax(-1) == y_cyc_te

            lg_f, _ = model(x_cyc_te, 18, G, freeze_fn=fn_arr) if mode == "cnn" else model(x_cyc_te, 18, M9, freeze_fn=fn_arr)
            p_f = lg_f.argmax(-1)
            cf0 = (p_f == y_cyc_te).float().mean().item() * 100
            gf0 = (p_f == y_cyc_te).all(-1).float().mean().item() * 100

        results[name] = {
            "time_s": round(elapsed, 1),
            "cell18": round(c18, 2),
            "grid18": round(g18, 2),
            "cell200": round(c200, 2),
            "grid200": round(g200, 2),
            "frz0_cell": round(cf0, 2),
            "frz0_grid": round(gf0, 2),
        }
        print(
            f"[{name:39s}] ({elapsed:4.1f}s) | R18={c18:5.2f}%({g18:5.1f}%) "
            f"| R200={c200:5.2f}%({g200:5.1f}%) | Freeze@arr(d=0)={cf0:5.2f}% (grid={gf0:5.1f}%)",
            flush=True,
        )
    return results


def run_bench3_r_gt_n():
    print("\n[Benchmark 3] Deep Self-Refinement (R > N, N=4, R=16 -> R=200)", flush=True)

    def sample_rn(B):
        x = torch.randint(0, 7, (B, 4))
        s = x.sum(dim=-1) % 7
        for step in range(12):
            s = (3 * s * s + x[:, step % 4] + 1) % 7
        return x.to(DEVICE), s.to(DEVICE)

    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool, device=DEVICE), diagonal=-1)
    seed_all(42)
    model = KLHEAModel(7, 7, 2, 8, 2, True, True, True, True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
    for _ in range(400):
        xb, yb = sample_rn(128)
        lg, _ = model(xb, 16, mask)
        loss = F.cross_entropy(lg[:, -1], yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        xt, yt = sample_rn(512)
        l4, P4 = model(xt, 4, mask)
        l16, P16 = model(xt, 16, mask)
        l200, P200 = model(xt, 200, mask)
        a4 = (l4[:, -1].argmax(-1) == yt).float().mean().item() * 100
        a16 = (l16[:, -1].argmax(-1) == yt).float().mean().item() * 100
        a200 = (l200[:, -1].argmax(-1) == yt).float().mean().item() * 100
        d4_16 = ((P16 - P4).norm() / (P16.norm() + 1e-8)).item()
        d16_200 = ((P200 - P16).norm() / (P200.norm() + 1e-8)).item()
    print(
        f"[KLH-EA R>N (N=4)] acc@4={a4:.2f}% -> acc@16={a16:.2f}% -> acc@200={a200:.2f}% "
        f"| d(P16,P4)={d4_16:.4f} | d(P200,P16)={d16_200:.2e}",
        flush=True,
    )
    return {
        "acc4": round(a4, 2),
        "acc16": round(a16, 2),
        "acc200": round(a200, 2),
        "d4_16": round(d4_16, 4),
        "d16_200": f"{d16_200:.2e}",
    }


def run_bench4_twohop_ood(n_ent=100, n_rel=20, deg=5, n_train_2hop=1500, epochs=400):
    print(
        f"\n[Benchmark 4] Two-Graph 2-Hop & 3-Hop OOD (NTP + p_ref) | "
        f"|G_A|=|G_B|={n_ent}, |R|={n_rel}, deg={deg}, train_2hop={n_train_2hop}",
        flush=True,
    )
    seed_all(42)
    TOK_S = 2 * n_ent + n_rel
    TOK_IS = TOK_S + 1
    TOK_DOT = TOK_IS + 1
    V = TOK_DOT + 1

    def make_graph(off):
        adj = {}
        for u in range(off, off + n_ent):
            rs = random.sample(range(2 * n_ent, 2 * n_ent + n_rel), deg)
            adj[u] = {r: random.randrange(off, off + n_ent) for r in rs}
        return adj

    adjA, adjB = make_graph(0), make_graph(n_ent)

    def enc_atomic(adj):
        xs, ps = [], []
        for a, mp in adj.items():
            for r, b in mp.items():
                xs.append([a, TOK_S, r, TOK_IS])
                p = torch.zeros(4, V)
                p[0, TOK_S] = 1.0
                for rr in adj[a]:
                    p[1, rr] = 1.0 / deg
                p[2, TOK_IS] = 1.0
                p[3, b] = 1.0
                ps.append(p)
        return torch.tensor(xs, dtype=torch.long), torch.stack(ps)

    def enc_2hop(adj, limit=None):
        items = [(a, r1, b, r2, c) for a, m1 in adj.items() for r1, b in m1.items() for r2, c in adj[b].items()]
        random.shuffle(items)
        if limit:
            items = items[:limit]
        xs, ps, brs = [], [], []
        for a, r1, b, r2, c in items:
            xs.append([a, TOK_S, r1, TOK_S, r2, TOK_IS])
            p = torch.zeros(6, V)
            p[0, TOK_S] = 1.0
            for rr in adj[a]:
                p[1, rr] = 1.0 / deg
            p[2, TOK_S] = 1.0
            for rr in adj[b]:
                p[3, rr] = 1.0 / deg
            p[4, TOK_IS] = 1.0
            p[5, c] = 1.0
            ps.append(p)
            brs.append(b)
        return torch.tensor(xs, dtype=torch.long), torch.stack(ps), torch.tensor(brs, dtype=torch.long)

    def enc_3hop(adj, limit=400):
        xs, ys = [], []
        keys = list(adj.keys())
        while len(xs) < limit:
            a = random.choice(keys)
            r1, b = random.choice(list(adj[a].items()))
            r2, c = random.choice(list(adj[b].items()))
            r3, d = random.choice(list(adj[c].items()))
            xs.append([a, TOK_S, r1, TOK_S, r2, TOK_S, r3, TOK_IS])
            ys.append(d)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    atA_x, atA_p = enc_atomic(adjA)
    atB_x, atB_p = enc_atomic(adjB)
    at_x = torch.cat([atA_x, atB_x], dim=0).to(DEVICE)
    at_p = torch.cat([atA_p, atB_p], dim=0).to(DEVICE)
    thA_x, thA_p, _ = enc_2hop(adjA, limit=n_train_2hop + 400)
    tr2_x, tr2_p = thA_x[:n_train_2hop].to(DEVICE), thA_p[:n_train_2hop].to(DEVICE)
    id2_x, id2_p = thA_x[n_train_2hop:].to(DEVICE), thA_p[n_train_2hop:].to(DEVICE)
    ood2_x, ood2_p, ood2_b = enc_2hop(adjB, limit=500)
    ood2_x, ood2_p, ood2_b = ood2_x.to(DEVICE), ood2_p.to(DEVICE), ood2_b.to(DEVICE)
    ood3_x, ood3_y = enc_3hop(adjB, limit=400)
    ood3_x, ood3_y = ood3_x.to(DEVICE), ood3_y.to(DEVICE)

    def soft_ce(logits, p_tgt):
        logp = F.log_softmax(logits, dim=-1)
        return -(p_tgt * logp).sum(dim=-1).mean()

    seed_all(42)
    base = BaselineLoopedTF(V, V, d=128, n_heads=4, max_len=16, use_pos=True).to(DEVICE)
    opt_b = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=1e-2)
    m4 = torch.tril(torch.ones(4, 4, dtype=torch.bool, device=DEVICE))
    m6 = torch.tril(torch.ones(6, 6, dtype=torch.bool, device=DEVICE))
    for _ in range(250):
        idx_a = torch.randint(0, len(at_x), (256,), device=DEVICE)
        idx_2 = torch.randint(0, len(tr2_x), (256,), device=DEVICE)
        la, _ = base(at_x[idx_a], 2, m4)
        l2, _ = base(tr2_x[idx_2], 2, m6)
        loss = soft_ce(la, at_p[idx_a]) + soft_ce(l2, tr2_p[idx_2])
        opt_b.zero_grad()
        loss.backward()
        opt_b.step()
    base.eval()
    with torch.no_grad():
        ba_acc = (base(at_x, 2, m4)[0][:, 3].argmax(-1) == at_p[:, 3].argmax(-1)).float().mean().item() * 100
        bid_acc = (base(id2_x, 2, m6)[0][:, 5].argmax(-1) == id2_p[:, 5].argmax(-1)).float().mean().item() * 100
        bood_acc = (base(ood2_x, 2, m6)[0][:, 5].argmax(-1) == ood2_p[:, 5].argmax(-1)).float().mean().item() * 100
    print(f"[Baseline Looped-TF (NTP+p_ref)] Atomic={ba_acc:.1f}% | 2H-ID={bid_acc:.1f}% | 2H-OOD={bood_acc:.1f}%", flush=True)

    seed_all(42)
    klh = UnitalKLHZeroHolonomy(V, m=16, rank_kraus=4, use_maxmin=True).to(DEVICE)
    opt_k = torch.optim.AdamW(klh.parameters(), lr=4e-3, weight_decay=1e-3)
    sched_k = torch.optim.lr_scheduler.CosineAnnealingLR(opt_k, epochs)
    t0 = time.time()
    peak_ood = 0.0
    history = []
    for ep in range(1, epochs + 1):
        klh.train()
        idx_a = torch.randint(0, len(at_x), (256,), device=DEVICE)
        idx_2 = torch.randint(0, len(tr2_x), (256,), device=DEVICE)
        la, _, _ = klh(at_x[idx_a], R=4)
        l2, _, _ = klh(tr2_x[idx_2], R=6)
        loss = soft_ce(la, at_p[idx_a]) + soft_ce(l2, tr2_p[idx_2])
        opt_k.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(klh.parameters(), 1.0)
        opt_k.step()
        sched_k.step()

        if ep % 50 == 0 or ep == epochs:
            klh.eval()
            with torch.no_grad():
                ka_l, _, _ = klh(at_x, R=4)
                kid_l, _, _ = klh(id2_x, R=6)
                kood_l, P_ood, _ = klh(ood2_x, R=6)
                kood50_l, P_ood50, _ = klh(ood2_x, R=50)
                k3_l, _, _ = klh(ood3_x, R=8)

                at_acc = (ka_l[:, 3].argmax(-1) == at_p[:, 3].argmax(-1)).float().mean().item() * 100
                id_acc = (kid_l[:, 5].argmax(-1) == id2_p[:, 5].argmax(-1)).float().mean().item() * 100
                ood_acc = (kood_l[:, 5].argmax(-1) == ood2_p[:, 5].argmax(-1)).float().mean().item() * 100
                ood50_acc = (kood50_l[:, 5].argmax(-1) == ood2_p[:, 5].argmax(-1)).float().mean().item() * 100
                ood3_acc = (k3_l[:, 7].argmax(-1) == ood3_y).float().mean().item() * 100
                peak_ood = max(peak_ood, ood_acc)

                # Direct trace probe of P_ood at pos 2 (r1) and pos 3 ('s) against E_all.
                E_all = klh.get_token_effects()
                tr_scores = torch.einsum("bnhpq,vhpq->bnv", P_ood, E_all)
                br2 = (tr_scores[:, 2].argmax(-1) == ood2_b).float().mean().item() * 100
                br3 = (tr_scores[:, 3].argmax(-1) == ood2_b).float().mean().item() * 100
                drift50 = ((P_ood50 - P_ood).norm() / (P_ood.norm() + 1e-8)).item()
                print(
                    f"  ep {ep:3d} ({time.time() - t0:4.1f}s) | loss={loss.item():.4f} | At={at_acc:5.1f}% ID={id_acc:5.1f}% "
                    f"| Br@2={br2:5.1f}% Br@3={br3:5.1f}% | 2H-OOD(R6)={ood_acc:5.1f}% (R50)={ood50_acc:5.1f}% "
                    f"| 3H-OOD={ood3_acc:5.1f}% | drift={drift50:.1e}",
                    flush=True,
                )
                history.append({
                    "ep": ep,
                    "at": round(at_acc, 2),
                    "id": round(id_acc, 2),
                    "br2": round(br2, 2),
                    "br3": round(br3, 2),
                    "ood": round(ood_acc, 2),
                    "ood50": round(ood50_acc, 2),
                    "ood3": round(ood3_acc, 2),
                })

    return {
        "baseline": {"at": round(ba_acc, 2), "id": round(bid_acc, 2), "ood": round(bood_acc, 2)},
        "klh_peak_ood": round(peak_ood, 2),
        "klh_final": history[-1],
    }


def run_bench5_profiling():
    print("\n[Benchmark 5] Forward Latency & Peak Memory Profiling", flush=True)
    prof = {}
    is_cuda = DEVICE.type == "cuda"
    for N in [32, 64, 128, 256]:
        x = torch.randint(0, 3, (16, N), device=DEVICE)
        m_klh = torch.tril(torch.ones(N, N, dtype=torch.bool, device=DEVICE), diagonal=-1)
        m_tf = torch.tril(torch.ones(N, N, dtype=torch.bool, device=DEVICE))

        klh = KLHEAModel(3, 6, H=2, m=8, L=2).to(DEVICE)
        tf = BaselineLoopedTF(3, 6, d=128, n_heads=4).to(DEVICE)

        def bench(fn):
            if is_cuda:
                if DEVICE.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
            for _ in range(3):
                fn()
            if is_cuda:
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(10):
                fn()
            if is_cuda:
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
            ms = (time.time() - t0) * 100.0
            mem_mb = (torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else 0.0) / (1024 ** 2) if is_cuda else 0.0
            return round(ms, 2), round(mem_mb, 1)

        with torch.no_grad():
            ms_k, mb_k = bench(lambda: klh(x, 8, m_klh))
            ms_t, mb_t = bench(lambda: tf(x, 8, m_tf))
        prof[N] = {"klh_ms": ms_k, "klh_mb": mb_k, "tf_ms": ms_t, "tf_mb": mb_t}
        print(f"  N={N:3d} (B=16, R=8) | KLH-EA: {ms_k:6.2f} ms, {mb_k:6.1f} MB | Looped-TF: {ms_t:6.2f} ms, {mb_t:6.1f} MB", flush=True)
    return prof


def main():
    dev_name = (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU') if DEVICE.type == "cuda" else "CPU"
    print(f"Running KLH-EA suite on {DEVICE} ({dev_name})", flush=True)
    t_all = time.time()
    out = {}
    out["bench4_twohop_ood"] = run_bench4_twohop_ood()
    out["bench1_mealy"] = run_bench1_mealy()
    out["bench2_maze"] = run_bench2_maze()
    out["bench3_r_gt_n"] = run_bench3_r_gt_n()
    out["bench5_profiling"] = run_bench5_profiling()
    out["total_time_s"] = round(time.time() - t_all, 1)

    results_path = Path(__file__).resolve().parent.parent / "results" / "klh_5090_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted in {out['total_time_s']}s. Saved results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
