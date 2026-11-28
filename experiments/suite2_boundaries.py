"""Boundary and tuning experiments for KLH-EA models.

Runs four experiments and writes results to results/klh_5090_boundaries.json:
  1. Two-hop and three-hop OOD readout boundaries (GaugeLockedKLH).
  2. 1D S_3 Mealy machine ablations, depth scaling, freeze/swap, and length OOD.
  3. 2D cyclic maze boundaries (depth, freeze, wall density, 15x15 OOD).
  4. Latency and peak VRAM profiling for dense vs. chunked max-min aggregation.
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


def cayley_lowner(Z: torch.Tensor) -> torch.Tensor:
    """Operator-monotone resolvent Z (I + Z)^{-1}."""
    m = Z.shape[-1]
    eye = torch.eye(m, device=Z.device, dtype=Z.dtype)
    return torch.linalg.solve(eye + Z, Z)


def mcweeny(X: torch.Tensor, damp: float = 1.0) -> torch.Tensor:
    """Third-order McWeeny purification step with optional damping."""
    if damp <= 0.0:
        return X
    X2 = X @ X
    M = 3.0 * X2 - 2.0 * (X2 @ X)
    return M if damp >= 1.0 else (1.0 - damp) * X + damp * M


def klh_graph_aggregate(Q, K, P, mask, use_maxmin=True, sharp_pow=1.0, chunk_size=0, eps=1e-6):
    """Two-hop max-min redundancy suppression with optional query chunking."""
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
                # (B, H, jc, N, 1) vs (B, H, 1, N, N) -> max over dim=-2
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
    U = torch.einsum("nhji,nihpq->njhpq", w, P)
    return U, At


class GaugeLockedKLH(nn.Module):
    """Gauge-locked KLH model with direct Born trace readout on state P."""

    def __init__(
        self,
        vocab_size: int,
        H: int = 2,
        m: int = 10,
        rank_kraus: int = 3,
        hidden: int = 384,
        readout_mode: str = "pure_born",
        sharp_pow: float = 2.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.H, self.m, self.L = H, m, rank_kraus
        self.readout_mode = readout_mode
        self.sharp_pow = sharp_pow
        d_eff = H * m * m

        B_init = torch.randn(vocab_size, H, m, 2)
        B_init, _ = torch.linalg.qr(B_init)
        self.U_tok = nn.Parameter(B_init * 2.5)

        self.proj_mode = nn.Linear(d_eff, 3)
        nn.init.zeros_(self.proj_mode.weight)
        nn.init.zeros_(self.proj_mode.bias)

        self.proj_Q = nn.Linear(d_eff, d_eff)
        self.proj_K = nn.Linear(d_eff, d_eff, bias=False)

        self.mp_net = nn.Sequential(
            nn.Linear(2 * d_eff, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, H * rank_kraus * m * m),
        )
        nn.init.normal_(self.mp_net[-1].weight, std=0.6 / math.sqrt(hidden))
        nn.init.zeros_(self.mp_net[-1].bias)

        self.logit_scale = nn.Parameter(torch.tensor(8.0))
        self.logit_bias = nn.Parameter(torch.zeros(vocab_size))
        if readout_mode == "tok_bias":
            self.tok_logits = nn.Linear(d_eff, vocab_size)

    def get_token_effects(self):
        Z = self.U_tok @ self.U_tok.transpose(-1, -2)
        return mcweeny(cayley_lowner(Z))

    def forward(self, x, R=6):
        B, N = x.shape
        H, m, L = self.H, self.m, self.L
        mask = torch.tril(torch.ones(N, N, device=x.device, dtype=torch.bool), diagonal=-1)

        E_all = self.get_token_effects()
        E = E_all[x]
        Ef = E.reshape(B, N, -1)

        pi = F.softmax(self.proj_mode(Ef), dim=-1)
        pi_E = pi[..., 0].view(B, N, 1, 1, 1)
        pi_pass = pi[..., 1].view(B, N, 1, 1, 1)
        pi_mp = pi[..., 2].view(B, N, 1, 1, 1)

        Qr = self.proj_Q(Ef).view(B, N, H, m, m)
        Q = cayley_lowner(Qr @ Qr.transpose(-1, -2))

        P = torch.zeros(B, N, H, m, m, device=x.device, dtype=E.dtype)
        # Position 0 has no causal predecessors (U=0, Z_mp=0), so Z_0 reduces to 3 * pi_E * E_0.
        for _ in range(R):
            Kr = self.proj_K(P.reshape(B, N, -1)).view(B, N, H, m, m)
            K = cayley_lowner(Kr @ Kr.transpose(-1, -2))
            U, _ = klh_graph_aggregate(Q, K, P, mask, use_maxmin=True, sharp_pow=self.sharp_pow)
            Uf = U.reshape(B, N, -1)
            A_ops = self.mp_net(torch.cat([Ef, Uf], dim=-1)).view(B, N, H, L, m, m)
            Z_mp = torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
            Z = 3.0 * (pi_E * E + pi_pass * U) + pi_mp * Z_mp
            P = mcweeny(cayley_lowner(Z))

        logits = self.logit_scale * torch.einsum("bnhpq,vhpq->bnv", P, E_all) + self.logit_bias
        if self.readout_mode == "tok_bias":
            logits = logits + self.tok_logits(Ef)
        return logits, P, pi


def run_exp1_twohop_boundaries():
    print("\n[Exp 1] Two-hop and three-hop OOD boundaries", flush=True)
    n_ent, n_rel, deg, n_tr2 = 40, 10, 4, 450
    seed_all(42)
    TOK_S = 2 * n_ent + n_rel
    TOK_IS = TOK_S + 1
    V = TOK_IS + 1

    def make_graph(off):
        adj = {}
        for u in range(off, off + n_ent):
            rs = random.sample(range(2 * n_ent, 2 * n_ent + n_rel), deg)
            adj[u] = {r: random.randrange(off, off + n_ent) for r in rs}
        return adj

    adjA, adjB = make_graph(0), make_graph(n_ent)

    def enc_at(adj):
        xs, ps, hs = [], [], []
        for a, mp in adj.items():
            for r, b in mp.items():
                xs.append([a, TOK_S, r, TOK_IS])
                hs.append([TOK_S, r, TOK_IS, b])
                p = torch.zeros(4, V)
                p[0, TOK_S] = 1.0
                for rr in adj[a]:
                    p[1, rr] = 1.0 / deg
                p[2, TOK_IS] = 1.0
                p[3, b] = 1.0
                ps.append(p)
        return torch.tensor(xs), torch.stack(ps), torch.tensor(hs)

    def enc_2h(adj, lim=None):
        items = [
            (a, r1, b, r2, c)
            for a, m1 in adj.items()
            for r1, b in m1.items()
            for r2, c in adj[b].items()
        ]
        random.shuffle(items)
        if lim:
            items = items[:lim]
        xs, ps, hs, brs = [], [], [], []
        for a, r1, b, r2, c in items:
            xs.append([a, TOK_S, r1, TOK_S, r2, TOK_IS])
            hs.append([TOK_S, r1, TOK_S, r2, TOK_IS, c])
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
        return torch.tensor(xs), torch.stack(ps), torch.tensor(hs), torch.tensor(brs)

    def enc_3h(adj, lim=300):
        xs, ys = [], []
        keys = list(adj.keys())
        while len(xs) < lim:
            a = random.choice(keys)
            r1, b = random.choice(list(adj[a].items()))
            r2, c = random.choice(list(adj[b].items()))
            r3, d = random.choice(list(adj[c].items()))
            xs.append([a, TOK_S, r1, TOK_S, r2, TOK_S, r3, TOK_IS])
            ys.append(d)
        return torch.tensor(xs), torch.tensor(ys)

    atA_x, atA_p, atA_h = enc_at(adjA)
    atB_x, atB_p, atB_h = enc_at(adjB)
    at_x = torch.cat([atA_x, atB_x]).to(DEVICE)
    at_p = torch.cat([atA_p, atB_p]).to(DEVICE)
    at_h = torch.cat([atA_h, atB_h]).to(DEVICE)
    thA_x, thA_p, thA_h, _ = enc_2h(adjA, n_tr2 + 300)
    tr2_x = thA_x[:n_tr2].to(DEVICE)
    tr2_p = thA_p[:n_tr2].to(DEVICE)
    tr2_h = thA_h[:n_tr2].to(DEVICE)
    id2_x = thA_x[n_tr2:].to(DEVICE)
    id2_p = thA_p[n_tr2:].to(DEVICE)
    ood2_x, ood2_p, _, ood2_b = enc_2h(adjB, 400)
    ood2_x = ood2_x.to(DEVICE)
    ood2_p = ood2_p.to(DEVICE)
    ood2_b = ood2_b.to(DEVICE)
    ood3_x, ood3_y = enc_3h(adjB, 300)
    ood3_x = ood3_x.to(DEVICE)
    ood3_y = ood3_y.to(DEVICE)

    variants = [
        ("V1_PureBorn_AnswerOnly", "pure_born", "answer_only", 1600),
        ("V2_TokBias_FullNTP_pref", "tok_bias", "pref", 1600),
        ("V3_PureBorn_AnswerOnly_LinearKraus_m14", "pure_born_lin", "answer_only", 1600),
    ]

    all_res = {}
    for label, rmode, loss_mode, steps in variants:
        print(f"\n  [{label}]", flush=True)
        seed_all(42)
        if rmode == "pure_born_lin":
            model = GaugeLockedKLH(V, H=2, m=14, rank_kraus=4, hidden=256, readout_mode="pure_born").to(DEVICE)
        else:
            model = GaugeLockedKLH(V, H=2, m=10, rank_kraus=3, hidden=384, readout_mode=rmode).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        t0 = time.time()
        ckpts = []
        for ep in range(1, steps + 1):
            model.train()
            ia = torch.randint(0, len(at_x), (256,), device=DEVICE)
            i2 = torch.randint(0, len(tr2_x), (256,), device=DEVICE)
            la, _, _ = model(at_x[ia], R=4)
            l2, _, _ = model(tr2_x[i2], R=6)
            if loss_mode == "answer_only":
                loss = F.cross_entropy(la[:, -1], at_h[ia, -1]) + F.cross_entropy(l2[:, -1], tr2_h[i2, -1])
            else:
                loss = (
                    -(at_p[ia] * F.log_softmax(la, -1)).sum(-1).mean()
                    - (tr2_p[i2] * F.log_softmax(l2, -1)).sum(-1).mean()
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if ep in [200, 400, 800, 1200, 1600]:
                model.eval()
                with torch.no_grad():
                    ka, _, _ = model(at_x, R=4)
                    kid, _, _ = model(id2_x, R=6)
                    kood, P_ood, pi_ood = model(ood2_x, R=6)
                    kood50, P_ood50, _ = model(ood2_x, R=50)
                    k3, _, _ = model(ood3_x, R=8)
                    at_acc = (ka[:, 3].argmax(-1) == at_p[:, 3].argmax(-1)).float().mean().item() * 100
                    id_acc = (kid[:, 5].argmax(-1) == id2_p[:, 5].argmax(-1)).float().mean().item() * 100
                    ood_acc = (kood[:, 5].argmax(-1) == ood2_p[:, 5].argmax(-1)).float().mean().item() * 100
                    ood50_acc = (kood50[:, 5].argmax(-1) == ood2_p[:, 5].argmax(-1)).float().mean().item() * 100
                    ood3_acc = (k3[:, 7].argmax(-1) == ood3_y).float().mean().item() * 100
                    E_all = model.get_token_effects()
                    tr_s = torch.einsum("bnhpq,vhpq->bnv", P_ood, E_all)
                    br2 = (tr_s[:, 2].argmax(-1) == ood2_b).float().mean().item() * 100
                    br3 = (tr_s[:, 3].argmax(-1) == ood2_b).float().mean().item() * 100
                    dr = ((P_ood50 - P_ood).norm() / (P_ood.norm() + 1e-8)).item()
                    row = {
                        "ep": ep,
                        "t": round(time.time() - t0, 1),
                        "at": round(at_acc, 2),
                        "id": round(id_acc, 2),
                        "br2": round(br2, 2),
                        "br3": round(br3, 2),
                        "ood6": round(ood_acc, 2),
                        "ood50": round(ood50_acc, 2),
                        "ood3h": round(ood3_acc, 2),
                        "drift": f"{dr:.1e}",
                    }
                    ckpts.append(row)
                    print(
                        f"  ep {ep:4d} ({row['t']:4.1f}s) | At={at_acc:5.1f}% ID={id_acc:5.1f}% "
                        f"| Br@2={br2:5.1f}% Br@3={br3:5.1f}% | 2H-OOD={ood_acc:5.1f}% (R50={ood50_acc:5.1f}%) "
                        f"| 3H-OOD={ood3_acc:5.1f}% | dr={dr:.1e}",
                        flush=True,
                    )
        pi_m = [[round(v, 2) for v in r] for r in pi_ood.mean(0).tolist()]
        print(f"  pi(E, pass, mp) = {pi_m}", flush=True)
        all_res[label] = {"checkpoints": ckpts, "pi": pi_m}
    return all_res


class TunableKLHMealy(nn.Module):
    """Configurable KLH-EA model for sequence and 2D grid recurrence."""

    def __init__(
        self,
        vocab_size=3,
        out_classes=6,
        H=2,
        m=8,
        L=2,
        mcweeny_damp=1.0,
        use_self_kraus=True,
        sharp_pow=1.0,
    ):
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
        K_ops = self.proj_K(Ef).view(B, N, H, L, m, m) if self.use_self_kraus else None
        P = torch.zeros(B, N, H, m, m, device=x.device, dtype=C.dtype)
        frozen = torch.zeros(B, N, dtype=torch.bool, device=x.device)
        for r in range(1, R + 1):
            Kz = torch.einsum("hlpq,nthqr,hlsr->nthps", self.W_key, P, self.W_key)
            K = cayley_lowner(Kz)
            U, _ = klh_graph_aggregate(Q, K, P, mask, use_maxmin=True, sharp_pow=self.sharp_pow)
            Z = C + torch.einsum("nthlpq,nthqr,nthlsr->nthps", A_ops, U, A_ops)
            if K_ops is not None:
                Z = Z + torch.einsum("nthlpq,nthqr,nthlsr->nthps", K_ops, P, K_ops)
            P_new = mcweeny(cayley_lowner(Z), damp=self.mcweeny_damp)
            if freeze_fn is not None:
                P = torch.where(frozen.view(B, N, 1, 1, 1), P, P_new)
                frozen = frozen | freeze_fn(r, P)
            else:
                P = P_new
            if swap is not None and r == swap["loop"]:
                P[:, swap["pos"]] = swap["state"]
        return self.head(P.reshape(B, N, -1)), P


def run_exp2_mealy_boundaries():
    print("\n[Exp 2] S_3 Mealy machine boundaries and ablations", flush=True)
    perms = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
    p2i = {p: i for i, p in enumerate(perms)}
    gens = [(1, 0, 2), (1, 2, 0), (0, 2, 1)]
    trans_t = torch.tensor(
        [[p2i[tuple(perms[q][g[j]] for j in range(3))] for g in gens] for q in range(6)],
        dtype=torch.long,
    )

    def sample_m(B, H):
        x = torch.randint(0, 3, (B, H))
        y = torch.zeros(B, H, dtype=torch.long)
        q = torch.zeros(B, dtype=torch.long)
        for t in range(H):
            q = trans_t[q, x[:, t]]
            y[:, t] = q
        return x.to(DEVICE), y.to(DEVICE)

    H_tr = 16
    masks = {L: torch.tril(torch.ones(L, L, dtype=torch.bool, device=DEVICE), diagonal=-1) for L in [16, 24, 32, 48, 64]}
    tests = {L: sample_m(128, L) for L in [16, 24, 32, 48, 64]}
    x_A, y_A = sample_m(256, H_tr)
    x_B, y_B = sample_m(256, H_tr)
    c_pos = 6
    y_cf = y_B.clone()
    q_cf = y_A[:, c_pos].clone()
    y_cf[:, c_pos] = q_cf
    for t in range(c_pos + 1, H_tr):
        q_cf = trans_t.to(DEVICE)[q_cf, x_B[:, t]]
        y_cf[:, t] = q_cf
    diff_m = y_A[:, c_pos] != y_B[:, c_pos]

    variants = [
        ("KLH_m8_Full_KopsON", dict(H=2, m=8, L=2, mcweeny_damp=1.0, use_self_kraus=True, sharp_pow=1.0)),
        ("KLH_m8_KopsOFF", dict(H=2, m=8, L=2, mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=1.0)),
        ("KLH_m8_DampedMcW_0.5", dict(H=2, m=8, L=2, mcweeny_damp=0.5, use_self_kraus=False, sharp_pow=1.0)),
        ("KLH_m8_SharpPow3_KopsOFF", dict(H=2, m=8, L=2, mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=3.0)),
        ("KLH_m4_Minimal_KopsOFF", dict(H=2, m=4, L=2, mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=2.0)),
        ("KLH_m12_Large_KopsOFF", dict(H=2, m=12, L=2, mcweeny_damp=1.0, use_self_kraus=False, sharp_pow=2.0)),
    ]

    results = {}
    for name, kw in variants:
        seed_all(42)
        model = TunableKLHMealy(**kw).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
        steps = 1200
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        t0 = time.time()
        ckpts = {}
        for s in range(1, steps + 1):
            xb, yb = sample_m(128, H_tr)
            lg, _ = model(xb, H_tr, masks[H_tr])
            loss = F.cross_entropy(lg.reshape(-1, 6), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if s in [200, 400, 800, 1200]:
                model.eval()
                with torch.no_grad():
                    xt, yt = tests[16]
                    a = (model(xt, 16, masks[16])[0][:, -1].argmax(-1) == yt[:, -1]).float().mean().item() * 100
                    ckpts[s] = round(a, 2)
                model.train()
        elapsed = time.time() - t0
        model.eval()
        with torch.no_grad():
            xt, yt = tests[16]
            l16, P16 = model(xt, 16, masks[16])
            l64, _ = model(xt, 64, masks[16])
            l500, P500 = model(xt, 500, masks[16])
            l2000, P2000 = model(xt, 2000, masks[16])
            r_accs = {
                16: round((l16[:, -1].argmax(-1) == yt[:, -1]).float().mean().item() * 100, 2),
                64: round((l64[:, -1].argmax(-1) == yt[:, -1]).float().mean().item() * 100, 2),
                500: round((l500[:, -1].argmax(-1) == yt[:, -1]).float().mean().item() * 100, 2),
                2000: round((l2000[:, -1].argmax(-1) == yt[:, -1]).float().mean().item() * 100, 2),
            }
            dr2000 = ((P2000 - P16).norm() / (P16.norm() + 1e-8)).item()
            eigs = torch.linalg.eigvalsh(0.5 * (P16 + P16.transpose(-1, -2)))
            mid_eigs = ((eigs > 0.2) & (eigs < 0.8)).float().mean().item() * 100

            pos_idx = torch.arange(H_tr, device=DEVICE).unsqueeze(0)
            frz = {}
            for dl in [0, 1, 2, 4]:
                lf, _ = model(
                    xt, 16, masks[16],
                    freeze_fn=lambda r, st, d=dl: (pos_idx + 1 + d <= r).expand(st.size(0), -1),
                )
                frz[dl] = round((lf[:, -1].argmax(-1) == yt[:, -1]).float().mean().item() * 100, 2)

            aged = {}
            for age in [4, 100, 500]:
                _, PA = model(x_A, c_pos + 1 + age, masks[16])
                lsw, _ = model(
                    x_B, 16, masks[16],
                    swap={"loop": c_pos + 1, "pos": c_pos, "state": PA[:, c_pos].clone()},
                )
                aged[age] = round((lsw[diff_m, -1].argmax(-1) == y_cf[diff_m, -1]).float().mean().item() * 100, 2)

            len_accs = {}
            for L_te in [16, 24, 32, 48, 64]:
                xl, yl = tests[L_te]
                ll, _ = model(xl, L_te, masks[L_te])
                len_accs[L_te] = round((ll[:, -1].argmax(-1) == yl[:, -1]).float().mean().item() * 100, 2)

        results[name] = {
            "time_s": round(elapsed, 1),
            "ckpts": ckpts,
            "depth": r_accs,
            "drift2000": f"{dr2000:.2e}",
            "mid_eig_pct": round(mid_eigs, 2),
            "freeze": frz,
            "aged": aged,
            "len_ood": len_accs,
        }
        print(
            f"[{name:25s}] ({elapsed:4.1f}s) | R16={r_accs[16]:5.1f}% R500={r_accs[500]:5.1f}% R2000={r_accs[2000]:5.1f}% "
            f"| Frz@0={frz[0]:5.1f}% @2={frz[2]:5.1f}% | Aged+4={aged[4]:5.1f}% +500={aged[500]:5.1f}% "
            f"| Len[24/32/48/64]={len_accs[24]:.0f}/{len_accs[32]:.0f}/{len_accs[48]:.0f}/{len_accs[64]:.0f}% "
            f"| midEig={mid_eigs:4.1f}% | dr2k={dr2000:.1e}",
            flush=True,
        )
    return results


def gen_maze(B, G=9, wall_p=0.28):
    xs = torch.ones(B, G, G, dtype=torch.long)
    ys = torch.zeros(B, G, G, dtype=torch.long)
    for b in range(B):
        xs[b][torch.rand(G, G) < wall_p] = 0
        opens = (xs[b] == 1).nonzero(as_tuple=False)
        if len(opens) < 2:
            xs[b, 0, 0] = 1
            xs[b, G - 1, G - 1] = 1
            opens = (xs[b] == 1).nonzero(as_tuple=False)
        p = torch.randperm(len(opens))[:2]
        a, bb = tuple(opens[p[0]].tolist()), tuple(opens[p[1]].tolist())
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


def run_exp3_maze_boundaries():
    print("\n[Exp 3] 2D cyclic maze boundaries", flush=True)
    M9, M15 = grid_mask(9), grid_mask(15)
    x9, y9 = gen_maze(128, 9, 0.28)
    x9_dense, y9_dense = gen_maze(128, 9, 0.40)
    x15, y15 = gen_maze(64, 15, 0.28)

    res = {}
    for name, damp in [("KLH_Maze_FullMcW", 1.0), ("KLH_Maze_DampedMcW_0.5", 0.5), ("KLH_Maze_NoMcW", 0.0)]:
        seed_all(42)
        model = TunableKLHMealy(
            vocab_size=4,
            out_classes=3,
            H=2,
            m=8,
            L=2,
            mcweeny_damp=damp,
            use_self_kraus=True,
            sharp_pow=1.0,
        ).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        steps = 700
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        t0 = time.time()
        for _ in range(steps):
            xb, yb = gen_maze(32, 9, 0.28)
            lg, _ = model(xb, 18, M9)
            loss = F.cross_entropy(lg.reshape(-1, 3), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        elapsed = time.time() - t0
        model.eval()
        with torch.no_grad():
            def ev(x, y, R, M):
                p = model(x, R, M)[0].argmax(-1)
                return (
                    round((p == y).float().mean().item() * 100, 2),
                    round((p == y).all(-1).float().mean().item() * 100, 2),
                )

            c18, g18 = ev(x9, y9, 18, M9)
            c200, g200 = ev(x9, y9, 200, M9)
            c500, g500 = ev(x9, y9, 500, M9)
            c_dense, g_dense = ev(x9_dense, y9_dense, 24, M9)
            c15, g15 = ev(x15, y15, 36, M15)

            # Freeze at arrival (d=0)
            p_f = model(
                x9, 18, M9,
                freeze_fn=lambda r, st: model.head(st.reshape(st.size(0), st.size(1), -1)).argmax(-1) == y9,
            )[0].argmax(-1)
            cf0 = round((p_f == y9).float().mean().item() * 100, 2)
            gf0 = round((p_f == y9).all(-1).float().mean().item() * 100, 2)

        res[name] = {
            "time_s": round(elapsed, 1),
            "r18": [c18, g18],
            "r200": [c200, g200],
            "r500": [c500, g500],
            "frz0": [cf0, gf0],
            "wall40_ood": [c_dense, g_dense],
            "size15x15_ood": [c15, g15],
        }
        print(
            f"[{name:23s}] ({elapsed:4.1f}s) | R18={c18:5.2f}%({g18:4.1f}%) R200={c200:5.2f}%({g200:4.1f}%) R500={c500:5.2f}% "
            f"| Frz@arr={cf0:5.2f}%({gf0:4.1f}%) | Wall40%={c_dense:5.2f}% | 15x15 OOD={c15:5.2f}%({g15:4.1f}%)",
            flush=True,
        )
    return res


def run_exp4_chunked_profiling():
    print("\n[Exp 4] Dense vs. chunked max-min latency and peak VRAM", flush=True)
    prof = {}
    for N in [32, 64, 128, 256, 512]:
        B, H, m = 8, 2, 8
        Q = torch.rand(B, N, H, m, m, device=DEVICE)
        K = torch.rand(B, N, H, m, m, device=DEVICE)
        P = torch.rand(B, N, H, m, m, device=DEVICE)
        mask = torch.tril(torch.ones(N, N, dtype=torch.bool, device=DEVICE), diagonal=-1)

        def measure(cs):
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
            if DEVICE.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            with torch.no_grad():
                for _ in range(2):
                    klh_graph_aggregate(Q, K, P, mask, True, 1.0, cs)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(5):
                    klh_graph_aggregate(Q, K, P, mask, True, 1.0, cs)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
            return round((time.time() - t0) * 200.0, 2), round((torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else 0.0) / (1024 ** 2), 1)

        ms_dense, mb_dense = measure(0) if N <= 256 else (-1, -1)
        ms_chunk, mb_chunk = measure(32)
        prof[N] = {
            "dense_ms": ms_dense,
            "dense_mb": mb_dense,
            "chunk32_ms": ms_chunk,
            "chunk32_mb": mb_chunk,
        }
        print(
            f"  N={N:3d} (B=8, H=2, m=8) | Dense: {ms_dense:6.2f} ms, {mb_dense:7.1f} MB "
            f"| Chunk-32: {ms_chunk:6.2f} ms, {mb_chunk:7.1f} MB",
            flush=True,
        )
    return prof


def main():
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(DEVICE)
    print(f"Running boundary suite on {device_name}", flush=True)
    t_all = time.time()
    out = {
        "exp1_twohop_boundaries": run_exp1_twohop_boundaries(),
        "exp2_mealy_boundaries": run_exp2_mealy_boundaries(),
        "exp3_maze_boundaries": run_exp3_maze_boundaries(),
        "exp4_chunked_profiling": run_exp4_chunked_profiling(),
    }
    out["total_time_s"] = round(time.time() - t_all, 1)

    out_path = Path(__file__).resolve().parent.parent / "results" / "klh_5090_boundaries.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted in {out['total_time_s']}s; saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
