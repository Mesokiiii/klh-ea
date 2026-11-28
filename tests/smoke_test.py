"""CPU smoke tests for KLH-EA experiment scripts and saved result artifacts."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import py_compile
import sys
import tempfile
import time
from typing import Any

import torch


EA_DIR = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = EA_DIR / "experiments"
RESULTS_DIR = EA_DIR / "results"
CPU = torch.device("cpu")

EXPERIMENT_SCRIPTS = (
    "suite1_s3_ablations.py",
    "suite2_boundaries.py",
    "suite3_s3_and_ic_mealy.py",
    "suite4_groups_graphs_noise.py",
    "suite5_hybrid_and_s5.py",
    "suite6a_dualstream_8row.py",
    "suite6b_dualstream_32row.py",
)

EXPECTED_RESULT_KEYS: dict[str, tuple[str, ...]] = {
    "klh_5090_results.json": (
        "bench4_twohop_ood",
        "bench1_mealy",
        "bench2_maze",
        "bench3_r_gt_n",
        "bench5_profiling",
        "total_time_s",
    ),
    "klh_5090_boundaries.json": (
        "exp1_twohop_boundaries",
        "exp2_mealy_boundaries",
        "exp3_maze_boundaries",
        "exp4_chunked_profiling",
        "total_time_s",
    ),
    "klh_5090_round3_iclr.json": (
        "gpu",
        "pytorch",
        "total_wall_s",
        "test_3_1_s3_fair_baseline",
        "test_3_2_incontext_mealy_zhou",
        "test_3_3_strict_audit",
    ),
    "klh_5090_round4_stress.json": (
        "gpu",
        "stress_0_zhou_baselines_tau",
        "stress_1_groups_s4_a5",
        "stress_2_dyck2_stack",
        "stress_3_cyclic_graphs",
        "stress_4_noise_3seeds",
        "stress_5_ic_multihop_ood",
        "total_wall_s",
    ),
    "klh_5090_round5_boss.json": (
        "gpu",
        "boss_1_hybrid_incontext_4x_ood",
        "boss_2_s5_120states",
        "total_wall_s",
    ),
    "klh_5090_round6_audit.json": (
        "gpu",
        "audit_1_dualstream_control_8x_ood",
        "audit_2_hard_table_q8_s4",
        "total_wall_s",
    ),
    "klh_5090_round6_audit2_hard.json": (
        "gpu",
        "config",
        "audit_2b_hard_table_q8_s4_8x_ood",
        "total_wall_s",
    ),
}


def _has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            return True
    return False


def _validate_top_level_ast(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assert _has_main_guard(tree), f"{path.name}: missing `if __name__ == '__main__':` guard"
    allowed = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.ClassDef, ast.FunctionDef)
    for node in tree.body:
        if isinstance(node, ast.If):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        assert isinstance(node, allowed), (
            f"{path.name}: unexpected unguarded top-level {type(node).__name__} at line {node.lineno}"
        )


def _import_experiment_module(filename: str) -> Any:
    path = EXPERIMENTS_DIR / filename
    assert path.is_file(), f"Missing experiment script: {path}"
    _validate_top_level_ast(path)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfile = Path(tmpdir) / f"{path.stem}.pyc"
        py_compile.compile(str(path), cfile=str(cfile), doraise=True)

    mod_name = f"ea_smoke_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None, f"Failed to load spec for {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    t0 = time.perf_counter()
    spec.loader.exec_module(module)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"{filename}: import took {elapsed:.2f}s (possible unguarded execution)"
    return module


def _assert_finite(tensor: torch.Tensor, label: str) -> None:
    assert torch.isfinite(tensor).all(), f"{label}: found NaN or Inf values"


def _assert_shape(tensor: torch.Tensor, expected: tuple[int, ...], label: str) -> None:
    assert tuple(tensor.shape) == expected, f"{label}: expected shape {expected}, got {tuple(tensor.shape)}"


def _assert_effect_interval(tensor: torch.Tensor, label: str, tol: float = 1e-4) -> None:
    """Verify matrices lie in [0, I]: finite, symmetric, and eigenvalues in [0, 1]."""
    _assert_finite(tensor, label)
    assert tensor.ndim >= 2 and tensor.shape[-1] == tensor.shape[-2], (
        f"{label}: expected square matrices in trailing dims, got {tuple(tensor.shape)}"
    )
    sym_err = (tensor - tensor.transpose(-1, -2)).abs().max().item()
    assert sym_err <= tol, f"{label}: asymmetry {sym_err:.2e} exceeds {tol:.1e}"
    sym = 0.5 * (tensor + tensor.transpose(-1, -2))
    eigvals = torch.linalg.eigvalsh(sym)
    min_ev = eigvals.min().item()
    max_ev = eigvals.max().item()
    assert min_ev >= -tol and max_ev <= 1.0 + tol, (
        f"{label}: eigenvalues [{min_ev:.3e}, {max_ev:.3e}] outside [0, 1]"
    )


def _causal_mask(length: int, include_self: bool) -> torch.Tensor:
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=CPU), diagonal=0 if include_self else -1)


def _ic_mask(prefix_len: int, horizon: int, include_self: bool) -> torch.Tensor:
    total = prefix_len + horizon
    mask = torch.zeros(total, total, dtype=torch.bool, device=CPU)
    mask[:prefix_len, :prefix_len] = True
    mask[prefix_len:, :prefix_len] = True
    mask[prefix_len:, prefix_len:] = _causal_mask(horizon, include_self=include_self)
    if not include_self:
        mask[:prefix_len, :prefix_len].fill_diagonal_(False)
    return mask


def _make_ic5_tokens(
    batch: int,
    prefix_len: int,
    horizon: int,
    ns_q: int,
    ns_a: int,
    ns_y: int,
) -> tuple[torch.Tensor, ...]:
    total = prefix_len + horizon
    kind = torch.zeros((batch, total), dtype=torch.long, device=CPU)
    kind[:, 1:prefix_len] = 1
    kind[:, prefix_len:] = 2

    fq = torch.full((batch, total), ns_q, dtype=torch.long, device=CPU)
    fa = torch.full((batch, total), ns_a, dtype=torch.long, device=CPU)
    fq2 = torch.full((batch, total), ns_q, dtype=torch.long, device=CPU)
    fy = torch.full((batch, total), ns_y, dtype=torch.long, device=CPU)

    fq[:, 0] = torch.randint(0, ns_q, (batch,), device=CPU)
    fq[:, 1:prefix_len] = torch.randint(0, ns_q, (batch, prefix_len - 1), device=CPU)
    fa[:, 1:prefix_len] = torch.randint(0, ns_a, (batch, prefix_len - 1), device=CPU)
    fq2[:, 1:prefix_len] = torch.randint(0, ns_q, (batch, prefix_len - 1), device=CPU)
    fy[:, 1:prefix_len] = torch.randint(0, ns_y, (batch, prefix_len - 1), device=CPU)
    fa[:, prefix_len:] = torch.randint(0, ns_a, (batch, horizon), device=CPU)
    return kind, fq, fa, fq2, fy


def _make_mh4_tokens(
    batch: int,
    prefix_len: int,
    horizon: int,
    ns_ent: int,
    ns_rel: int,
) -> tuple[torch.Tensor, ...]:
    total = prefix_len + horizon
    kind = torch.zeros((batch, total), dtype=torch.long, device=CPU)
    kind[:, 1:prefix_len] = 1
    kind[:, prefix_len:] = 2

    fu = torch.full((batch, total), ns_ent, dtype=torch.long, device=CPU)
    fr = torch.full((batch, total), ns_rel, dtype=torch.long, device=CPU)
    fv = torch.full((batch, total), ns_ent, dtype=torch.long, device=CPU)

    fu[:, 0] = torch.randint(0, ns_ent, (batch,), device=CPU)
    fu[:, 1:prefix_len] = torch.randint(0, ns_ent, (batch, prefix_len - 1), device=CPU)
    fr[:, 1:prefix_len] = torch.randint(0, ns_rel, (batch, prefix_len - 1), device=CPU)
    fv[:, 1:prefix_len] = torch.randint(0, ns_ent, (batch, prefix_len - 1), device=CPU)
    fr[:, prefix_len:] = torch.randint(0, ns_rel, (batch, horizon), device=CPU)
    return kind, fu, fr, fv


def _load_modules() -> dict[str, Any]:
    return {name: _import_experiment_module(name) for name in EXPERIMENT_SCRIPTS}


def test_compile_and_import_all_scripts() -> None:
    found = sorted(p.name for p in EXPERIMENTS_DIR.glob("*.py"))
    assert found == sorted(EXPERIMENT_SCRIPTS), f"Unexpected experiment files: {found}"
    modules = _load_modules()
    assert len(modules) == 7


@torch.no_grad()
def test_suite1_models() -> None:
    torch.manual_seed(0)
    mod = _import_experiment_module("suite1_s3_ablations.py")
    B, N, R = 2, 5, 3
    x3 = torch.randint(0, 3, (B, N), device=CPU)

    klh = mod.KLHEAModel(vocab_size=3, out_classes=6, H=2, m=4, L=2).to(CPU).eval()
    logits, P = klh(x3, R=R, mask=_causal_mask(N, include_self=False))
    _assert_shape(logits, (B, N, 6), "suite1.KLHEAModel.logits")
    _assert_finite(logits, "suite1.KLHEAModel.logits")
    _assert_shape(P, (B, N, 2, 4, 4), "suite1.KLHEAModel.P")
    _assert_effect_interval(P, "suite1.KLHEAModel.P")
    _assert_effect_interval(klh.get_token_effects(), "suite1.KLHEAModel.token_effects")

    tf = mod.BaselineLoopedTF(vocab_size=3, out_classes=6, d=32, n_heads=4, max_len=16).to(CPU).eval()
    logits_tf, h_tf = tf(x3, R=R, mask=_causal_mask(N, include_self=True))
    _assert_shape(logits_tf, (B, N, 6), "suite1.BaselineLoopedTF.logits")
    _assert_shape(h_tf, (B, N, 32), "suite1.BaselineLoopedTF.h")
    _assert_finite(logits_tf, "suite1.BaselineLoopedTF.logits")
    _assert_finite(h_tf, "suite1.BaselineLoopedTF.h")

    x8 = torch.randint(0, 8, (B, N), device=CPU)
    unital = mod.UnitalKLHZeroHolonomy(vocab_size=8, m=4, rank_kraus=2).to(CPU).eval()
    logits_u, P_u, g_u = unital(x8, R=R)
    _assert_shape(logits_u, (B, N, 8), "suite1.UnitalKLHZeroHolonomy.logits")
    _assert_finite(logits_u, "suite1.UnitalKLHZeroHolonomy.logits")
    _assert_shape(P_u, (B, N, 1, 4, 4), "suite1.UnitalKLHZeroHolonomy.P")
    _assert_effect_interval(P_u, "suite1.UnitalKLHZeroHolonomy.P")
    _assert_shape(g_u, (B, N), "suite1.UnitalKLHZeroHolonomy.g")
    _assert_finite(g_u, "suite1.UnitalKLHZeroHolonomy.g")
    assert g_u.min().item() >= 0.0 and g_u.max().item() <= 1.0

    G = 3
    x_maze = torch.randint(0, 4, (B, G * G), device=CPU)
    cnn = mod.BaselineRecallCNN(d=16).to(CPU).eval()
    logits_c, h_c = cnn(x_maze, R=R, G=G)
    _assert_shape(logits_c, (B, G * G, 3), "suite1.BaselineRecallCNN.logits")
    _assert_shape(h_c, (B, 16, G, G), "suite1.BaselineRecallCNN.h")
    _assert_finite(logits_c, "suite1.BaselineRecallCNN.logits")
    _assert_finite(h_c, "suite1.BaselineRecallCNN.h")


@torch.no_grad()
def test_suite2_models() -> None:
    torch.manual_seed(0)
    mod = _import_experiment_module("suite2_boundaries.py")
    B, N, R = 2, 5, 3

    x8 = torch.randint(0, 8, (B, N), device=CPU)
    gl = mod.GaugeLockedKLH(vocab_size=8, H=2, m=4, rank_kraus=2, hidden=32).to(CPU).eval()
    logits_g, P_g, pi = gl(x8, R=R)
    _assert_shape(logits_g, (B, N, 8), "suite2.GaugeLockedKLH.logits")
    _assert_finite(logits_g, "suite2.GaugeLockedKLH.logits")
    _assert_shape(P_g, (B, N, 2, 4, 4), "suite2.GaugeLockedKLH.P")
    _assert_effect_interval(P_g, "suite2.GaugeLockedKLH.P")
    _assert_shape(pi, (B, N, 3), "suite2.GaugeLockedKLH.pi")
    _assert_finite(pi, "suite2.GaugeLockedKLH.pi")
    assert pi.min().item() >= 0.0 and (pi.sum(dim=-1) - 1.0).abs().max().item() <= 1e-5

    x3 = torch.randint(0, 3, (B, N), device=CPU)
    tunable = mod.TunableKLHMealy(
        vocab_size=3, out_classes=6, H=2, m=4, L=2, mcweeny_damp=0.5, sharp_pow=2.0
    ).to(CPU).eval()
    logits_t, P_t = tunable(x3, R=R, mask=_causal_mask(N, include_self=False))
    _assert_shape(logits_t, (B, N, 6), "suite2.TunableKLHMealy.logits")
    _assert_finite(logits_t, "suite2.TunableKLHMealy.logits")
    _assert_shape(P_t, (B, N, 2, 4, 4), "suite2.TunableKLHMealy.P")
    _assert_effect_interval(P_t, "suite2.TunableKLHMealy.P")


@torch.no_grad()
def test_suite3_models() -> None:
    torch.manual_seed(0)
    mod = _import_experiment_module("suite3_s3_and_ic_mealy.py")
    B, N, R = 2, 5, 3
    x3 = torch.randint(0, 3, (B, N), device=CPU)

    tf_s3 = mod.ZhouLoopedTF_S3(vocab_size=3, out_classes=6, d_model=32, n_heads=4, ffn_dim=64).to(CPU).eval()
    logits_tf, h_tf = tf_s3(x3, R=R, mask_bool=_causal_mask(N, include_self=True))
    _assert_shape(logits_tf, (B, N, 6), "suite3.ZhouLoopedTF_S3.logits")
    _assert_shape(h_tf, (B, N, 32), "suite3.ZhouLoopedTF_S3.h")
    _assert_finite(logits_tf, "suite3.ZhouLoopedTF_S3.logits")
    _assert_finite(h_tf, "suite3.ZhouLoopedTF_S3.h")

    klh_s3 = mod.KLHMealy_S3(vocab_size=3, out_classes=6, H=2, m=4, L=2).to(CPU).eval()
    logits_k, P_k = klh_s3(x3, R=R, mask_strict=_causal_mask(N, include_self=False))
    _assert_shape(logits_k, (B, N, 6), "suite3.KLHMealy_S3.logits")
    _assert_finite(logits_k, "suite3.KLHMealy_S3.logits")
    _assert_shape(P_k, (B, N, 2, 4, 4), "suite3.KLHMealy_S3.P")
    _assert_effect_interval(P_k, "suite3.KLHMealy_S3.P")

    P_len, H_act = 5, 3
    T = P_len + H_act
    xt = _make_ic5_tokens(B, P_len, H_act, ns_q=8, ns_a=8, ns_y=4)

    tf_ic = mod.ZhouLoopedTF_InContext(
        d_model=32, n_heads=4, ffn_dim=64, n_layers=2, ns_states=8, ns_outputs=4
    ).to(CPU).eval()
    mask_ic_tf = mod.make_zhou_incontext_mask(P_len, H_act, include_self=True, device=CPU)
    lq_tf, ly_tf, h_ic = tf_ic(xt, R=R, mask_bool=mask_ic_tf, P_len=P_len)
    _assert_shape(lq_tf, (B, H_act, 8), "suite3.ZhouLoopedTF_InContext.lq")
    _assert_shape(ly_tf, (B, H_act, 4), "suite3.ZhouLoopedTF_InContext.ly")
    _assert_shape(h_ic, (B, T, 32), "suite3.ZhouLoopedTF_InContext.h")
    _assert_finite(lq_tf, "suite3.ZhouLoopedTF_InContext.lq")
    _assert_finite(ly_tf, "suite3.ZhouLoopedTF_InContext.ly")
    _assert_finite(h_ic, "suite3.ZhouLoopedTF_InContext.h")

    klh_ic = mod.KLHInContextMealy(H=2, m=4, L=2, ns_states=8, ns_outputs=4).to(CPU).eval()
    mask_ic_klh = mod.make_zhou_incontext_mask(P_len, H_act, include_self=False, device=CPU)
    lq_k, ly_k, P_ic = klh_ic(xt, R=R, mask_strict=mask_ic_klh, P_len=P_len)
    _assert_shape(lq_k, (B, H_act, 8), "suite3.KLHInContextMealy.lq")
    _assert_shape(ly_k, (B, H_act, 4), "suite3.KLHInContextMealy.ly")
    _assert_shape(P_ic, (B, T, 2, 4, 4), "suite3.KLHInContextMealy.P")
    _assert_finite(lq_k, "suite3.KLHInContextMealy.lq")
    _assert_finite(ly_k, "suite3.KLHInContextMealy.ly")
    _assert_effect_interval(P_ic, "suite3.KLHInContextMealy.P")


@torch.no_grad()
def test_suite4_models() -> None:
    torch.manual_seed(0)
    mod = _import_experiment_module("suite4_groups_graphs_noise.py")
    B, N, R = 2, 5, 3
    x4 = torch.randint(0, 4, (B, N), device=CPU)

    tf1d = mod.LoopedTF1D(vocab_size=4, out_classes=6, d_model=32, n_heads=4, ffn_dim=64).to(CPU).eval()
    logits_tf, h_tf = tf1d(x4, R=R, mask=_causal_mask(N, include_self=True))
    _assert_shape(logits_tf, (B, N, 6), "suite4.LoopedTF1D.logits")
    _assert_shape(h_tf, (B, N, 32), "suite4.LoopedTF1D.h")
    _assert_finite(logits_tf, "suite4.LoopedTF1D.logits")
    _assert_finite(h_tf, "suite4.LoopedTF1D.h")

    klh1d = mod.KLH1D(vocab_size=4, out_classes=6, H=2, m=4, L=2).to(CPU).eval()
    logits_k, P_k = klh1d(x4, R=R, mask=_causal_mask(N, include_self=False))
    _assert_shape(logits_k, (B, N, 6), "suite4.KLH1D.logits")
    _assert_finite(logits_k, "suite4.KLH1D.logits")
    _assert_shape(P_k, (B, N, 2, 4, 4), "suite4.KLH1D.P")
    _assert_effect_interval(P_k, "suite4.KLH1D.P")

    G_nodes = 6
    x_graph = torch.randint(0, 2, (B, G_nodes), device=CPU)
    adj = torch.zeros((B, G_nodes, G_nodes), dtype=torch.bool, device=CPU)
    for i in range(G_nodes):
        adj[:, (i + 1) % G_nodes, i] = True
    adj[:, 2, 0] = True
    graph_klh = mod.KLHGraphCyclic(out_classes=10, H=2, m=4, L=2, mcweeny_damp=1.0).to(CPU).eval()
    logits_g, P_g = graph_klh(x_graph, R=R, adj_mask=adj)
    _assert_shape(logits_g, (B, G_nodes, 10), "suite4.KLHGraphCyclic.logits")
    _assert_finite(logits_g, "suite4.KLHGraphCyclic.logits")
    _assert_shape(P_g, (B, G_nodes, 2, 4, 4), "suite4.KLHGraphCyclic.P")
    _assert_effect_interval(P_g, "suite4.KLHGraphCyclic.P")

    P_len, H_hops = 5, 3
    T = P_len + H_hops
    xt_mh = _make_mh4_tokens(B, P_len, H_hops, ns_ent=8, ns_rel=4)

    mh_tf = mod.MHBaselineTF(d_model=32, n_heads=4, ffn_dim=64, n_layers=2, ns_ent=8).to(CPU).eval()
    logits_mtf, h_mtf = mh_tf(xt_mh, R=R, mask=_ic_mask(P_len, H_hops, include_self=True), P_len=P_len)
    _assert_shape(logits_mtf, (B, H_hops, 8), "suite4.MHBaselineTF.logits")
    _assert_shape(h_mtf, (B, T, 32), "suite4.MHBaselineTF.h")
    _assert_finite(logits_mtf, "suite4.MHBaselineTF.logits")
    _assert_finite(h_mtf, "suite4.MHBaselineTF.h")

    mh_klh = mod.MHKLH(H=2, m=4, L=2, ns_ent=8).to(CPU).eval()
    logits_mk, P_mk = mh_klh(xt_mh, R=R, mask=_ic_mask(P_len, H_hops, include_self=False), P_len=P_len)
    _assert_shape(logits_mk, (B, H_hops, 8), "suite4.MHKLH.logits")
    _assert_finite(logits_mk, "suite4.MHKLH.logits")
    _assert_shape(P_mk, (B, T, 2, 4, 4), "suite4.MHKLH.P")
    _assert_effect_interval(P_mk, "suite4.MHKLH.P")


@torch.no_grad()
def test_suite5_models() -> None:
    torch.manual_seed(0)
    mod = _import_experiment_module("suite5_hybrid_and_s5.py")
    B, P_len, H_act, R = 2, 5, 3, 3
    T = P_len + H_act
    xt = _make_ic5_tokens(B, P_len, H_act, ns_q=8, ns_a=4, ns_y=2)

    boss_tf = mod.BossBaselineTF(d_model=32, n_heads=4, ffn_dim=64, n_layers=2, ns_q=8, ns_y=2).to(CPU).eval()
    lq_tf, ly_tf, h_tf = boss_tf(xt, R=R, mask=_ic_mask(P_len, H_act, include_self=True), P_len=P_len)
    _assert_shape(lq_tf, (B, H_act, 8), "suite5.BossBaselineTF.lq")
    _assert_shape(ly_tf, (B, H_act, 2), "suite5.BossBaselineTF.ly")
    _assert_shape(h_tf, (B, T, 32), "suite5.BossBaselineTF.h")
    _assert_finite(lq_tf, "suite5.BossBaselineTF.lq")
    _assert_finite(ly_tf, "suite5.BossBaselineTF.ly")
    _assert_finite(h_tf, "suite5.BossBaselineTF.h")

    hyb = mod.HybridKLHMealy(H=2, m=4, L=2, d_attn=32, n_attn_heads=4, ns_q=8, ns_y=2).to(CPU).eval()
    lq_h, ly_h, P_h = hyb(xt, R=R, P_len=P_len)
    _assert_shape(lq_h, (B, H_act, 8), "suite5.HybridKLHMealy.lq")
    _assert_shape(ly_h, (B, H_act, 2), "suite5.HybridKLHMealy.ly")
    _assert_shape(P_h, (B, H_act, 2, 4, 4), "suite5.HybridKLHMealy.P_act")
    _assert_finite(lq_h, "suite5.HybridKLHMealy.lq")
    _assert_finite(ly_h, "suite5.HybridKLHMealy.ly")
    _assert_effect_interval(P_h, "suite5.HybridKLHMealy.P_act")

    N = 5
    x5 = torch.randint(0, 5, (B, N), device=CPU)
    tf1d = mod.LoopedTF1D(vocab_size=5, out_classes=12, d_model=32, n_heads=4, ffn_dim=64).to(CPU).eval()
    logits_1d, h_1d = tf1d(x5, R=R, mask=_causal_mask(N, include_self=True))
    _assert_shape(logits_1d, (B, N, 12), "suite5.LoopedTF1D.logits")
    _assert_shape(h_1d, (B, N, 32), "suite5.LoopedTF1D.h")
    _assert_finite(logits_1d, "suite5.LoopedTF1D.logits")
    _assert_finite(h_1d, "suite5.LoopedTF1D.h")

    klh1d = mod.KLH1D(vocab_size=5, out_classes=12, H=2, m=4, L=2).to(CPU).eval()
    logits_k1d, P_k1d = klh1d(x5, R=R, mask=_causal_mask(N, include_self=False))
    _assert_shape(logits_k1d, (B, N, 12), "suite5.KLH1D.logits")
    _assert_finite(logits_k1d, "suite5.KLH1D.logits")
    _assert_shape(P_k1d, (B, N, 2, 4, 4), "suite5.KLH1D.P")
    _assert_effect_interval(P_k1d, "suite5.KLH1D.P")


def _check_dualstream_suite(filename: str, ns_q: int, ns_a: int, ns_y: int) -> None:
    torch.manual_seed(0)
    mod = _import_experiment_module(filename)
    B, P_len, H_act, R = 2, 5, 3, 3
    xt = _make_ic5_tokens(B, P_len, H_act, ns_q=ns_q, ns_a=ns_a, ns_y=ns_y)

    tf = mod.DualStreamBaselineTF(d_model=32, n_heads=4, ns_q=ns_q, ns_a=ns_a, ns_y=ns_y).to(CPU).eval()
    lq_tf, ly_tf, h_tf = tf(xt, R=R, P_len=P_len)
    _assert_shape(lq_tf, (B, H_act, ns_q), f"{filename}.DualStreamBaselineTF.lq")
    _assert_shape(ly_tf, (B, H_act, ns_y), f"{filename}.DualStreamBaselineTF.ly")
    _assert_shape(h_tf, (B, H_act, 32), f"{filename}.DualStreamBaselineTF.h_act")
    _assert_finite(lq_tf, f"{filename}.DualStreamBaselineTF.lq")
    _assert_finite(ly_tf, f"{filename}.DualStreamBaselineTF.ly")
    _assert_finite(h_tf, f"{filename}.DualStreamBaselineTF.h_act")

    hyb = mod.HybridKLHMealy(
        H=2, m=4, L=2, d_attn=32, n_attn_heads=4, ns_q=ns_q, ns_a=ns_a, ns_y=ns_y
    ).to(CPU).eval()
    lq_h, ly_h, P_h = hyb(xt, R=R, P_len=P_len)
    _assert_shape(lq_h, (B, H_act, ns_q), f"{filename}.HybridKLHMealy.lq")
    _assert_shape(ly_h, (B, H_act, ns_y), f"{filename}.HybridKLHMealy.ly")
    _assert_shape(P_h, (B, H_act, 2, 4, 4), f"{filename}.HybridKLHMealy.P_act")
    _assert_finite(lq_h, f"{filename}.HybridKLHMealy.lq")
    _assert_finite(ly_h, f"{filename}.HybridKLHMealy.ly")
    _assert_effect_interval(P_h, f"{filename}.HybridKLHMealy.P_act")


@torch.no_grad()
def test_suite6a_models() -> None:
    _check_dualstream_suite("suite6a_dualstream_8row.py", ns_q=8, ns_a=4, ns_y=2)


@torch.no_grad()
def test_suite6b_models() -> None:
    _check_dualstream_suite("suite6b_dualstream_32row.py", ns_q=16, ns_a=8, ns_y=2)


def test_results_json_files() -> None:
    found = sorted(p.name for p in RESULTS_DIR.glob("*.json"))
    expected = sorted(EXPECTED_RESULT_KEYS.keys())
    assert found == expected, f"Unexpected JSON files in {RESULTS_DIR}: {found}"

    for filename, required_keys in EXPECTED_RESULT_KEYS.items():
        path = RESULTS_DIR / filename
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict), f"{filename}: top-level JSON must be an object"
        missing = [k for k in required_keys if k not in data]
        assert not missing, f"{filename}: missing expected keys {missing}"
        for key in required_keys:
            val = data[key]
            if isinstance(val, dict):
                assert len(val) > 0, f"{filename}[{key}]: empty dict"


def main() -> int:
    t0 = time.perf_counter()
    tests = [
        test_compile_and_import_all_scripts,
        test_suite1_models,
        test_suite2_models,
        test_suite3_models,
        test_suite4_models,
        test_suite5_models,
        test_suite6a_models,
        test_suite6b_models,
        test_results_json_files,
    ]
    for test_fn in tests:
        t_step = time.perf_counter()
        test_fn()
        dt = time.perf_counter() - t_step
        print(f"PASS {test_fn.__name__} ({dt:.2f}s)")
    total = time.perf_counter() - t0
    print(f"All {len(tests)} smoke tests passed in {total:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
