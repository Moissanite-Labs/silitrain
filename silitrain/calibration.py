"""Disjoint split enforcement, LoopCD-Hidden, Double-GS QR nullspace, Riccati-Cayley, and adaptive halting calibration."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Iterable, Sequence

from ._validation import (
    EXIT_COS_MIN,
    GOLDEN_RATIO_CONJ,
    STEP_RATIO_DIV_CAP,
    canonical_json_bytes,
    require,
    require_finite,
    require_positive,
    sha256_bytes,
)

DEFAULT_OUTLIER_RMS_THRESH = 8.0


class DisjointSplitRegistry:
    """Fail-closed registry ensuring zero overlap across cal, val, test, and ood splits."""

    VALID_SPLITS = ("cal", "val", "test", "ood")

    def __init__(self) -> None:
        self._split_keys: dict[str, set[str]] = {s: set() for s in self.VALID_SPLITS}
        self._key_owner: dict[str, str] = {}

    @staticmethod
    def canonical_item_key(item: Any) -> str:
        """Compute deterministic canonical fingerprint for an item or identifier."""
        if isinstance(item, dict):
            if "nums" in item and isinstance(item["nums"], (list, tuple)):
                return f"countdown:{sorted(int(x) for x in item['nums'])}"
            if "id" in item:
                return f"id:{item['id']}"
            if "question" in item:
                return f"q:{sha256_bytes(str(item['question']).strip().encode('utf-8'))}"
            if "prompt" in item:
                return f"p:{sha256_bytes(str(item['prompt']).strip().encode('utf-8'))}"
            return f"obj:{sha256_bytes(canonical_json_bytes(item))}"
        return f"str:{sha256_bytes(str(item).strip().encode('utf-8'))}"

    def register_split(self, split_name: str, items: Iterable[Any]) -> int:
        """Register items into a named split, failing closed on any cross-split collision."""
        require(split_name in self.VALID_SPLITS, "BAD_SPLIT", f"Unknown split: {split_name}")
        count = 0
        for item in items:
            key = self.canonical_item_key(item)
            owner = self._key_owner.get(key)
            if owner is not None and owner != split_name:
                raise ValueError(f"SPLIT_LEAKAGE: item {key} overlaps splits '{owner}' and '{split_name}'")
            self._key_owner[key] = split_name
            self._split_keys[split_name].add(key)
            count += 1
        return count

    def assert_all_disjoint(self) -> dict[str, int]:
        """Verify pairwise intersections across all registered splits are strictly empty."""
        names = list(self.VALID_SPLITS)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = self._split_keys[names[i]] & self._split_keys[names[j]]
                require(not overlap, "SPLIT_LEAKAGE", f"Overlap between {names[i]} and {names[j]}: {len(overlap)}")
        return {name: len(self._split_keys[name]) for name in names}


def assert_disjoint_splits(splits: dict[str, Sequence[Any]]) -> dict[str, int]:
    """Validate a dictionary of named splits has zero item/signature leakage."""
    reg = DisjointSplitRegistry()
    for split_name, items in splits.items():
        reg.register_split(split_name, items)
    return reg.assert_all_disjoint()


def cal_selection_score(
    cd_cal: float,
    gsm_cal: float,
    base_gsm_cal: float,
    wt2_val_kl: float = 0.0,
    wt2_val_drift: float = 0.0,
) -> float:
    """Compute disjoint calibration-only selection score without touching test sets."""
    return (
        require_finite(cd_cal, "cd_cal")
        + 8.0 * max(0.0, require_finite(gsm_cal, "gsm_cal") - require_finite(base_gsm_cal, "base_gsm_cal"))
        + 8.0 * max(0.0, require_finite(wt2_val_drift, "wt2_val_drift") - 0.0025)
        + 4.0 * max(0.0, require_finite(wt2_val_kl, "wt2_val_kl") - 0.015)
    )


@dataclasses.dataclass
class OODClampDecision:
    """Result of disjoint calibration OOD and perplexity trust clamp."""

    step: int
    cd_ok: bool
    gsm_ok: bool
    wt2_ok: bool
    admissible: bool
    action: str
    should_rollback: bool
    eta_mult_after: float
    cal_score: float


def evaluate_ood_clamp(
    *,
    step: int,
    cd_cal: float,
    gsm_cal: float,
    wt2_val_kl: float,
    wt2_val_drift: float,
    best_cd_cal: float,
    base_gsm_cal: float,
    best_cal_score: float,
    cd_tol: float = 0.005,
    gsm_tol: float = 0.003,
    wt2_kl_cap: float = 0.10,
    wt2_drift_cap: float = 0.10,
    record_only_steps: Sequence[int] = (0, 2),
) -> OODClampDecision:
    """Evaluate disjoint calibration trust clamp with early record-only settling steps."""
    cd_ok = require_finite(cd_cal, "cd_cal") <= (require_finite(best_cd_cal, "best_cd_cal") + float(cd_tol))
    gsm_ok = require_finite(gsm_cal, "gsm_cal") <= (require_finite(base_gsm_cal, "base_gsm_cal") + float(gsm_tol))
    wt2_ok = (require_finite(wt2_val_kl, "wt2_val_kl") <= float(wt2_kl_cap)) and (
        require_finite(wt2_val_drift, "wt2_val_drift") <= float(wt2_drift_cap)
    )
    admissible = bool(cd_ok and gsm_ok and wt2_ok)
    score = cal_selection_score(cd_cal, gsm_cal, base_gsm_cal, wt2_val_kl, wt2_val_drift)
    if int(step) in set(record_only_steps):
        action = "RECORD_ONLY"
        should_rollback = False
    elif admissible:
        action = "SAVE_BEST" if score < float(best_cal_score) else "KEEP_BEST"
        should_rollback = False
    else:
        action = "ROLLBACK_OOD_OR_WT2"
        should_rollback = True
    return OODClampDecision(
        step=int(step),
        cd_ok=cd_ok,
        gsm_ok=gsm_ok,
        wt2_ok=wt2_ok,
        admissible=admissible,
        action=action,
        should_rollback=should_rollback,
        eta_mult_after=0.5 if should_rollback else 1.0,
        cal_score=score,
    )


def loopcd_hidden_extrapolate(
    h_base: Sequence[float],
    h_recurrent: Sequence[float],
    omega: float,
    *,
    outlier_rms_thresh: float = DEFAULT_OUTLIER_RMS_THRESH,
) -> dict[str, Any]:
    """Apply LoopCD-Hidden h' = h_R + omega * (h_R - h_b) at 1.000x FLOPs with FP32 outlier-channel guard."""
    dim = len(h_recurrent)
    require(dim >= 1 and len(h_base) == dim, "LOOPCD_DIM", "h_base and h_recurrent must have matching non-zero dims")
    w = require_finite(omega, "omega")
    thresh = require_finite(outlier_rms_thresh, "outlier_rms_thresh")
    hb = [require_finite(v, "h_base") for v in h_base]
    hr = [require_finite(v, "h_recurrent") for v in h_recurrent]

    if w == 0.0:
        return {"h_out": list(hr), "rms": math.sqrt(sum(v * v for v in hr) / float(dim)), "guarded_indices": []}

    rms = math.sqrt(sum(v * v for v in hr) / float(dim) + 1e-6)
    limit = thresh * rms if thresh > 0.0 else float("inf")
    h_out: list[float] = []
    guarded_indices: list[int] = []
    for idx in range(dim):
        if abs(hr[idx]) > limit:
            h_out.append(hr[idx])
            guarded_indices.append(idx)
        else:
            h_out.append(hr[idx] + w * (hr[idx] - hb[idx]))
    return {"h_out": h_out, "rms": rms, "guarded_indices": guarded_indices}


def double_gs_qr_basis(cols: Sequence[Sequence[float]], tol: float = 1e-10) -> list[list[float]]:
    """Build orthonormal column basis (as list of column vectors) via Double Gram-Schmidt QR."""
    require(len(cols) >= 1, "QR_EMPTY", "Need at least 1 basis vector")
    dim = len(cols[0])
    require(dim >= 1, "QR_DIM", "Vector dimension must be >= 1")
    q_cols: list[list[float]] = []
    for raw in cols:
        require(len(raw) == dim, "QR_ROW_LEN", "Inconsistent vector dimension in QR basis")
        v = [require_finite(x, "qr_entry") for x in raw]
        for _ in range(2):
            for q in q_cols:
                dot = sum(q[i] * v[i] for i in range(dim))
                for i in range(dim):
                    v[i] -= dot * q[i]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > tol:
            q_cols.append([x / norm for x in v])
    return q_cols


def double_gs_project_vec(vec: Sequence[float], q_basis: Sequence[Sequence[float]]) -> list[float]:
    """Project a vector onto ker(Q^T) via two passes of Gram-Schmidt orthogonalization."""
    dim = len(vec)
    out = [require_finite(v, "vec") for v in vec]
    if not q_basis:
        return out
    for _ in range(2):
        for q in q_basis:
            require(len(q) == dim, "PROJ_DIM", "Q basis vector length mismatch")
            dot = sum(q[i] * out[i] for i in range(dim))
            for i in range(dim):
                out[i] -= dot * q[i]
    return out


def project_keep_subspace_dgs(
    delta_w: Sequence[Sequence[float]],
    x_keep: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Project weight update rows orthogonally onto ker(x_keep) with Double-GS QR (<= 1e-7 leak)."""
    require(len(delta_w) >= 1 and len(x_keep) >= 1, "SUBSPACE_EMPTY", "delta_w and x_keep must be non-empty")
    dim = len(delta_w[0])
    require(len(x_keep[0]) == dim, "SUBSPACE_DIM", "Column dimension mismatch between delta_w and x_keep")
    q_basis = double_gs_qr_basis(x_keep)
    require(len(q_basis) < dim, "RANK_EXHAUSTED", f"Keep basis rank {len(q_basis)} >= dim {dim}")
    projected = [double_gs_project_vec(row, q_basis) for row in delta_w]

    dw_f2 = sum(v * v for row in projected for v in row)
    leak_f2 = 0.0
    for xk in x_keep:
        for row in projected:
            dot = sum(float(xk[j]) * row[j] for j in range(dim))
            leak_f2 += dot * dot
    leak_rel = math.sqrt(leak_f2 / max(dw_f2, 1e-30))
    return {
        "projected_dw": projected,
        "rank_keep": len(q_basis),
        "keep_leak_rel": leak_rel,
    }


def _solve_cholesky(a_mat: list[list[float]], b_rhs: list[float]) -> list[float]:
    n = len(a_mat)
    require(n >= 1 and len(b_rhs) == n, "CHOL_DIM", "Invalid SPD linear system dimensions")
    l_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a_mat[i][j] - sum(l_mat[i][k] * l_mat[j][k] for k in range(j))
            if i == j:
                require(s > 1e-15, "CHOL_NOT_SPD", f"Non-SPD pivot {s} at row {i}")
                l_mat[i][j] = math.sqrt(s)
            else:
                l_mat[i][j] = s / l_mat[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b_rhs[i] - sum(l_mat[i][k] * y[k] for k in range(i))) / l_mat[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(l_mat[k][i] * x[k] for k in range(i + 1, n))) / l_mat[i][i]
    return x


def solve_fpsolve_exact_nullspace(
    x_keep: Sequence[Sequence[float]],
    x_edit: Sequence[Sequence[float]],
    dy_target: Sequence[Sequence[float]],
    *,
    lam_2: float = 0.02,
    lam_keep_soft: float = 4.0,
) -> dict[str, Any]:
    """Solve exact Double-GS QR nullspace ridge update vs soft-penalty baseline."""
    require(len(x_keep) >= 1 and len(x_edit) >= 1 and len(dy_target) == len(x_edit), "FPSOLVE_IN", "Invalid input shapes")
    d_in = len(x_keep[0])
    d_out = len(dy_target[0])
    q_basis = double_gs_qr_basis(x_keep)
    rank_keep = len(q_basis)
    require(rank_keep < d_in, "RANK_EXHAUSTED", f"rank_keep={rank_keep} >= d_in={d_in}")

    x_edit_perp = [double_gs_project_vec(r, q_basis) for r in x_edit]
    n_e = float(len(x_edit))
    g_perp = [[(lam_2 if i == j else 0.0) for j in range(d_in)] for i in range(d_in)]
    for r in x_edit_perp:
        for i in range(d_in):
            ri = r[i]
            if ri != 0.0:
                for j in range(d_in):
                    g_perp[i][j] += (ri * r[j]) / n_e

    dw_exact: list[list[float]] = []
    for o in range(d_out):
        rhs = [sum(x_edit_perp[n][i] * float(dy_target[n][o]) for n in range(len(x_edit))) / n_e for i in range(d_in)]
        dw_exact.append(double_gs_project_vec(_solve_cholesky(g_perp, rhs), q_basis))

    n_k = float(len(x_keep))
    g_soft = [[(lam_2 if i == j else 0.0) for j in range(d_in)] for i in range(d_in)]
    for r in x_edit:
        for i in range(d_in):
            for j in range(d_in):
                g_soft[i][j] += (float(r[i]) * float(r[j])) / n_e
    for r in x_keep:
        for i in range(d_in):
            for j in range(d_in):
                g_soft[i][j] += lam_keep_soft * (float(r[i]) * float(r[j])) / n_k

    dw_soft: list[list[float]] = []
    for o in range(d_out):
        rhs_s = [sum(float(x_edit[n][i]) * float(dy_target[n][o]) for n in range(len(x_edit))) / n_e for i in range(d_in)]
        dw_soft.append(_solve_cholesky(g_soft, rhs_s))

    def _leak(dw: Sequence[Sequence[float]]) -> float:
        dw_f2 = sum(v * v for row in dw for v in row)
        leak_f2 = 0.0
        for xk in x_keep:
            for row in dw:
                dot = sum(float(xk[j]) * row[j] for j in range(d_in))
                leak_f2 += dot * dot
        return math.sqrt(leak_f2 / max(dw_f2, 1e-30))

    return {
        "rank_keep": rank_keep,
        "dw_exact": dw_exact,
        "exact_keep_leak_rel": _leak(dw_exact),
        "soft_keep_leak_rel": _leak(dw_soft),
    }


def evaluate_orbit_contraction(
    pass_states: Sequence[Sequence[float]],
    *,
    rho_max: float = GOLDEN_RATIO_CONJ,
    step_ratio_max: float = STEP_RATIO_DIV_CAP,
    exit_cos_min: float = EXIT_COS_MIN,
) -> dict[str, Any]:
    """Compute empirical Riccati contraction ratio rho_hat, step_ratio, and exit cosine across loop passes."""
    require(len(pass_states) >= 3, "ORBIT_PASSES", f"Need >= 3 pass states, got {len(pass_states)}")
    dim = len(pass_states[0])
    require(dim >= 1 and all(len(s) == dim for s in pass_states), "ORBIT_DIM", "Inconsistent pass state dimensions")

    step_ratios: list[float] = []
    exit_cosines: list[float] = []
    rho_hats: list[float] = []

    for p in range(1, len(pass_states)):
        prev = [require_finite(v, "pass_prev") for v in pass_states[p - 1]]
        cur = [require_finite(v, "pass_cur") for v in pass_states[p]]
        n_prev = math.sqrt(sum(v * v for v in prev))
        n_cur = math.sqrt(sum(v * v for v in cur))
        diff = [cur[i] - prev[i] for i in range(dim)]
        n_diff = math.sqrt(sum(v * v for v in diff))
        step_ratios.append(n_diff / (n_prev + 1e-6))
        dot = sum(prev[i] * cur[i] for i in range(dim))
        exit_cosines.append(max(-1.0, min(1.0, dot / max(n_prev * n_cur, 1e-12))))
        if p >= 2:
            p0 = pass_states[p - 2]
            prev_diff = math.sqrt(sum((prev[i] - float(p0[i])) ** 2 for i in range(dim)))
            require(prev_diff > 1e-12, "ORBIT_DEGEN_DIFF", "Degenerate pass difference encountered")
            rho_hats.append(n_diff / prev_diff)

    max_rho = max(rho_hats)
    max_sr = max(step_ratios)
    min_cos = min(exit_cosines)
    contractive = bool(max_rho < float(rho_max) and max_sr < float(step_ratio_max) and min_cos >= float(exit_cos_min))
    return {
        "k_passes": len(pass_states),
        "step_ratios": [round(v, 6) for v in step_ratios],
        "exit_cosines": [round(v, 6) for v in exit_cosines],
        "rho_hats": [round(v, 6) for v in rho_hats],
        "max_rho_hat": round(max_rho, 6),
        "max_step_ratio": round(max_sr, 6),
        "min_exit_cos": round(min_cos, 6),
        "contractive": contractive,
    }


def calibrate_riccati_cayley_step(
    h_prev: Sequence[float],
    f_raw: Sequence[float],
    prev_delta: Sequence[float],
    *,
    q_keep: Sequence[Sequence[float]] | None = None,
    eta_p: float = 0.35,
    rho_guard: float = 0.56,
    contract_keep_scale: float = 0.55,
    rho_total_guard: float = 0.56,
) -> dict[str, Any]:
    """Apply Double-GS keep-subspace projection and contractive Riccati-Cayley orbit damping."""
    dim = len(h_prev)
    require(dim >= 1 and len(f_raw) == dim and len(prev_delta) == dim, "RICCATI_DIM", "Mismatched vector dimensions")
    require(0.0 < rho_guard < GOLDEN_RATIO_CONJ, "RICCATI_RHO", f"rho_guard={rho_guard} must be in (0, {GOLDEN_RATIO_CONJ})")
    require(0.0 < rho_total_guard < GOLDEN_RATIO_CONJ, "RICCATI_RHO_TOT", "rho_total_guard out of contractive range")

    hp = [require_finite(v, "h_prev") for v in h_prev]
    fr = [require_finite(v, "f_raw") for v in f_raw]
    pd = [require_finite(v, "prev_delta") for v in prev_delta]
    delta = [fr[i] - hp[i] for i in range(dim)]
    proj = double_gs_project_vec(delta, q_keep or ())
    d_keep = [delta[i] - proj[i] for i in range(dim)]

    n_proj = math.sqrt(sum(v * v for v in proj))
    n_pd = math.sqrt(sum(v * v for v in pd))
    scale = float(eta_p)
    if n_pd > 1e-12 and n_proj > 1e-12:
        max_step = float(rho_guard) * n_pd
        if scale * n_proj > max_step:
            scale = max_step / n_proj
    cand_perp = double_gs_project_vec([scale * v for v in proj], q_keep or ())

    step_vec = [float(contract_keep_scale) * d_keep[i] + cand_perp[i] for i in range(dim)]
    n_step = math.sqrt(sum(v * v for v in step_vec))
    total_sc = 1.0
    if n_pd > 1e-12 and n_step > float(rho_total_guard) * n_pd:
        total_sc = (float(rho_total_guard) * n_pd) / n_step

    final_step = [total_sc * v for v in step_vec]
    h_next = [hp[i] + final_step[i] for i in range(dim)]
    final_norm = math.sqrt(sum(v * v for v in final_step))
    rho_after = final_norm / max(n_pd, 1e-12)

    leak_rel = 0.0
    if q_keep:
        perp_norm = math.sqrt(sum(v * v for v in cand_perp))
        if perp_norm > 1e-12:
            leak_sq = sum(sum(float(q[i]) * cand_perp[i] for i in range(dim)) ** 2 for q in q_keep)
            leak_rel = math.sqrt(leak_sq) / perp_norm

    return {
        "h_next": h_next,
        "rho_after": rho_after,
        "keep_leak_rel": leak_rel,
        "contractive": rho_after < GOLDEN_RATIO_CONJ,
    }


def evaluate_norm_gated_halt(
    *,
    pass_idx: int,
    max_k: int,
    step_ratio: float,
    exit_cos: float,
    rho_hat: float,
    tau_res: float,
    tau_cos: float,
    rho_star: float = GOLDEN_RATIO_CONJ,
) -> dict[str, Any]:
    """Evaluate norm-gated adaptive halting criterion for a recurrent pass."""
    require(1 <= pass_idx <= max_k, "HALT_PASS", f"pass_idx={pass_idx} out of [1, {max_k}]")
    sr = require_finite(step_ratio, "step_ratio")
    cos_v = require_finite(exit_cos, "exit_cos")
    rho_v = require_finite(rho_hat, "rho_hat")
    require(sr < STEP_RATIO_DIV_CAP and cos_v >= EXIT_COS_MIN, "HALT_DIVERGE", "Step-ratio/cosine divergence guard tripped")
    require(rho_v < GOLDEN_RATIO_CONJ, "HALT_RHO", f"Non-contractive rho_hat={rho_v} >= {GOLDEN_RATIO_CONJ}")
    if pass_idx == max_k:
        should_halt = True
        reason = "MAX_K"
    elif pass_idx >= 2 and sr <= float(tau_res) and cos_v >= float(tau_cos) and rho_v < float(rho_star):
        should_halt = True
        reason = "NORM_GATE"
    else:
        should_halt = False
        reason = "CONTINUE"
    return {"pass_idx": pass_idx, "should_halt": should_halt, "reason": reason}


def calibrate_adaptive_halting(
    cal_orbit_samples: Sequence[Sequence[dict[str, float]]],
    *,
    tau_res_grid: Sequence[float],
    tau_cos_grid: Sequence[float],
    base_cal_loss: float,
    max_cal_drift: float = 0.05,
    max_k: int = 5,
) -> dict[str, Any]:
    """Grid-calibrate (tau_res, tau_cos) thresholds strictly on disjoint calibration orbits."""
    require(len(cal_orbit_samples) >= 1, "CAL_EMPTY", "Need >= 1 calibration orbit sample")
    require(len(tau_res_grid) >= 1 and len(tau_cos_grid) >= 1, "GRID_EMPTY", "Threshold grids must be non-empty")
    base_loss = require_finite(base_cal_loss, "base_cal_loss")

    pareto: list[dict[str, Any]] = []
    for t_res in tau_res_grid:
        for t_cos in tau_cos_grid:
            k_list: list[int] = []
            losses: list[float] = []
            for sample in cal_orbit_samples:
                chosen = sample[-1]
                chosen_k = min(len(sample), max_k)
                for step_info in sample:
                    p_idx = int(step_info["pass_idx"])
                    res = evaluate_norm_gated_halt(
                        pass_idx=p_idx,
                        max_k=min(len(sample), max_k),
                        step_ratio=float(step_info["step_ratio"]),
                        exit_cos=float(step_info["exit_cos"]),
                        rho_hat=float(step_info["rho_hat"]),
                        tau_res=float(t_res),
                        tau_cos=float(t_cos),
                    )
                    if res["should_halt"]:
                        chosen = step_info
                        chosen_k = p_idx
                        break
                k_list.append(chosen_k)
                losses.append(float(chosen["cal_loss"]))
            mean_k = sum(k_list) / float(len(k_list))
            mean_loss = sum(losses) / float(len(losses))
            drift = mean_loss - base_loss
            pareto.append({
                "tau_res": float(t_res),
                "tau_cos": float(t_cos),
                "mean_k": round(mean_k, 4),
                "cal_loss": round(mean_loss, 6),
                "cal_drift": round(drift, 6),
                "admissible": drift <= float(max_cal_drift),
            })

    admissible_pts = [pt for pt in pareto if pt["admissible"]]
    best = min(admissible_pts, key=lambda pt: (pt["mean_k"], pt["cal_loss"])) if admissible_pts else min(pareto, key=lambda pt: pt["cal_loss"])
    return {
        "best": best,
        "n_candidates": len(pareto),
        "n_admissible": len(admissible_pts),
        "pareto": pareto,
    }
