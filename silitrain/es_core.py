"""Zero-backprop ES optimizer core, perturbation manifolds, prefix hoisting, FT-PIWL, and rollback."""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Callable, Sequence

from ._validation import (
    A16_INFO_POSITIONS,
    canonical_json_bytes,
    require,
    require_finite,
    require_positive,
    sha256_bytes,
    validate_seed,
)

QMC_BLOCK_DIM = 64


@dataclasses.dataclass(frozen=True)
class PrefixHoistSpec:
    """Model-family prefix-hoisting specification for frozen early-layer activation reuse."""

    family: str
    total_layers: int
    prefix_layers: int
    reference_speedup_x: float
    notes: str

    def __post_init__(self) -> None:
        require(self.total_layers >= 2, "HOIST_TOTAL_LAYERS", f"total_layers must be >= 2, got {self.total_layers}")
        require(
            0 < self.prefix_layers < self.total_layers,
            "HOIST_PREFIX_RANGE",
            f"prefix_layers={self.prefix_layers} must satisfy 0 < prefix_layers < {self.total_layers}",
        )
        require_positive(self.reference_speedup_x, "reference_speedup_x")

    @property
    def skipped_fraction(self) -> float:
        return float(self.prefix_layers) / float(self.total_layers)

    @property
    def theoretical_max_speedup(self) -> float:
        return float(self.total_layers) / float(self.total_layers - self.prefix_layers)


PRESET_HOIST_SPECS: dict[str, PrefixHoistSpec] = {
    "qwen2.5-1.5b": PrefixHoistSpec(
        family="qwen2.5-1.5b",
        total_layers=28,
        prefix_layers=10,
        reference_speedup_x=1.564,
        notes="Frozen embed + L0..L9 (35.71% layers skipped) across antithetic ES suffix rollouts.",
    ),
    "inkling-2-mini": PrefixHoistSpec(
        family="inkling-2-mini",
        total_layers=24,
        prefix_layers=6,
        reference_speedup_x=1.345,
        notes="Frozen embed + L0..L5 pre-loop state (H_pre, B_pre) feeding [6..17] recurrent core.",
    ),
    "gemma-4-e2b": PrefixHoistSpec(
        family="gemma-4-e2b",
        total_layers=35,
        prefix_layers=10,
        reference_speedup_x=1.266,
        notes="Frozen embed + CPU-PLE + L0..L9 (28.57% layers skipped) 1x exact prefix hoist.",
    ),
}


def ndtri_acklam(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF for p in (0, 1)."""
    p_val = require_finite(p, "p")
    require(0.0 < p_val < 1.0, "NDTRI_RANGE", f"p must lie in (0, 1), got {p_val}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p_val < p_low:
        q = math.sqrt(-2.0 * math.log(p_val))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p_val > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p_val))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p_val - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def plastic_ratio(dim: int = QMC_BLOCK_DIM) -> float:
    """Solve x^(dim + 1) - x - 1 = 0 by safeguarded Newton iterations (x > 1)."""
    require(isinstance(dim, int) and not isinstance(dim, bool) and dim >= 1, "PLASTIC_DIM", f"dim must be >= 1, got {dim}")
    x = 1.0 + 1.0 / float(dim)
    for _ in range(80):
        xp = x ** dim
        f = xp * x - x - 1.0
        df = float(dim + 1) * xp - 1.0
        step = f / df
        x_next = x - step
        if x_next <= 1.0:
            x_next = 0.5 * (1.0 + x)
        x = x_next
        if abs(step) < 1e-15:
            break
    return x


def plastic_phid_alphas(dim: int = QMC_BLOCK_DIM) -> list[float]:
    """Return Kronecker low-discrepancy multipliers frac(phi_d^(-(j+1))) for j in 0..dim-1."""
    phi = plastic_ratio(dim)
    alphas: list[float] = []
    cur = 1.0 / phi
    for _ in range(dim):
        alphas.append(cur - math.floor(cur))
        cur /= phi
    return alphas


def gram_schmidt_orthonormal_cols(mat: Sequence[Sequence[float]], tol: float = 1e-12) -> list[list[float]]:
    """Return double-pass modified Gram-Schmidt column-orthonormal basis (rows x r_eff)."""
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    q_cols: list[list[float]] = []
    for c in range(cols):
        v = [float(mat[r][c]) for r in range(rows)]
        for _ in range(2):
            for prev in q_cols:
                dot = sum(v[r] * prev[r] for r in range(rows))
                for r in range(rows):
                    v[r] -= dot * prev[r]
        norm = math.sqrt(sum(x * x for x in v))
        if norm > tol:
            q_cols.append([x / norm for x in v])
    out = [[0.0] * len(q_cols) for _ in range(rows)]
    for j, col in enumerate(q_cols):
        for r in range(rows):
            out[r][j] = col[r]
    return out


def rademacher_antithetic_pairs(dim: int, n_pairs: int, seed: int) -> list[list[float]]:
    """Generate 2 * n_pairs deterministic antithetic Rademacher (+1/-1) perturbation vectors."""
    require(dim >= 1 and n_pairs >= 1, "RAD_ARGS", "dim and n_pairs must be >= 1")
    rng = random.Random(validate_seed(seed))
    out: list[list[float]] = []
    for _ in range(n_pairs):
        vec = [1.0 if rng.random() >= 0.5 else -1.0 for _ in range(dim)]
        out.append(vec)
        out.append([-v for v in vec])
    return out


def gaussian_antithetic_pairs(dim: int, n_pairs: int, seed: int) -> list[list[float]]:
    """Generate 2 * n_pairs deterministic antithetic N(0, 1) perturbation vectors."""
    require(dim >= 1 and n_pairs >= 1, "GAUSS_ARGS", "dim and n_pairs must be >= 1")
    rng = random.Random(validate_seed(seed))
    out: list[list[float]] = []
    for _ in range(n_pairs):
        vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        out.append(vec)
        out.append([-v for v in vec])
    return out


def plastic_phid_qmc_pairs(
    numel: int,
    n_pairs: int,
    seed: int,
    *,
    block_dim: int = QMC_BLOCK_DIM,
    orthogonalize: bool = True,
    antithetic: bool = True,
) -> list[list[float]]:
    """Generate Block-d Plastic-Ratio Kronecker QMC perturbation directions with L2=sqrt(block_dim) per block."""
    require(numel >= 1 and n_pairs >= 1 and block_dim >= 2, "QMC_ARGS", "invalid numel/n_pairs/block_dim")
    rng = random.Random(validate_seed(seed) & 0x7FFFFFFF)
    alphas = plastic_phid_alphas(block_dim)
    n_blocks = (numel + block_dim - 1) // block_dim
    u0 = [[rng.random() for _ in range(block_dim)] for _ in range(n_blocks)]

    q_mat: list[list[float]] | None = None
    if orthogonalize:
        g_mat = [[rng.gauss(0.0, 1.0) for _ in range(block_dim)] for _ in range(block_dim)]
        q_mat = gram_schmidt_orthonormal_cols(g_mat)
        require(len(q_mat) == block_dim and len(q_mat[0]) == block_dim, "QMC_RANK", "orthogonal rotation rank deficiency")

    out: list[list[float]] = []
    target_norm = math.sqrt(float(block_dim))
    for k in range(1, n_pairs + 1):
        flat: list[float] = []
        for b_idx in range(n_blocks):
            z = [
                ndtri_acklam(min(1.0 - 1e-6, max(1e-6, (u0[b_idx][j] + float(k) * alphas[j]) % 1.0)))
                for j in range(block_dim)
            ]
            if q_mat is not None:
                z = [sum(z[i] * q_mat[i][c] for i in range(block_dim)) for c in range(block_dim)]
            norm = max(math.sqrt(sum(v * v for v in z)), 1e-12)
            scale = target_norm / norm
            flat.extend(v * scale for v in z)
        pos = flat[:numel]
        out.append(pos)
        if antithetic:
            out.append([-v for v in pos])
    return out


def d4_24cell_pairs() -> list[list[float]]:
    """Return exact 24 unit vertices of the D4 24-cell spherical 5-design in 12 antithetic pairs."""
    pos_dirs: list[list[float]] = []
    for axis in range(4):
        vec = [0.0, 0.0, 0.0, 0.0]
        vec[axis] = 1.0
        pos_dirs.append(vec)
    for s1 in (-0.5, 0.5):
        for s2 in (-0.5, 0.5):
            for s3 in (-0.5, 0.5):
                pos_dirs.append([0.5, s1, s2, s3])
    out: list[list[float]] = []
    for vec in pos_dirs:
        out.append(list(vec))
        out.append([-v for v in vec])
    return out


def antithetic_es_gradient(
    pos_rewards: Sequence[float],
    neg_rewards: Sequence[float],
    directions: Sequence[Sequence[float]],
    sigma: float,
) -> list[float]:
    """Compute centered antithetic ES gradient estimate (1 / (2 * sigma * P)) sum_p (r_p+ - r_p-) eps_p."""
    n_pairs = len(pos_rewards)
    require(n_pairs >= 1, "ES_EMPTY", "Need at least 1 antithetic pair")
    require(len(neg_rewards) == n_pairs and len(directions) == n_pairs, "ES_LEN", "Mismatched antithetic lengths")
    sig = require_positive(sigma, "sigma")
    dim = len(directions[0])
    require(dim >= 1, "ES_DIM", "Direction dimension must be >= 1")
    scale = 1.0 / (2.0 * sig * float(n_pairs))
    grad = [0.0] * dim
    for p_idx in range(n_pairs):
        require(len(directions[p_idx]) == dim, "ES_DIR_DIM", "Inconsistent direction vector dimension")
        diff = require_finite(pos_rewards[p_idx], "pos_reward") - require_finite(neg_rewards[p_idx], "neg_reward")
        coeff = diff * scale
        for j in range(dim):
            grad[j] += coeff * float(directions[p_idx][j])
    return grad


def loo_roll_advantages(rewards: Sequence[float]) -> list[float]:
    """Compute LOO-ROLL leave-one-out centered advantage vector r_i - mean_{j != i}(r_j)."""
    n_pop = len(rewards)
    require(n_pop >= 3, "LOO_N", f"LOO-ROLL requires n_pop >= 3, got {n_pop}")
    vals = [require_finite(r, f"reward[{i}]") for i, r in enumerate(rewards)]
    tot_r = sum(vals)
    inv_nm1 = 1.0 / float(n_pop - 1)
    return [r - (tot_r - r) * inv_nm1 for r in vals]


def loo_roll_gradient(
    rewards: Sequence[float],
    directions: Sequence[Sequence[float]],
    sigma: float,
) -> list[float]:
    """Compute single-evaluation LOO-ROLL ES gradient estimate (halves MSE on quadratics)."""
    advs = loo_roll_advantages(rewards)
    n_pop = len(advs)
    require(len(directions) == n_pop, "LOO_LEN", "Mismatched rewards and directions length")
    sig = require_positive(sigma, "sigma")
    dim = len(directions[0])
    require(dim >= 1, "LOO_DIM", "Direction dimension must be >= 1")
    scale = 1.0 / (sig * float(n_pop))
    grad = [0.0] * dim
    for i in range(n_pop):
        require(len(directions[i]) == dim, "LOO_DIR_DIM", "Inconsistent direction vector dimension")
        coeff = advs[i] * scale
        for j in range(dim):
            grad[j] += coeff * float(directions[i][j])
    return grad


def eta_cosine_schedule(step_idx: int, n_steps: int, eta_max: float, eta_min: float) -> float:
    """Cosine learning-rate schedule across step_idx in [0, n_steps - 1]."""
    require(n_steps >= 1, "ETA_STEPS", f"n_steps must be >= 1, got {n_steps}")
    emax = require_finite(eta_max, "eta_max")
    emin = require_finite(eta_min, "eta_min")
    if n_steps == 1:
        return emin
    t = max(0, min(int(step_idx), int(n_steps) - 1))
    frac = float(t) / float(n_steps - 1)
    return emin + 0.5 * (emax - emin) * (1.0 + math.cos(math.pi * frac))


@dataclasses.dataclass(frozen=True)
class LinearResidualLayer:
    """Immutable deterministic residual layer y = x + 0.25 * (W + delta) @ x for CPU parity checks."""

    weight: tuple[tuple[float, ...], ...]

    @property
    def dim(self) -> int:
        return len(self.weight)

    def forward(self, x: Sequence[float], delta: Sequence[Sequence[float]] | None = None) -> list[float]:
        d = self.dim
        require(len(x) == d, "LAYER_DIM", f"Expected state length {d}, got {len(x)}")
        if delta is None:
            return [float(x[r]) + 0.25 * sum(self.weight[r][c] * float(x[c]) for c in range(d)) for r in range(d)]
        require(len(delta) == d, "DELTA_ROWS", "Delta row mismatch")
        out: list[float] = []
        for r in range(d):
            row = self.weight[r]
            drow = delta[r]
            require(len(drow) == d, "DELTA_COLS", "Delta column mismatch")
            acc = sum((row[c] + float(drow[c])) * float(x[c]) for c in range(d))
            out.append(float(x[r]) + 0.25 * acc)
        return out


@dataclasses.dataclass(frozen=True)
class PrefixHoistCache:
    """Cached frozen-prefix hidden activations enabling zero-drift ES suffix rollouts."""

    n_prefix_layers: int
    total_layers: int
    prefix_states: tuple[tuple[float, ...], ...]
    input_digest: str


def build_synthetic_residual_stack(n_layers: int, dim: int, seed: int) -> list[LinearResidualLayer]:
    """Build deterministic synthetic transformer residual stack for CPU hoist verification."""
    require(n_layers >= 2 and dim >= 2, "STACK_SHAPE", "n_layers and dim must be >= 2")
    rng = random.Random(validate_seed(seed))
    layers: list[LinearResidualLayer] = []
    for _ in range(n_layers):
        w = tuple(tuple(rng.gauss(0.0, 0.1) for _ in range(dim)) for _ in range(dim))
        layers.append(LinearResidualLayer(weight=w))
    return layers


def capture_prefix_cache(
    layers: Sequence[LinearResidualLayer],
    batch_inputs: Sequence[Sequence[float]],
    n_prefix_layers: int,
) -> PrefixHoistCache:
    """Evaluate frozen prefix layers 0..n_prefix_layers-1 once and freeze resulting states."""
    total = len(layers)
    require(0 <= n_prefix_layers < total, "HOIST_RANGE", f"n_prefix_layers={n_prefix_layers} out of [0, {total})")
    require(len(batch_inputs) >= 1, "HOIST_EMPTY_BATCH", "batch_inputs must be non-empty")
    states: list[tuple[float, ...]] = []
    for x0 in batch_inputs:
        h = [require_finite(v, "x0") for v in x0]
        for li in range(n_prefix_layers):
            h = layers[li].forward(h)
        states.append(tuple(h))
    digest = sha256_bytes(canonical_json_bytes({"inputs": [list(x) for x in batch_inputs], "n_prefix": n_prefix_layers}))
    return PrefixHoistCache(
        n_prefix_layers=n_prefix_layers,
        total_layers=total,
        prefix_states=tuple(states),
        input_digest=digest,
    )


def run_hoisted_suffix(
    layers: Sequence[LinearResidualLayer],
    cache: PrefixHoistCache,
    suffix_deltas: Sequence[Sequence[Sequence[float]] | None] | None = None,
) -> list[list[float]]:
    """Run only suffix layers n_prefix_layers..total-1 starting from cached prefix activations."""
    require(len(layers) == cache.total_layers, "HOIST_LAYER_COUNT", "Layer count mismatch against PrefixHoistCache")
    n_pref = cache.n_prefix_layers
    n_suf = cache.total_layers - n_pref
    if suffix_deltas is not None:
        require(len(suffix_deltas) == n_suf, "HOIST_DELTA_LEN", f"Expected {n_suf} suffix deltas, got {len(suffix_deltas)}")
    outputs: list[list[float]] = []
    for h_pref in cache.prefix_states:
        h = list(h_pref)
        for offset in range(n_suf):
            delta = None if suffix_deltas is None else suffix_deltas[offset]
            h = layers[n_pref + offset].forward(h, delta=delta)
        outputs.append(h)
    return outputs


def verify_prefix_hoist_exact(
    *,
    n_layers: int = 12,
    n_prefix_layers: int = 4,
    n_members: int = 6,
    batch_size: int = 3,
    dim: int = 12,
    seed: int = 180001,
) -> dict[str, Any]:
    """Verify exact 0.0 numerical drift between full unhoisted forward and hoisted prefix+suffix rollout."""
    rng = random.Random(validate_seed(seed))
    layers = build_synthetic_residual_stack(n_layers, dim, seed)
    batch_x = [[rng.gauss(0.0, 0.5) for _ in range(dim)] for _ in range(batch_size)]
    cache = capture_prefix_cache(layers, batch_x, n_prefix_layers)
    n_suf = n_layers - n_prefix_layers

    max_abs_diff = 0.0
    for _ in range(n_members):
        suf_deltas = [
            [[rng.gauss(0.0, 0.02) for _ in range(dim)] for _ in range(dim)]
            for _ in range(n_suf)
        ]
        full_deltas: list[list[list[float]] | None] = [None] * n_prefix_layers + suf_deltas
        hoisted_outs = run_hoisted_suffix(layers, cache, suf_deltas)
        for b_idx, x0 in enumerate(batch_x):
            h_full = list(x0)
            for li in range(n_layers):
                h_full = layers[li].forward(h_full, delta=full_deltas[li])
            diff = max(abs(a - b) for a, b in zip(h_full, hoisted_outs[b_idx]))
            if diff > max_abs_diff:
                max_abs_diff = diff

    require(max_abs_diff == 0.0, "HOIST_DRIFT", f"Non-zero prefix hoist drift: {max_abs_diff}")
    return {
        "n_layers": n_layers,
        "n_prefix_layers": n_prefix_layers,
        "n_members": n_members,
        "batch_size": batch_size,
        "max_abs_diff": max_abs_diff,
        "skipped_fraction": float(n_prefix_layers) / float(n_layers),
        "cache_digest": cache.input_digest,
    }


def check_a16_syndrome(vec16: Sequence[int]) -> bool:
    """Return True iff 16-element integer vector satisfies Extended Hamming [16, 11, 4] even parity."""
    require(len(vec16) == 16, "A16_LEN", f"Expected length 16, got {len(vec16)}")
    b = [int(v) & 1 for v in vec16]
    p0 = sum(b) & 1
    s0 = sum(b[i] for i in range(1, 16, 2)) & 1
    s1 = (sum(b[2:16:4]) + sum(b[3:16:4])) & 1
    s2 = (sum(b[4:8]) + sum(b[12:16])) & 1
    s3 = sum(b[8:16]) & 1
    return (p0 | s0 | s1 | s2 | s3) == 0


def build_a16_codewords() -> list[tuple[int, ...]]:
    """Build all 2,048 Extended Hamming [16, 11, 4] binary coset codewords."""
    out: list[tuple[int, ...]] = []
    for u11 in range(2048):
        bits = [0] * 16
        for bit_idx, pos in enumerate(A16_INFO_POSITIONS):
            bits[pos] = (u11 >> bit_idx) & 1
        bits[1] = bits[3] ^ bits[5] ^ bits[7] ^ bits[9] ^ bits[11] ^ bits[13] ^ bits[15]
        bits[2] = bits[3] ^ bits[6] ^ bits[7] ^ bits[10] ^ bits[11] ^ bits[14] ^ bits[15]
        bits[4] = bits[5] ^ bits[6] ^ bits[7] ^ bits[12] ^ bits[13] ^ bits[14] ^ bits[15]
        bits[8] = bits[9] ^ bits[10] ^ bits[11] ^ bits[12] ^ bits[13] ^ bits[14] ^ bits[15]
        bits[0] = sum(bits[1:]) & 1
        out.append(tuple(bits))
    return out


def a16_nearest(x16: Sequence[float], codewords: Sequence[tuple[int, ...]] | None = None) -> list[int]:
    """Exact maximum-likelihood nearest A_16 lattice integer vector y = 2k + c."""
    require(len(x16) == 16, "A16_LEN", f"Expected length 16, got {len(x16)}")
    cws = codewords if codewords is not None else build_a16_codewords()
    best_dist = float("inf")
    best_y = [0] * 16
    for cw in cws:
        cand = [0] * 16
        d2 = 0.0
        for i in range(16):
            k_val = int(round((float(x16[i]) - float(cw[i])) * 0.5))
            y_val = 2 * k_val + cw[i]
            cand[i] = y_val
            err = float(x16[i]) - float(y_val)
            d2 += err * err
        if d2 < best_dist:
            best_dist = d2
            best_y = cand
    return best_y


def ft_piwl_step(
    y_cur16: Sequence[int],
    scale: float,
    dw16: Sequence[float],
    ef_cur16: Sequence[float],
    codewords: Sequence[tuple[int, ...]] | None = None,
    *,
    rail_limit: int | None = None,
) -> dict[str, Any]:
    """Zero-byte in-loop FT-PIWL lattice update with conditional rail anti-windup."""
    require(len(y_cur16) == 16 and len(dw16) == 16 and len(ef_cur16) == 16, "PIWL_LEN", "Expected 16 elements")
    require(check_a16_syndrome(y_cur16), "PIWL_CUR_SYN", "Input y_cur16 violates A_16 SECDED parity")
    sc = require_positive(scale, "scale")
    cws = codewords if codewords is not None else build_a16_codewords()

    w_cur = [float(y_cur16[i]) * sc for i in range(16)]
    target = [w_cur[i] + float(dw16[i]) + float(ef_cur16[i]) for i in range(16)]
    x_scaled = [t / sc for t in target]
    y_new = a16_nearest(x_scaled, cws)
    if rail_limit is not None:
        lim = abs(int(rail_limit))
        y_clamped = [max(-lim, min(lim, int(v))) for v in y_new]
        if not check_a16_syndrome(y_clamped):
            y_clamped = [int(v) for v in y_cur16]
        y_new = y_clamped
    require(check_a16_syndrome(y_new), "PIWL_NEW_SYN", "Committed block violates A_16 SECDED parity")
    w_new = [float(y_new[i]) * sc for i in range(16)]
    ef_new: list[float] = []
    for i in range(16):
        err = target[i] - w_new[i]
        if rail_limit is not None:
            lim = abs(int(rail_limit))
            sat_hi = y_new[i] >= lim and err > 0.0
            sat_lo = y_new[i] <= -lim and err < 0.0
            if sat_hi or sat_lo:
                ef_new.append(float(ef_cur16[i]))
                continue
        ef_new.append(err)
    return {"y_new": y_new, "w_new": w_new, "ef_new": ef_new}


@dataclasses.dataclass(frozen=True)
class PerturbationSnapshot:
    """Immutable parameter snapshot for deterministic rollback."""

    params: tuple[float, ...]
    digest: str


def snapshot_parameters(params: Sequence[float]) -> PerturbationSnapshot:
    """Capture an immutable parameter snapshot and content SHA-256."""
    vals = tuple(require_finite(p, "param") for p in params)
    digest = sha256_bytes(canonical_json_bytes({"params": list(vals)}))
    return PerturbationSnapshot(params=vals, digest=digest)


def restore_parameters(target_params: list[float], snapshot: PerturbationSnapshot) -> None:
    """Restore target parameter vector bit-identically from snapshot."""
    require(len(target_params) == len(snapshot.params), "SNAP_LEN", "Parameter length mismatch on rollback")
    for idx, val in enumerate(snapshot.params):
        target_params[idx] = val


def run_seeded_es_optimization(
    *,
    initial_params: Sequence[float],
    reward_fn: Callable[[Sequence[float]], float],
    n_steps: int,
    n_pairs: int,
    sigma: float,
    eta_max: float,
    eta_min: float,
    seed: int,
    perturbation_kind: str = "plastic_qmc",
    rollback_on_regress: bool = True,
) -> dict[str, Any]:
    """Run deterministic zero-backprop ES optimization on CPU with optional rollback."""
    require(n_steps >= 1 and n_pairs >= 1, "ES_STEPS", "n_steps and n_pairs must be >= 1")
    sig = require_positive(sigma, "sigma")
    base_seed = validate_seed(seed)
    params = [require_finite(v, "initial_param") for v in initial_params]
    dim = len(params)
    require(dim >= 1, "ES_EMPTY_PARAMS", "initial_params must be non-empty")

    best_snap = snapshot_parameters(params)
    best_reward = require_finite(reward_fn(params), "initial_reward")
    accepted_steps = 0
    rollbacks = 0
    history: list[dict[str, Any]] = []

    for step in range(n_steps):
        step_seed = base_seed * 1000003 + step * 9176 + 17
        if perturbation_kind == "plastic_qmc":
            raw_pairs = plastic_phid_qmc_pairs(dim, n_pairs, step_seed, antithetic=True)
        elif perturbation_kind == "rademacher":
            raw_pairs = rademacher_antithetic_pairs(dim, n_pairs, step_seed)
        elif perturbation_kind == "gaussian":
            raw_pairs = gaussian_antithetic_pairs(dim, n_pairs, step_seed)
        else:
            raise ValueError(f"Unsupported perturbation_kind={perturbation_kind}")

        dirs: list[list[float]] = []
        pos_r: list[float] = []
        neg_r: list[float] = []
        for p_idx in range(n_pairs):
            eps = raw_pairs[2 * p_idx]
            dirs.append(eps)
            cand_pos = [params[j] + sig * eps[j] for j in range(dim)]
            cand_neg = [params[j] - sig * eps[j] for j in range(dim)]
            pos_r.append(require_finite(reward_fn(cand_pos), "pos_reward"))
            neg_r.append(require_finite(reward_fn(cand_neg), "neg_reward"))

        grad = antithetic_es_gradient(pos_r, neg_r, dirs, sig)
        eta = eta_cosine_schedule(step, n_steps, eta_max, eta_min)
        candidate = [params[j] + eta * grad[j] for j in range(dim)]
        cand_reward = require_finite(reward_fn(candidate), "cand_reward")

        if rollback_on_regress and cand_reward < best_reward:
            restore_parameters(params, best_snap)
            rollbacks += 1
            action = "ROLLBACK"
        else:
            params = candidate
            if cand_reward >= best_reward:
                best_reward = cand_reward
                best_snap = snapshot_parameters(params)
            accepted_steps += 1
            action = "COMMIT"
        history.append({"step": step, "eta": eta, "cand_reward": cand_reward, "best_reward": best_reward, "action": action})

    final_snap = snapshot_parameters(params)
    return {
        "final_params": list(params),
        "final_digest": final_snap.digest,
        "best_reward": best_reward,
        "accepted_steps": accepted_steps,
        "rollbacks": rollbacks,
        "history": history,
    }
