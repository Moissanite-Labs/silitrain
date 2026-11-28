"""Deterministic token-weighted WT2/GSM8K/Countdown evaluation harnesses, BOS guard, and paired statistics."""

from __future__ import annotations

import ast
from fractions import Fraction
import math
import random
import re
from typing import Any, Callable, Sequence

from ._validation import require, require_finite, validate_seed
from .calibration import assert_disjoint_splits


def validate_bos_guard(
    input_ids: Sequence[int],
    *,
    bos_token_id: int | None,
    eos_token_id: int | None = None,
    chat_template: str | None = None,
    require_chat_template: bool = False,
    label: str = "sequence",
) -> dict[str, Any]:
    """Fail-closed tokenizer contract guard preventing missing-BOS perplexity collapse."""
    require(len(input_ids) >= 1, "TOK_EMPTY", f"Empty token sequence for {label}")
    if eos_token_id is not None:
        require(isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool), "TOK_BAD_EOS", "Invalid eos_token_id")
    if require_chat_template:
        require(isinstance(chat_template, str) and len(chat_template.strip()) > 0, "TOK_NO_TEMPLATE", "Empty chat_template")
    first_tok = int(input_ids[0])
    if bos_token_id is not None:
        require(
            first_tok == int(bos_token_id),
            "TOK_MISSING_BOS",
            f"Missing required BOS token for {label}: expected ids[0]=={int(bos_token_id)}, got {first_tok}",
        )
    return {"bos_token_id": bos_token_id, "first_token_id": first_tok, "length": len(input_ids)}


def encode_with_explicit_bos(
    encode_fn: Callable[[str], Sequence[int]],
    text: str,
    *,
    bos_token_id: int = 2,
    label: str = "input",
) -> list[int]:
    """Encode text and guarantee leading bos_token_id even if tokenizer omits BOS."""
    raw = [int(t) for t in encode_fn(text)]
    ids = raw if (raw and raw[0] == int(bos_token_id)) else [int(bos_token_id), *raw]
    validate_bos_guard(ids, bos_token_id=bos_token_id, label=label)
    return ids


def enforce_batch_bos(
    batch_ids: Sequence[Sequence[int]],
    attention_masks: Sequence[Sequence[int]],
    *,
    bos_token_id: int = 2,
    label: str = "batch",
) -> None:
    """Verify every row in a batch begins its active tokens with bos_token_id."""
    require(len(batch_ids) >= 1 and len(batch_ids) == len(attention_masks), "BATCH_BOS_SHAPE", "Invalid batch/mask shape")
    for row_idx, (ids, mask) in enumerate(zip(batch_ids, attention_masks)):
        require(len(ids) == len(mask) and len(ids) >= 1, "BATCH_ROW_LEN", f"Row {row_idx} length mismatch")
        active_indices = [i for i, m in enumerate(mask) if int(m) != 0]
        require(len(active_indices) >= 1, "BATCH_ALL_MASKED", f"All-masked row {row_idx} in {label}")
        first_idx = active_indices[0]
        require(
            int(ids[first_idx]) == int(bos_token_id),
            "BATCH_MISSING_BOS",
            f"{label}[{row_idx}, {first_idx}] expected bos={bos_token_id}, got {ids[first_idx]}",
        )


def compute_token_weighted_nll(
    token_nlls_by_example: Sequence[Sequence[float]],
    *,
    masks_by_example: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Compute exact token-weighted cross-entropy NLL and PPL (never unweighted example mean)."""
    require(len(token_nlls_by_example) >= 1, "NLL_EMPTY", "Need at least 1 example for NLL computation")
    if masks_by_example is not None:
        require(len(masks_by_example) == len(token_nlls_by_example), "NLL_MASK_LEN", "Mask count mismatch")

    total_nll = 0.0
    total_tokens = 0
    per_example_means: list[float] = []
    for ex_idx, nlls in enumerate(token_nlls_by_example):
        mask = None if masks_by_example is None else masks_by_example[ex_idx]
        if mask is not None:
            require(len(mask) == len(nlls), "NLL_ROW_MASK", f"Example {ex_idx} mask length mismatch")
        ex_sum = 0.0
        ex_cnt = 0
        for t_idx, val in enumerate(nlls):
            if mask is not None and int(mask[t_idx]) == 0:
                continue
            v = require_finite(val, f"nll[{ex_idx}][{t_idx}]")
            require(v >= 0.0, "NLL_NEGATIVE", f"Negative NLL at [{ex_idx}][{t_idx}]: {v}")
            ex_sum += v
            ex_cnt += 1
        require(ex_cnt >= 1, "NLL_ZERO_ACTIVE_TOKENS", f"Example {ex_idx} has 0 active tokens")
        total_nll += ex_sum
        total_tokens += ex_cnt
        per_example_means.append(ex_sum / float(ex_cnt))

    weighted_nll = total_nll / float(total_tokens)
    unweighted_mean = sum(per_example_means) / float(len(per_example_means))
    ppl = math.exp(min(weighted_nll, 700.0))
    return {
        "token_weighted_nll": weighted_nll,
        "perplexity": ppl,
        "total_tokens": total_tokens,
        "n_examples": len(token_nlls_by_example),
        "unweighted_example_mean_diagnostic": unweighted_mean,
    }


def eval_ast_fraction(expr: str) -> tuple[Fraction, list[int]]:
    """Safely evaluate integer arithmetic AST (+, -, *, /) returning exact Fraction and leaf integers."""
    tree = ast.parse(expr, mode="eval")
    leaves: list[int] = []

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            leaves.append(int(node.value))
            return Fraction(int(node.value), 1)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _walk(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            lhs = _walk(node.left)
            rhs = _walk(node.right)
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if rhs == 0:
                raise ZeroDivisionError("Division by zero in Countdown expression")
            return lhs / rhs
        raise ValueError(f"Disallowed AST node in Countdown expression: {type(node).__name__}")

    return _walk(tree), leaves


def verify_countdown_completion(text: str, nums: Sequence[int], target: int) -> tuple[bool, float]:
    """Verify exact Countdown arithmetic expression, operand multiset, and target equality."""
    raw_line = str(text).strip().splitlines()[0].strip() if str(text).strip() else ""
    expr_str = raw_line.split("=", 1)[0].strip()
    if not expr_str:
        return False, 0.0
    try:
        val, leaves = eval_ast_fraction(expr_str)
    except Exception:
        return False, 0.0
    avail = [int(x) for x in nums]
    for leaf in leaves:
        if leaf not in avail:
            return False, 0.0
        avail.remove(leaf)
    if not leaves:
        return False, 0.0
    ok = val == Fraction(int(target), 1)
    return bool(ok), (1.0 if ok else 0.0)


def _solve_countdown_four(nums: tuple[int, int, int, int], rng: random.Random) -> tuple[int, str] | None:
    items = [(Fraction(n, 1), str(n)) for n in nums]
    solutions: list[tuple[int, str]] = []

    def _rec(cur: list[tuple[Fraction, str]]) -> None:
        if len(cur) == 1:
            v, ex = cur[0]
            if v.denominator == 1 and 11 <= v.numerator <= 250:
                solutions.append((int(v.numerator), ex))
            return
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                a, sa = cur[i]
                b, sb = cur[j]
                rest = [cur[k] for k in range(len(cur)) if k != i and k != j]
                cands = [
                    (a + b, f"({sa} + {sb})"),
                    (a - b, f"({sa} - {sb})"),
                    (b - a, f"({sb} - {sa})"),
                    (a * b, f"({sa} * {sb})"),
                ]
                if b != 0:
                    cands.append((a / b, f"({sa} / {sb})"))
                if a != 0:
                    cands.append((b / a, f"({sb} / {sa})"))
                for nv, nexpr in cands:
                    _rec(rest + [(nv, nexpr)])
                    if len(solutions) >= 24:
                        return

    _rec(items)
    if not solutions:
        return None
    return solutions[rng.randrange(len(solutions))]


def build_disjoint_countdown_splits(
    n_per_split: int = 12,
    *,
    seed_cal: int = 183091,
    seed_hold: int = 183092,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic disjoint Countdown calibration and held-out splits."""
    require(n_per_split >= 1, "CD_COUNT", "n_per_split must be >= 1")
    s_cal = validate_seed(seed_cal)
    s_hold = validate_seed(seed_hold)
    splits: list[list[dict[str, Any]]] = [[], []]
    used_global: set[tuple[int, ...]] = set()
    for s_idx, base_seed in enumerate((s_cal, s_hold)):
        rng = random.Random(base_seed)
        while len(splits[s_idx]) < n_per_split:
            nums = (rng.randint(2, 13), rng.randint(2, 19), rng.randint(5, 25), rng.randint(10, 75))
            key = tuple(sorted(nums))
            if key in used_global:
                continue
            sol = _solve_countdown_four(nums, rng)
            if sol is None:
                continue
            target, expr = sol
            ok, rew = verify_countdown_completion(f"{expr} = {target}", nums, target)
            if not ok or rew != 1.0:
                continue
            used_global.add(key)
            prompt = f"Using numbers {list(nums)} at most once with + - * /, reach {target}. Expression:"
            completion = f" {expr} = {target}"
            splits[s_idx].append({
                "nums": list(nums),
                "target": int(target),
                "expr": expr,
                "prompt": prompt,
                "completion": completion,
                "full_text": prompt + completion,
            })
    assert_disjoint_splits({"cal": splits[0], "test": splits[1]})
    return splits[0], splits[1]


def gsm8k_extract_gold_fraction(answer_text: str) -> Fraction | None:
    """Extract canonical exact Fraction gold answer after '####' marker."""
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?(?:/[0-9]+)?)", str(answer_text))
    if m is None:
        return None
    tok = m.group(1).replace(",", "")
    try:
        return Fraction(tok)
    except Exception:
        return None


def verify_gsm8k_annotations(answer_text: str) -> tuple[bool, int]:
    """Re-evaluate every '<<expr=value>>' calculation tag in GSM8K reference text."""
    tags = re.findall(r"<<([^=<>]+)=([^<>]+)>>", str(answer_text))
    for expr_raw, val_raw in tags:
        expr = expr_raw.strip().replace(",", "")
        val_tok = val_raw.strip().replace(",", "")
        try:
            got, _ = eval_ast_fraction(expr)
            exp = Fraction(val_tok)
        except Exception:
            return False, len(tags)
        if got != exp:
            return False, len(tags)
    return True, len(tags)


def verify_gsm8k_completion(pred_text: str, gold_frac: Fraction) -> tuple[bool, float]:
    """Verify predicted GSM8K completion against exact Fraction gold answer."""
    txt = str(pred_text)
    m = re.search(r"####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?(?:/[0-9]+)?)", txt)
    if m is None:
        nums = re.findall(r"[-+]?[0-9][0-9,]*(?:\.[0-9]+)?", txt)
        if not nums:
            return False, 0.0
        tok = nums[-1].replace(",", "")
    else:
        tok = m.group(1).replace(",", "")
    try:
        ok = Fraction(tok) == gold_frac
        return bool(ok), (1.0 if ok else 0.0)
    except Exception:
        return False, 0.0


def exact_paired_sign_flip_p(diffs: Sequence[float], *, one_sided: bool = True) -> float:
    """Compute exact non-parametric paired sign-flip p-value across <= 14 items/seeds."""
    n = len(diffs)
    require(1 <= n <= 14, "SIGN_FLIP_N", f"Exact enumeration supports 1 <= n <= 14, got {n}")
    vals = [require_finite(d, "diff") for d in diffs]
    obs = sum(vals) / float(n)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        signed = [(-vals[i] if ((mask >> i) & 1) else vals[i]) for i in range(n)]
        m_val = sum(signed) / float(n)
        if one_sided:
            if m_val >= obs - 1e-15:
                extreme += 1
        else:
            if abs(m_val) >= abs(obs) - 1e-15:
                extreme += 1
    return float(extreme) / float(total)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 175001,
) -> dict[str, float]:
    """Compute deterministic seeded paired bootstrap 95% CI and two-sided permutation p-value."""
    n = len(diffs)
    require(n >= 1 and n_boot >= 100, "BOOT_ARGS", "Need >= 1 diff and n_boot >= 100")
    vals = [require_finite(d, "diff") for d in diffs]
    rng = random.Random(validate_seed(seed))
    obs_mean = sum(vals) / float(n)
    boots: list[float] = []
    perm_extreme = 0
    for _ in range(n_boot):
        b_sum = 0.0
        p_sum = 0.0
        for i in range(n):
            b_sum += vals[rng.randrange(n)]
            p_sum += vals[i] if rng.random() >= 0.5 else -vals[i]
        boots.append(b_sum / float(n))
        if abs(p_sum / float(n)) >= abs(obs_mean) - 1e-15:
            perm_extreme += 1
    boots.sort()
    lo_idx = max(0, int(0.025 * float(n_boot)))
    hi_idx = min(n_boot - 1, int(0.975 * float(n_boot)))
    return {
        "n_items": n,
        "mean_diff": obs_mean,
        "ci95_lo": boots[lo_idx],
        "ci95_hi": boots[hi_idx],
        "two_sided_perm_p": float(perm_extreme + 1) / float(n_boot + 1),
    }
