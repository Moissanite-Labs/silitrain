"""Reproducible CPU-only CLI for silitrain (selftest, split verification, adaptive halting calibration)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from silitrain import __version__
from silitrain._validation import canonical_json_bytes, load_json_strict, require, sha256_bytes
from silitrain.calibration import (
    assert_disjoint_splits,
    calibrate_adaptive_halting,
    calibrate_riccati_cayley_step,
    evaluate_ood_clamp,
    evaluate_orbit_contraction,
    loopcd_hidden_extrapolate,
    project_keep_subspace_dgs,
    solve_fpsolve_exact_nullspace,
)
from silitrain.es_core import (
    PRESET_HOIST_SPECS,
    antithetic_es_gradient,
    build_a16_codewords,
    d4_24cell_pairs,
    ft_piwl_step,
    gaussian_antithetic_pairs,
    loo_roll_gradient,
    plastic_phid_qmc_pairs,
    rademacher_antithetic_pairs,
    run_seeded_es_optimization,
    verify_prefix_hoist_exact,
)
from silitrain.eval_harness import (
    build_disjoint_countdown_splits,
    compute_token_weighted_nll,
    exact_paired_sign_flip_p,
    gsm8k_extract_gold_fraction,
    paired_bootstrap_ci,
    validate_bos_guard,
    verify_countdown_completion,
    verify_gsm8k_annotations,
    verify_gsm8k_completion,
)
from silitrain.valves import (
    ValveControllerState,
    build_gemma4_h1_kv_hub_spec,
    build_gemma4_h2_calm_valves_spec,
    build_inkling2_loop_es_spec,
    build_qwen25_native_valve_spec,
    calm_valve_kl_penalty,
    compare_norm_topologies,
    gauge_lora_multiplier,
)


def run_selftest() -> dict[str, Any]:
    """Run deterministic pure-CPU verification across all silitrain modules (0 PyTorch, 0 GPU)."""
    # 1. ES perturbation & estimator checks
    rad = rademacher_antithetic_pairs(16, 4, seed=101)
    gaus = gaussian_antithetic_pairs(16, 4, seed=102)
    qmc = plastic_phid_qmc_pairs(64, 6, seed=103)
    d4 = d4_24cell_pairs()
    require(len(rad) == 8 and len(gaus) == 8 and len(qmc) == 12 and len(d4) == 24, "ST_PERT_LEN", "Unexpected pair count")

    # Verify LOO-ROLL baseline invariance: adding arbitrary constant baseline C leaves gradient bit-close
    dirs = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    rewards_raw = [2.0, -2.0, -1.0, 1.0]
    loo_g = loo_roll_gradient(rewards_raw, dirs, sigma=1.0)
    loo_g_shifted = loo_roll_gradient([r + 1000.0 for r in rewards_raw], dirs, sigma=1.0)
    require(all(abs(a - b) < 1e-9 for a, b in zip(loo_g, loo_g_shifted)), "ST_LOO_MATCH", "LOO-ROLL baseline shift failed")
    require(loo_g[0] > 0.0 and loo_g[1] < 0.0, "ST_LOO_SIGN", "LOO-ROLL gradient sign mismatch")
    anti_g = antithetic_es_gradient([2.0, -1.0], [-2.0, 1.0], [[1.0, 0.0], [0.0, 1.0]], sigma=1.0)
    require(abs(anti_g[0] - 1.0) < 1e-12 and abs(anti_g[1] + 0.5) < 1e-12, "ST_ANTI_EXACT", "Antithetic ES gradient mismatch")

    # 2. Prefix hoisting exact 0.0 drift
    hoist_res = verify_prefix_hoist_exact(n_layers=12, n_prefix_layers=4, n_members=4, batch_size=2, dim=10, seed=180001)
    require(hoist_res["max_abs_diff"] == 0.0, "ST_HOIST_DRIFT", "Prefix hoist drift != 0")

    # 3. Seeded ES optimization with rollback
    target = [0.25, -0.5, 0.75, -0.25]
    es_run = run_seeded_es_optimization(
        initial_params=[0.0, 0.0, 0.0, 0.0],
        reward_fn=lambda w: -sum((w[i] - target[i]) ** 2 for i in range(4)),
        n_steps=16,
        n_pairs=6,
        sigma=0.05,
        eta_max=0.4,
        eta_min=0.05,
        seed=202611,
    )
    require(es_run["best_reward"] > -0.05, "ST_ES_CONV", f"ES did not converge: {es_run['best_reward']}")

    # 4. FT-PIWL A_16 lattice update
    cws = build_a16_codewords()
    piwl = ft_piwl_step([0] * 16, 0.05, [0.06] * 16, [0.0] * 16, codewords=cws)
    require(len(piwl["y_new"]) == 16, "ST_PIWL", "Invalid FT-PIWL block output")

    # 5. Functor adapters & valve checks
    h1 = build_gemma4_h1_kv_hub_spec()
    h2 = build_gemma4_h2_calm_valves_spec(valve_sigma=0.0005)
    qwen_v = build_qwen25_native_valve_spec()
    loop168 = build_inkling2_loop_es_spec()
    require(h1.expected_n_linears == 46 and h1.expected_lora_subspace_d == 638976, "ST_H1_SPEC", "H1 spec mismatch")
    require(h2.expected_n_linears == 47 and h2.expected_lora_subspace_d == 572416 and h2.expected_valve_tensors == 84, "ST_H2_SPEC", "H2 spec mismatch")
    require(qwen_v.expected_n_linears == 51 and qwen_v.expected_valve_params == 87040, "ST_QWEN_SPEC", "Qwen2.5 valve spec mismatch")
    require(loop168["n_tensors"] == 168 and loop168["bulk_experts_touched"] == 0, "ST_LOOP168", "168-tensor spec mismatch")
    topo = compare_norm_topologies()
    require(topo["sandwich_damping_ratio"] < 1.0, "ST_TOPO", "Sandwich norm failed to damp growth")
    vstate = ValveControllerState({"layers.25.layer_scalar": [1.0], "layers.25.input_layernorm.weight": [1.0, 1.0, 1.0, 1.0]})
    vstate.set_perturbation({"layers.25.layer_scalar": [2.0], "layers.25.input_layernorm.weight": [0.0005] * 4}, mode=-1)
    require(vstate.active_valves["layers.25.layer_scalar"][0] >= 0.05, "ST_VALVE_FLOOR", "Scalar valve floor violated")

    # 6. Calibration, Double-GS QR, LoopCD-Hidden, Riccati-Cayley, adaptive halting
    sub = project_keep_subspace_dgs([[1.0, 0.5, -0.3, 0.2, 0.1, -0.4]], [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    require(sub["keep_leak_rel"] <= 1e-12, "ST_QR_LEAK", f"Keep leak too large: {sub['keep_leak_rel']}")
    fp_solve = solve_fpsolve_exact_nullspace(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        [[0.2, 0.3, 1.0, -0.5], [0.1, -0.2, 0.5, 1.0]],
        [[0.4], [-0.3]],
    )
    require(fp_solve["exact_keep_leak_rel"] <= 1e-12, "ST_FPSOLVE_LEAK", "FP-Solve keep leak too high")

    loopcd = loopcd_hidden_extrapolate([1.0, 1.0, 1.0, 1.0, 1.0, 100.0], [2.0, 2.0, 2.0, 2.0, 2.0, 100.0], omega=0.3, outlier_rms_thresh=2.0)
    require(abs(loopcd["h_out"][0] - 2.3) < 1e-9 and loopcd["guarded_indices"] == [5], "ST_LOOPCD", "LoopCD outlier guard mismatch")

    orb = evaluate_orbit_contraction([
        [1.0, 0.0, 0.0, 0.0],
        [1.4, 0.2, 0.0, 0.0],
        [1.6, 0.3, 0.0, 0.0],
        [1.7, 0.35, 0.0, 0.0],
    ])
    require(orb["contractive"], "ST_ORBIT", "Expected contractive orbit")
    ric = calibrate_riccati_cayley_step(
        [1.0, 0.5, 0.2, 0.1],
        [1.5, 0.8, 0.3, 0.15],
        [0.8, 0.4, 0.2, 0.1],
        q_keep=[[1.0, 0.0, 0.0, 0.0]],
    )
    require(ric["contractive"] and ric["keep_leak_rel"] <= 1e-12, "ST_RICCATI", "Riccati calibration check failed")

    halt_cal = calibrate_adaptive_halting(
        [
            [
                {"pass_idx": 1, "step_ratio": 0.40, "exit_cos": 0.90, "rho_hat": 0.50, "cal_loss": 2.10},
                {"pass_idx": 2, "step_ratio": 0.18, "exit_cos": 0.96, "rho_hat": 0.45, "cal_loss": 1.98},
                {"pass_idx": 3, "step_ratio": 0.08, "exit_cos": 0.99, "rho_hat": 0.40, "cal_loss": 1.97},
            ]
        ],
        tau_res_grid=(0.10, 0.20),
        tau_cos_grid=(0.95, 0.98),
        base_cal_loss=1.97,
    )
    require(halt_cal["best"]["mean_k"] == 2.0, "ST_HALT_CAL", "Expected mean_k=2.0 calibration optimum")

    clamp = evaluate_ood_clamp(
        step=4,
        cd_cal=0.51,
        gsm_cal=0.62,
        wt2_val_kl=0.15,
        wt2_val_drift=0.04,
        best_cd_cal=0.50,
        base_gsm_cal=0.61,
        best_cal_score=0.50,
    )
    require(clamp.should_rollback and clamp.action == "ROLLBACK_OOD_OR_WT2", "ST_CLAMP", "Expected OOD clamp rollback")

    # 7. Disjoint splits, BOS guard, token-weighted NLL, Countdown & GSM8K
    cd_cal, cd_hold = build_disjoint_countdown_splits(6)
    split_counts = assert_disjoint_splits({"cal": cd_cal, "test": cd_hold})
    require(split_counts["cal"] == 6 and split_counts["test"] == 6, "ST_SPLITS", "Unexpected split counts")
    ok_cd, rew_cd = verify_countdown_completion(cd_hold[0]["completion"], cd_hold[0]["nums"], cd_hold[0]["target"])
    require(ok_cd and rew_cd == 1.0, "ST_CD_VER", "Countdown verifier failed")
    gold = gsm8k_extract_gold_fraction("Compute 6*7 = <<6*7=42>>42.\n#### 42")
    require(gold is not None and verify_gsm8k_completion("#### 42", gold)[0], "ST_GSM", "GSM8K verifier failed")
    ann_ok, n_tags = verify_gsm8k_annotations("Compute 6*7 = <<6*7=42>>42.\n#### 42")
    require(ann_ok and n_tags == 1, "ST_GSM_ANN", "GSM8K annotation check failed")
    bos_res = validate_bos_guard([2, 10, 20], bos_token_id=2, eos_token_id=1, chat_template="tmpl", require_chat_template=True)
    nll_res = compute_token_weighted_nll([[1.0, 2.0, 3.0], [1.0]])
    require(abs(nll_res["token_weighted_nll"] - 1.75) < 1e-12, "ST_NLL", "Token-weighted NLL mismatch")
    boot = paired_bootstrap_ci([0.1, 0.2, 0.15, 0.12], n_boot=200, seed=175001)
    p_sign = exact_paired_sign_flip_p([0.1, 0.2, 0.15, 0.12])
    require(boot["ci95_lo"] > 0.0 and p_sign < 0.1, "ST_STATS", "Paired statistics check failed")

    receipt = {
        "schema": "silitrain.selftest.v1",
        "version": __version__,
        "status": "PASS",
        "cpu_only": True,
        "pytorch_required": False,
        "hoist_presets": sorted(PRESET_HOIST_SPECS.keys()),
        "hoist_max_abs_diff": hoist_res["max_abs_diff"],
        "es_best_reward": round(es_run["best_reward"], 6),
        "gemma4_h1_linears": h1.expected_n_linears,
        "gemma4_h2_valve_tensors": h2.expected_valve_tensors,
        "qwen25_native_valves": qwen_v.expected_valve_params,
        "inkling2_loop_tensors": loop168["n_tensors"],
        "qr_keep_leak_rel": sub["keep_leak_rel"],
        "fpsolve_keep_leak_rel": fp_solve["exact_keep_leak_rel"],
        "riccati_rho_after": round(ric["rho_after"], 6),
        "halt_cal_mean_k": halt_cal["best"]["mean_k"],
        "bos_first_token_id": bos_res["first_token_id"],
        "token_weighted_nll": nll_res["token_weighted_nll"],
        "gauge_lora_mult_sample": round(gauge_lora_multiplier(0.02), 6),
        "calm_kl_pen_sample": round(calm_valve_kl_penalty(0.3), 6),
        "disjoint_countdown_counts": {"cal": split_counts["cal"], "test": split_counts["test"]},
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json_bytes(receipt))
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="silitrain",
        description="Zero-backprop ES training, prefix hoisting, functor valves, and calibration suite.",
    )
    parser.add_argument("--version", action="version", version=f"silitrain {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("selftest", help="Run pure-CPU deterministic selftest across all silitrain components.")
    p_st.add_argument("--json", action="store_true", help="Emit canonical JSON receipt.")

    p_sp = sub.add_parser("check-splits", help="Verify calibration and evaluation JSON item files are strictly disjoint.")
    p_sp.add_argument("--cal", required=True, type=Path, help="Calibration split JSON path (list of items).")
    p_sp.add_argument("--eval", required=True, type=Path, help="Evaluation split JSON path (list of items).")

    p_hc = sub.add_parser("calibrate-halt", help="Calibrate adaptive norm-gated halting thresholds from JSON orbit logs.")
    p_hc.add_argument("--orbits", required=True, type=Path, help="Calibration orbits JSON path.")
    p_hc.add_argument("--base-loss", type=float, default=2.0, help="Baseline calibration loss.")
    p_hc.add_argument("--max-drift", type=float, default=0.05, help="Maximum calibration loss drift.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "selftest":
        res = run_selftest()
        if args.json:
            sys.stdout.write(json.dumps(res, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
        else:
            sys.stdout.write(
                f"silitrain {res['version']} selftest PASS "
                f"(hoist_diff={res['hoist_max_abs_diff']}, "
                f"loop_tensors={res['inkling2_loop_tensors']}, "
                f"sha256={res['receipt_sha256'][:16]})\n"
            )
        return 0
    if args.command == "check-splits":
        cal_items = load_json_strict(args.cal)
        eval_items = load_json_strict(args.eval)
        require(isinstance(cal_items, list) and isinstance(eval_items, list), "BAD_SPLIT_JSON", "Splits must be JSON lists")
        counts = assert_disjoint_splits({"cal": cal_items, "test": eval_items})
        sys.stdout.write(json.dumps({"status": "DISJOINT_PASS", "counts": counts}, indent=2, sort_keys=True) + "\n")
        return 0
    if args.command == "calibrate-halt":
        raw = load_json_strict(args.orbits)
        require(isinstance(raw, list), "BAD_ORBITS_JSON", "Orbits file must be a JSON list")
        out = calibrate_adaptive_halting(
            raw,
            tau_res_grid=(0.15, 0.30, 0.50, 0.75, 1.0),
            tau_cos_grid=(0.80, 0.90, 0.95),
            base_cal_loss=float(args.base_loss),
            max_cal_drift=float(args.max_drift),
        )
        sys.stdout.write(json.dumps(out, indent=2, sort_keys=True) + "\n")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
