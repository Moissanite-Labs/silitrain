#!/usr/bin/env python3
"""Pure-CPU stdlib-only 3x -I bit-identical test suite and fail-closed negative controls for silitrain."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import silitrain  # noqa: E402
from silitrain.cli import main as cli_main, run_selftest  # noqa: E402

SLASH = chr(47)
HOST_USER_RE = re.compile(
    "(?:" + SLASH + "ho" + "me" + SLASH + "|" + SLASH + "Us" + "ers" + SLASH + ")[A-Za-z0-9._-]+"
)
INTERNAL_ID_RE = re.compile(
    r"(?:(?i:\btrack[-_ ]?s\d+[a-z0-9_-]*\b)"
    r"|\bEXP-Q\d+[A-Za-z0-9_-]*\b"
    r"|\bKG-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSOP-\d+[A-Za-z0-9-]*\b"
    r"|\bCS-\d+[A-Z0-9-]*\b"
    r"|\bAUDIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|\bP2[23][0-9][a-z]*\b"
    r"|\bS97\b|\bS164\b|\bS18[0-9][a-z0-9]*\b"
    r"|expedi" + "tion" + SLASH + "track-"
    r"|Proj" + "ects" + SLASH + "expedi" + "tion"
    r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
)
SECRET_RE = re.compile(
    r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
)


class TestSiliTrainCPU(unittest.TestCase):
    """Comprehensive deterministic CPU unit and negative-control tests."""

    def test_01_repo_hygiene_zero_bare_asserts_leaks_and_internal_ids(self) -> None:
        py_files = list((REPO_ROOT / "silitrain").glob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for p in sorted(REPO_ROOT.rglob("*")):
            if ".git" in p.parts:
                continue
            self.assertFalse(p.is_symlink(), f"Symlink forbidden: {p}")
            self.assertNotEqual(p.name, "__pycache__", f"Bytecode cache forbidden: {p}")
            self.assertNotIn(p.suffix, (".pyc", ".pyo", ".safetensors", ".slqi", ".slgb", ".slqw", ".so", ".o", ".a", ".pt", ".pth", ".bin"))
            if p.is_file():
                raw = p.read_bytes()
                self.assertNotEqual(raw[:4], b"\x7fELF", f"ELF binary forbidden: {p}")
                if p.suffix in (".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml") or p.name == "Makefile":
                    self.assertNotIn(b"\r", raw, f"CRLF forbidden in {p}")
                    txt = raw.decode("utf-8")
                    self.assertIsNone(HOST_USER_RE.search(txt), f"Host user path leak in {p}")
                    self.assertIsNone(SECRET_RE.search(txt), f"Secret literal detected in {p}")
                    self.assertIsNone(INTERNAL_ID_RE.search(txt), f"Internal ID detected in {p}")
                    if p.suffix == ".py":
                        tree = ast.parse(txt, filename=str(p))
                        for node in ast.walk(tree):
                            self.assertFalse(isinstance(node, ast.Assert), f"Bare assert in {p}:{getattr(node, 'lineno', 0)}")

    def test_02_es_perturbations_and_estimators(self) -> None:
        rad = silitrain.rademacher_antithetic_pairs(12, 3, seed=7)
        self.assertEqual(len(rad), 6)
        for i in range(3):
            pos, neg = rad[2 * i], rad[2 * i + 1]
            self.assertTrue(all(v in (-1.0, 1.0) for v in pos))
            self.assertEqual([a + b for a, b in zip(pos, neg)], [0.0] * 12)

        gaus = silitrain.gaussian_antithetic_pairs(8, 2, seed=9)
        self.assertEqual(len(gaus), 4)
        self.assertEqual([round(a + b, 12) for a, b in zip(gaus[0], gaus[1])], [0.0] * 8)

        qmc = silitrain.plastic_phid_qmc_pairs(64, 4, seed=11, block_dim=64, orthogonalize=True, antithetic=True)
        self.assertEqual(len(qmc), 8)
        self.assertAlmostEqual(sum(v * v for v in qmc[0]), 64.0, places=8)
        self.assertEqual([round(a + b, 12) for a, b in zip(qmc[0], qmc[1])], [0.0] * 64)

        d4 = silitrain.d4_24cell_pairs()
        self.assertEqual(len(d4), 24)
        for v in d4:
            self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=12)

        # LOO-ROLL baseline invariance & exact ratio on orthogonal antithetic probe
        dirs = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
        rew = [4.0, -4.0, -2.0, 2.0]
        g_loo = silitrain.loo_roll_gradient(rew, dirs, sigma=0.5)
        g_loo_shift = silitrain.loo_roll_gradient([r + 500.0 for r in rew], dirs, sigma=0.5)
        g_ant = silitrain.antithetic_es_gradient([4.0, -2.0], [-4.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], sigma=0.5)
        self.assertAlmostEqual(g_ant[0], 4.0, places=12)
        self.assertAlmostEqual(g_ant[1], -2.0, places=12)
        # On 4 zero-mean orthogonal directions, r_i - r_{-i} = (4/3) r_i -> exact (4/3) * g_ant
        self.assertAlmostEqual(g_loo[0], (4.0 / 3.0) * g_ant[0], places=12)
        self.assertAlmostEqual(g_loo[1], (4.0 / 3.0) * g_ant[1], places=12)
        for a, b in zip(g_loo, g_loo_shift):
            self.assertAlmostEqual(a, b, places=10)

    def test_03_prefix_hoist_exact_zero_drift_and_presets(self) -> None:
        self.assertAlmostEqual(silitrain.PRESET_HOIST_SPECS["qwen2.5-1.5b"].reference_speedup_x, 1.564, places=3)
        self.assertAlmostEqual(silitrain.PRESET_HOIST_SPECS["inkling-2-mini"].reference_speedup_x, 1.345, places=3)
        self.assertAlmostEqual(silitrain.PRESET_HOIST_SPECS["gemma-4-e2b"].reference_speedup_x, 1.266, places=3)
        res = silitrain.verify_prefix_hoist_exact(n_layers=10, n_prefix_layers=4, n_members=5, batch_size=3, dim=8, seed=42)
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertAlmostEqual(res["skipped_fraction"], 0.4, places=12)

    def test_04_es_optimization_rollback_and_ft_piwl(self) -> None:
        target = [0.3, -0.4, 0.2]
        out = silitrain.run_seeded_es_optimization(
            initial_params=[0.0, 0.0, 0.0],
            reward_fn=lambda w: -sum((w[i] - target[i]) ** 2 for i in range(3)),
            n_steps=12,
            n_pairs=6,
            sigma=0.05,
            eta_max=0.4,
            eta_min=0.05,
            seed=77,
            perturbation_kind="plastic_qmc",
        )
        self.assertGreater(out["best_reward"], -0.05)

        cws = silitrain.build_a16_codewords()
        self.assertEqual(len(cws), 2048)
        step = silitrain.ft_piwl_step([0] * 16, 0.1, [0.15] * 16, [0.0] * 16, codewords=cws, rail_limit=4)
        self.assertTrue(silitrain.check_a16_syndrome(step["y_new"]))
        with self.assertRaises(silitrain.SiliTrainError):
            silitrain.ft_piwl_step([1] + [0] * 15, 0.1, [0.0] * 16, [0.0] * 16, codewords=cws)

    def test_05_functor_adapters_calm_valves_and_168_loop_es(self) -> None:
        h1 = silitrain.build_gemma4_h1_kv_hub_spec()
        h2 = silitrain.build_gemma4_h2_calm_valves_spec(valve_sigma=0.0005)
        qw = silitrain.build_qwen25_native_valve_spec()
        l168 = silitrain.build_inkling2_loop_es_spec()

        self.assertEqual(h1.expected_n_linears, 46)
        self.assertEqual(h1.expected_lora_subspace_d, 638_976)
        self.assertEqual(h2.expected_n_linears, 47)
        self.assertEqual(h2.expected_lora_subspace_d, 572_416)
        self.assertEqual(h2.expected_valve_tensors, 84)
        self.assertEqual(h2.expected_valve_params, 107_534)
        self.assertEqual(qw.expected_n_linears, 51)
        self.assertEqual(qw.expected_lora_subspace_d, 1_131_520)
        self.assertEqual(qw.expected_valve_params, 87_040)
        self.assertEqual(l168["n_tensors"], 168)
        self.assertEqual(l168["bulk_experts_touched"], 0)

        topo = silitrain.compare_norm_topologies(dim=8, n_layers=8, seed=99)
        self.assertLess(topo["sandwich_damping_ratio"], 1.0)
        self.assertAlmostEqual(silitrain.gauge_lora_multiplier(0.0001), 1.0, places=12)
        self.assertAlmostEqual(silitrain.gauge_lora_multiplier(0.1), 10.0, places=12)

        vs = silitrain.ValveControllerState({"layers.25.layer_scalar": [0.2], "layers.25.input_layernorm.weight": [1.0, 1.0]})
        snap = vs.snapshot()
        vs.set_perturbation({"layers.25.layer_scalar": [1.0], "layers.25.input_layernorm.weight": [0.1, -0.1]}, mode=-1)
        self.assertGreaterEqual(vs.active_valves["layers.25.layer_scalar"][0], silitrain.VALVE_RMS_FLOOR)
        vs.step_commit({"layers.25.layer_scalar": [0.5], "layers.25.input_layernorm.weight": [0.2, 0.2]}, eta_valve=0.1)
        vs.restore(snap)
        self.assertAlmostEqual(vs.base_valves["layers.25.layer_scalar"][0], 0.2, places=12)
        self.assertGreater(silitrain.calm_valve_kl_penalty(0.6), 1e6)

    def test_06_disjoint_splits_loopcd_qr_riccati_and_halting(self) -> None:
        # Negative control: overlapping splits must fail closed
        with self.assertRaises(ValueError):
            silitrain.assert_disjoint_splits({"cal": [{"nums": [2, 3, 5, 7]}], "test": [{"nums": [7, 5, 3, 2]}]})

        # LoopCD-Hidden 1.000x FLOPs + Goodfire outlier guard
        out = silitrain.loopcd_hidden_extrapolate(
            [1.0, 2.0, 1.0, 1.0, 1.0, 100.0],
            [1.5, 3.0, 1.2, 1.2, 1.2, 100.0],
            omega=0.4,
            outlier_rms_thresh=2.0,
        )
        self.assertAlmostEqual(out["h_out"][0], 1.7, places=12)
        self.assertAlmostEqual(out["h_out"][5], 100.0, places=12)
        self.assertEqual(out["guarded_indices"], [5])

        # Double-GS QR keep-subspace leak <= 1e-12
        proj = silitrain.project_keep_subspace_dgs(
            [[1.0, -0.5, 0.3, 0.7, -0.2]],
            [[1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0]],
        )
        self.assertLessEqual(proj["keep_leak_rel"], 1e-12)

        fp = silitrain.solve_fpsolve_exact_nullspace(
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.3, 1.0, -0.4, 0.2], [0.1, -0.5, 1.0, 0.3]],
            [[0.5], [-0.2]],
        )
        self.assertLessEqual(fp["exact_keep_leak_rel"], 1e-12)
        self.assertGreater(fp["soft_keep_leak_rel"], 1e-4)

        # Contractive orbit passes, divergent orbit fails
        orb_ok = silitrain.evaluate_orbit_contraction([[1.0, 0.0], [1.4, 0.2], [1.6, 0.3], [1.7, 0.35]])
        self.assertTrue(orb_ok["contractive"])
        orb_bad = silitrain.evaluate_orbit_contraction([[1.0, 0.0], [1.5, 0.0], [2.5, 0.0], [4.5, 0.0]])
        self.assertFalse(orb_bad["contractive"])

        with self.assertRaises(silitrain.SiliTrainError):
            silitrain.calibrate_riccati_cayley_step([1.0, 0.0], [1.5, 0.0], [0.5, 0.0], rho_guard=0.75)

        cal = silitrain.calibrate_adaptive_halting(
            [
                [
                    {"pass_idx": 1, "step_ratio": 0.40, "exit_cos": 0.90, "rho_hat": 0.50, "cal_loss": 2.15},
                    {"pass_idx": 2, "step_ratio": 0.15, "exit_cos": 0.96, "rho_hat": 0.45, "cal_loss": 2.00},
                    {"pass_idx": 3, "step_ratio": 0.05, "exit_cos": 0.99, "rho_hat": 0.40, "cal_loss": 1.99},
                ]
            ],
            tau_res_grid=(0.10, 0.20),
            tau_cos_grid=(0.95, 0.98),
            base_cal_loss=1.99,
        )
        self.assertEqual(cal["best"]["mean_k"], 2.0)

        clamp_rec = silitrain.evaluate_ood_clamp(
            step=0,
            cd_cal=0.9,
            gsm_cal=0.9,
            wt2_val_kl=0.5,
            wt2_val_drift=0.5,
            best_cd_cal=0.5,
            base_gsm_cal=0.5,
            best_cal_score=0.5,
        )
        self.assertFalse(clamp_rec.should_rollback)
        self.assertEqual(clamp_rec.action, "RECORD_ONLY")

    def test_07_eval_harness_bos_guard_nll_and_cli_selftest(self) -> None:
        # Missing BOS=2 must fail closed
        with self.assertRaises(silitrain.SiliTrainError):
            silitrain.validate_bos_guard([10, 20, 30], bos_token_id=2)

        enc = silitrain.encode_with_explicit_bos(lambda s: [10, 20], "hello", bos_token_id=2)
        self.assertEqual(enc, [2, 10, 20])
        silitrain.enforce_batch_bos([[0, 2, 10], [2, 11, 12]], [[0, 1, 1], [1, 1, 1]], bos_token_id=2)
        with self.assertRaises(silitrain.SiliTrainError):
            silitrain.enforce_batch_bos([[0, 99, 10]], [[0, 1, 1]], bos_token_id=2)

        # Token-weighted NLL strictly differs from unweighted example mean on unequal lengths
        nll = silitrain.compute_token_weighted_nll([[1.0, 1.0, 1.0], [5.0]])
        self.assertAlmostEqual(nll["token_weighted_nll"], 2.0, places=12)
        self.assertAlmostEqual(nll["unweighted_example_mean_diagnostic"], 3.0, places=12)

        cd_cal, cd_hold = silitrain.build_disjoint_countdown_splits(6)
        self.assertEqual(len(cd_cal), 6)
        self.assertEqual(len(cd_hold), 6)
        ok, rew = silitrain.verify_countdown_completion(cd_cal[0]["completion"], cd_cal[0]["nums"], cd_cal[0]["target"])
        self.assertTrue(ok and rew == 1.0)
        bad_ok, bad_rew = silitrain.verify_countdown_completion("999 = 999", cd_cal[0]["nums"], 999)
        self.assertFalse(bad_ok)
        self.assertEqual(bad_rew, 0.0)

        gold = silitrain.gsm8k_extract_gold_fraction("Step <<3*4=12>>12\n#### 12")
        self.assertIsNotNone(gold)
        if gold is not None:
            self.assertTrue(silitrain.verify_gsm8k_completion("#### 12", gold)[0])
            self.assertFalse(silitrain.verify_gsm8k_completion("#### 13", gold)[0])

        st = run_selftest()
        self.assertEqual(st["status"], "PASS")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cal_p = td_p / "cal.json"
            ev_p = td_p / "eval.json"
            silitrain.write_json_strict(cal_p, cd_cal)
            silitrain.write_json_strict(ev_p, cd_hold)
            buf = io.StringIO()
            old_out = sys.stdout
            sys.stdout = buf
            try:
                rc = cli_main(["check-splits", "--cal", str(cal_p), "--eval", str(ev_p)])
            finally:
                sys.stdout = old_out
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["status"], "DISJOINT_PASS")


def run_deterministic() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestSiliTrainCPU)
    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=1)
    result = runner.run(suite)
    ok = result.wasSuccessful() and len(result.skipped) == 0
    summary = {
        "schema": "silitrain.tests.cpu.v1",
        "passed": ok,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
    }
    canon = json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    summary["summary_sha256"] = hashlib.sha256(canon).hexdigest()
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
    if not ok:
        sys.stderr.write(stream.getvalue())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_deterministic())
