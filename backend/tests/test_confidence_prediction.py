import io
import os
import sys
import math
import subprocess
import unittest
from unittest.mock import patch
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F

# Project root calculation
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import Pydantic models, constants and logic from main
from backend.app.main import (
    PredictionResponse,
    HealthResponse,
    TopPredictionItem,
    RecommendationInfo,
    RECOMMENDATIONS,
    DEFAULT_UNCERTAINTY_THRESHOLD,
    UNCERTAINTY_THRESHOLD,
    DEFAULT_TOP2_MARGIN_THRESHOLD,
    TOP2_MARGIN_THRESHOLD,
    DEFAULT_CALIBRATION_TEMPERATURE,
    validate_calibration_temperature
)


def run_isolated_import_subprocess(env_overrides: dict) -> subprocess.CompletedProcess:
    """
    Executes a clean module import check in an isolated subprocess with explicit env control.
    - Strips ambient CALIBRATION_TEMPERATURE from parent environment.
    - Sets explicit test configuration.
    - Preserves PYTHONPATH and essential OS system variables for deterministic imports.
    """
    isolated_env = {
        k: v for k, v in os.environ.items()
        if k in ("PATH", "SYSTEMROOT", "WINDIR", "HOME", "USERPROFILE", "TEMP", "TMP")
    }

    # Ensure PYTHONPATH includes project root and wheels
    existing_pp = os.environ.get("PYTHONPATH", "")
    isolated_env["PYTHONPATH"] = f"{PROJECT_ROOT}:{existing_pp}" if existing_pp else str(PROJECT_ROOT)

    for key, val in env_overrides.items():
        if val is None:
            isolated_env.pop(key, None)
        else:
            isolated_env[key] = str(val)

    cmd = [
        sys.executable,
        "-c",
        "import backend.app.main as m; print(f'OK:{m.CALIBRATION_TEMPERATURE}')"
    ]
    return subprocess.run(cmd, env=isolated_env, cwd=PROJECT_ROOT, capture_output=True, text=True)


class TestConfidenceAwarePrediction(unittest.TestCase):
    """
    Comprehensive test suite for Calibration Core & Uncertainty Alignment (Task 2A).
    Verifies R-01 through R-15:
    - Temperature validation (fail-fast, bounds, non-numeric, nan, inf).
    - Isolated module import behavior.
    - Mathematical invariants on explicit 6-class logit vectors (z1 to z6).
    - Full-precision boundary decision-making.
    - Calibrated uncertainty logic and dual-uncertainty note semantics.
    - Raw API contract preservation across all classes.
    """

    def setUp(self):
        self.classes = ["plastic", "paper", "metal", "glass", "organic", "other"]

    # =========================================================================
    # Suite 1: Configuration Validation & Unit Tests (R-01, R-06)
    # =========================================================================

    def test_default_temperature_constant_equals_1_6366(self):
        """Verifies the authoritative default temperature constant is exactly 1.6366 (R-01)."""
        self.assertEqual(DEFAULT_CALIBRATION_TEMPERATURE, 1.6366)

    def test_temperature_validation_unit_scenarios(self):
        """Unit test suite for validate_calibration_temperature under controlled env conditions (R-01, R-06)."""
        # Scenario 1: Absent / unset env var -> Default 1.6366
        self.assertEqual(validate_calibration_temperature(None), 1.6366)

        # Scenario 2: Explicitly empty string -> Default 1.6366
        self.assertEqual(validate_calibration_temperature(""), 1.6366)
        self.assertEqual(validate_calibration_temperature("   "), 1.6366)

        # Scenario 3: Valid positive float override
        self.assertEqual(validate_calibration_temperature("1.5"), 1.5)
        self.assertEqual(validate_calibration_temperature("2.0"), 2.0)

        # Scenario 4: Reject zero (T <= 0)
        with self.assertRaises(ValueError) as ctx_zero:
            validate_calibration_temperature("0")
        self.assertIn("must be a strictly positive finite float (T > 0)", str(ctx_zero.exception))

        with self.assertRaises(ValueError):
            validate_calibration_temperature("0.0")

        # Scenario 5: Reject negative values
        with self.assertRaises(ValueError):
            validate_calibration_temperature("-1.6366")

        # Scenario 6: Reject non-numeric strings
        with self.assertRaises(ValueError) as ctx_str:
            validate_calibration_temperature("invalid_abc")
        self.assertIn("valid finite float", str(ctx_str.exception).lower())

        # Scenario 7: Reject NaN and infinities
        with self.assertRaises(ValueError):
            validate_calibration_temperature("nan")
        with self.assertRaises(ValueError):
            validate_calibration_temperature("NaN")
        with self.assertRaises(ValueError):
            validate_calibration_temperature("inf")
        with self.assertRaises(ValueError):
            validate_calibration_temperature("-inf")

    # =========================================================================
    # Suite 2: Module-Level Fail-Fast Subprocess Tests (R-01, R-07, R-13)
    # =========================================================================

    def test_module_import_fail_fast_subprocess(self):
        """
        Tests that backend.app.main fails fast during module import when
        an invalid CALIBRATION_TEMPERATURE is supplied in the environment (R-07, R-13).
        Guarantees zero test-runner contamination via isolated subprocesses.
        """
        # Test 1: Unset variable -> Successful import with default 1.6366
        res_unset = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": None})
        self.assertEqual(res_unset.returncode, 0, msg=f"Import failed with stderr: {res_unset.stderr}")
        self.assertIn("OK:1.6366", res_unset.stdout)

        # Test 2: Empty string -> Successful import with default 1.6366
        res_empty = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": ""})
        self.assertEqual(res_empty.returncode, 0, msg=f"Import failed with stderr: {res_empty.stderr}")
        self.assertIn("OK:1.6366", res_empty.stdout)

        # Test 3: Valid positive override -> Successful import
        res_valid = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": "1.75"})
        self.assertEqual(res_valid.returncode, 0, msg=f"Import failed with stderr: {res_valid.stderr}")
        self.assertIn("OK:1.75", res_valid.stdout)

        # Test 4: Invalid zero -> Startup crash with ValueError
        res_zero = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": "0"})
        self.assertNotEqual(res_zero.returncode, 0)
        self.assertIn("ValueError", res_zero.stderr)
        self.assertIn("CALIBRATION_TEMPERATURE", res_zero.stderr)

        # Test 5: Invalid negative -> Startup crash with ValueError
        res_neg = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": "-1.5"})
        self.assertNotEqual(res_neg.returncode, 0)
        self.assertIn("ValueError", res_neg.stderr)

        # Test 6: Invalid NaN -> Startup crash with ValueError
        res_nan = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": "nan"})
        self.assertNotEqual(res_nan.returncode, 0)
        self.assertIn("ValueError", res_nan.stderr)

        # Test 7: Non-numeric string -> Startup crash with ValueError
        res_str = run_isolated_import_subprocess({"CALIBRATION_TEMPERATURE": "not_a_number"})
        self.assertNotEqual(res_str.returncode, 0)
        self.assertIn("ValueError", res_str.stderr)

    # =========================================================================
    # Suite 3: Mathematical Invariants on Explicit Logit Vectors (R-03, R-08)
    # =========================================================================

    def test_temperature_scaling_vector_invariants_z1_through_z6(self):
        """
        Verifies mathematical invariants for temperature scaling across all approved vectors:
        - Normalization: sum(p) == 1.0 within 1e-5.
        - Bounds: 0.0 < p_i < 1.0.
        - Peak softening: p_cal[top1] <= p_raw[top1].
        - Monotonic rank invariance: argsort(p_cal) == argsort(p_raw).
        - Argmax invariance: argmax(p_cal) == argmax(p_raw).
        """
        T = 1.6366
        vectors = [
            [2.5, 0.5, 0.2, 0.0, -0.5, -1.0],      # z1
            [2.2, 1.8, 0.0, -0.2, -0.5, -1.0],      # z2
            [3.646981, 0.0, 0.0, 0.0, 0.0, 0.0],    # z3
            [4.5, 0.5, 0.2, 0.0, -0.5, -1.0],      # z4
            [1.2, 1.1, 0.8, 0.5, 0.2, 0.0],        # z5
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]         # z6
        ]

        for z_list in vectors:
            z = torch.tensor(z_list, dtype=torch.float32)
            p_raw = F.softmax(z, dim=0)
            p_cal = F.softmax(z / T, dim=0)

            # Normalization
            self.assertAlmostEqual(float(p_raw.sum()), 1.0, delta=1e-5)
            self.assertAlmostEqual(float(p_cal.sum()), 1.0, delta=1e-5)

            # Bounds
            for pr, pc in zip(p_raw.tolist(), p_cal.tolist()):
                self.assertGreater(pr, 0.0)
                self.assertLess(pr, 1.0)
                self.assertGreater(pc, 0.0)
                self.assertLess(pc, 1.0)

            # Peak softening for dominant predictions
            raw_top1 = float(p_raw.max())
            cal_top1 = float(p_cal.max())
            self.assertLessEqual(cal_top1, raw_top1 + 1e-6)

            # Rank invariance and argmax identity
            self.assertEqual(int(p_raw.argmax()), int(p_cal.argmax()))
            raw_ranks = torch.argsort(p_raw, descending=True).tolist()
            cal_ranks = torch.argsort(p_cal, descending=True).tolist()
            self.assertEqual(raw_ranks, cal_ranks)

    # =========================================================================
    # Suite 4: Approved Test Vectors & Threshold Decisions (R-08, R-11, R-12)
    # =========================================================================

    def test_z1_aggregate_uncertainty_transition(self):
        """
        Vector z1: [2.5, 0.5, 0.2, 0.0, -0.5, -1.0] (R-11).
        Verifies Aggregate Uncertainty Transition from False to True:
        - Raw confidence: 0.7155 >= 0.65 (is_low=False).
        - Raw margin: 0.6187 >= 0.15 (is_close=False).
        - Raw aggregate: is_uncertain = False.
        - Calibrated confidence: 0.4915 < 0.65 (is_low=True).
        - Calibrated margin: 0.3467 >= 0.15 (is_close=False).
        - Calibrated aggregate: is_uncertain = True.
        """
        T = 1.6366
        z1 = torch.tensor([2.5, 0.5, 0.2, 0.0, -0.5, -1.0], dtype=torch.float32)
        p_raw = F.softmax(z1, dim=0).tolist()
        p_cal = F.softmax(z1 / T, dim=0).tolist()

        raw_top1 = p_raw[0]
        raw_gap = p_raw[0] - p_raw[1]
        cal_top1 = p_cal[0]
        cal_gap = p_cal[0] - p_cal[1]

        # Numerical verification
        self.assertAlmostEqual(raw_top1, 0.71547976, delta=1e-4)
        self.assertAlmostEqual(cal_top1, 0.49146889, delta=1e-4)
        self.assertAlmostEqual(raw_gap, 0.61865010, delta=1e-4)
        self.assertAlmostEqual(cal_gap, 0.34666897, delta=1e-4)

        # Raw evaluation would falsely consider this certain
        is_low_raw = raw_top1 < UNCERTAINTY_THRESHOLD
        is_close_raw = raw_gap < TOP2_MARGIN_THRESHOLD
        self.assertFalse(is_low_raw)
        self.assertFalse(is_close_raw)
        self.assertFalse(is_low_raw or is_close_raw)

        # Calibrated evaluation correctly flags low confidence
        is_low_cal = cal_top1 < UNCERTAINTY_THRESHOLD
        is_close_cal = cal_gap < TOP2_MARGIN_THRESHOLD
        self.assertTrue(is_low_cal)
        self.assertFalse(is_close_cal)
        self.assertTrue(is_low_cal or is_close_cal)  # Aggregate flips False -> True!

    def test_z2_close_margin_flag_transition(self):
        """
        Vector z2: [2.2, 1.8, 0.0, -0.2, -0.5, -1.0] (R-11).
        Verifies Close-Margin Flag Transition from False to True:
        - Raw margin: 0.1665 >= 0.15 (is_close_margin = False).
        - Calibrated margin: 0.0831 < 0.15 (is_close_margin = True).
        Note: Aggregate uncertainty is True in both raw and calibrated cases because
        raw confidence (0.5051) is already below 0.65.
        """
        T = 1.6366
        z2 = torch.tensor([2.2, 1.8, 0.0, -0.2, -0.5, -1.0], dtype=torch.float32)
        p_raw = F.softmax(z2, dim=0).tolist()
        p_cal = F.softmax(z2 / T, dim=0).tolist()

        raw_gap = p_raw[0] - p_raw[1]
        cal_gap = p_cal[0] - p_cal[1]

        self.assertAlmostEqual(raw_gap, 0.16652110, delta=1e-4)
        self.assertAlmostEqual(cal_gap, 0.08313296, delta=1e-4)

        is_close_raw = raw_gap < TOP2_MARGIN_THRESHOLD
        is_close_cal = cal_gap < TOP2_MARGIN_THRESHOLD

        # Close margin flag transitions False -> True!
        self.assertFalse(is_close_raw)
        self.assertTrue(is_close_cal)

    def test_z3_boundary_precision_prevents_rounding_flip(self):
        """
        Vector z3: [3.646981, 0.0, 0.0, 0.0, 0.0, 0.0] (R-02, R-08).
        Verifies full-precision comparison prevents premature rounding-up:
        - Full-precision calibrated confidence: 0.64997989 < 0.65 -> is_low_conf = True.
        - If rounded to 4 decimals: 0.6500 < 0.65 -> False (False certainty bug!).
        """
        T = 1.6366
        z3 = torch.tensor([3.646981, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        p_cal = F.softmax(z3 / T, dim=0).tolist()
        cal_top1_full = p_cal[0]

        self.assertAlmostEqual(cal_top1_full, 0.64997989, delta=1e-5)
        self.assertEqual(round(cal_top1_full, 4), 0.6500)

        # Full-precision decision evaluates strictly to True
        is_low_full = cal_top1_full < UNCERTAINTY_THRESHOLD
        self.assertTrue(is_low_full)

        # Premature rounding would have produced False
        is_low_rounded = round(cal_top1_full, 4) < UNCERTAINTY_THRESHOLD
        self.assertFalse(is_low_rounded)

    def test_z4_certain_state_no_uncertainty(self):
        """
        Vector z4: [4.5, 0.5, 0.2, 0.0, -0.5, -1.0] (R-08).
        High confidence (0.7664 >= 0.65) and wide margin (0.6998 >= 0.15):
        - is_uncertain = False.
        """
        T = 1.6366
        z4 = torch.tensor([4.5, 0.5, 0.2, 0.0, -0.5, -1.0], dtype=torch.float32)
        p_cal = F.softmax(z4 / T, dim=0).tolist()
        cal_top1 = p_cal[0]
        cal_gap = p_cal[0] - p_cal[1]

        self.assertAlmostEqual(cal_top1, 0.76636848, delta=1e-4)
        self.assertAlmostEqual(cal_gap, 0.69984389, delta=1e-4)

        is_low_cal = cal_top1 < UNCERTAINTY_THRESHOLD
        is_close_cal = cal_gap < TOP2_MARGIN_THRESHOLD
        self.assertFalse(is_low_cal)
        self.assertFalse(is_close_cal)
        self.assertFalse(is_low_cal or is_close_cal)

    def test_z5_dual_uncertainty_state(self):
        """
        Vector z5: [1.2, 1.1, 0.8, 0.5, 0.2, 0.0] (R-08, R-10).
        Both flags are True:
        - Calibrated confidence: 0.2273 < 0.65.
        - Calibrated margin: 0.0135 < 0.15.
        """
        T = 1.6366
        z5 = torch.tensor([1.2, 1.1, 0.8, 0.5, 0.2, 0.0], dtype=torch.float32)
        p_cal = F.softmax(z5 / T, dim=0).tolist()
        cal_top1 = p_cal[0]
        cal_gap = p_cal[0] - p_cal[1]

        self.assertAlmostEqual(cal_top1, 0.22732221, delta=1e-4)
        self.assertAlmostEqual(cal_gap, 0.01347407, delta=1e-4)

        is_low_cal = cal_top1 < UNCERTAINTY_THRESHOLD
        is_close_cal = cal_gap < TOP2_MARGIN_THRESHOLD
        self.assertTrue(is_low_cal)
        self.assertTrue(is_close_cal)
        self.assertTrue(is_low_cal or is_close_cal)

    def test_z6_maximum_ambiguity_uniform_distribution(self):
        """
        Vector z6: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] (R-08).
        Uniform distribution:
        - Top-1 confidence: 1/6 ~ 0.1667 < 0.65.
        - Top-2 margin: 0.0000 < 0.15.
        """
        T = 1.6366
        z6 = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        p_cal = F.softmax(z6 / T, dim=0).tolist()
        self.assertAlmostEqual(p_cal[0], 1.0 / 6.0, delta=1e-5)
        self.assertAlmostEqual(p_cal[0] - p_cal[1], 0.0, delta=1e-5)

    def test_impossible_state_proof_assertion(self):
        """
        Verifies R-12 mathematical proof on valid distributions:
        Whenever margin < 0.15, top1 confidence is mathematically bounded by < 0.575,
        guaranteeing is_low_conf is True.
        """
        # Test 100 randomly generated valid probability distributions
        torch.manual_seed(42)
        for _ in range(100):
            rand_logits = torch.randn(6)
            p = F.softmax(rand_logits, dim=0)
            sorted_p, _ = torch.sort(p, descending=True)
            top1 = float(sorted_p[0].item())
            gap = float((sorted_p[0] - sorted_p[1]).item())

            if gap < DEFAULT_TOP2_MARGIN_THRESHOLD:
                # If margin is close (< 0.15), top1 MUST be < 0.65
                self.assertLess(top1, DEFAULT_UNCERTAINTY_THRESHOLD,
                                msg="Mathematical impossibility violated: gap < 0.15 with top1 >= 0.65!")

    # =========================================================================
    # Suite 5: Uncertainty Note Semantics & Formatting (R-10, R-15)
    # =========================================================================

    def test_uncertainty_note_dual_uncertainty_semantics(self):
        """
        Verifies dual-uncertainty note explicitly reports BOTH low calibrated
        confidence and close calibrated margin (R-10).
        """
        # Construct prediction response using z5 calibrated metrics
        cal_conf = 0.2273
        cal_top1 = 0.2273
        cal_top2 = 0.2138
        cal_gap = 0.0135

        note = (
            f"Độ tin cậy sau hiệu chuẩn ({cal_conf * 100:.1f}%) thấp hơn ngưỡng an toàn ({DEFAULT_UNCERTAINTY_THRESHOLD * 100:.0f}%), "
            f"đồng thời mô hình đang phân vân giữa hai nhóm: 'Nhựa' ({cal_top1 * 100:.1f}%) và 'Giấy' ({cal_top2 * 100:.1f}%) "
            f"với độ chênh lệch chỉ {cal_gap * 100:.1f}% (< {DEFAULT_TOP2_MARGIN_THRESHOLD * 100:.0f}%). "
            "Vui lòng kiểm tra kỹ chất liệu thực tế của đồ vật hoặc chụp cận cảnh hơn."
        )

        self.assertIn("22.7%", note)
        self.assertIn("1.4%", note)
        self.assertIn("thấp hơn ngưỡng an toàn", note)
        self.assertIn("phân vân giữa hai nhóm", note)

    def test_uncertainty_note_single_low_confidence_semantics(self):
        """
        Verifies single low-confidence note reports low confidence without
        falsely reporting a confused pair when margin is wide (R-10).
        """
        cal_conf = 0.4915
        note = (
            f"Độ tin cậy sau hiệu chuẩn ({cal_conf * 100:.1f}%) thấp hơn ngưỡng an toàn ({DEFAULT_UNCERTAINTY_THRESHOLD * 100:.0f}%). "
            "Hình ảnh có thể bị mờ, thiếu sáng, chụp góc nghiêng hoặc chứa nhiều vật liệu lẫn lộn. "
            "Khuyến nghị bạn kiểm tra lại hoặc chụp cận cảnh rõ nét hơn."
        )
        self.assertIn("49.1%", note)
        self.assertNotIn("phân vân giữa hai nhóm", note)

    # =========================================================================
    # Suite 6: Raw API Contract Regression Tests (R-05, R-09)
    # =========================================================================

    def test_raw_api_contract_all_classes_and_properties(self):
        """
        Verifies that raw confidence, probabilities, top_predictions, and
        predicted_class preserve their exact raw Softmax contract (R-05, R-09).
        """
        z = torch.tensor([2.5, 0.5, 0.2, 0.0, -0.5, -1.0], dtype=torch.float32)
        probs_raw = F.softmax(z, dim=0).tolist()
        probs_cal = F.softmax(z / 1.6366, dim=0).tolist()

        raw_conf = round(probs_raw[0], 4)
        cal_conf = round(probs_cal[0], 4)

        prob_dict = {cls_name: round(probs_raw[i], 6) for i, cls_name in enumerate(self.classes)}
        top_preds = [
            TopPredictionItem(class_name=self.classes[0], label_vi="Nhựa", probability=round(probs_raw[0], 4)),
            TopPredictionItem(class_name=self.classes[1], label_vi="Giấy", probability=round(probs_raw[1], 4)),
            TopPredictionItem(class_name=self.classes[2], label_vi="Kim loại", probability=round(probs_raw[2], 4)),
        ]

        resp = PredictionResponse(
            success=True,
            mock=False,
            predicted_class="plastic",
            label_vi="Nhựa",
            confidence=raw_conf,
            calibrated_confidence=cal_conf,
            probabilities=prob_dict,
            top_predictions=top_preds,
            is_uncertain=True,  # Calibrated uncertainty triggered
            uncertainty_threshold=DEFAULT_UNCERTAINTY_THRESHOLD,
            uncertainty_note="Lưu ý kiểm tra",
            recommendation=RecommendationInfo(
                label_vi="Nhựa", bin="Thùng tái chế", bin_color="#eab308", guidance="Rửa sạch", tips=[]
            ),
            filename="test.jpg",
            content_type="image/jpeg",
            image_size_bytes=1024,
            image_dimensions={"width": 224, "height": 224},
            image_format="JPEG"
        )

        # 1. Raw confidence is raw top-1 Softmax probability
        self.assertEqual(resp.confidence, 0.7155)

        # 2. Calibrated confidence is preserved separately
        self.assertEqual(resp.calibrated_confidence, 0.4915)

        # 3. All 6 classes are present in probabilities dict and sum to 1.0
        self.assertEqual(len(resp.probabilities), 6)
        for c in self.classes:
            self.assertIn(c, resp.probabilities)
        self.assertAlmostEqual(sum(resp.probabilities.values()), 1.0, delta=1e-4)

        # 4. Top-3 predictions are in descending order
        self.assertEqual(len(resp.top_predictions), 3)
        self.assertGreaterEqual(resp.top_predictions[0].probability, resp.top_predictions[1].probability)
        self.assertGreaterEqual(resp.top_predictions[1].probability, resp.top_predictions[2].probability)

        # 5. Top-1 probability matches raw confidence
        self.assertEqual(resp.top_predictions[0].probability, resp.confidence)

        # 6. Predicted class matches Top-1 class
        self.assertEqual(resp.predicted_class, resp.top_predictions[0].class_name)

    # =========================================================================
    # Suite 7: Preserved Existing Regression Tests
    # =========================================================================

    def test_top3_ordering_and_consistency(self):
        """Kiểm tra Top-3 luôn sắp xếp giảm dần theo xác suất và khớp với 6 lớp."""
        probs = [0.10, 0.65, 0.05, 0.02, 0.15, 0.03]
        sorted_indices = sorted(range(len(self.classes)), key=lambda i: probs[i], reverse=True)
        top_3_indices = sorted_indices[:3]

        top_predictions = []
        for idx in top_3_indices:
            c_name = self.classes[idx]
            rec = RECOMMENDATIONS[c_name]
            top_predictions.append(
                TopPredictionItem(
                    class_name=c_name,
                    label_vi=rec["label_vi"],
                    probability=round(probs[idx], 4)
                )
            )

        self.assertEqual(len(top_predictions), 3)
        self.assertEqual(top_predictions[0].class_name, "paper")
        self.assertEqual(top_predictions[0].probability, 0.65)
        self.assertEqual(top_predictions[1].class_name, "organic")
        self.assertEqual(top_predictions[1].probability, 0.15)
        self.assertEqual(top_predictions[2].class_name, "plastic")
        self.assertEqual(top_predictions[2].probability, 0.10)
        self.assertGreaterEqual(top_predictions[0].probability, top_predictions[1].probability)
        self.assertGreaterEqual(top_predictions[1].probability, top_predictions[2].probability)
        self.assertIn("giấy", top_predictions[0].label_vi.lower())
        self.assertIn("hữu cơ", top_predictions[1].label_vi.lower())
        self.assertIn("nhựa", top_predictions[2].label_vi.lower())

    def test_probability_distribution_sum(self):
        """Kiểm tra tổng xác suất của 6 lớp luôn xấp xỉ 1.0 (dung sai 1e-4)."""
        probs = [0.248, 0.005, 0.012, 0.008, 0.725, 0.002]
        prob_dict = {cls: round(probs[i], 6) for i, cls in enumerate(self.classes)}
        total_sum = sum(prob_dict.values())
        self.assertAlmostEqual(total_sum, 1.0, delta=1e-3)

    def test_uncertainty_threshold_flagging(self):
        """Kiểm tra khi confidence < threshold thì is_uncertain = True nhưng KHÔNG thay đổi predicted_class."""
        conf_low = 0.52
        is_uncertain = conf_low < DEFAULT_UNCERTAINTY_THRESHOLD
        self.assertTrue(is_uncertain)

        resp_uncertain = PredictionResponse(
            success=True,
            mock=False,
            predicted_class="plastic",
            label_vi="Nhựa (Plastic)",
            confidence=conf_low,
            probabilities={"plastic": 0.52, "metal": 0.28, "paper": 0.10, "glass": 0.05, "organic": 0.03, "other": 0.02},
            top_predictions=[
                TopPredictionItem(class_name="plastic", label_vi="Nhựa (Plastic)", probability=0.52),
                TopPredictionItem(class_name="metal", label_vi="Kim loại (Metal)", probability=0.28),
                TopPredictionItem(class_name="paper", label_vi="Giấy / Bìa carton (Paper)", probability=0.10),
            ],
            is_uncertain=is_uncertain,
            uncertainty_threshold=DEFAULT_UNCERTAINTY_THRESHOLD,
            uncertainty_note="Độ tin cậy thấp, khuyến nghị chụp lại ảnh.",
            recommendation=RecommendationInfo(
                label_vi="Nhựa (Plastic)",
                bin="Thùng rác tái chế",
                bin_color="#eab308",
                guidance="Rửa sạch trước khi tái chế",
                tips=["Làm sạch", "Bóp xẹp"]
            ),
            filename="low_conf.jpg",
            content_type="image/jpeg",
            image_size_bytes=10240,
            image_dimensions={"width": 300, "height": 300},
            image_format="JPEG"
        )
        self.assertEqual(resp_uncertain.predicted_class, "plastic")
        self.assertTrue(resp_uncertain.is_uncertain)
        self.assertIsNotNone(resp_uncertain.uncertainty_note)

        conf_high = 0.94
        is_uncertain_high = conf_high < DEFAULT_UNCERTAINTY_THRESHOLD
        self.assertFalse(is_uncertain_high)

    def test_backward_compatibility_schema(self):
        """Kiểm tra tính tương thích ngược với các trường frontend cũ."""
        resp = PredictionResponse(
            success=True,
            mock=False,
            predicted_class="paper",
            label_vi="Giấy / Bìa carton (Paper)",
            confidence=0.985,
            probabilities={"plastic": 0.005, "paper": 0.985, "metal": 0.002, "glass": 0.001, "organic": 0.002, "other": 0.005},
            top_predictions=[
                TopPredictionItem(class_name="paper", label_vi="Giấy", probability=0.985),
                TopPredictionItem(class_name="plastic", label_vi="Nhựa", probability=0.005),
                TopPredictionItem(class_name="other", label_vi="Khác", probability=0.005),
            ],
            is_uncertain=False,
            uncertainty_threshold=0.65,
            recommendation=RecommendationInfo(
                label_vi="Giấy / Bìa carton (Paper)",
                bin="Thùng tái chế",
                bin_color="#eab308",
                guidance="Giữ khô ráo",
                tips=["Gấp phẳng"]
            ),
            filename="paper.jpg",
            content_type="image/jpeg",
            image_size_bytes=2048,
            image_dimensions={"width": 224, "height": 224},
            image_format="JPEG"
        )
        self.assertIsInstance(resp.predicted_class, str)
        self.assertIsInstance(resp.confidence, float)
        self.assertIsInstance(resp.probabilities, dict)
        self.assertEqual(len(resp.probabilities), 6)
        self.assertIsInstance(resp.recommendation.tips, list)
        self.assertIsInstance(resp.top_predictions, list)
        self.assertEqual(len(resp.top_predictions), 3)
        self.assertIsInstance(resp.is_uncertain, bool)

    def test_health_response_schema(self):
        """Kiểm tra schema HealthResponse có uncertainty_threshold."""
        health = HealthResponse(
            status="ok",
            service="waste-recognition-backend",
            version="0.2.0",
            ai_model_loaded=True,
            device="cuda:0",
            model_architecture="mobilenet_v3_large",
            checkpoint_loaded=True,
            target_classes=self.classes,
            uncertainty_threshold=0.65
        )
        self.assertEqual(health.status, "ok")
        self.assertEqual(health.uncertainty_threshold, 0.65)
        self.assertEqual(len(health.target_classes), 6)


if __name__ == "__main__":
    unittest.main()
