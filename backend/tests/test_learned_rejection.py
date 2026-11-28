import io
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image, ImageDraw

from backend.app import main
from backend.app import detector


class LearnedRejectionTest(unittest.TestCase):
    def predict(self, values, classes):
        image = Image.new("RGB", (120, 120), "white")
        ImageDraw.Draw(image).rectangle((30, 30, 90, 90), fill="navy")
        encoded = io.BytesIO()
        image.save(encoded, format="PNG")
        with patch.dict(main.app.state._state, {
            "model_loaded": True, "model": lambda _: torch.tensor([values]),
            "device": "cpu", "classes": classes,
            "transform": lambda _: torch.zeros(3, 224, 224),
        }), patch.object(main, "detect_non_waste_or_ood", return_value={
            "is_waste_detected": True,
        }) as legacy, patch.object(main, "save_prediction_record", Mock(return_value={"id": 1})):
            result = main.process_waste_image_bytes(encoded.getvalue(), "sample.png", include_gradcam=False)
            return result, legacy.called

    def test_non_waste_result_has_no_sorting_prediction(self):
        result, legacy_called = self.predict([0., -1., 6.], ["plastic", "paper", "unsupported_non_waste"])
        self.assertFalse(result.is_waste_detected)
        self.assertTrue(result.is_uncertain)
        self.assertEqual(result.predicted_class, "unsupported_non_waste")
        self.assertEqual(result.top_predictions, [])
        self.assertEqual(set(result.probabilities), {"plastic", "paper"})
        self.assertFalse(legacy_called)

    def test_waste_distribution_remains_normalized(self):
        result, _ = self.predict([6., 0., -1.], ["plastic", "paper", "unsupported_non_waste"])
        self.assertEqual(result.predicted_class, "plastic")
        self.assertNotIn("unsupported_non_waste", result.probabilities)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1., places=3)

    def test_legacy_checkpoint_still_calls_gatekeeper(self):
        result, legacy_called = self.predict([6., 0.], ["plastic", "paper"])
        self.assertEqual(result.predicted_class, "plastic")
        self.assertTrue(legacy_called)

    def test_multi_object_omits_outside_scope_crop(self):
        img = Image.new("RGB", (240, 240), "white")
        proposal = {
            "boxes": torch.tensor([[25., 25., 125., 125.]]),
            "scores": torch.tensor([.8]),
            "labels": torch.tensor([0]),
        }
        with patch.object(detector, "get_detector_model", return_value=(
            Mock(return_value=[proposal]), ["bottle"]
        )):
            result = detector.detect_and_classify_multiple_objects(
                image=img, classifier_model=lambda _: torch.tensor([[1., -1., 8.]]),
                classifier_transform=lambda _: torch.zeros(3, 224, 224),
                target_classes=["plastic", "paper", "unsupported_non_waste"],
                recommendations_db={}, device=torch.device("cpu"),
            )
        self.assertEqual(result["total_objects"], 0)
        self.assertTrue(result["has_non_waste"])
        self.assertIsNone(result["annotated_image"])
        self.assertNotIn("unsupported_non_waste", result["category_counts"])

    def test_mixed_scene_requires_supported_crop_to_be_confident(self):
        proposal = {
            "boxes": torch.tensor([[25., 25., 125., 125.], [120., 10., 220., 230.]]),
            "scores": torch.tensor([.5, .95]),
            "labels": torch.tensor([0, 1]),
        }
        for values, object_count in [([1.3, 0.9, -6.], 0), ([6., -2., -6.], 1)]:
            with self.subTest(object_count=object_count), patch.object(
                detector, "get_detector_model",
                return_value=(Mock(return_value=[proposal]), ["bottle", "person"]),
            ):
                result = detector.detect_and_classify_multiple_objects(
                    image=Image.new("RGB", (240, 240), "white"),
                    classifier_model=lambda _: torch.tensor([values]),
                    classifier_transform=lambda _: torch.zeros(3, 224, 224),
                    target_classes=["plastic", "paper", "unsupported_non_waste"],
                    recommendations_db={}, device=torch.device("cpu"),
                )
                self.assertEqual(result["total_objects"], object_count)
                self.assertTrue(result["has_non_waste"])

    def test_learned_mixed_scene_is_independent_of_proposal_order(self):
        marginal = torch.tensor([[1.3, 0.9, -6.]])
        rejected = torch.tensor([[1., -1., 8.]])
        for first, second in [(marginal, rejected), (rejected, marginal)]:
            proposal = {
                "boxes": torch.tensor([[25., 25., 100., 100.], [130., 130., 210., 210.]]),
                "scores": torch.tensor([.8, .7]),
                "labels": torch.tensor([0, 0]),
            }
            with patch.object(detector, "get_detector_model", return_value=(
                Mock(return_value=[proposal]), ["bottle"]
            )):
                result = detector.detect_and_classify_multiple_objects(
                    image=Image.new("RGB", (240, 240), "white"),
                    classifier_model=Mock(side_effect=[first, second], waste_reject_threshold=.5, waste_temperature=1.),
                    classifier_transform=lambda _: torch.zeros(3, 224, 224),
                    target_classes=["plastic", "paper", "unsupported_non_waste"],
                    recommendations_db={}, device=torch.device("cpu"),
                )
            self.assertEqual(result["total_objects"], 0)
