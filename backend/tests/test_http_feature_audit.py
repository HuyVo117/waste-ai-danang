"""Exercise HTTP contracts and persistence independently of trained weights."""

import base64
import io
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import database
from backend.app import main


class TestHttpFeatureAudit(unittest.TestCase):
    def setUp(self):
        self.contexts = ExitStack()
        self.addCleanup(self.contexts.close)
        directory = self.contexts.enter_context(tempfile.TemporaryDirectory())
        self.contexts.enter_context(patch.object(database, "DB_PATH", Path(directory) / "audit.db"))
        self.contexts.enter_context(patch.object(main, "load_model_from_checkpoint", side_effect=FileNotFoundError))
        self.client = self.contexts.enter_context(TestClient(main.app))
        self.image = Image.new("RGB", (240, 180), (190, 200, 195))
        ImageDraw.Draw(self.image).ellipse((45, 30, 160, 155), fill=(35, 115, 65))
        buf = io.BytesIO()
        self.image.save(buf, format="PNG")
        self.picture = ("sample.png", buf.getvalue(), "image/png")

    def use_model_fixture(self):
        state = {
            "model_loaded": True,
            "model": Mock(return_value=torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])),
            "device": "cpu",
            "classes": ["plastic", "paper", "metal", "glass", "organic", "other", "medical"],
            "transform": lambda _: torch.zeros((3, 224, 224)),
        }
        self.contexts.enter_context(patch.dict(main.app.state._state, state))
        self.contexts.enter_context(patch.object(
            main, "detect_non_waste_or_ood", return_value={"is_waste_detected": True},
        ))

    def test_prediction_feedback_history_analytics_and_exports(self):
        self.use_model_fixture()
        response = self.client.post("/api/predict?include_gradcam=false", files={"file": self.picture})
        self.assertEqual(response.status_code, 200, response.text)
        prediction = response.json()
        self.assertEqual(prediction["predicted_class"], "plastic")
        self.assertFalse(prediction["is_uncertain"])
        self.assertTrue(prediction["recommendation"]["guidance"])
        record_id = prediction["record_id"]
        feedback = self.client.post(f"/api/history/{record_id}/feedback", json={
            "is_correct": False, "feedback_status": "incorrect", "correct_class": "metal",
        })
        self.assertEqual(feedback.status_code, 200)
        history = self.client.get("/api/history", params={"class_name": "plastic"}).json()
        self.assertEqual(history["items"][0]["feedback_correct_class"], "metal")
        analytics = self.client.get("/api/analytics/dashboard").json()
        self.assertEqual(analytics["total_predictions"], 1)
        self.assertEqual(analytics["feedback_metrics"]["disagreed_count"], 1)
        for path in ("/api/history/export", "/api/analytics/errors/export"):
            export = self.client.get(path)
            self.assertEqual(export.status_code, 200)
            self.assertIn("text/csv", export.headers["content-type"])
            self.assertIn("sample.png", export.text)

    def test_download_route_and_batch_rejection_are_distinct_from_bad_input(self):
        self.use_model_fixture()
        download = io.BytesIO(self.picture[1])
        download.headers = {"Content-Type": "image/png"}
        with patch.object(main.urllib.request, "urlopen", return_value=download) as request:
            response = self.client.post("/api/predict/url?include_gradcam=false", json={
                "image_url": "https://example.com/sample.png",
            })
        request.assert_called_once()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["filename"], "sample.png")

        with patch.object(main, "detect_non_waste_or_ood", return_value={
            "is_waste_detected": False, "rejection_reason": "No waste visible.",
        }):
            response = self.client.post("/api/predict/batch", files=[
                ("files", self.picture), ("files", ("invalid.png", b"invalid", "image/png")),
            ])
        self.assertEqual(response.status_code, 200, response.text)
        batch = response.json()
        self.assertFalse(batch["items"][0]["result"]["is_waste_detected"])
        self.assertFalse(batch["items"][1]["success"])
        self.assertEqual(batch["total"], 2)

    def test_litter_report_keeps_photo_without_classifier(self):
        response = self.client.post("/api/litter-reports", files={"file": self.picture}, data={
            "latitude": "10.77", "longitude": "106.70", "description": "Temporary test report",
        })
        self.assertEqual(response.status_code, 200, response.text)
        report_id = response.json()["report_id"]
        reports = self.client.get("/api/litter-reports").json()
        item = next(report for report in reports if report["id"] == report_id)
        self.assertTrue((item["image_base64"] or "").startswith("data:image/jpeg;base64,"))
        encoded = item["image_base64"].split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as thumbnail:
            self.assertEqual(thumbnail.size, self.image.size)
        self.assertEqual(item["detected_waste_classes"], [])

    def test_centers_can_filter_by_city_and_material(self):
        response = self.client.get("/api/recycling-centers", params={"city": "Hà Nội", "material": "plastic"})
        self.assertEqual(response.status_code, 200)
        centers = response.json()
        self.assertTrue(centers)
        self.assertTrue(all(center["city"] == "Hà Nội" and "plastic" in center["accepted_materials"]
                            for center in centers))
