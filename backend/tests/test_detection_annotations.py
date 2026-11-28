import base64
import io
import unittest

from PIL import Image
from backend.app.detector import draw_detection_annotations

class DetectionAnnotationTest(unittest.TestCase):
    def test_ellipse_follows_detected_box(self):
        img = Image.new("RGB", (320, 240), "white")
        objects = [{"bbox": [60, 60, 260, 200], "index": 1, "label_vi": "Nhựa",
                    "classifier_confidence": 0.9}]
        uri = draw_detection_annotations(img, objects)
        self.assertTrue(uri.startswith("data:image/jpeg;base64,"))
        result = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")
        def red(x, y):
            r, g, b = result.getpixel((x, y))
            return r > 150 and r > g * 1.5 and r > b * 1.5
        self.assertTrue(red(160, 200), "ellipse bottom edge should be visible")
        self.assertFalse(red(62, 198), "bounding box corner should remain unmarked")
        self.assertTrue(red(60, 130), "ellipse side should be visible")

if __name__ == "__main__":
    unittest.main()
