"""
Regression tests for Grad-CAM spatial alignment and outside-crop masking.
Verifies that activation heatmaps correctly map to the cropped region of the original
image and that unexamined peripheral regions are NOT deceptively tinted with activation colors.
"""

import io
import base64
import unittest
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from backend.app.gradcam import (
    generate_gradcam_overlay,
    compute_crop_coordinates,
    align_cam_to_original,
    _jet_colormap,
)


class DummyModel(nn.Module):
    """Minimal dummy model mimicking MobileNetV3 structure for Grad-CAM tests."""
    def __init__(self):
        super().__init__()
        # features[-1] acts as the target layer
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(32, 6)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def decode_data_uri_image(data_uri: str) -> Image.Image:
    """Decodes a base64 Data URI string into a PIL Image."""
    header, b64_data = data_uri.split(",", 1)
    img_bytes = base64.b64decode(b64_data)
    return Image.open(io.BytesIO(img_bytes))


class TestGradCAMSpatialAlignment(unittest.TestCase):
    """Test suite ensuring accurate spatial registration of Grad-CAM heatmaps."""

    def test_compute_crop_coordinates_square(self):
        """Square 500x500: Resized to 256x256, center cropped to 224x224."""
        cl, ct, cw, ch, rw, rh = compute_crop_coordinates(500, 500, resize_size=256, crop_size=224)
        self.assertEqual((rw, rh), (256, 256))
        self.assertEqual((cw, ch), (224, 224))
        self.assertEqual((cl, ct), (16, 16))

    def test_compute_crop_coordinates_landscape(self):
        """Landscape 800x400: Resized to 512x256, center cropped horizontally."""
        cl, ct, cw, ch, rw, rh = compute_crop_coordinates(800, 400, resize_size=256, crop_size=224)
        self.assertEqual((rw, rh), (512, 256))
        self.assertEqual((cw, ch), (224, 224))
        self.assertEqual((cl, ct), (144, 16))

    def test_compute_crop_coordinates_portrait(self):
        """Portrait 400x800: Resized to 256x512, center cropped vertically."""
        cl, ct, cw, ch, rw, rh = compute_crop_coordinates(400, 800, resize_size=256, crop_size=224)
        self.assertEqual((rw, rh), (256, 512))
        self.assertEqual((cw, ch), (224, 224))
        self.assertEqual((cl, ct), (16, 144))

    def test_align_cam_landscape_peak_preservation(self):
        """
        In an 800x400 image, an activation at crop coordinate (16, 16)
        must map back to physical coordinate (250, 50) within 2px tolerance.
        (Previously, naive resizing mapped it to (57, 29), an error of ~193px).
        """
        orig_w, orig_h = 800, 400
        cam_2d = np.zeros((224, 224), dtype=np.float32)
        # Synthetic activation peak at (y=16, x=16) in crop
        cam_2d[16, 16] = 1.0

        aligned_cam = align_cam_to_original(cam_2d, orig_w, orig_h)
        self.assertEqual(aligned_cam.shape, (orig_h, orig_w))

        peak_y, peak_x = np.unravel_index(np.argmax(aligned_cam), aligned_cam.shape)
        expected_x, expected_y = 250, 50

        self.assertAlmostEqual(peak_x, expected_x, delta=2,
                               msg=f"Peak X {peak_x} does not match physical feature X {expected_x}")
        self.assertAlmostEqual(peak_y, expected_y, delta=2,
                               msg=f"Peak Y {peak_y} does not match physical feature Y {expected_y}")

    def test_align_cam_portrait_peak_preservation(self):
        """
        In a 400x800 image, an activation at crop coordinate (16, 16)
        must map back to physical coordinate (50, 250) within 2px tolerance.
        (Previously, naive resizing mapped it to (29, 57), an error of ~193px).
        """
        orig_w, orig_h = 400, 800
        cam_2d = np.zeros((224, 224), dtype=np.float32)
        cam_2d[16, 16] = 1.0

        aligned_cam = align_cam_to_original(cam_2d, orig_w, orig_h)
        self.assertEqual(aligned_cam.shape, (orig_h, orig_w))

        peak_y, peak_x = np.unravel_index(np.argmax(aligned_cam), aligned_cam.shape)
        expected_x, expected_y = 50, 250

        self.assertAlmostEqual(peak_x, expected_x, delta=2,
                               msg=f"Peak X {peak_x} does not match physical feature X {expected_x}")
        self.assertAlmostEqual(peak_y, expected_y, delta=2,
                               msg=f"Peak Y {peak_y} does not match physical feature Y {expected_y}")

    def test_align_cam_square_peak_preservation(self):
        """
        In a 500x500 image, an activation at crop coordinate (16, 16)
        must map back to physical coordinate (63, 63) within 2px tolerance.
        """
        orig_w, orig_h = 500, 500
        cam_2d = np.zeros((224, 224), dtype=np.float32)
        cam_2d[16, 16] = 1.0

        aligned_cam = align_cam_to_original(cam_2d, orig_w, orig_h)
        self.assertEqual(aligned_cam.shape, (orig_h, orig_w))

        peak_y, peak_x = np.unravel_index(np.argmax(aligned_cam), aligned_cam.shape)
        expected_x, expected_y = 63, 63

        self.assertAlmostEqual(peak_x, expected_x, delta=2)
        self.assertAlmostEqual(peak_y, expected_y, delta=2)

    def test_generate_gradcam_overlay_contract(self):
        """End-to-end verification of generate_gradcam_overlay return format."""
        model = DummyModel()
        model.eval()

        input_tensor = torch.randn(1, 3, 224, 224)
        orig_img = Image.new("RGB", (640, 480), color=(128, 128, 128))

        overlay_b64, heatmap_b64 = generate_gradcam_overlay(
            model=model,
            input_tensor=input_tensor,
            class_idx=1,
            original_pil_img=orig_img,
            alpha=0.45
        )

        self.assertIsNotNone(overlay_b64)
        self.assertIsNotNone(heatmap_b64)
        self.assertTrue(overlay_b64.startswith("data:image/jpeg;base64,"))
        self.assertTrue(heatmap_b64.startswith("data:image/png;base64,"))

    # =========================================================================
    # Corrective Tests for F-01 & F-02: Outside-Crop Neutrality and Transparency
    # =========================================================================

    def test_outside_crop_overlay_neutrality_landscape(self):
        """
        Landscape (800x400): Crop evaluated by model is [225..575, 25..375].
        Pixels outside this crop (e.g., at x=50, y=200) must remain identical
        to the original image (within JPEG compression tolerance of 3 levels).
        """
        model = DummyModel().eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        base_color = (180, 150, 120)
        orig_img = Image.new("RGB", (800, 400), color=base_color)

        overlay_b64, _ = generate_gradcam_overlay(
            model=model, input_tensor=input_tensor, class_idx=0, original_pil_img=orig_img, alpha=0.45
        )

        overlay_img = decode_data_uri_image(overlay_b64)
        # Point far outside crop in landscape mode (x=50 is well outside [225..575])
        outside_pixel = overlay_img.getpixel((50, 200))

        for c_out, c_base in zip(outside_pixel, base_color):
            self.assertAlmostEqual(
                c_out, c_base, delta=4,
                msg=f"Outside-crop pixel {outside_pixel} was altered from original base {base_color}"
            )

    def test_outside_crop_overlay_neutrality_portrait(self):
        """
        Portrait (400x800): Crop evaluated by model is [25..375, 225..575].
        Pixels outside this crop (e.g., at x=200, y=50) must remain identical
        to the original image.
        """
        model = DummyModel().eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        base_color = (130, 160, 190)
        orig_img = Image.new("RGB", (400, 800), color=base_color)

        overlay_b64, _ = generate_gradcam_overlay(
            model=model, input_tensor=input_tensor, class_idx=0, original_pil_img=orig_img, alpha=0.45
        )

        overlay_img = decode_data_uri_image(overlay_b64)
        outside_pixel = overlay_img.getpixel((200, 50))

        for c_out, c_base in zip(outside_pixel, base_color):
            self.assertAlmostEqual(
                c_out, c_base, delta=4,
                msg=f"Portrait outside-crop pixel {outside_pixel} was altered from original base {base_color}"
            )

    def test_outside_crop_overlay_neutrality_square(self):
        """
        Square (500x500): Crop evaluated is [31..469, 31..469].
        Pixels outside (e.g., at x=10, y=10) must remain identical to the original image.
        """
        model = DummyModel().eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        base_color = (210, 210, 210)
        orig_img = Image.new("RGB", (500, 500), color=base_color)

        overlay_b64, _ = generate_gradcam_overlay(
            model=model, input_tensor=input_tensor, class_idx=0, original_pil_img=orig_img, alpha=0.45
        )

        overlay_img = decode_data_uri_image(overlay_b64)
        outside_pixel = overlay_img.getpixel((10, 10))

        for c_out, c_base in zip(outside_pixel, base_color):
            self.assertAlmostEqual(
                c_out, c_base, delta=4,
                msg=f"Square outside-crop pixel {outside_pixel} was altered from original base {base_color}"
            )

    def test_standalone_heatmap_transparency_landscape(self):
        """
        Standalone heatmap PNG must be in RGBA mode.
        Pixels outside the evaluated crop must have alpha == 0 (fully transparent).
        Pixels inside the evaluated crop must have alpha == 255 (visible).
        """
        model = DummyModel().eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        orig_img = Image.new("RGB", (800, 400), color=(128, 128, 128))

        _, heatmap_b64 = generate_gradcam_overlay(
            model=model, input_tensor=input_tensor, class_idx=0, original_pil_img=orig_img
        )

        heatmap_img = decode_data_uri_image(heatmap_b64)
        self.assertEqual(heatmap_img.mode, "RGBA", "Heatmap PNG must have an RGBA alpha channel")

        # Outside crop (x=50, y=200): alpha must be 0
        outside_pixel = heatmap_img.getpixel((50, 200))
        self.assertEqual(outside_pixel[3], 0, f"Expected alpha=0 outside crop, got {outside_pixel[3]}")

        # Inside crop (x=400, y=200): alpha must be 255
        inside_pixel = heatmap_img.getpixel((400, 200))
        self.assertEqual(inside_pixel[3], 255, f"Expected alpha=255 inside crop, got {inside_pixel[3]}")

    def test_standalone_heatmap_transparency_portrait(self):
        """Standalone heatmap in portrait mode must have alpha=0 outside and alpha=255 inside."""
        model = DummyModel().eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        orig_img = Image.new("RGB", (400, 800), color=(128, 128, 128))

        _, heatmap_b64 = generate_gradcam_overlay(
            model=model, input_tensor=input_tensor, class_idx=0, original_pil_img=orig_img
        )

        heatmap_img = decode_data_uri_image(heatmap_b64)
        self.assertEqual(heatmap_img.mode, "RGBA")

        # Outside crop (x=200, y=50): alpha must be 0
        outside_pixel = heatmap_img.getpixel((200, 50))
        self.assertEqual(outside_pixel[3], 0)

        # Inside crop (x=200, y=400): alpha must be 255
        inside_pixel = heatmap_img.getpixel((200, 400))
        self.assertEqual(inside_pixel[3], 255)

    def test_inside_crop_overlay_blending_respects_alpha(self):
        """
        Verifies that inside the crop, overlay blending actually alters the original
        pixel by blending the heatmap with the specified alpha.
        """
        model = DummyModel().eval()
        input_tensor = torch.randn(1, 3, 224, 224)
        base_color = (255, 255, 255) # Pure white
        orig_img = Image.new("RGB", (500, 500), color=base_color)

        overlay_b64, _ = generate_gradcam_overlay(
            model=model, input_tensor=input_tensor, class_idx=0, original_pil_img=orig_img, alpha=0.5
        )

        overlay_img = decode_data_uri_image(overlay_b64)
        center_pixel = overlay_img.getpixel((250, 250))
        # Heatmap will have non-white color, so blended center pixel must differ from pure white
        self.assertTrue(
            center_pixel[0] < 250 or center_pixel[1] < 250 or center_pixel[2] < 250,
            f"Expected center pixel to be blended, but was {center_pixel}"
        )


if __name__ == "__main__":
    unittest.main()
