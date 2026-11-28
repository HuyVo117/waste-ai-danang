"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Module for MobileNetV3-Large.

Implements Explainable AI (XAI) to highlight the discriminative image regions
used by the deep neural network to make waste classification decisions.
Operates purely with PyTorch, NumPy, and Pillow (no OpenCV or Matplotlib dependencies).
"""

import base64
import io
import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger("waste_recognition_gradcam")


def _jet_colormap(gray_values: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi mảng giá trị độ sáng 2D (0.0 đến 1.0) thành ảnh RGB 3D
    sử dụng bảng màu Jet colormap (tính toán thuần NumPy không cần OpenCV/Matplotlib).
    Jet: Xanh lam (thấp) -> Lục (trung bình) -> Vàng -> Đỏ (cao).
    """
    val = np.clip(gray_values, 0.0, 1.0)
    
    r = np.clip(1.5 - np.abs(4.0 * val - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * val - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * val - 1.0), 0.0, 1.0)
    
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return rgb.astype(np.uint8)


class GradCAM:
    """
    Lớp tính toán Grad-CAM cho mạng nơ-ron MobileNetV3.
    Mặc định gắn hook vào tầng Conv cuối cùng của backbone: model.features[-1].
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or model.features[-1]
        
        self.gradients = None
        self.activations = None
        self.handlers = []

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        # grad_out[0] có shape: (batch_size, channels, H, W)
        self.gradients = grad_out[0].detach()

    def register_hooks(self):
        self.handlers.append(self.target_layer.register_forward_hook(self._forward_hook))
        self.handlers.append(self.target_layer.register_full_backward_hook(self._backward_hook))

    def remove_hooks(self):
        for h in self.handlers:
            h.remove()
        self.handlers.clear()

    def compute_cam(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Tính toán ma trận kích hoạt Grad-CAM 2D chuẩn hóa trong khoảng [0, 1].
        """
        self.register_hooks()
        try:
            # Bật gradient để có thể backward
            with torch.enable_grad():
                tensor_clone = input_tensor.clone().requires_grad_(True)
                logits = self.model(tensor_clone)
                
                score = logits[0, class_idx]
                self.model.zero_grad()
                score.backward()

            if self.gradients is None or self.activations is None:
                raise RuntimeError("Grad-CAM hooks failed to capture gradients or activations.")

            # Global Average Pooling trên gradients để tính trọng số alpha
            # gradients: (1, C, H, W) -> weights: (1, C, 1, 1)
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

            # Tổng có trọng số của các bản đồ kích hoạt: (1, 1, H, W)
            cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
            cam = F.relu(cam)  # Chỉ giữ các đặc trưng đóng góp tích cực

            # Nội suy song tuyến tính (Bilinear interpolation) lên kích thước input tensor
            input_h, input_w = input_tensor.shape[2], input_tensor.shape[3]
            cam = F.interpolate(cam, size=(input_h, input_w), mode="bilinear", align_corners=False)

            cam = cam.squeeze().cpu().numpy()
            
            # Chuẩn hóa về [0, 1]
            cam_min, cam_max = cam.min(), cam.max()
            if cam_max - cam_min > 1e-7:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)

            return cam
        finally:
            self.remove_hooks()


def compute_crop_coordinates(
    orig_w: int,
    orig_h: int,
    resize_size: int = 256,
    crop_size: int = 224
) -> Tuple[int, int, int, int, int, int]:
    """
    Calculates the exact intermediate resized dimensions and center crop box
    used by torchvision.transforms: Resize(resize_size) -> CenterCrop(crop_size).

    Returns:
        (crop_left, crop_top, crop_width, crop_height, resized_w, resized_h)
    """
    if orig_w < orig_h:
        resized_w = resize_size
        resized_h = int(resize_size * orig_h / orig_w)
    else:
        resized_h = resize_size
        resized_w = int(resize_size * orig_w / orig_h)

    crop_top = int(round((resized_h - crop_size) / 2.0))
    crop_left = int(round((resized_w - crop_size) / 2.0))
    return crop_left, crop_top, crop_size, crop_size, resized_w, resized_h


def compute_crop_mask(
    orig_w: int,
    orig_h: int,
    resize_size: int = 256,
    crop_size: int = 224
) -> Image.Image:
    """
    Tạo mặt nạ nhị phân (PIL mode 'L') theo kích thước ảnh gốc:
    - Giá trị 255: Vùng cắt trung tâm (vùng mô hình thực sự đánh giá).
    - Giá trị 0: Ngoài vùng cắt (vùng bị loại bỏ, mô hình không xử lý).
    """
    cl, ct, cw, ch, rw, rh = compute_crop_coordinates(
        orig_w, orig_h, resize_size=resize_size, crop_size=crop_size
    )
    mask_res = np.zeros((rh, rw), dtype=np.uint8)
    mask_res[ct : ct + ch, cl : cl + cw] = 255
    return Image.fromarray(mask_res).resize((orig_w, orig_h), resample=Image.Resampling.NEAREST)


def align_cam_to_original(
    cam_2d: np.ndarray,
    orig_w: int,
    orig_h: int,
    resize_size: int = 256,
    crop_size: int = 224
) -> np.ndarray:
    """
    Maps the 2D Grad-CAM crop matrix back to the full original image frame,
    preserving spatial geometry and aspect ratio.
    """
    cl, ct, cw, ch, rw, rh = compute_crop_coordinates(
        orig_w, orig_h, resize_size=resize_size, crop_size=crop_size
    )

    # Place the crop CAM inside the resized-canvas coordinate space
    full_cam_resized = np.zeros((rh, rw), dtype=np.float32)
    full_cam_resized[ct : ct + ch, cl : cl + cw] = cam_2d

    # Scale resized canvas back to original dimensions using Bilinear interpolation
    cam_pil = Image.fromarray(full_cam_resized)
    aligned_cam_pil = cam_pil.resize((orig_w, orig_h), resample=Image.Resampling.BILINEAR)
    return np.array(aligned_cam_pil, dtype=np.float32)


def generate_gradcam_overlay(
    model: nn.Module,
    input_tensor: torch.Tensor,
    class_idx: int,
    original_pil_img: Image.Image,
    alpha: float = 0.45,
    resize_size: int = 256,
    crop_size: int = 224
) -> Tuple[Optional[str], Optional[str]]:
    """
    Sinh hình ảnh trực quan hóa Grad-CAM cho ảnh đầu vào:
    - overlay_base64: Ảnh gốc có phủ lớp nhiệt Grad-CAM mờ (alpha blend) CHỈ trong vùng cắt
    - heatmap_base64: Bản đồ nhiệt RGBA trong suốt ngoài vùng cắt
    
    Được căn chỉnh chính xác theo vùng cắt của mô hình, không làm méo tỷ lệ khung hình.
    Trả về định dạng Data URI: "data:image/jpeg;base64,..." và "data:image/png;base64,..."
    """
    try:
        gradcam = GradCAM(model)
        cam_2d = gradcam.compute_cam(input_tensor, class_idx)

        orig_w, orig_h = original_pil_img.size

        # Căn chỉnh ma trận kích hoạt về tọa độ ảnh gốc
        aligned_cam = align_cam_to_original(
            cam_2d, orig_w, orig_h, resize_size=resize_size, crop_size=crop_size
        )

        # 1. Tạo Heatmap Jet RGB từ ma trận đã căn chỉnh
        heatmap_rgb = _jet_colormap(aligned_cam)
        heatmap_pil = Image.fromarray(heatmap_rgb)

        # 2. Tạo mặt nạ vùng cắt (255 trong vùng đánh giá, 0 ngoài vùng bị cắt)
        crop_mask = compute_crop_mask(
            orig_w, orig_h, resize_size=resize_size, crop_size=crop_size
        )

        # 3. Blend với ảnh gốc: chỉ áp dụng lớp phủ bên trong vùng cắt
        base_rgb = original_pil_img.convert("RGB")
        blended_full = Image.blend(base_rgb, heatmap_pil, alpha=alpha)
        overlay_pil = Image.composite(blended_full, base_rgb, crop_mask)

        # 4. Mã hóa base64 overlay (JPEG)
        overlay_buf = io.BytesIO()
        overlay_pil.save(overlay_buf, format="JPEG", quality=85)
        overlay_b64 = "data:image/jpeg;base64," + base64.b64encode(overlay_buf.getvalue()).decode("utf-8")

        # 5. Mã hóa base64 heatmap độc lập dạng RGBA với nền trong suốt bên ngoài vùng cắt
        heatmap_rgba = heatmap_pil.convert("RGBA")
        heatmap_rgba.putalpha(crop_mask)
        heatmap_buf = io.BytesIO()
        heatmap_rgba.save(heatmap_buf, format="PNG")
        heatmap_b64 = "data:image/png;base64," + base64.b64encode(heatmap_buf.getvalue()).decode("utf-8")

        return overlay_b64, heatmap_b64
    except Exception as e:
        logger.warning(f"Grad-CAM generation failed: {e}", exc_info=True)
        return None, None

