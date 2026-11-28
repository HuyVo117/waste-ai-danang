"""
Multi-Object Waste Detection and Two-Stage Classification Module.

Stage 1: Object Proposal & Localization using SSDLite320-MobileNetV3.
- Detects candidate objects and locations [x1, y1, x2, y2].
- Filters out non-waste entities (people, pets, furniture, vehicles).
- Applies class-agnostic Non-Maximum Suppression (NMS) to eliminate duplicate overlapping bounding boxes.

Stage 2: Fine-Grained Waste Classification using MobileNetV3-Large (mobilenetv3_best.pth).
- Safely crops each detected bounding box with margin padding and image boundary clamping.
- Classifies each crop into the project's 6 canonical waste categories:
  plastic, paper, metal, glass, organic, other.
- Keeps detector confidence and classifier confidence strictly separated.

Stage 3: High-Contrast Visual Annotation.
- Renders red ellipses (#ef4444) over detected bounding boxes with scalable stroke width.
- Generates index tags (#1, #2...) and dual-language labels.
- Encodes the annotated image to Base64 JPEG.
"""

import io
import os
import base64
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from PIL import Image, ImageDraw, ImageFont
from backend.app.knowledge_base import get_disposal_guidance
from backend.app.recognition_policy import NON_WASTE_CLASS, classify_waste_logits
import numpy as np
import torch
import torch.nn as nn
import torchvision.models.detection as detection_models
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torchvision.ops as ops

logger = logging.getLogger("waste_recognition_detector")

# Default Confidence Thresholds
DEFAULT_DETECTOR_SCORE_THRESH = float(os.getenv("DETECTOR_SCORE_THRESH", "0.10"))
DEFAULT_NMS_IOU_THRESH = float(os.getenv("DETECTOR_NMS_IOU_THRESH", "0.38"))
DEFAULT_CLASSIFIER_CONF_THRESH = float(os.getenv("CLASSIFIER_CONF_THRESH", "0.35"))
MIXED_SCENE_WASTE_CONFIDENCE = 0.65
CROP_PADDING_RATIO = float(os.getenv("CROP_PADDING_RATIO", "0.06"))
MIN_CROP_DIMENSION = int(os.getenv("MIN_CROP_DIMENSION", "16"))
MAX_DETECTED_OBJECTS = int(os.getenv("MAX_DETECTED_OBJECTS", "35"))

# Candidate COCO categories that represent potential recyclable or disposable waste
COCO_WASTE_CANDIDATES = {
    # Beverage & Food Containers
    "bottle": "Chai / Lọ",
    "wine glass": "Ly / Cốc thủy tinh",
    "cup": "Cốc / Ly",
    "bowl": "Tô / Bát",
    "fork": "Nĩa",
    "knife": "Dao",
    "spoon": "Muỗng / Thìa",
    # Organic / Food Waste
    "banana": "Chuối / Vỏ chuối",
    "apple": "Táo",
    "sandwich": "Bánh mì / Thức ăn thừa",
    "orange": "Cam / Vỏ cam",
    "broccoli": "Rau súp lơ",
    "carrot": "Cà rốt",
    "hot dog": "Xúc xích / Thức ăn",
    "pizza": "Bánh pizza",
    "donut": "Bánh ngọt",
    "cake": "Bánh kem",
    # Paper & Packaging
    "book": "Sách / Giấy / Báo",
    # Other potential waste / recyclables
    "scissors": "Kéo kim loại",
    "vase": "Bình / Lọ hoa",
    "toothbrush": "Bàn chải",
    "cell phone": "Điện thoại cũ (Rác điện tử)",
    "mouse": "Chuột máy tính cũ (Rác điện tử)",
    "remote": "Điều khiển từ xa (Rác điện tử)",
    "keyboard": "Bàn phím cũ (Rác điện tử)",
    "backpack": "Ba lô cũ (Vải)",
    "handbag": "Túi xách cũ",
    "suitcase": "Vali cũ",
    "boat": "Khung / Vỏ kim loại phế liệu",
    # Packaging / Wrappings / Containers frequently appearing in dense litter
    "umbrella": "Ô / Dù cũ",
    "sports ball": "Bóng / Phế phẩm cao su",
    "frisbee": "Đĩa nhựa / Vỏ nhựa",
    "potted plant": "Chậu cây / Vỏ chậu",
}

# Explicit Non-Waste COCO categories (suppressed from waste classification)
COCO_NON_WASTE_CLASSES = {
    # People
    "person",
    # Animals / Pets
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    # Vehicles
    "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    # Furniture & Fixtures
    "chair", "couch", "bed", "dining table", "toilet", "sink", "refrigerator", "oven", "toaster", "microwave",
    # Outdoor / Infrastructure
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench"
}

_detector_model: Optional[nn.Module] = None
_coco_categories: Optional[List[str]] = None


def get_detector_model(device: torch.device) -> Tuple[nn.Module, List[str]]:
    """Lazily loads the SSDLite320-MobileNetV3 detector model using official weights."""
    global _detector_model, _coco_categories
    if _detector_model is not None and _coco_categories is not None:
        return _detector_model, _coco_categories

    logger.info("Initializing SSDLite320-MobileNetV3 object detector...")
    weights = detection_models.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    _coco_categories = weights.meta["categories"]
    
    # Load model
    model = detection_models.ssdlite320_mobilenet_v3_large(weights=weights)
    model.to(device)
    model.eval()
    _detector_model = model
    logger.info(f"SSDLite320 detector loaded successfully on device: {device}")
    return _detector_model, _coco_categories


def extract_safe_crop(
    image: Image.Image,
    box: List[float],
    padding_ratio: float = CROP_PADDING_RATIO
) -> Optional[Image.Image]:
    """
    Safely crops an image within bounding box coordinates [x1, y1, x2, y2],
    applying safety padding and clamping to image boundaries.
    """
    width, height = image.size
    x1, y1, x2, y2 = box

    w = x2 - x1
    h = y2 - y1

    if w < MIN_CROP_DIMENSION or h < MIN_CROP_DIMENSION:
        return None

    # Apply padding
    pad_w = w * padding_ratio
    pad_h = h * padding_ratio

    px1 = max(0, int(round(x1 - pad_w)))
    py1 = max(0, int(round(y1 - pad_h)))
    px2 = min(width, int(round(x2 + pad_w)))
    py2 = min(height, int(round(y2 + pad_h)))

    if (px2 - px1) < MIN_CROP_DIMENSION or (py2 - py1) < MIN_CROP_DIMENSION:
        return None

    return image.crop((px1, py1, px2, py2))


def draw_detection_annotations(
    image: Image.Image,
    detected_objects: List[Dict[str, Any]],
    box_color: str = "#ef4444"
) -> str:
    """
    Draws red ellipses around detected regions and labeled badges on the image.
    Returns Base64 encoded JPEG data URI.
    """
    annotated = image.copy().convert("RGB")
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size

    # Dynamic line width based on image dimensions
    line_width = max(3, int(min(w, h) / 180))
    font_size = max(13, int(min(w, h) / 36))

    # Try loading a system TrueType font, otherwise fallback to default
    font = None
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    for item in detected_objects:
        box = item["bbox"]
        idx = item["index"]
        waste_label_vi = item.get("label_vi", item.get("waste_class", "Rác"))
        class_conf = item["classifier_confidence"]
        
        x1, y1, x2, y2 = box

        # 1. Draw an ellipse using the detected bounding box as its extent.
        draw.ellipse([x1, y1, x2, y2], outline=box_color, width=line_width)

        # 2. Text badge string: "#1 Nhựa | 98%"
        badge_text = f"#{idx} {waste_label_vi} ({class_conf * 100:.0f}%)"

        # Calculate text bounding box
        try:
            bbox_text = draw.textbbox((x1, y1), badge_text, font=font)
            text_w = bbox_text[2] - bbox_text[0]
            text_h = bbox_text[3] - bbox_text[1]
        except Exception:
            text_w = len(badge_text) * (font_size * 0.6)
            text_h = font_size

        pad = 4
        # Determine badge placement (prefer above the box if room, else inside)
        if y1 - (text_h + pad * 2) >= 0:
            bg_y1 = y1 - (text_h + pad * 2)
            bg_y2 = y1
        else:
            bg_y1 = y1
            bg_y2 = y1 + text_h + pad * 2

        bg_x1 = max(0, x1)
        bg_x2 = min(w, bg_x1 + text_w + pad * 2)

        # Draw red badge background
        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=box_color)

        # Draw badge text in white
        draw.text((bg_x1 + pad, bg_y1 + pad), badge_text, fill="#ffffff", font=font)

    # Export to Base64 JPEG
    buffer = io.BytesIO()
    annotated.save(buffer, format="JPEG", quality=90)
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def detect_and_classify_multiple_objects(
    image: Image.Image,
    classifier_model: nn.Module,
    classifier_transform: transforms.Compose,
    target_classes: List[str],
    recommendations_db: Dict[str, Dict[str, Any]],
    device: torch.device,
    detector_score_thresh: float = DEFAULT_DETECTOR_SCORE_THRESH,
    nms_iou_thresh: float = DEFAULT_NMS_IOU_THRESH,
    classifier_conf_thresh: float = DEFAULT_CLASSIFIER_CONF_THRESH
) -> Dict[str, Any]:
    """
    Main pipeline for multi-object detection and two-stage classification with
    Multi-Scale Slicing Inference (SAHI pattern):
    1. Multi-scale sliced candidate proposal extraction across full image + overlapping quadrants.
    2. Identifies non-waste objects (people, animals, furniture).
    3. Performs class-agnostic NMS to eliminate overlapping proposals.
    4. Crops candidate waste boxes with padding & clamping.
    5. Feeds crops into MobileNetV3-Large classifier.
    6. Annotates original image and aggregates category statistics.
    """
    img_rgb = image.convert("RGB")
    width, height = img_rgb.size

    # Load detector
    detector, coco_cats = get_detector_model(device)

    # Multi-Scale Slicing Setup (Full image + 5 overlapping sub-quadrants when resolution permits)
    # Allows SSDLite320 to resolve small, crushed, or clustered items in dense piles
    patches = [(0, 0, width, height)]
    if width >= 360 and height >= 270:
        patches.append((0, 0, int(width * 0.58), int(height * 0.58)))
        patches.append((int(width * 0.42), 0, width, int(height * 0.58)))
        patches.append((0, int(height * 0.42), int(width * 0.58), height))
        patches.append((int(width * 0.42), int(height * 0.42), width, height))
        patches.append((int(width * 0.22), int(height * 0.22), int(width * 0.78), int(height * 0.78)))

    detected_non_waste: List[Dict[str, Any]] = []
    candidate_boxes_list: List[torch.Tensor] = []
    candidate_scores_list: List[torch.Tensor] = []
    candidate_labels_list: List[str] = []

    effective_score_thresh = max(0.08, float(detector_score_thresh))

    for sx1, sy1, sx2, sy2 in patches:
        patch_img = img_rgb.crop((sx1, sy1, sx2, sy2))
        patch_tensor = TF.to_tensor(patch_img).to(device)

        with torch.inference_mode():
            detections = detector([patch_tensor])[0]

        raw_boxes = detections["boxes"]
        raw_scores = detections["scores"]
        raw_labels = detections["labels"]

        score_mask = raw_scores >= effective_score_thresh
        p_boxes = raw_boxes[score_mask]
        p_scores = raw_scores[score_mask]
        p_labels = raw_labels[score_mask]

        for box, score, label_idx in zip(p_boxes, p_scores, p_labels):
            cat_name = coco_cats[label_idx.item()]
            score_val = float(score.item())

            # Translate patch coordinates back to global image coordinates
            gx1 = max(0.0, min(float(width), box[0].item() + sx1))
            gy1 = max(0.0, min(float(height), box[1].item() + sy1))
            gx2 = max(0.0, min(float(width), box[2].item() + sx1))
            gy2 = max(0.0, min(float(height), box[3].item() + sy1))

            if (gx2 - gx1) < MIN_CROP_DIMENSION or (gy2 - gy1) < MIN_CROP_DIMENSION:
                continue

            global_box = torch.tensor([gx1, gy1, gx2, gy2], device=device)

            if cat_name in COCO_NON_WASTE_CLASSES and score_val >= 0.35:
                # Add non-waste if not duplicate
                is_dup_nw = any(
                    abs(nw["bbox"][0] - gx1) < 15 and abs(nw["bbox"][1] - gy1) < 15
                    for nw in detected_non_waste
                )
                if not is_dup_nw:
                    detected_non_waste.append({
                        "class_name": cat_name,
                        "detector_confidence": round(score_val, 4),
                        "bbox": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)]
                    })
            elif cat_name in COCO_WASTE_CANDIDATES:
                candidate_boxes_list.append(global_box)
                candidate_scores_list.append(score)
                candidate_labels_list.append(cat_name)

    # Check if real non-waste entities like person or pets are present
    has_person_or_animal = any(
        obj["class_name"] in {"person", "cat", "dog", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
        for obj in detected_non_waste
    )

    # If no candidate waste proposals found
    rejection_threshold = getattr(classifier_model, "waste_reject_threshold", 0.5)
    if not candidate_boxes_list:
        scene_rejected = False
        # Check image texture/variance to avoid triggering on blank/uniform images
        img_variance = float(np.std(np.array(img_rgb)))
        if not has_person_or_animal and img_variance > 25.0:
            # Fallback: check if the overall scene is bulk/scrapyard waste
            try:
                full_tensor = classifier_transform(img_rgb).unsqueeze(0).to(device)
                with torch.inference_mode():
                    full_logits = classifier_model(full_tensor)
                    output = classify_waste_logits(full_logits, target_classes, rejection_threshold)
                if output is None:
                    scene_rejected = True
                else:
                    waste_logits, waste_labels = output
                    full_probs = torch.softmax(waste_logits, dim=1)[0].cpu().numpy()
                    scene_pred_idx = int(full_probs.argmax())
                    scene_class = waste_labels[scene_pred_idx]
                    scene_conf = float(full_probs[scene_pred_idx])
                
                if output is not None and scene_conf >= 0.40:
                    scene_box = [10.0, 10.0, float(width - 10), float(height - 10)]
                    scene_label_vi = f"{scene_class.capitalize()} (Bãi/Đống phế liệu tổng thể)"
                    if scene_class == "metal":
                        scene_label_vi = "Kim loại (Bãi phế liệu sắt thép)"
                    elif scene_class == "other":
                        scene_label_vi = "Rác tổng hợp / Bãi phế liệu hỗn hợp"
                    elif scene_class == "plastic":
                        scene_label_vi = "Nhựa (Cụm rác thải nhựa quy mô lớn)"
                    
                    recom = get_disposal_guidance(scene_class, detected_object="Bãi phế liệu quy mô lớn")
                    
                    scene_object = {
                        "index": 1,
                        "bbox": scene_box,
                        "bbox_normalized": [
                            round(scene_box[0] / width, 4),
                            round(scene_box[1] / height, 4),
                            round(scene_box[2] / width, 4),
                            round(scene_box[3] / height, 4)
                        ],
                        "detector_label": "bulk_waste_scene",
                        "detector_label_vi": "Cảnh bãi rác / Phế liệu tổng thể",
                        "detector_confidence": round(scene_conf, 4),
                        "waste_class": scene_class,
                        "label_vi": scene_label_vi,
                        "classifier_confidence": round(scene_conf, 4),
                        "probabilities": {cls_name: round(float(p), 4) for cls_name, p in zip(waste_labels, full_probs)},
                        "confidence_source": "scene_level_classifier_fallback",
                        "recommendation": recom
                    }
                    
                    annotated_base64 = draw_detection_annotations(img_rgb, [scene_object])
                    cat_counts = {c: 0 for c in waste_labels}
                    cat_counts[scene_class] = 1
                    
                    return {
                        "total_objects": 1,
                        "objects": [scene_object],
                        "category_counts": cat_counts,
                        "has_non_waste": False,
                        "non_waste_objects": [],
                        "annotated_image": annotated_base64,
                        "image_dimensions": {"width": width, "height": height},
                        "scene_fallback_applied": True,
                        "scene_note": "Phát hiện cụm phế liệu / bãi rác quy mô lớn (Bulk Scrapyard Scene)."
                    }
            except Exception as e:
                logger.warning(f"Scene-level fallback failed: {e}")

        return {
            "total_objects": 0,
            "objects": [],
            "category_counts": {c: 0 for c in target_classes if c != NON_WASTE_CLASS},
            "has_non_waste": scene_rejected or bool(detected_non_waste),
            "non_waste_objects": detected_non_waste,
            "annotated_image": None,
            "image_dimensions": {"width": width, "height": height}
        }

    # Stack candidate tensors
    t_boxes = torch.stack(candidate_boxes_list)
    t_scores = torch.stack(candidate_scores_list)

    # Non-Maximum Suppression (NMS) to eliminate duplicate bounding boxes across slices
    keep_indices = ops.nms(t_boxes, t_scores, nms_iou_thresh)

    confirmed_candidates: List[Dict[str, Any]] = []
    mixed_scene_candidates: List[Dict[str, Any]] = []
    learned_rejection = NON_WASTE_CLASS in target_classes
    temperature = getattr(classifier_model, "waste_temperature", 1.0)

    for k_idx in keep_indices:
        i = k_idx.item()
        box = t_boxes[i].cpu().numpy().tolist()
        det_score = float(t_scores[i].item())
        coco_label = candidate_labels_list[i]
        coco_label_vi = COCO_WASTE_CANDIDATES.get(coco_label, coco_label)

        # 1. Extract crop from original un-resized image with margin padding
        crop = extract_safe_crop(img_rgb, box, padding_ratio=CROP_PADDING_RATIO)
        if crop is None:
            continue

        # 2. Classify crop with fine-tuned MobileNetV3-Large
        crop_tensor = classifier_transform(crop).unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = classifier_model(crop_tensor)
            output = classify_waste_logits(logits, target_classes, rejection_threshold)
        if output is None:
            detected_non_waste.append({
                "class_name": NON_WASTE_CLASS,
                "detector_confidence": det_score,
                "bbox": box,
            })
            continue
        waste_logits, waste_labels = output
        probs = torch.softmax(waste_logits, dim=1)[0].cpu().numpy()

        pred_idx = int(probs.argmax())
        waste_class = waste_labels[pred_idx]
        class_conf = float(probs[pred_idx])

        # Filter out crops where classifier confidence is unreliably low
        if class_conf < classifier_conf_thresh:
            continue

        # Retrieve verified guidance from Knowledge Base with object detection cues
        recom = get_disposal_guidance(
            waste_class=waste_class,
            detected_object=coco_label,
            is_uncertain=(class_conf < MIXED_SCENE_WASTE_CONFIDENCE)
        )
        label_vi = recom.get("label_vi", waste_class.capitalize())

        # Build detected item record
        obj_item = {
            "bbox": [round(float(c), 1) for c in box],
            "bbox_normalized": [
                round(box[0] / width, 4),
                round(box[1] / height, 4),
                round(box[2] / width, 4),
                round(box[3] / height, 4)
            ],
            "detector_label": coco_label,
            "detector_label_vi": coco_label_vi,
            "detector_confidence": round(det_score, 4),
            "waste_class": waste_class,
            "label_vi": label_vi,
            "classifier_confidence": round(class_conf, 4),
            "probabilities": {cls_name: round(float(p), 4) for cls_name, p in zip(waste_labels, probs)},
            "recommendation": {
                "bin": recom.get("bin", "Thùng rác phân loại"),
                "bin_color": recom.get("bin_color", "#10b981"),
                "special_destination": recom.get("special_destination"),
                "guidance": recom.get("guidance", ""),
                "preparation_requirements": recom.get("preparation_requirements", []),
                "tips": recom.get("tips", [])[:2],
                "source": recom.get("source"),
                "last_verified": recom.get("last_verified")
            }
        }
        confirmed_candidates.append(obj_item)
        if learned_rejection and float((waste_logits / temperature).softmax(dim=1)[0, pred_idx]) >= MIXED_SCENE_WASTE_CONFIDENCE:
            mixed_scene_candidates.append(obj_item)

    # Sort confirmed items by combination of classifier confidence and detector confidence
    if learned_rejection and detected_non_waste:
        confirmed_candidates = mixed_scene_candidates
    confirmed_candidates.sort(key=lambda x: (x["classifier_confidence"] * 0.7 + x["detector_confidence"] * 0.3), reverse=True)

    # Cap to MAX_DETECTED_OBJECTS to keep rendering responsive and clutter-free
    final_objects = confirmed_candidates[:MAX_DETECTED_OBJECTS]

    # Assign sequential 1-based indexes and count categories
    category_counts: Dict[str, int] = {c: 0 for c in target_classes if c != NON_WASTE_CLASS}
    for idx, obj in enumerate(final_objects, 1):
        obj["index"] = idx
        w_cls = obj["waste_class"]
        category_counts[w_cls] = category_counts.get(w_cls, 0) + 1

    # Render annotations
    annotated_uri = None
    if final_objects:
        annotated_uri = draw_detection_annotations(img_rgb, final_objects, box_color="#ef4444")

    return {
        "total_objects": len(final_objects),
        "objects": final_objects,
        "category_counts": category_counts,
        "has_non_waste": len(detected_non_waste) > 0,
        "non_waste_objects": detected_non_waste,
        "annotated_image": annotated_uri,
        "image_dimensions": {"width": width, "height": height}
    }

