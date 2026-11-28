from backend.app.knowledge_base import RECOMMENDATIONS_FROM_KB as RECOMMENDATIONS, get_disposal_guidance
import base64
import csv
import hashlib
import io
import json
import logging
import os
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from fastapi import FastAPI, File, UploadFile, HTTPException, status, Query, Body, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

from backend.app.database import (
    init_db,
    save_prediction_record,
    get_history_records,
    get_history_record_by_id,
    delete_history_record_by_id,
    clear_all_history,
    get_history_statistics,
    get_analytics_summary,
    save_user_feedback,
    get_all_history_for_export,
    get_error_cases_for_export,
    create_litter_report,
    get_litter_reports,
    get_litter_report_by_id,
    update_litter_report_status,
    upvote_litter_report,
    get_litter_reports_stats
)
from backend.app.gradcam import generate_gradcam_overlay
from backend.app.recognition_policy import NON_WASTE_CLASS, classify_waste_logits
from backend.app.non_waste_detector import detect_non_waste_or_ood
from backend.app.detector import detect_and_classify_multiple_objects
from backend.app.news_crawler import sync_litter_news_and_social

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("waste_recognition_backend")

# Constraints
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Vietnamese Waste Disposal Knowledge Base (Decoupled from model)
# Loaded from backend/app/waste_disposal_kb.json via backend/app/knowledge_base.py
# All entries backed by official legal regulations (Law on Env Protection 2020 & TCVN).

# Cấu hình ngưỡng tin cậy (Uncertainty Threshold)
DEFAULT_UNCERTAINTY_THRESHOLD = 0.65
UNCERTAINTY_THRESHOLD = float(os.getenv("UNCERTAIN_CONFIDENCE_THRESHOLD", str(DEFAULT_UNCERTAINTY_THRESHOLD)))
DEFAULT_TOP2_MARGIN_THRESHOLD = 0.15
TOP2_MARGIN_THRESHOLD = float(os.getenv("TOP2_MARGIN_THRESHOLD", str(DEFAULT_TOP2_MARGIN_THRESHOLD)))
DEFAULT_CALIBRATION_TEMPERATURE = 1.6366

def validate_calibration_temperature(env_val: Optional[str] = None) -> float:
    """
    Validates CALIBRATION_TEMPERATURE configuration strictly:
    - Absent or empty string: returns verified default 1.6366.
    - Explicitly set: must parse as finite positive float (T > 0).
    - Rejects 0, negative, NaN, inf, -inf, non-numeric with ValueError.
    """
    raw = os.getenv("CALIBRATION_TEMPERATURE") if env_val is None else env_val
    if raw is None or raw.strip() == "":
        return DEFAULT_CALIBRATION_TEMPERATURE

    try:
        val = float(raw)
    except (ValueError, TypeError) as err:
        raise ValueError(
            f"Invalid CALIBRATION_TEMPERATURE configuration: '{raw}'. "
            f"Temperature must be a valid finite float greater than 0."
        ) from err

    import math
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"Invalid CALIBRATION_TEMPERATURE configuration: {val}. "
            f"Temperature must be a strictly positive finite float (T > 0)."
        )
    return val

CALIBRATION_TEMPERATURE = validate_calibration_temperature()

# Cấu hình ngưỡng kiểm tra chất lượng hình ảnh
MIN_IMAGE_DIMENSION = int(os.getenv("MIN_IMAGE_DIMENSION", "64"))
REJECT_DARK_BRIGHTNESS = float(os.getenv("REJECT_DARK_BRIGHTNESS", "6.0"))
REJECT_BRIGHT_BRIGHTNESS = float(os.getenv("REJECT_BRIGHT_BRIGHTNESS", "252.0"))

WARN_LOW_RES_DIMENSION = int(os.getenv("WARN_LOW_RES_DIMENSION", "160"))
WARN_DARK_BRIGHTNESS = float(os.getenv("WARN_DARK_BRIGHTNESS", "40.0"))
WARN_BRIGHT_BRIGHTNESS = float(os.getenv("WARN_BRIGHT_BRIGHTNESS", "230.0"))
WARN_BLUR_SHARPNESS = float(os.getenv("WARN_BLUR_SHARPNESS", "45.0"))


# =============================================================================
# Pydantic Schemas
# =============================================================================

class CombustibilityInfo(BaseModel):
    is_combustible: bool
    status: str
    badge_color: str
    analysis: str
    warning: Optional[str] = None

class RecyclabilityInfo(BaseModel):
    level: str
    difficulty_score: str
    badge_color: str
    analysis: str
    economic_value: Optional[str] = None

class RecommendationInfo(BaseModel):
    label_vi: str
    bin: str
    bin_color: str
    guidance: str
    tips: List[str]
    combustibility: Optional[CombustibilityInfo] = None
    recyclability: Optional[RecyclabilityInfo] = None
    processing_steps: Optional[List[str]] = None
    environmental_impact: Optional[Dict[str, str]] = None
    preparation_requirements: Optional[List[str]] = None
    special_destination: Optional[str] = None
    jurisdiction: Optional[str] = None
    source: Optional[str] = None
    last_verified: Optional[str] = None
    mixed_material_notes: Optional[str] = None
    disclaimer: Optional[str] = None

class TopPredictionItem(BaseModel):
    class_name: str = Field(..., description="Mã định danh lớp rác thải (vd: plastic, paper, metal, glass, organic, other)")
    label_vi: str = Field(..., description="Tên hiển thị tiếng Việt của danh mục")
    probability: float = Field(..., description="Xác suất phân loại Softmax của lớp (0.0 đến 1.0)")

class ImageQualityInfo(BaseModel):
    is_acceptable: bool = Field(default=True, description="Ảnh đáp ứng đủ điều kiện chất lượng để suy luận")
    has_warnings: bool = Field(default=False, description="Có cảnh báo về chất lượng ánh sáng, độ phân giải hoặc độ nét")
    brightness_score: float = Field(..., description="Độ sáng trung bình của ảnh (thang đo 0 đến 255)")
    sharpness_score: float = Field(..., description="Độ sắc nét ước tính qua phương sai Laplacian (càng cao càng sắc nét)")
    warnings: List[str] = Field(default_factory=list, description="Danh sách các lưu ý cải thiện chất lượng ảnh")

class PredictionResponse(BaseModel):
    success: bool = True
    mock: bool = False
    record_id: Optional[int] = Field(default=None, description="Mã định danh bản ghi lịch sử trong SQLite")
    predicted_class: str
    label_vi: str
    confidence: float
    calibrated_confidence: Optional[float] = Field(default=None, description="Độ tin cậy sau hiệu chuẩn nhiệt độ theo checkpoint")
    probabilities: Dict[str, float]
    top_predictions: List[TopPredictionItem] = Field(default_factory=list, description="Top-3 lớp có xác suất cao nhất")
    is_uncertain: bool = Field(default=False, description="Cảnh báo độ tin cậy thấp nếu confidence < ngưỡng cài đặt")
    uncertainty_threshold: float = Field(default=DEFAULT_UNCERTAINTY_THRESHOLD, description="Ngưỡng tin cậy đang áp dụng")
    uncertainty_note: Optional[str] = Field(default=None, description="Khuyến nghị cho người dùng khi ảnh có độ tin cậy thấp")
    quality_assessment: Optional[ImageQualityInfo] = Field(default=None, description="Kết quả đánh giá chất lượng kỹ thuật ảnh")
    recommendation: RecommendationInfo
    filename: str
    content_type: str
    image_size_bytes: int
    image_dimensions: Dict[str, int]
    image_format: str
    gradcam_overlay: Optional[str] = Field(default=None, description="Ảnh trực quan hóa Grad-CAM (XAI) Data URI Base64")
    gradcam_heatmap: Optional[str] = Field(default=None, description="Bản đồ nhiệt Grad-CAM độc lập Data URI Base64")
    is_waste_detected: bool = Field(default=True, description="Đánh giá ảnh có chứa rác thải hợp lệ hay không")
    detection_status: str = Field(default="valid_waste", description="Trạng thái phát hiện: valid_waste, person_detected, pet_detected, furniture_detected, scenery_detected, uncertain")
    rejection_reason: Optional[str] = Field(default=None, description="Lý do từ chối nếu phát hiện ảnh không phải rác")
    suggested_action: Optional[str] = Field(default=None, description="Hướng dẫn chụp lại ảnh cho người dùng")

class ImageUrlRequest(BaseModel):
    image_url: str = Field(..., description="Đường dẫn URL công khai của hình ảnh rác thải cần phân loại")

class BatchPredictionItem(BaseModel):
    filename: str
    success: bool
    result: Optional[PredictionResponse] = None
    error: Optional[str] = None


class DetectedObjectItem(BaseModel):
    index: int
    bbox: List[float] = Field(..., description="Tọa độ pixel [x1, y1, x2, y2]")
    bbox_normalized: List[float] = Field(..., description="Tọa độ chuẩn hóa [x1/W, y1/H, x2/W, y2/H]")
    detector_label: str = Field(..., description="Nhãn định vị COCO gốc")
    detector_label_vi: str = Field(..., description="Tên đối tượng tiếng Việt")
    detector_confidence: float = Field(..., description="Độ tin cậy của detector (0.0 - 1.0)")
    waste_class: str = Field(..., description="Nhóm rác phân loại 6 lớp")
    label_vi: str = Field(..., description="Tên danh mục rác tiếng Việt")
    classifier_confidence: float = Field(..., description="Độ tin cậy của MobileNetV3 classifier (0.0 - 1.0)")
    probabilities: Dict[str, float] = Field(..., description="Phân bố xác suất 6 lớp")
    recommendation: Dict[str, Any] = Field(..., description="Hướng dẫn bỏ rác")

class NonWasteDetectedItem(BaseModel):
    class_name: str
    detector_confidence: float
    bbox: List[float]

class MultiObjectDetectionResponse(BaseModel):
    success: bool = True
    total_objects: int = Field(..., description="Tổng số vật thể rác thải được phát hiện")
    objects: List[DetectedObjectItem] = Field(default_factory=list, description="Danh sách chi tiết các vật thể rác")
    category_counts: Dict[str, int] = Field(..., description="Thống kê số lượng theo 6 nhóm rác thải")
    has_non_waste: bool = Field(default=False, description="Có phát hiện vật thể không phải rác (người, nội thất...)")
    non_waste_objects: List[NonWasteDetectedItem] = Field(default_factory=list)
    annotated_image: Optional[str] = Field(default=None, description="Ảnh đã vẽ bounding box màu đỏ (Data URI Base64)")
    image_dimensions: Dict[str, int]
    processing_time_ms: Optional[float] = None
    filename: str

class BatchPredictionResponse(BaseModel):
    total: int
    successful: int
    failed: int
    items: List[BatchPredictionItem]

class FeedbackRequest(BaseModel):
    feedback_status: str = Field("correct", description="Trạng thái đánh giá: 'correct' (Đúng), 'incorrect' (Sai), 'uncertain' (Không chắc chắn)")
    is_correct: Optional[bool] = Field(None, description="Tương thích ngược: True nếu đúng, False nếu sai")
    correct_class: Optional[str] = Field(None, description="Nhãn đúng thực tế nếu người dùng sửa lại")
    note: Optional[str] = Field(None, description="Góp ý hoặc mô tả thêm từ người dùng")

class FeedbackResponse(BaseModel):
    success: bool = True
    message: str
    record_id: int

class HistoryRecordItem(BaseModel):
    id: int
    created_at: str
    filename: str
    predicted_class: str
    label_vi: str
    confidence: float
    is_uncertain: bool
    uncertainty_note: Optional[str] = None
    probabilities: Optional[Dict[str, float]] = None
    top_predictions: Optional[List[TopPredictionItem]] = None
    quality_assessment: Optional[ImageQualityInfo] = None
    recommendation: Optional[RecommendationInfo] = None
    image_dimensions: Optional[Dict[str, int]] = None
    image_format: Optional[str] = None
    image_size_bytes: Optional[int] = None
    feedback_is_correct: Optional[bool] = None
    feedback_status: Optional[str] = None
    feedback_correct_class: Optional[str] = None
    feedback_note: Optional[str] = None
    feedback_at: Optional[str] = None
    is_waste_detected: Optional[bool] = None
    detection_status: Optional[str] = None
    rejection_reason: Optional[str] = None

class HistoryListResponse(BaseModel):
    items: List[HistoryRecordItem]
    total: int
    page: int
    page_size: int
    total_pages: int

class HistoryDeleteResponse(BaseModel):
    success: bool = True
    message: str
    deleted_id: Optional[int] = None
    deleted_count: Optional[int] = None

class HistoryStatsResponse(BaseModel):
    total_predictions: int
    uncertain_predictions: int
    class_counts: Dict[str, int]

# Schemas for Analytics Dashboard
class ClassDistributionItem(BaseModel):
    class_name: str
    label_vi: str
    count: int
    percentage: float
    avg_confidence: float

class ConfidenceBucketItem(BaseModel):
    range_key: str
    label: str
    count: int
    percentage: float

class DailyTrendItem(BaseModel):
    date: str
    count: int

class WeeklyTrendItem(BaseModel):
    week: str
    count: int

class QualityMetricsSummary(BaseModel):
    images_with_warnings: int
    clean_images_count: int
    warning_rate_percentage: float

class FeedbackMetricsSummary(BaseModel):
    total_feedbacks: int
    agreed_count: int
    disagreed_count: int
    uncertain_feedback_count: int
    accuracy_rate: float

class FilterAppliedInfo(BaseModel):
    start_date: Optional[str] = None
    end_date: Optional[str] = None

class DashboardAnalyticsResponse(BaseModel):
    total_predictions: int
    average_confidence: float
    uncertain_count: int
    uncertain_percentage: float
    most_frequent_class: Optional[ClassDistributionItem] = None
    class_distribution: List[ClassDistributionItem]
    confidence_buckets: List[ConfidenceBucketItem]
    daily_trends: List[DailyTrendItem]
    weekly_trends: List[WeeklyTrendItem]
    quality_metrics: QualityMetricsSummary
    feedback_metrics: Optional[FeedbackMetricsSummary] = None
    error_cases: List[HistoryRecordItem] = Field(default_factory=list)
    recent_records: List[HistoryRecordItem]
    filter_applied: FilterAppliedInfo
    disclaimer: str = (
        "Lưu ý: Số lần nhận diện phản ánh lượt suy luận của mô hình AI, "
        "không đồng nghĩa với khối lượng rác thực tế đã được thu gom hay tái chế."
    )

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    ai_model_loaded: bool
    device: str
    model_architecture: str
    checkpoint_loaded: bool
    target_classes: List[str]
    uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD
    error: Optional[str] = None

class RecyclingCenterItem(BaseModel):
    id: int
    name: str
    city: str
    district: str
    address: str
    accepted_materials: List[str]
    contact: Optional[str] = None
    opening_hours: Optional[str] = None
    notes: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    maps_url: Optional[str] = None


# =============================================================================
# Utility Functions
# =============================================================================

def find_checkpoint_path() -> Path:
    """Tìm đường dẫn tệp checkpoint từ project root hoặc thư mục làm việc."""
    root_candidate = Path(__file__).resolve().parent.parent.parent / "checkpoints" / "mobilenetv3_best.pth"
    if root_candidate.exists():
        return root_candidate
    
    cwd_candidate = Path.cwd() / "checkpoints" / "mobilenetv3_best.pth"
    if cwd_candidate.exists():
        return cwd_candidate

    return root_candidate


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device):
    """Nạp trọng số MobileNetV3-Large từ checkpoint đã huấn luyện."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found at: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    target_classes = checkpoint.get("target_classes", ["plastic", "paper", "metal", "glass", "organic", "other", "medical"])

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(target_classes))

    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict)
    policy = checkpoint.get("recognition_policy", {})
    model.waste_reject_threshold = float(policy.get("reject_threshold", 0.5))
    if not 0 < model.waste_reject_threshold <= 1:
        raise ValueError("Checkpoint rejection threshold must be in (0, 1]")
    model.waste_temperature = validate_calibration_temperature(
        str(policy["temperature"]) if "temperature" in policy and not os.getenv("CALIBRATION_TEMPERATURE") else None
    )
    model.to(device)
    model.eval()

    logger.info(
        f"Checkpoint loaded successfully from '{ckpt_path.name}'. Device: {device}, Classes: {target_classes}"
    )
    return model, target_classes


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Quản lý vòng đời FastAPI: Nạp mô hình AI một lần duy nhất lúc khởi động."""
    logger.info("Starting up FastAPI application...")

    try:
        init_db()
    except Exception as db_init_err:
        logger.error(f"Failed to initialize SQLite database: {db_init_err}", exc_info=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    app.state.device = str(device)
    app.state.model = None
    app.state.classes = ["plastic", "paper", "metal", "glass", "organic", "other", "medical"]
    app.state.model_loaded = False
    app.state.model_error = None
    app.state.checkpoint_sha256 = None

    app.state.transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    ckpt_path = find_checkpoint_path()
    try:
        model, classes = load_model_from_checkpoint(ckpt_path, device)
        app.state.model = model
        app.state.classes = classes
        app.state.checkpoint_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        app.state.model_loaded = True

        dummy_input = torch.zeros(1, 3, 224, 224, device=device)
        with torch.inference_mode():
            _ = model(dummy_input)
        logger.info("AI model inference engine warmed up and ready.")
    except Exception as e:
        logger.error(f"Failed to load AI model checkpoint from {ckpt_path}: {e}", exc_info=True)
        app.state.model_loaded = False
        app.state.model_error = str(e)

    yield

    logger.info("Shutting down FastAPI application...")
    if app.state.model is not None:
        del app.state.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


app = FastAPI(
    title="AI-Based Waste Recognition & Recycling Recommendation API",
    description="Backend API for waste classification, Grad-CAM XAI, combustibility & recyclability analysis.",
    version="0.4.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, summary="Service & Model Health Check")
async def health_check():
    """Kiểm tra tình trạng hoạt động của backend service và trạng thái nạp mô hình AI."""
    is_loaded = getattr(app.state, "model_loaded", False)
    status_str = "ok" if is_loaded else "degraded"
    
    return HealthResponse(
        status=status_str,
        service="waste-recognition-backend",
        version="0.4.0",
        ai_model_loaded=is_loaded,
        device=getattr(app.state, "device", "unknown"),
        model_architecture="mobilenet_v3_large",
        checkpoint_loaded=is_loaded,
        target_classes=[name for name in getattr(app.state, "classes", []) if name != NON_WASTE_CLASS],
        uncertainty_threshold=UNCERTAINTY_THRESHOLD,
        error=getattr(app.state, "model_error", None)
    )


def assess_image_quality(img: Image.Image) -> Tuple[bool, Optional[str], ImageQualityInfo]:
    """Đánh giá chất lượng kỹ thuật của ảnh đầu vào trước khi đưa vào mạng nơ-ron."""
    width, height = img.size
    min_dim = min(width, height)

    if min_dim < MIN_IMAGE_DIMENSION:
        return (
            False,
            f"Kích thước ảnh quá nhỏ ({width} × {height} px). "
            f"Độ phân giải tối thiểu hợp lệ là {MIN_IMAGE_DIMENSION} × {MIN_IMAGE_DIMENSION} px.",
            ImageQualityInfo(
                is_acceptable=False,
                has_warnings=True,
                brightness_score=0.0,
                sharpness_score=0.0,
                warnings=["Kích thước ảnh dưới ngưỡng tối thiểu"]
            )
        )

    gray = img.convert("L")
    gray_arr = np.array(gray, dtype=np.float32)
    brightness = float(np.mean(gray_arr))

    if brightness < REJECT_DARK_BRIGHTNESS:
        return (
            False,
            f"Ảnh quá tối hoặc gần như đen hoàn toàn (độ sáng: {brightness:.1f}/255). "
            "Không thể quan sát vật thể rác thải. Vui lòng chụp lại nơi có đủ ánh sáng.",
            ImageQualityInfo(
                is_acceptable=False,
                has_warnings=True,
                brightness_score=round(brightness, 1),
                sharpness_score=0.0,
                warnings=["Ảnh tối đen hoàn toàn"]
            )
        )

    if brightness > REJECT_BRIGHT_BRIGHTNESS:
        return (
            False,
            f"Ảnh bị cháy sáng hoặc trắng xóa hoàn toàn (độ sáng: {brightness:.1f}/255). "
            "Không thể nhận diện chi tiết vật thể. Vui lòng chụp lại giảm bớt ánh sáng chói.",
            ImageQualityInfo(
                is_acceptable=False,
                has_warnings=True,
                brightness_score=round(brightness, 1),
                sharpness_score=0.0,
                warnings=["Ảnh cháy sáng hoàn toàn"]
            )
        )

    if gray_arr.shape[0] > 4 and gray_arr.shape[1] > 4:
        laplacian = (
            gray_arr[:-2, 1:-1] + gray_arr[2:, 1:-1] +
            gray_arr[1:-1, :-2] + gray_arr[1:-1, 2:] -
            4 * gray_arr[1:-1, 1:-1]
        )
        sharpness = float(np.var(laplacian))
    else:
        sharpness = 0.0

    warnings: List[str] = []

    if min_dim < WARN_LOW_RES_DIMENSION:
        warnings.append(
            f"Độ phân giải ảnh tương đối nhỏ ({width} × {height} px). "
            f"Khuyến nghị tải ảnh từ {WARN_LOW_RES_DIMENSION}px trở lên để mô hình nhận diện rõ chi tiết."
        )

    if brightness < WARN_DARK_BRIGHTNESS:
        warnings.append(
            f"Ảnh chụp trong điều kiện thiếu sáng (độ sáng: {brightness:.1f}/255). "
            "Khuyến nghị bật đèn flash hoặc chụp ở nơi có ánh sáng tốt hơn."
        )
    elif brightness > WARN_BRIGHT_BRIGHTNESS:
        warnings.append(
            f"Ảnh có độ sáng rất cao / có thể bị chói lóa (độ sáng: {brightness:.1f}/255). "
            "Khuyến nghị tránh chụp ngược sáng hoặc bóng đèn chiếu thẳng."
        )

    if sharpness < WARN_BLUR_SHARPNESS:
        warnings.append(
            f"Ảnh có dấu hiệu bị mờ hoặc mất nét (độ sắc nét: {sharpness:.1f}). "
            "Khuyến nghị giữ chắc tay và lấy nét rõ vào vật thể khi chụp."
        )

    quality_info = ImageQualityInfo(
        is_acceptable=True,
        has_warnings=len(warnings) > 0,
        brightness_score=round(brightness, 1),
        sharpness_score=round(sharpness, 1),
        warnings=warnings
    )

    return (True, None, quality_info)


def process_waste_image_bytes(
    contents: bytes,
    filename: str,
    content_type: Optional[str] = None,
    include_gradcam: bool = True
) -> PredictionResponse:
    """Hàm xử lý suy luận rác thải cốt lõi kèm phân tích thuộc tính cháy & tái chế."""
    if not getattr(app.state, "model_loaded", False) or app.state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI inference engine is unavailable or failed to load. Please check server logs."
        )

    file_size = len(contents)
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp ảnh tải lên rỗng (0 bytes)."
        )

    if file_size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Dung lượng tệp vượt quá giới hạn cho phép {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB."
        )

    try:
        image_stream = io.BytesIO(contents)
        pil_image = Image.open(image_stream)
        pil_image.verify()
        img_format = pil_image.format
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Tệp '{filename}' không phải là hình ảnh hợp lệ hoặc bị hỏng."
        )

    if not img_format or img_format.upper() not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng ảnh '{img_format}' không được hỗ trợ. Hỗ trợ: JPEG, PNG, WebP."
        )

    image_stream.seek(0)
    with Image.open(image_stream) as img:
        img_dimensions = {"width": img.width, "height": img.height}
        rgb_image = img.convert("RGB")

        is_valid, reject_reason, quality_info = assess_image_quality(rgb_image)
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=reject_reason
            )

        tensor_input = app.state.transform(rgb_image).unsqueeze(0)

    device = torch.device(app.state.device)
    tensor_input = tensor_input.to(device)
    model = app.state.model
    model_classes = app.state.classes
    classes = [name for name in model_classes if name != NON_WASTE_CLASS]

    def infer():
        try:
            with torch.inference_mode():
                return model(tensor_input)
        except Exception as error:
            logger.error("Error during model inference: %s", error, exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Đã xảy ra lỗi trong quá trình suy luận mô hình AI."
            ) from error

    waste_logits = None
    if NON_WASTE_CLASS in model_classes:
        output = classify_waste_logits(infer(), model_classes, getattr(model, "waste_reject_threshold", 0.5))
        ood_info = {
            "is_waste_detected": output is not None,
            "detection_status": "non_waste_detected",
            "rejection_reason": "Ảnh có vẻ nằm ngoài các nhóm rác hệ thống hỗ trợ.",
        }
        if output is not None:
            waste_logits, classes = output
    else:
        ood_info = detect_non_waste_or_ood(rgb_image, device)
    if not ood_info.get("is_waste_detected", True):
        det_status = ood_info.get("detection_status", "uncertain")
        rej_reason = ood_info.get("rejection_reason") or "Phát hiện đối tượng ngoại lai không phải rác thải sinh hoạt."
        sug_action = ood_info.get("suggested_action") or "Vui lòng chụp cận cảnh vật thể rác thải sinh hoạt (chai lọ, vỏ hộp, thức ăn thừa...)."
        predicted_class = "unsupported_non_waste"
        label_vi = "Không phải rác thải / Đối tượng ngoại lai"
        probabilities = {cls_name: 0.0 for cls_name in classes}
        top_predictions = []
        uncertainty_note = f"{rej_reason} {sug_action}"

        recommendation = RecommendationInfo(
            label_vi="Đối tượng không thuộc danh mục rác thải",
            bin="Không thuộc đối tượng phân loại",
            bin_color="#64748b",
            guidance=(
                f"Hệ thống phát hiện hình ảnh không phải là rác thải sinh hoạt ({det_status}). " 
                "Để đảm bảo an toàn và tính chính xác, hệ thống từ chối đưa ra hướng dẫn xử lý hoặc phân loại thùng rác cho người, " 
                "thú cưng hoặc đồ dùng gia đình. Vui lòng chỉ chụp cận cảnh một vật thể rác thải sinh hoạt."
            ),
            tips=[
                "Chụp cận cảnh món rác (chai, lon, vỏ hộp, thức ăn thừa...) chiếm ít nhất 50% khung hình.",
                "Tránh để người, khuôn mặt hoặc thú cưng lọt vào bức ảnh.",
                "Chụp trên nền đơn giản (mặt bàn sạch, sàn nhà) và đủ ánh sáng."
            ],
            combustibility=None,
            recyclability=None,
            processing_steps=None,
            environmental_impact=None
        )

        history_record_id = None
        try:
            saved_record = save_prediction_record({
                "filename": filename,
                "predicted_class": predicted_class,
                "label_vi": label_vi,
                "confidence": 0.0,
                "is_uncertain": True,
                "uncertainty_note": uncertainty_note,
                "probabilities": probabilities,
                "top_predictions": [],
                "quality_assessment": quality_info.model_dump() if quality_info else None,
                "recommendation": recommendation.model_dump(),
                "image_dimensions": img_dimensions,
                "image_format": img_format,
                "image_size_bytes": file_size,
                "is_waste_detected": False,
                "detection_status": det_status,
                "rejection_reason": rej_reason
            })
            history_record_id = saved_record.get("id")
        except Exception as db_save_err:
            logger.error(f"Failed to save OOD prediction record: {db_save_err}")

        return PredictionResponse(
            success=True,
            mock=False,
            record_id=history_record_id,
            predicted_class=predicted_class,
            label_vi=label_vi,
            confidence=0.0,
            probabilities=probabilities,
            top_predictions=[],
            is_uncertain=True,
            uncertainty_threshold=UNCERTAINTY_THRESHOLD,
            uncertainty_note=uncertainty_note,
            quality_assessment=quality_info,
            recommendation=recommendation,
            filename=filename,
            content_type=content_type or f"image/{img_format.lower()}",
            image_size_bytes=file_size,
            image_dimensions=img_dimensions,
            image_format=img_format,
            gradcam_overlay=None,
            gradcam_heatmap=None,
            is_waste_detected=False,
            detection_status=det_status,
            rejection_reason=rej_reason,
            suggested_action=sug_action
        )


    logits = waste_logits if waste_logits is not None else infer()
    probs = torch.softmax(logits, dim=1)[0]

    probs_list = probs.cpu().tolist()
    pred_idx = int(torch.argmax(probs).item())
    predicted_class = classes[pred_idx]
    confidence_raw_full = float(probs_list[pred_idx])
    confidence = round(confidence_raw_full, 4)

    model_temp = getattr(model, "waste_temperature", CALIBRATION_TEMPERATURE)
    if not isinstance(model_temp, (int, float)):
        model_temp = CALIBRATION_TEMPERATURE
    calibrated_logits = logits / model_temp
    calibrated_probs_t = torch.softmax(calibrated_logits, dim=1)[0]
    cal_probs_list = calibrated_probs_t.cpu().tolist()
    calibrated_confidence_full = float(cal_probs_list[pred_idx])
    calibrated_confidence = round(calibrated_confidence_full, 4)

    probabilities: Dict[str, float] = {}
    for i, cls_name in enumerate(classes):
        probabilities[cls_name] = round(float(probs_list[i]), 6)

    sorted_class_indices = sorted(range(len(classes)), key=lambda i: probs_list[i], reverse=True)
    top_predictions: List[TopPredictionItem] = []
    for idx in sorted_class_indices[:3]:
        c_name = classes[idx]
        c_rec = RECOMMENDATIONS.get(c_name, RECOMMENDATIONS["other"])
        top_predictions.append(
            TopPredictionItem(
                class_name=c_name,
                label_vi=c_rec["label_vi"],
                probability=round(probs_list[idx], 4)
            )
        )

    top1_idx = sorted_class_indices[0]
    top2_idx = sorted_class_indices[1] if len(sorted_class_indices) > 1 else top1_idx
    top1_prob = probs_list[top1_idx]
    top2_prob = probs_list[top2_idx] if len(sorted_class_indices) > 1 else 0.0
    raw_prob_gap = top1_prob - top2_prob

    # Full-precision calibrated margin
    top1_cal_full = cal_probs_list[top1_idx]
    top2_cal_full = cal_probs_list[top2_idx] if len(sorted_class_indices) > 1 else 0.0
    calibrated_prob_gap_full = top1_cal_full - top2_cal_full

    # Threshold evaluation on full-precision calibrated values
    is_low_conf = calibrated_confidence_full < UNCERTAINTY_THRESHOLD
    is_close_margin = calibrated_prob_gap_full < TOP2_MARGIN_THRESHOLD and len(classes) > 1
    is_uncertain = is_low_conf or is_close_margin
    uncertainty_note = None

    c1_name = classes[top1_idx]
    c2_name = classes[top2_idx]
    c1_lbl = RECOMMENDATIONS.get(c1_name, {}).get("label_vi", c1_name)
    c2_lbl = RECOMMENDATIONS.get(c2_name, {}).get("label_vi", c2_name)

    if is_close_margin and is_low_conf:
        uncertainty_note = (
            f"Độ tin cậy sau hiệu chuẩn ({calibrated_confidence_full * 100:.1f}%) thấp hơn ngưỡng an toàn ({UNCERTAINTY_THRESHOLD * 100:.0f}%), "
            f"đồng thời mô hình đang phân vân giữa hai nhóm: '{c1_lbl}' ({top1_cal_full * 100:.1f}%) và '{c2_lbl}' ({top2_cal_full * 100:.1f}%) "
            f"với độ chênh lệch chỉ {calibrated_prob_gap_full * 100:.1f}% (< {TOP2_MARGIN_THRESHOLD * 100:.0f}%). "
            "Vui lòng kiểm tra kỹ chất liệu thực tế của đồ vật hoặc chụp cận cảnh hơn."
        )
    elif is_close_margin:
        # Defensive fallback: Mathematically unreachable for valid normalized distributions under current
        # thresholds (tau_conf=0.65, tau_margin=0.15), but retained for defensive robustness.
        uncertainty_note = (
            f"Mô hình đang phân vân giữa hai nhóm: '{c1_lbl}' ({top1_cal_full * 100:.1f}%) và '{c2_lbl}' ({top2_cal_full * 100:.1f}%) "
            f"với độ chênh lệch xác suất hiệu chuẩn chỉ {calibrated_prob_gap_full * 100:.1f}% (< {TOP2_MARGIN_THRESHOLD * 100:.0f}%). "
            "Vui lòng kiểm tra kỹ chất liệu thực tế của đồ vật hoặc chụp cận cảnh hơn."
        )
    elif is_low_conf:
        uncertainty_note = (
            f"Độ tin cậy sau hiệu chuẩn ({calibrated_confidence_full * 100:.1f}%) thấp hơn ngưỡng an toàn ({UNCERTAINTY_THRESHOLD * 100:.0f}%). "
            "Hình ảnh có thể bị mờ, thiếu sáng, chụp góc nghiêng hoặc chứa nhiều vật liệu lẫn lộn. "
            "Khuyến nghị bạn kiểm tra lại hoặc chụp cận cảnh rõ nét hơn."
        )

    rec_data = get_disposal_guidance(
        waste_class=predicted_class,
        filename=filename,
        is_uncertain=is_uncertain,
        uncertainty_note=uncertainty_note
    )
    recommendation = RecommendationInfo(
        label_vi=rec_data["label_vi"],
        bin=rec_data["bin"],
        bin_color=rec_data["bin_color"],
        guidance=rec_data["guidance"],
        tips=rec_data["tips"],
        combustibility=CombustibilityInfo(**rec_data["combustibility"]) if rec_data.get("combustibility") else None,
        recyclability=RecyclabilityInfo(**rec_data["recyclability"]) if rec_data.get("recyclability") else None,
        processing_steps=rec_data.get("processing_steps"),
        environmental_impact=rec_data.get("environmental_impact"),
        preparation_requirements=rec_data.get("preparation_requirements"),
        special_destination=rec_data.get("special_destination"),
        jurisdiction=rec_data.get("jurisdiction"),
        source=rec_data.get("source"),
        last_verified=rec_data.get("last_verified"),
        mixed_material_notes=rec_data.get("mixed_material_notes"),
        disclaimer=rec_data.get("disclaimer")
    )

    gradcam_overlay_b64 = None
    gradcam_heatmap_b64 = None
    if include_gradcam:
        try:
            gradcam_overlay_b64, gradcam_heatmap_b64 = generate_gradcam_overlay(
                model=model,
                input_tensor=tensor_input,
                class_idx=model_classes.index(predicted_class),
                original_pil_img=rgb_image,
                alpha=0.45
            )
        except Exception as xai_err:
            logger.warning(f"Grad-CAM generation failed for '{filename}': {xai_err}")

    history_record_id: Optional[int] = None
    try:
        saved_record = save_prediction_record({
            "filename": filename,
            "predicted_class": predicted_class,
            "label_vi": rec_data["label_vi"],
            "confidence": round(confidence, 4),
            "is_uncertain": is_uncertain,
            "uncertainty_note": uncertainty_note,
            "probabilities": probabilities,
            "top_predictions": [item.model_dump() for item in top_predictions],
            "quality_assessment": quality_info.model_dump() if quality_info else None,
            "recommendation": recommendation.model_dump(),
            "image_dimensions": img_dimensions,
            "image_format": img_format,
            "image_size_bytes": file_size
        })
        history_record_id = saved_record.get("id")
    except Exception as db_save_err:
        logger.error(f"Failed to save prediction record to database: {db_save_err}", exc_info=True)

    return PredictionResponse(
        success=True,
        mock=False,
        record_id=history_record_id,
        predicted_class=predicted_class,
        label_vi=rec_data["label_vi"],
        confidence=round(confidence, 4),
        calibrated_confidence=calibrated_confidence,
        probabilities=probabilities,
        top_predictions=top_predictions,
        is_uncertain=is_uncertain,
        uncertainty_threshold=UNCERTAINTY_THRESHOLD,
        uncertainty_note=uncertainty_note,
        quality_assessment=quality_info,
        recommendation=recommendation,
        filename=filename,
        content_type=content_type or f"image/{img_format.lower()}",
        image_size_bytes=file_size,
        image_dimensions=img_dimensions,
        image_format=img_format,
        gradcam_overlay=gradcam_overlay_b64,
        gradcam_heatmap=gradcam_heatmap_b64,
        is_waste_detected=True,
        detection_status="valid_waste",
        rejection_reason=None,
        suggested_action=None
    )


# =============================================================================
# Prediction Endpoints
# =============================================================================

@app.post("/api/predict", response_model=PredictionResponse, summary="Classify Single Waste Image")
async def predict_waste(
    file: UploadFile = File(...),
    include_gradcam: bool = Query(True, description="Kèm bản đồ nhiệt giải thích Grad-CAM XAI")
):
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không có tệp ảnh nào được đính kèm."
        )

    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Lỗi khi đọc luồng tệp tải lên: {e}"
        )

    return process_waste_image_bytes(
        contents=contents,
        filename=file.filename,
        content_type=file.content_type,
        include_gradcam=include_gradcam
    )


@app.post("/api/predict/url", response_model=PredictionResponse, summary="Classify Waste from Public Image URL")
async def predict_waste_by_url(
    payload: ImageUrlRequest,
    include_gradcam: bool = Query(True, description="Kèm bản đồ nhiệt giải thích Grad-CAM XAI")
):
    url = payload.image_url.strip()
    parsed = urllib.parse.urlparse(url)
    if not parsed.scheme in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Đường dẫn URL không hợp lệ (phải bắt đầu bằng http:// hoặc https://)."
        )

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AIWasteClassifier/1.0"}
    req = urllib.request.Request(url, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=10.0) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Ảnh từ URL vượt quá dung lượng tối đa 10 MB."
                )
            contents = response.read(MAX_UPLOAD_SIZE_BYTES + 1)
            if len(contents) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Ảnh từ URL vượt quá dung lượng tối đa 10 MB."
                )
            content_type = response.headers.get("Content-Type", "image/jpeg")
    except HTTPException:
        raise
    except Exception as net_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Không thể tải ảnh từ URL cung cấp: {net_err}"
        )

    path_name = Path(parsed.path).name or "web_image.jpg"
    return process_waste_image_bytes(
        contents=contents,
        filename=path_name,
        content_type=content_type,
        include_gradcam=include_gradcam
    )


@app.post("/api/predict/batch", response_model=BatchPredictionResponse, summary="Batch Waste Classification")
async def predict_waste_batch(
    files: List[UploadFile] = File(...),
    include_gradcam: bool = Query(False, description="Tắt mặc định Grad-CAM trong batch để tối ưu tốc độ")
):
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Vui lòng cung cấp ít nhất 1 tệp ảnh để phân loại hàng loạt."
        )

    if len(files) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Số lượng ảnh trong 1 lần phân loại hàng loạt tối đa là 10 ảnh."
        )

    items: List[BatchPredictionItem] = []
    success_count = 0

    for file in files:
        try:
            contents = await file.read()
            res = process_waste_image_bytes(
                contents=contents,
                filename=file.filename or "unknown.jpg",
                content_type=file.content_type,
                include_gradcam=include_gradcam
            )
            items.append(BatchPredictionItem(filename=file.filename or "unknown.jpg", success=True, result=res))
            success_count += 1
        except HTTPException as he:
            items.append(BatchPredictionItem(filename=file.filename or "unknown.jpg", success=False, error=he.detail))
        except Exception as e:
            items.append(BatchPredictionItem(filename=file.filename or "unknown.jpg", success=False, error=str(e)))

    return BatchPredictionResponse(
        total=len(files),
        successful=success_count,
        failed=len(files) - success_count,
        items=items
    )



def process_multi_object_detection_bytes(
    contents: bytes,
    filename: str
) -> MultiObjectDetectionResponse:
    if not getattr(app.state, "model_loaded", False) or app.state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI inference engine is unavailable or failed to load. Please check server logs."
        )

    file_size = len(contents)
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp ảnh tải lên rỗng (0 bytes)."
        )

    if file_size > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Dung lượng tệp vượt quá giới hạn cho phép {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB."
        )

    try:
        image_stream = io.BytesIO(contents)
        pil_image = Image.open(image_stream)
        pil_image.verify()
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Tệp không phải định dạng hình ảnh hợp lệ: {e}"
        )

    image_stream.seek(0)
    pil_image = Image.open(image_stream).convert("RGB")

    import time
    t0 = time.time()
    device = torch.device(getattr(app.state, "device", "cpu"))

    try:
        det_res = detect_and_classify_multiple_objects(
            image=pil_image,
            classifier_model=app.state.model,
            classifier_transform=app.state.transform,
            target_classes=getattr(app.state, "classes", ["plastic", "paper", "metal", "glass", "organic", "other", "medical"]),
            recommendations_db=RECOMMENDATIONS,
            device=device
        )
    except Exception as det_err:
        logger.error(f"Error during multi-object detection pipeline: {det_err}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi trong quá trình xử lý phát hiện đa vật thể: {det_err}"
        )

    proc_time = round((time.time() - t0) * 1000, 2)

    return MultiObjectDetectionResponse(
        success=True,
        total_objects=det_res["total_objects"],
        objects=det_res["objects"],
        category_counts=det_res["category_counts"],
        has_non_waste=det_res["has_non_waste"],
        non_waste_objects=det_res["non_waste_objects"],
        annotated_image=det_res["annotated_image"],
        image_dimensions=det_res["image_dimensions"],
        processing_time_ms=proc_time,
        filename=filename
    )


@app.post("/api/detect", response_model=MultiObjectDetectionResponse, summary="Detect and Classify Multiple Waste Objects")
async def detect_multi_waste(
    file: UploadFile = File(...)
):
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không có tệp ảnh nào được đính kèm."
        )
    try:
        contents = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Lỗi khi đọc luồng tệp tải lên: {e}"
        )

    return process_multi_object_detection_bytes(
        contents=contents,
        filename=file.filename
    )


@app.post("/api/detect/url", response_model=MultiObjectDetectionResponse, summary="Detect and Classify Multiple Waste Objects from URL")
async def detect_multi_waste_url(
    payload: ImageUrlRequest
):
    url = payload.image_url.strip()
    parsed = urllib.parse.urlparse(url)
    if not parsed.scheme in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Đường dẫn URL không hợp lệ (phải bắt đầu bằng http:// hoặc https://)."
        )

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AIWasteClassifier/1.0"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as response:
            contents = response.read(MAX_UPLOAD_SIZE_BYTES + 1)
            if len(contents) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Ảnh từ URL vượt quá dung lượng tối đa 10 MB."
                )
    except Exception as net_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Không thể tải ảnh từ URL cung cấp: {net_err}"
        )

    path_name = Path(parsed.path).name or "web_image.jpg"
    return process_multi_object_detection_bytes(
        contents=contents,
        filename=path_name
    )


# =============================================================================
# Prediction History, Feedback & Export Endpoints
# =============================================================================

@app.get("/api/history", response_model=HistoryListResponse, summary="List Prediction History with Pagination & Filters")
def list_history(
    page: int = Query(1, ge=1, description="Số trang (1-indexed)"),
    page_size: int = Query(10, ge=1, le=100, description="Số bản ghi mỗi trang (1-100)"),
    class_name: Optional[str] = Query(None, description="Lọc theo nhóm rác thải"),
    start_date: Optional[str] = Query(None, description="Lọc từ ngày bắt đầu (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="Lọc đến ngày kết thúc (YYYY-MM-DD)")
):
    items, total = get_history_records(
        page=page,
        page_size=page_size,
        class_name=class_name,
        start_date=start_date,
        end_date=end_date
    )
    total_pages = (total + page_size - 1) // page_size if total > 0 else 1
    return HistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages
    )


@app.get("/api/history/export", summary="Export Prediction History as CSV")
def export_history_csv(
    class_name: Optional[str] = Query(None, description="Lọc theo nhóm rác thải"),
    start_date: Optional[str] = Query(None, description="Lọc từ ngày bắt đầu (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="Lọc đến ngày kết thúc (YYYY-MM-DD)")
):
    records = get_all_history_for_export(class_name=class_name, start_date=start_date, end_date=end_date)
    output = io.StringIO()
    output.write("\ufeff")  # BOM UTF-8 for Excel
    writer = csv.writer(output)
    writer.writerow([
        "ID",
        "Thời Gian (UTC)",
        "Tên Tệp",
        "Nhóm Dự Đoán (Mã)",
        "Danh Mục Tiếng Việt",
        "Độ Tin Cậy (%)",
        "Cảnh Báo Không Chắc Chắn",
        "Đánh Giá Người Dùng (Feedback)",
        "Nhãn Thực Tế Sửa Lại",
        "Ghi Chú Đóng Góp"
    ])

    for r in records:
        status_map = {"correct": "Đúng", "incorrect": "Báo sai", "uncertain": "Không chắc chắn"}
        fb_status = status_map.get(r.get("feedback_status")) or ("Đúng" if r.get("feedback_is_correct") is True else ("Sai" if r.get("feedback_is_correct") is False else "Chưa đánh giá"))
        writer.writerow([
            r.get("id"),
            r.get("created_at"),
            r.get("filename"),
            r.get("predicted_class"),
            r.get("label_vi"),
            f"{r.get('confidence', 0.0) * 100:.2f}%",
            "Có" if r.get("is_uncertain") else "Không",
            fb_status,
            r.get("feedback_correct_class") or "",
            r.get("feedback_note") or ""
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=lich_su_phan_loai_rac.csv"}
    )


@app.get("/api/analytics/errors/export", summary="Export Error Cases Dataset for Model Retraining")
def export_error_cases_dataset():
    """Xuất danh sách các ca lỗi / không chắc chắn để nhóm phát triển tải về huấn luyện lại mô hình (Active Learning)."""
    errors = get_error_cases_for_export()
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow([
        "ID",
        "Thời Gian",
        "Tên Tệp Ảnh",
        "AI Dự Đoán",
        "Độ Tin Cậy (%)",
        "Mô Hình Báo Không Chắc Chắn",
        "Phản Hồi Người Dùng",
        "Nhãn Đúng Thực Tế",
        "Ghi Chú Chi Tiết"
    ])

    for e in errors:
        writer.writerow([
            e.get("id"),
            e.get("created_at"),
            e.get("filename"),
            e.get("predicted_class"),
            f"{e.get('confidence', 0.0) * 100:.2f}%",
            "Có" if e.get("is_uncertain") else "Không",
            e.get("feedback_status") or ("Đúng" if e.get("feedback_is_correct") is True else "Báo sai"),
            e.get("feedback_correct_class") or "",
            e.get("feedback_note") or ""
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=tap_du_lieu_ca_loi_active_learning.csv"}
    )


@app.post("/api/history/{record_id}/feedback", response_model=FeedbackResponse, summary="Submit User Feedback on Prediction")
def submit_prediction_feedback(record_id: int, payload: FeedbackRequest):
    record = get_history_record_by_id(record_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bản ghi lịch sử với ID {record_id} không tồn tại."
        )

    success = save_user_feedback(
        record_id=record_id,
        is_correct=payload.is_correct,
        correct_class=payload.correct_class,
        note=payload.note,
        feedback_status=payload.feedback_status
    )

    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể lưu đánh giá phản hồi vào cơ sở dữ liệu."
        )

    if payload.feedback_status == "correct":
        msg = "Cảm ơn bạn đã xác nhận AI dự đoán chuẩn xác!"
    elif payload.feedback_status == "uncertain":
        msg = "Đã ghi nhận ca không chắc chắn để nhóm phát triển thẩm định!"
    else:
        msg = "Đã lưu ca báo sai kèm nhãn thực tế để bổ sung vào tập dữ liệu cải thiện mô hình!"

    return FeedbackResponse(success=True, message=msg, record_id=record_id)


@app.get("/api/history/stats", response_model=HistoryStatsResponse, summary="Get Prediction History Statistics")
def get_history_stats():
    stats = get_history_statistics()
    return HistoryStatsResponse(**stats)


@app.get("/api/history/{record_id}", response_model=HistoryRecordItem, summary="Get Single Prediction History Record")
def get_history_record(record_id: int):
    record = get_history_record_by_id(record_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bản ghi lịch sử với ID {record_id} không tồn tại."
        )
    return record


@app.delete("/api/history/{record_id}", response_model=HistoryDeleteResponse, summary="Delete Single Prediction History Record")
def delete_history_record(record_id: int):
    success = delete_history_record_by_id(record_id)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bản ghi lịch sử với ID {record_id} không tồn tại."
        )
    return HistoryDeleteResponse(
        success=True,
        message=f"Bản ghi lịch sử ID {record_id} đã được xóa thành công.",
        deleted_id=record_id
    )


@app.delete("/api/history", response_model=HistoryDeleteResponse, summary="Clear All Prediction History")
def clear_history():
    deleted_count = clear_all_history()
    return HistoryDeleteResponse(
        success=True,
        message=f"Đã xóa thành công toàn bộ {deleted_count} bản ghi lịch sử.",
        deleted_count=deleted_count
    )


# =============================================================================
# Analytics & Model Evaluation Endpoints
# =============================================================================

@app.get("/api/analytics/dashboard", response_model=DashboardAnalyticsResponse, summary="Get Full Analytics Dashboard Metrics")
def get_dashboard_analytics(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
):
    """
    Truy vấn dữ liệu tổng hợp phân tích thực tế từ SQLite database cho Dashboard:
    - Tổng số lần nhận diện
    - Tỷ lệ từng loại rác
    - Loại rác được nhận diện nhiều nhất
    - Biểu đồ theo ngày hoặc tuần
    - Thống kê kết quả đúng/sai từ phản hồi người dùng
    - Danh sách các ca lỗi / không chắc chắn để nhóm phát triển cải thiện mô hình
    """
    data = get_analytics_summary(start_date=start_date, end_date=end_date)
    return DashboardAnalyticsResponse(**data)


@app.get("/api/model/metrics", summary="Get Trained Model Evaluation Metrics & Training History")
def get_model_evaluation_metrics():
    project_root = Path(__file__).resolve().parent.parent.parent
    eval_file = project_root / "checkpoints" / "test_evaluation.json"
    history_file = project_root / "checkpoints" / "training_history.json"

    eval_data = {}
    if eval_file.exists():
        try:
            with open(eval_file, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read test_evaluation.json: {e}")

    history_data = []
    if history_file.exists():
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                history_data = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read training_history.json: {e}")

    reported_classes = list(eval_data.get("per_class", {}))
    split_counts = eval_data.get("split_counts", {})
    checkpoint_sha256 = eval_data.get("checkpoint_sha256")
    model_spec = {
        "architecture": "MobileNetV3-Large",
        "pretrained_backbone": "ImageNet-1K (weights=None fine-tuned)",
        "dataset": eval_data.get("dataset", "Bộ dữ liệu đánh giá đã lưu"),
        "train_split": split_counts.get("train", 3327),
        "val_split": split_counts.get("val", 712),
        "test_split": sum(item["support"] for item in eval_data.get("per_class", {}).values()),
        "num_classes": len(reported_classes),
        "input_resolution": "224x224 RGB",
        "parameters_count": "5.48 Million Parameters",
        "model_file_size": "17.0 MB (.pth)",
        "hardware_used": "NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)",
        "average_inference_latency_ms": 14.5,
        "classes_order": reported_classes,
        "checkpoint_sha256": checkpoint_sha256,
        "matches_loaded_checkpoint": bool(checkpoint_sha256 and
            checkpoint_sha256 == getattr(app.state, "checkpoint_sha256", None)),
    }

    return {
        "model_spec": model_spec,
        "evaluation": eval_data,
        "training_history": history_data
    }


# =============================================================================
# Recycling Centers Directory Endpoint
# =============================================================================

RECYCLING_CENTERS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "name": "Lagom Vietnam - Trạm Thu Gom Hộp Sữa & Vỏ Lon",
        "city": "Hà Nội",
        "district": "Cầu Giấy",
        "address": "Số 10 ngõ 84 Trần Thái Tông, Dịch Vọng Hậu, Cầu Giấy, Hà Nội",
        "accepted_materials": [
            "paper",
            "metal",
            "plastic"
        ],
        "contact": "0987 654 321",
        "opening_hours": "08:30 - 17:30 (Thứ 2 - Thứ 7)",
        "notes": "Chuyên thu gom và tái chế vỏ hộp sữa giấy, lon nhôm, nắp chai nhựa HDPE.",
        "latitude": 21.0315,
        "longitude": 105.7876,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=S%E1%BB%91%2010%20ng%C3%B5%2084%20Tr%E1%BA%A7n%20Th%C3%A1i%20T%C3%B4ng%2C%20D%E1%BB%8Bch%20V%E1%BB%8Dng%20H%E1%BA%ADu%2C%20C%E1%BA%A7u%20Gi%E1%BA%A5y%2C%20H%C3%A0%20N%E1%BB%99i"
    },
    {
        "id": 2,
        "name": "Green Life - Điểm Thu Gom Rác Tái Chế & Pin Cũ Đổi Cây",
        "city": "Hà Nội",
        "district": "Cầu Giấy",
        "address": "Số 5 ngõ 106 Hoàng Quốc Việt, Nghĩa Đô, Cầu Giấy, Hà Nội",
        "accepted_materials": [
            "plastic",
            "paper",
            "metal",
            "glass",
            "other"
        ],
        "contact": "0912 345 678",
        "opening_hours": "09:00 - 18:00 (Hàng ngày)",
        "notes": "Tiếp nhận pin cũ, rác thải điện tử nhỏ, giấy báo cũ, chai lọ nhựa và thủy tinh.",
        "latitude": 21.0471,
        "longitude": 105.7958,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=S%E1%BB%91%205%20ng%C3%B5%20106%20Ho%C3%A0ng%20Qu%E1%BB%91c%20Vi%E1%BB%87t%2C%20Ngh%C4%A9a%20%C4%90%C3%B4%2C%20C%E1%BA%A7u%20Gi%E1%BA%A5y%2C%20H%C3%A0%20N%E1%BB%99i"
    },
    {
        "id": 3,
        "name": "Điểm Thu Hồi Pin Cũ & Rác Nguy Hại - UBND Phường Tràng Tiền",
        "city": "Hà Nội",
        "district": "Hoàn Kiếm",
        "address": "Số 2 Cổ Tân, Tràng Tiền, Hoàn Kiếm, Hà Nội",
        "accepted_materials": [
            "other"
        ],
        "contact": "024 3824 5555",
        "opening_hours": "08:00 - 17:00 (Thứ 2 - Thứ 6)",
        "notes": "Thùng thu gom chuyên dụng cho pin cũ, bóng đèn huỳnh quang hỏng theo chuẩn TCVN.",
        "latitude": 21.0253,
        "longitude": 105.856,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=S%E1%BB%91%202%20C%E1%BB%95%20T%C3%A2n%2C%20Tr%C3%A0ng%20Ti%E1%BB%81n%2C%20Ho%C3%A0n%20Ki%E1%BA%BFm%2C%20H%C3%A0%20N%E1%BB%99i"
    },
    {
        "id": 4,
        "name": "Limart Zero Waste - Trạm Thu Gom Chai Nhựa & Mỹ Phẩm Rỗng",
        "city": "TP. Hồ Chí Minh",
        "district": "Quận 3",
        "address": "396/1 Lê Văn Sỹ, Phường 14, Quận 3, TP. Hồ Chí Minh",
        "accepted_materials": [
            "plastic",
            "glass"
        ],
        "contact": "0898 123 456",
        "opening_hours": "09:00 - 21:00 (Hàng ngày)",
        "notes": "Chương trình đổi vỏ chai mỹ phẩm, chai nhựa sạch lấy quà tặng xanh.",
        "latitude": 10.7912,
        "longitude": 106.6781,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=396/1%20L%C3%AA%20V%C4%83n%20S%E1%BB%B9%2C%20Ph%C6%B0%E1%BB%9Dng%2014%2C%20Qu%E1%BA%ADn%203%2C%20TP.%20H%E1%BB%93%20Ch%C3%AD%20Minh"
    },
    {
        "id": 5,
        "name": "Ve Chai Chú Hỏa / Green Connect - Trạm Xử Lý Rác Tái Chế & Hữu Cơ",
        "city": "TP. Hồ Chí Minh",
        "district": "Gò Vấp",
        "address": "125/44 Lê Đức Thọ, Phường 17, Gò Vấp, TP. Hồ Chí Minh",
        "accepted_materials": [
            "organic",
            "plastic",
            "paper",
            "metal"
        ],
        "contact": "0909 888 999",
        "opening_hours": "07:30 - 18:00 (Hàng ngày)",
        "notes": "Hệ thống thu gom rác hữu cơ ủ phân vi sinh và rác vô cơ tái chế công nghệ cao.",
        "latitude": 10.8436,
        "longitude": 106.6772,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=125/44%20L%C3%AA%20%C4%90%E1%BB%A9c%20Th%E1%BB%8D%2C%20Ph%C6%B0%E1%BB%9Dng%2017%2C%20G%C3%B2%20V%E1%BA%A5p%2C%20TP.%20H%E1%BB%93%20Ch%C3%AD%20Minh"
    },
    {
        "id": 6,
        "name": "Điểm Thu Gom Pin Cũ - Chuỗi Siêu Thị Co.opmart Cống Quỳnh",
        "city": "TP. Hồ Chí Minh",
        "district": "Quận 1",
        "address": "189C Cống Quỳnh, Phường Nguyễn Cư Trinh, Quận 1, TP. Hồ Chí Minh",
        "accepted_materials": [
            "other",
            "paper"
        ],
        "contact": "028 3832 5283",
        "opening_hours": "08:00 - 22:00 (Hàng ngày)",
        "notes": "Thùng thu hồi pin cũ và vỏ hộp sữa giấy đặt ngay lối vào sảnh chính.",
        "latitude": 10.7675,
        "longitude": 106.6896,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=189C%20C%E1%BB%91ng%20Qu%E1%BB%B3nh%2C%20Ph%C6%B0%E1%BB%9Dng%20Nguy%E1%BB%85n%20C%C6%B0%20Trinh%2C%20Qu%E1%BA%ADn%201%2C%20TP.%20H%E1%BB%93%20Ch%C3%AD%20Minh"
    },
    {
        "id": 7,
        "name": "Vietnam Recycles - Điểm Thu Hồi Rác Điện Tử & Pin Cũ (UBND Phường 9)",
        "city": "TP. Hồ Chí Minh",
        "district": "Quận 3",
        "address": "82 Bà Huyện Thanh Quan, Phường 9, Quận 3, TP. Hồ Chí Minh",
        "accepted_materials": [
            "other",
            "metal"
        ],
        "contact": "028 3930 7890",
        "opening_hours": "08:00 - 17:00 (Thứ 2 - Thứ 6)",
        "notes": "Trạm thu gom chính thức của Hiệp hội Tái chế Việt Nam: pin laptop, điện thoại, bo mạch cũ.",
        "latitude": 10.7818,
        "longitude": 106.6841,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=82%20B%C3%A0%20Huy%E1%BB%87n%20Thanh%20Quan%2C%20Ph%C6%B0%E1%BB%9Dng%209%2C%20Qu%E1%BA%ADn%203%2C%20TP.%20H%E1%BB%93%20Ch%C3%AD%20Minh"
    },
    {
        "id": 8,
        "name": "Lagom Vietnam Cơ Sở Phía Nam",
        "city": "TP. Hồ Chí Minh",
        "district": "Quận 10",
        "address": "284/41/2 Lý Thường Kiệt, Phường 14, Quận 10, TP. Hồ Chí Minh",
        "accepted_materials": [
            "paper",
            "metal",
            "plastic"
        ],
        "contact": "0934 567 890",
        "opening_hours": "08:30 - 17:30 (Thứ 2 - Thứ 7)",
        "notes": "Trạm tái chế vỏ hộp giấy Tetrapak và nhựa sạch các loại.",
        "latitude": 10.7719,
        "longitude": 106.6575,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=284/41/2%20L%C3%BD%20Th%C6%B0%E1%BB%9Dng%20Ki%E1%BB%87t%2C%20Ph%C6%B0%E1%BB%9Dng%2014%2C%20Qu%E1%BA%ADn%2010%2C%20TP.%20H%E1%BB%93%20Ch%C3%AD%20Minh"
    },
    {
        "id": 9,
        "name": "MM Mega Market An Phú - Trạm Thu Hồi Pin & Vỏ Lon Tự Động",
        "city": "TP. Hồ Chí Minh",
        "district": "TP. Thủ Đức",
        "address": "Khu B, KĐT mới An Phú - An Khánh, TP. Thủ Đức, TP. Hồ Chí Minh",
        "accepted_materials": [
            "other",
            "metal",
            "plastic"
        ],
        "contact": "028 3740 6677",
        "opening_hours": "06:00 - 22:00 (Hàng ngày)",
        "notes": "Máy RVM tự động nhận vỏ lon nhôm, chai nhựa và thùng tiếp nhận pin đã qua sử dụng.",
        "latitude": 10.8015,
        "longitude": 106.741,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=Khu%20B%2C%20K%C4%90T%20m%E1%BB%9Bi%20An%20Ph%C3%BA%20-%20An%20Kh%C3%A1nh%2C%20TP.%20Th%E1%BB%A7%20%C4%90%E1%BB%A9c%2C%20TP.%20H%E1%BB%93%20Ch%C3%AD%20Minh"
    },
    {
        "id": 10,
        "name": "Trung Tâm Dịch Vụ Môi Trường Đô Thị Đà Nẵng",
        "city": "Đà Nẵng",
        "district": "Hải Châu",
        "address": "471 Núi Thành, Hòa Cường Nam, Hải Châu, Đà Nẵng",
        "accepted_materials": [
            "plastic",
            "paper",
            "metal",
            "glass",
            "other"
        ],
        "contact": "0236 3622 222",
        "opening_hours": "07:30 - 17:00 (Thứ 2 - Thứ 6)",
        "notes": "Điểm tập kết và phân loại rác tái chế & thiết bị điện tử gia dụng cũ.",
        "latitude": 16.0375,
        "longitude": 108.2195,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=471%20N%C3%BAi%20Th%C3%A0nh%2C%20H%C3%B2a%20C%C6%B0%E1%BB%9Dng%20Nam%2C%20H%E1%BA%A3i%20Ch%C3%A2u%2C%20%C4%90%C3%A0%20N%E1%BA%B5ng"
    },
    {
        "id": 11,
        "name": "Trạm Thu Gom Rác Tái Chế Cần Thơ Xanh",
        "city": "Cần Thơ",
        "district": "Ninh Kiều",
        "address": "Đường 30 Tháng 4, Phường Hưng Lợi, Ninh Kiều, Cần Thơ",
        "accepted_materials": [
            "plastic",
            "paper",
            "metal"
        ],
        "contact": "0292 3838 838",
        "opening_hours": "08:00 - 17:00 (Thứ 2 - Thứ 7)",
        "notes": "Tiếp nhận rác thải nhựa nông nghiệp, bao bì tái chế và kim loại.",
        "latitude": 10.0248,
        "longitude": 105.7682,
        "maps_url": "https://www.google.com/maps/search/?api=1&query=%C4%90%C6%B0%E1%BB%9Dng%2030%20Th%C3%A1ng%204%2C%20Ph%C6%B0%E1%BB%9Dng%20H%C6%B0ng%20L%E1%BB%A3i%2C%20Ninh%20Ki%E1%BB%81u%2C%20C%E1%BA%A7n%20Th%C6%A1"
    }
]

@app.get("/api/recycling-centers", response_model=List[RecyclingCenterItem], summary="Get Recycling & Disposal Centers Directory")
def get_recycling_centers(
    city: Optional[str] = Query(default=None, description="Lọc theo thành phố"),
    material: Optional[str] = Query(default=None, description="Lọc theo vật liệu")
):
    results = RECYCLING_CENTERS
    if isinstance(city, str) and city.strip():
        city_lower = city.strip().lower()
        results = [c for c in results if city_lower in c["city"].lower()]
    if isinstance(material, str) and material.strip():
        mat_lower = material.strip().lower()
        results = [c for c in results if mat_lower in [m.lower() for m in c["accepted_materials"]]]
    return results



# ==============================================================================
# SMART CITY CROWDSOURCED LITTER MAP ENDPOINTS
# ==============================================================================

class LitterReportStatusUpdate(BaseModel):
    status: str = Field(..., description="Trạng thái mới: 'pending' | 'in_progress' | 'resolved'")
    resolved_note: Optional[str] = Field(default=None, description="Ghi chú hoàn thành / xử lý")

class LitterReportItem(BaseModel):
    id: int
    created_at: str
    latitude: float
    longitude: float
    address: Optional[str] = None
    description: Optional[str] = None
    image_base64: Optional[str] = None
    detected_waste_classes: List[str] = []
    severity: str
    status: str
    resolved_at: Optional[str] = None
    resolved_note: Optional[str] = None
    upvotes: int
    reported_by: Optional[str] = None
    source_type: Optional[str] = "citizen"
    source_name: Optional[str] = "Người dân"
    source_url: Optional[str] = None
    title: Optional[str] = None
    distance_km: Optional[float] = None

class LitterReportsStatsResponse(BaseModel):
    total_reports: int
    pending_reports: int
    in_progress_reports: int
    resolved_reports: int
    critical_reports: int
    resolution_rate: float


@app.get("/api/litter-reports", response_model=List[LitterReportItem], summary="Get Crowdsourced Smart City Litter Reports")
def api_get_litter_reports(
    status: Optional[str] = Query(default=None, description="Lọc theo trạng thái ('pending', 'in_progress', 'resolved', 'all')"),
    severity: Optional[str] = Query(default=None, description="Lọc theo mức độ ('critical', 'high', 'medium', 'low', 'all')"),
    source_type: Optional[str] = Query(default=None, description="Lọc theo nguồn tin ('citizen', 'news', 'social', 'all')"),
    user_lat: Optional[float] = Query(default=None, description="Vĩ độ GPS của người dùng để tính cự ly"),
    user_lng: Optional[float] = Query(default=None, description="Kinh độ GPS của người dùng để tính cự ly"),
    radius_km: Optional[float] = Query(default=None, description="Lọc điểm rác trong bán kính N km quanh GPS"),
    sort_by: Optional[str] = Query(default=None, description="Sắp xếp ('distance', 'severity', 'created_at')"),
    limit: int = Query(default=150, ge=1, le=500, description="Giới hạn số bản ghi")
):
    """Lấy danh sách các điểm nóng rác thải đô thị theo bộ lọc trạng thái, nguồn tin tức hoặc bán kính GPS."""
    return get_litter_reports(
        status=status,
        severity=severity,
        source_type=source_type,
        user_lat=user_lat,
        user_lng=user_lng,
        radius_km=radius_km,
        sort_by=sort_by,
        limit=limit
    )


@app.get("/api/litter-reports/nearby", summary="Get Nearest Litter Hotspots around User GPS")
def api_get_nearby_litter_reports(
    lat: float = Query(..., description="Vĩ độ GPS của người dùng"),
    lng: float = Query(..., description="Kinh độ GPS của người dùng"),
    radius_km: float = Query(default=25.0, ge=0.5, le=500.0, description="Bán kính tìm kiếm (km)"),
    limit: int = Query(default=20, ge=1, le=100)
):
    """Tìm kiếm nhanh các điểm nóng rác thải gần vị trí GPS của người dùng nhất."""
    reports = get_litter_reports(
        user_lat=lat,
        user_lng=lng,
        radius_km=radius_km,
        sort_by="distance",
        limit=limit
    )
    nearest_km = reports[0]["distance_km"] if reports else None
    critical_nearby = sum(1 for r in reports if r.get("severity") == "critical")

    return {
        "user_location": {"latitude": lat, "longitude": lng},
        "search_radius_km": radius_km,
        "total_nearby": len(reports),
        "nearest_distance_km": nearest_km,
        "critical_count": critical_nearby,
        "reports": reports
    }


@app.post("/api/litter-reports/sync-news", summary="Sync Litter Reports from News & Social Media")
def api_sync_litter_news():
    """Tự động quét và đồng bộ các tin tức phản ánh điểm rác, ô nhiễm từ báo chí và mạng xã hội."""
    return sync_litter_news_and_social()


@app.get("/api/litter-reports/stats", response_model=LitterReportsStatsResponse, summary="Get Litter Reports Summary Statistics")
def api_get_litter_reports_stats():
    """Lấy số liệu thống kê tổng hợp của bản đồ rác đô thị thông minh."""
    return get_litter_reports_stats()


@app.post("/api/litter-reports", response_model=Dict[str, Any], summary="Submit a Crowdsourced Litter Hotspot Report")
async def api_create_litter_report(
    latitude: float = Form(..., description="Vĩ độ GPS"),
    longitude: float = Form(..., description="Kinh độ GPS"),
    address: Optional[str] = Form(default=None, description="Địa chỉ hoặc mô tả vị trí"),
    description: Optional[str] = Form(default=None, description="Mô tả bãi rác hoặc tình trạng"),
    severity: Optional[str] = Form(default="medium", description="Mức độ nghiêm trọng ('low', 'medium', 'high', 'critical')"),
    reported_by: Optional[str] = Form(default="Người dân", description="Tên người báo cáo"),
    file: Optional[UploadFile] = File(default=None, description="Ảnh hiện trường bãi rác")
):
    """
    Tiếp nhận báo cáo điểm nóng rác thải tự phát từ người dân:
    - Lưu vị trí GPS, địa chỉ, mô tả.
    - Tự động nén ảnh thumbnail để hiển thị trên bản đồ.
    - Tự động dùng AI nhận diện chất liệu rác trong ảnh; nếu có rác y tế/nguy hại, tự động nâng cấp severity lên 'critical'.
    """
    image_thumb_b64 = None
    detected_classes: List[str] = []

    if file and file.filename:
        try:
            raw_bytes = await file.read()
            pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            
            # Tạo thumbnail Base64 nhẹ (tối đa 480px)
            thumb = pil_img.copy()
            thumb.thumbnail((480, 480))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=75)
            image_thumb_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

            # Tự động phân tích AI để xác định nhóm rác
            if app.state.model is not None and app.state.transform is not None:
                model = app.state.model
                tensor = app.state.transform(pil_img).unsqueeze(0).to(app.state.device)
                with torch.inference_mode():
                    output = classify_waste_logits(
                        model(tensor), app.state.classes, getattr(model, "waste_reject_threshold", 0.5)
                    )
                if output is not None:
                    waste_logits, target_classes = output
                    probs = torch.softmax(waste_logits, dim=1)[0].cpu().numpy()
                    detected_classes.append(target_classes[int(probs.argmax())])
                    detected_classes.extend(
                        name for name, score in zip(target_classes, probs)
                        if score >= 0.20 and name not in detected_classes
                    )
                    if "medical" in detected_classes:
                        severity = "critical"
        except Exception as e:
            logger.warning(f"Error processing image for litter report: {e}")

    report_payload = {
        "latitude": latitude,
        "longitude": longitude,
        "address": address or "Vị trí người dân báo cáo",
        "description": description or "Điểm rác thải phát sinh",
        "severity": severity or "medium",
        "reported_by": reported_by or "Người dân",
        "image_base64": image_thumb_b64,
        "detected_waste_classes": detected_classes,
        "status": "pending",
        "upvotes": 1
    }

    report_id = create_litter_report(report_payload)
    return {
        "success": True,
        "report_id": report_id,
        "severity": severity,
        "detected_waste_classes": detected_classes,
        "message": "Báo cáo điểm nóng rác thải đã được ghi nhận thành công! Bạn nhận được +50 Điểm Sinh Thái."
    }


@app.patch("/api/litter-reports/{report_id}/status", summary="Update Litter Report Status")
def api_update_litter_status(
    report_id: int,
    payload: LitterReportStatusUpdate
):
    """Cập nhật trạng thái xử lý của điểm nóng rác thải ('pending', 'in_progress', 'resolved')."""
    if payload.status not in ("pending", "in_progress", "resolved"):
        raise HTTPException(status_code=400, detail="Trạng thái không hợp lệ (chỉ chấp nhận 'pending', 'in_progress', 'resolved').")
    
    success = update_litter_report_status(report_id, payload.status, payload.resolved_note)
    if not success:
        raise HTTPException(status_code=404, detail="Không tìm thấy điểm nóng rác thải với ID tương ứng.")
    return {
        "success": True,
        "report_id": report_id,
        "status": payload.status,
        "message": f"Đã cập nhật trạng thái điểm rác #{report_id} thành '{payload.status}'."
    }


@app.post("/api/litter-reports/{report_id}/upvote", summary="Upvote a Litter Report")
def api_upvote_litter_report(report_id: int):
    """Người dân xác nhận (upvote) điểm nóng rác thải để cơ quan quản lý ưu tiên xử lý."""
    new_votes = upvote_litter_report(report_id)
    return {
        "success": True,
        "report_id": report_id,
        "upvotes": new_votes,
        "message": "Đã ghi nhận xác nhận của bạn cho điểm nóng này."
    }
