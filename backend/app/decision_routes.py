"""Decision Engine v1 HTTP routes: detector + battery branch + mapping-table decisions."""
import logging
import math
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field, ValidationError, model_validator

from . import analysis_cache, battery_screen, city_rules, decision_engine as de, open_vocab, yolo_detector
from .image_input import MAX_UPLOAD_SIZE_BYTES
from .knowledge_base import get_disposal_guidance

router = APIRouter(prefix='/api/decision', tags=['Decision Engine v1'])
logger = logging.getLogger(__name__)


@router.get('/info')
def info():
    return de.info() | {
        'open_vocab': open_vocab.capabilities(),
        'feedback_labels': {name: group['label_vi'] for name, group in de.engine()['groups'].items()},
    }


@router.get('/cities')
def cities():
    return {'default': city_rules.DEFAULT_CITY, 'cities': city_rules.cities()}


@router.get('/regions')
def regions():
    """City boundaries for the browser to turn a location into a city offline; no coordinates come back here."""
    return city_rules.regions()


@router.get('/lookup')
def lookup(city: str = Query(..., max_length=30), q: str = Query(..., min_length=1, max_length=60)):
    if city == city_rules.DEFAULT_CITY:
        return {'city': city, 'items': [], 'note': 'Tra cứu theo tên hiện có cho các thành phố có tờ hướng dẫn chi tiết (Nagasaki, Yokkaichi).'}
    check_city(city)
    return {'city': city, 'items': city_rules.lookup(city, q)}


def check_city(city: str):
    if city != city_rules.DEFAULT_CITY:
        try:
            city_rules.city(city)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


def apply_city(result: dict, city: str) -> dict:
    """Re-map the Vietnamese decisions to a city's own sheet; the battery override is re-applied after mapping."""
    summary = city_rules.summary(city or city_rules.DEFAULT_CITY)
    if summary['id'] == city_rules.DEFAULT_CITY:
        return result | {'city': summary}
    mapped = []
    for o in result['objects']:
        if o['detection'].get('source') == 'open_vocab':
            mapped.append(city_rules.open_decision(city, o['detection']['class_name'][5:], o['detection']['confidence']))
        else:
            mapped.append(city_rules.decide_city(city, de.Decision.model_validate(o['decision'])))
    mapped = de.apply_image_battery(mapped, result['image_hazard'])
    objects = [{**o, 'decision': d.model_dump(), 'knowledge_base': None} for o, d in zip(result['objects'], mapped)]
    limitations = [x for x in result['limitations'] if 'màu thùng' not in x]
    limitations.append(f"Thùng theo tờ hướng dẫn \"{summary['source']['title']}\"; mục đọc không rõ trả về chưa rõ, không đoán.")
    if summary['city_name_status'] != 'confirmed':
        limitations.append('Tên thành phố của tờ hướng dẫn này là suy luận, chưa xác nhận.')
    return {**result, 'objects': objects, 'state_counts': de.summarize(mapped), 'city': summary, 'limitations': limitations}


@router.post('/analyses/{analysis_id}/city', responses={410: {'description': 'Analysis expired; send the photo again'}})
def analysis_for_city(analysis_id: str, city: str = Query(..., max_length=30)):
    """The same photo under another city's rules: rule layer only, no YOLO, Grounding DINO or battery model call."""
    check_city(city)
    base = analysis_cache.get(analysis_id) if len(analysis_id) <= 64 else None
    if base is None:
        raise HTTPException(410, 'Kết quả phân tích này đã hết hạn trên máy chủ (giữ tối đa 3 giờ). Chọn lại ảnh để phân tích.')
    return apply_city(base, city) | {'analysis_id': analysis_id}


@router.post('/resolve', response_model=de.Decision)
def resolve(request: de.ResolveRequest):
    try:
        return de.resolve(request)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _crop(image, box, padding):
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
    return image.crop((max(0, x1 - pw), max(0, y1 - ph), min(image.width, x2 + pw), min(image.height, y2 + ph)))


def battery_branch(image, detections, quality, max_crops, padding):
    """Image-level screen + per-object crop screens. Unavailable never means 'no battery'."""
    caps = battery_screen.capabilities()
    if not caps['runtime_ready']:
        return {'status': 'unavailable', 'reason': caps['readiness_reason'], 'image': None, 'objects': {},
                'note': 'Nhánh pin không chạy; không kết luận ảnh không có pin.'}
    try:
        whole = battery_screen.screen_image(image, quality)
        order = sorted(range(len(detections)), key=lambda i: -detections[i].confidence)[:max_crops]
        objects = {}
        for i in order:
            crop = _crop(image, detections[i].bounding_box, padding)
            try:
                r = battery_screen.screen_image(crop, quality)
            finally:
                crop.close()
            objects[i] = {'battery_suspected': r['battery_suspected'], 'battery_score': r['battery_score']}
    except Exception:
        logger.exception('Battery branch failed')
        return {'status': 'failed', 'reason': 'Suy luận nhánh pin lỗi.', 'image': None, 'objects': {},
                'note': 'Nhánh pin lỗi; không kết luận ảnh không có pin.'}
    return {'status': 'completed', 'threshold': whole['threshold'], 'screened_objects': len(objects),
            'skipped_objects': max(0, len(detections) - len(objects)),
            'image': {'battery_suspected': whole['battery_suspected'], 'battery_score': whole['battery_score']},
            'objects': objects, 'score_is_calibrated_probability': False,
            'note': 'Classifier pin thử nghiệm, huấn luyện trên ảnh cận cảnh; điểm thấp không xác nhận an toàn.'}


def _kb(decision):
    if decision.state == 'HAZARD':
        key = 'battery' if 'battery_branch_positive' in decision.reasons else 'medical'
    elif decision.state == 'ACCEPT' and decision.material:
        key = de.engine()['cfg']['material_to_kb'][decision.material]
    else:
        return None
    g = get_disposal_guidance(key)
    return {k: g.get(k) for k in ('material_id', 'label_vi', 'guidance', 'special_destination', 'tips')}


def read_upload(file: UploadFile) -> bytes:
    if not file.filename:
        raise HTTPException(400, 'Không có tên tệp ảnh được đính kèm.')
    contents = file.file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    if len(contents) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(413, 'Ảnh vượt quá giới hạn dung lượng.')
    return contents


def analyze_bytes(contents: bytes, filename: str, city: str = 'danang', open_vocab_on: bool = True) -> dict:
    return with_city(_analyze_vn(contents, filename, open_vocab_on), city)


def with_city(base: dict, city: str) -> dict:
    """Cache the city-independent analysis, answer for one city. The response carries analysis_id so a later
    city change only re-maps bins (POST /analyses/{id}/city), without running any model again."""
    return apply_city(base, city) | {'analysis_id': analysis_cache.put(base)}


def _analyze_vn(contents: bytes, filename: str, open_vocab_on: bool = True) -> dict:
    """Shared by /api/decision/analyze and the phone -> big-screen pairing route."""
    from .main import validate_legacy_image
    image, _, quality = validate_legacy_image(contents, filename)
    try:
        q = quality.model_dump()
        try:
            detected = yolo_detector.detect(image, q)
        except yolo_detector.YoloServiceError as exc:
            raise HTTPException(exc.http_status, detail={'code': exc.code, 'message': exc.message}) from exc
        t = de.engine()['cfg']['thresholds']
        battery = battery_branch(image, detected.detections, q, t['max_battery_crops'], t['crop_padding'])
        image_hazard = bool(battery['image'] and battery['image']['battery_suspected'])
        decisions = []
        for i, d in enumerate(detected.detections):
            group = de.adapt_group(d.class_name)
            suspected = bool(battery['objects'].get(i, {}).get('battery_suspected'))
            decisions.append(de.decide(group, d.confidence, d.bounding_box, not q['has_warnings'], suspected))
        # Open-vocabulary branch: only things outside the detector's groups, never a box YOLO already has.
        rgb = image.convert('RGB')
        # The user can switch the branch off per photo (it names objects, not waste: a clean cafe has furniture).
        extra = (open_vocab.detect(rgb, [d.bounding_box for d in detected.detections]) if open_vocab_on
                 else {'status': 'off_by_user', 'objects': []})
        detections = [d.model_dump() for d in detected.detections]
        for o in extra['objects']:
            label = open_vocab.config()['concepts'][o['concept']]['label_vi']
            detections.append({'class_id': -1, 'class_name': f"open:{o['concept']}", 'label_vi': label, 'confidence': o['score'],
                               'bounding_box': o['box'], 'is_uncertain': True, 'source': 'open_vocab', 'prompt_label': o['label'],
                               'uncertainty_note': 'Gợi ý của model mở rộng (Grounding DINO), chưa được đánh giá; cần xác nhận.'})
            decisions.append(city_rules.open_decision(city_rules.DEFAULT_CITY, o['concept'], o['score']))
        decisions = de.apply_image_battery(decisions, image_hazard)
        objects = [{'index': i, 'detection': d, 'decision': decision.model_dump(),
                    'knowledge_base': _kb(decision), 'battery': battery['objects'].get(i)}
                   for i, (d, decision) in enumerate(zip(detections, decisions))]
        notes = []
        if not objects:
            notes.append('Không có vật vượt ngưỡng; không kết luận ảnh không có rác hoặc vật nguy hại.')
        if image_hazard:
            notes.append('Nhánh pin nghi có pin trong ảnh: tách riêng, không bỏ vào thùng thường.')
        missing = de.engine()['cfg']['detector_adapters']['object_groups_v1'].get('missing_v2_groups', [])
        return {
            'engine': de.info() | {'detector_adapter': 'object_groups_v1'},
            'image_width': detected.image_width, 'image_height': detected.image_height,
            'quality_assessment': q, 'objects': objects, 'state_counts': de.summarize(decisions),
            'image_hazard': image_hazard, 'battery_branch': battery,
            'detector': {'model': detected.model.model_dump(), 'confidence_threshold': detected.confidence_threshold,
                         'processing_time_ms': detected.processing_time_ms},
            'open_vocab': {k: v for k, v in extra.items() if k != 'objects'} | {'objects': len(extra['objects'])},
            'limitations': ([f"Detector hiện tại (taxonomy v1) chưa có nhóm: {', '.join(missing)}."] if missing else [])
                           + (['Khung nét đứt là gợi ý của model mở rộng (Grounding DINO), chưa được đánh giá; chỉ chỉ thùng sau khi bạn xác nhận.']
                              if extra['objects'] else [])
                           + ['Ngưỡng là tạm thời, chưa chỉnh trên val_dev; chưa kiểm định tại Đà Nẵng.',
                              'Màu thùng không hiển thị vì chưa tìm thấy quy định màu thùng của Đà Nẵng.'],
            'notes': notes, 'experimental': True, 'confirmed_safe': False,
        }
    finally:
        image.close()


@router.post('/analyze', responses={400: {'description': 'Invalid image'}, 503: {'description': 'Detector unavailable'}})
def analyze(file: UploadFile = File(...), city: str = Query('danang', max_length=30), open_vocab: bool = Query(True)):
    check_city(city)
    try:
        return analyze_bytes(read_upload(file), file.filename, city, open_vocab)
    finally:
        file.file.close()


CONTRIBUTIONS_DIR = de.ROOT / 'data/contributions'
MAX_META_BYTES = 20000
LOCATION_KEYS = {'lat', 'lng', 'lon', 'long', 'latitude', 'longitude', 'gps', 'coords', 'coordinates', 'location', 'position', 'geo'}


class FeedbackAnnotation(BaseModel):
    kind: Literal['correction', 'missed', 'not_waste']
    box: tuple[float, float, float, float]
    object_index: int | None = Field(default=None, ge=0)
    model_label: str | None = Field(default=None, max_length=160)
    label: str | None = Field(default=None, max_length=40)
    custom_label: str | None = Field(default=None, min_length=1, max_length=80)

    @model_validator(mode='after')
    def validate_annotation(self):
        x1, y1, x2, y2 = self.box
        if not (all(math.isfinite(v) for v in self.box) and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('box must be normalized xyxy')
        if (self.kind == 'missed') != (self.object_index is None):
            raise ValueError('only missed objects have no object_index')
        if self.kind == 'not_waste':
            if self.label is not None or self.custom_label is not None:
                raise ValueError('not_waste cannot have a waste label')
        elif self.label == 'custom':
            if not (self.custom_label or '').strip():
                raise ValueError('custom label is required')
        elif self.custom_label is not None or self.label not in {*de.engine()['groups'], 'battery'}:
            raise ValueError('unknown label')
        return self


class ContributionFeedback(BaseModel):
    comment: str = Field(default='', max_length=1000)
    annotations: list[FeedbackAnnotation] = Field(default_factory=list, max_length=50)
    demo_id: str | None = Field(default=None, min_length=1, max_length=80, pattern=r'^[a-zA-Z0-9_-]+$')

    @model_validator(mode='after')
    def validate_feedback(self):
        if not self.comment.strip() and not self.annotations:
            raise ValueError('comment or annotation required')
        indexes = [annotation.object_index for annotation in self.annotations if annotation.object_index is not None]
        if len(indexes) != len(set(indexes)):
            raise ValueError('each detected object can have only one annotation')
        return self


def strip_metadata(image) -> bytes:
    """Re-encode the (already EXIF-rotated) pixels: no EXIF, GPS, XMP, maker notes or ICC text survive (ADR D11)."""
    import io
    out = io.BytesIO()
    image.convert('RGB').save(out, format='JPEG', quality=95)
    image.close()
    return out.getvalue()


def drop_location(value):
    """Only the city id may be kept: any coordinate-like key in client metadata is dropped, at any depth."""
    if isinstance(value, dict):
        return {k: drop_location(v) for k, v in value.items() if str(k).lower() not in LOCATION_KEYS}
    if isinstance(value, list):
        return [drop_location(v) for v in value]
    return value


@router.post('/contribute')
def contribute(file: UploadFile = File(...), consent: str = Form(...), meta: str = Form('{}')):
    """Store a photo ONLY with explicit consent; it goes to a review queue, never to a test set."""
    import hashlib
    import json
    from datetime import datetime, timezone
    try:
        if consent != 'true':
            raise HTTPException(400, 'Chỉ lưu ảnh khi người dùng đồng ý.')
        if len(meta.encode()) > MAX_META_BYTES:
            raise HTTPException(413, 'Thông tin kèm ảnh quá lớn.')
        try:
            meta_obj = json.loads(meta)
        except ValueError as exc:
            raise HTTPException(400, 'Thông tin kèm ảnh không phải JSON.') from exc
        if not isinstance(meta_obj, dict):
            raise HTTPException(400, 'Thông tin kèm ảnh phải là object.')
        feedback = None
        if 'feedback' in meta_obj:
            try:
                feedback = ContributionFeedback.model_validate(meta_obj['feedback'])
            except ValidationError as exc:
                raise HTTPException(400, 'Góp ý hoặc nhãn không hợp lệ. Kiểm tra nhãn và khung đã đánh dấu.') from exc
            meta_obj['feedback'] = feedback.model_dump(mode='json', exclude_none=True)
        contents = read_upload(file)
        from .main import validate_legacy_image
        image, _, _ = validate_legacy_image(contents, file.filename)   # EXIF rotation already applied
        stored = strip_metadata(image)
        digest = hashlib.sha256(stored).hexdigest()
        now = datetime.now(timezone.utc)
        folder = CONTRIBUTIONS_DIR / now.strftime('%Y-%m-%d')
        folder.mkdir(parents=True, exist_ok=True)
        record_id = digest[:16] if feedback is None else f'{digest[:16]}-{uuid4().hex}'
        record = {'sha256': digest, 'received_at': now.isoformat(timespec='seconds'), 'consent': True,
                  'purpose': 'review_queue_only', 'never_test': True, 'source': 'user_contribution',
                  'metadata_removed': True, 'meta': drop_location(meta_obj)}
        if feedback is not None and feedback.demo_id is not None:
            record['never_train'] = True
        image_path = folder / f'{record_id}.jpg'
        record_path = folder / f'{record_id}.json'
        if feedback is None:
            image_path.write_bytes(stored)
            record_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')
        else:
            pending_path = record_path.with_suffix('.tmp')
            try:
                image_path.write_bytes(stored)
                pending_path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding='utf-8')
                pending_path.replace(record_path)
            except OSError:
                pending_path.unlink(missing_ok=True)
                image_path.unlink(missing_ok=True)
                raise
        return {'saved': True, 'id': record_id, 'purpose': 'review_queue_only'}
    finally:
        file.file.close()
