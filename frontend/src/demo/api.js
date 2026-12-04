import { errorMessage } from './logic.mjs';

// Same origin: Vite proxies /api in development; FastAPI serves the built app in the demo.
export async function api(path, { method = 'GET', json, form, signal, timeoutMs = 60000 } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  signal?.addEventListener('abort', () => controller.abort());
  try {
    const init = { method, signal: controller.signal, credentials: 'same-origin' };
    if (json !== undefined) { init.body = JSON.stringify(json); init.headers = { 'Content-Type': 'application/json' }; }
    if (form) init.body = form;
    const response = await fetch(path, init);
    const text = await response.text();
    let body = null;
    try { body = text ? JSON.parse(text) : null; } catch { body = null; }
    if (!response.ok) throw new Error(errorMessage(response.status, body));
    return body;
  } catch (err) {
    if (err.name === 'AbortError') throw new Error(signal?.aborted ? 'Đã hủy.' : 'Máy chủ phản hồi quá lâu.');
    if (err instanceof TypeError) throw new Error('Không kết nối được máy chủ. Kiểm tra Wi-Fi/hotspot và địa chỉ.');
    throw err;
  } finally { clearTimeout(timer); }
}

/** Phone photos are 12 MP: rotate by EXIF, cap the long side at 1920 px (YOLO uses 640), re-encode JPEG. */
export async function prepareImage(file, maxSide = 1920) {
  if (!file || file.size === 0) throw new Error('Chọn một ảnh có nội dung.');
  if (file.size > 25 * 1024 * 1024) throw new Error('Ảnh vượt quá 25 MB.');
  let bitmap;
  try { bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch { throw new Error('Không đọc được ảnh (định dạng không hỗ trợ hoặc tệp hỏng).'); }
  try {
    if (Math.min(bitmap.width, bitmap.height) < 64) throw new Error('Ảnh quá nhỏ (cần ít nhất 64 px mỗi chiều).');
    const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
    const width = Math.round(bitmap.width * scale);
    const height = Math.round(bitmap.height * scale);
    const canvas = document.createElement('canvas');
    canvas.width = width; canvas.height = height;
    const context = canvas.getContext('2d');
    context.fillStyle = '#fff'; context.fillRect(0, 0, width, height);
    context.drawImage(bitmap, 0, 0, width, height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.9));
    if (!blob) throw new Error('Trình duyệt không chuẩn hóa được ảnh.');
    return { file: new File([blob], 'photo.jpg', { type: 'image/jpeg' }), url: URL.createObjectURL(blob), width, height };
  } finally { bitmap.close(); }
}
