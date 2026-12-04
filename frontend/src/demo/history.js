// Per-device history (the browser's localStorage only; nothing is sent to the server).
import { historyEntry } from './logic.mjs';

const KEY = 'waste-history-v1';
const MAX = 40;

export function loadHistory() {
  try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { return []; }
}

function store(entries) {
  // Thumbnails can exceed the quota on small devices: drop the oldest until it fits.
  for (let n = entries.length; n > 0; n -= 1) {
    try { localStorage.setItem(KEY, JSON.stringify(entries.slice(0, n))); return; } catch { /* keep shrinking */ }
  }
}

export function upsertHistory(result, meta) {
  const entries = loadHistory().filter((e) => e.id !== meta.id);
  entries.unshift(historyEntry(result, meta));
  store(entries.slice(0, MAX));
}

export function clearHistory() {
  try { localStorage.removeItem(KEY); } catch { /* storage blocked: nothing to clear */ }
}

/** Small JPEG data URL of an image URL (same origin or blob:), for the history list. */
export async function thumbnail(url, side = 160) {
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const scale = Math.min(1, side / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(img.naturalWidth * scale); canvas.height = Math.round(img.naturalHeight * scale);
    canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.7);
  } catch { return null; }
}
