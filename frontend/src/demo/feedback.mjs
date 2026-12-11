const clamp = (value) => Math.max(0, Math.min(1, value));

export function imagePoint(event, frame) {
  return [clamp((event.clientX - frame.left) / frame.width), clamp((event.clientY - frame.top) / frame.height)];
}

export function boxFromPoints([x1, y1], [x2, y2]) {
  return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
}

export function modelBox([x1, y1, x2, y2], width, height) {
  return [clamp(x1 / width), clamp(y1 / height), clamp(x2 / width), clamp(y2 / height)];
}

export function addAnnotation(annotations, next) {
  const existing = next.object_index == null ? -1 : annotations.findIndex((a) => a.object_index === next.object_index);
  return existing < 0 ? [...annotations, next] : annotations.map((a, i) => i === existing ? next : a);
}
