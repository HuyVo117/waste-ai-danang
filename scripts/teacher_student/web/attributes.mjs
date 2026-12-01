// Taxonomy-v2 box helpers (docs/LABELING_GUIDE.md). Pure functions, unit-tested in Node.

export function newObjectBox(classId, box, origin = 'human', extra = {}) {
  return { kind: 'object', class_id: classId, box, origin, material: null, food_residue: null,
    battery_visible: false, ...extra };
}

export function newIgnoreRegion(box) {
  return { kind: 'ignore', class_id: null, box, origin: 'human', material: null, food_residue: null,
    battery_visible: false };
}

// Fields the server will reject at approval time; shown to the reviewer before saving.
export function missingForApproval(box, session) {
  if (box.kind === 'ignore') return [];
  const missing = [];
  if (box.class_id === null || box.class_id === undefined) missing.push('class');
  if (!box.material) missing.push('material');
  const name = session.taxonomy[box.class_id];
  if (name && (session.food_residue_required || []).includes(name) && !box.food_residue) missing.push('food_residue');
  return missing;
}
