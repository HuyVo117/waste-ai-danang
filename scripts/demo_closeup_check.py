"""Quick sanity check before a demo: does the detector find the expected group on the 12 close-up demo photos?

Not an evaluation set (the photos were picked while the old model was live, so they favour it); it only catches
regressions like v5b (3/12). Writes eval/demo_checks/<run>.json, which scripts/training_log.py shows.

  backend/.venv-linux/bin/python scripts/demo_closeup_check.py --run <run name> [--imgsz 960] [--weights <best.pt>]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / 'data/demo_extra_buoichieu'
EXPECTED = {'01': 'bottle_jar', '02': 'bottle_jar', '03': 'can', '04': 'cap_lid', '05': 'carton', '06': 'carton',
            '07': 'bag_film_wrapper', '08': 'bag_film_wrapper', '09': 'carton', '10': 'other_litter', '11': 'other_litter', '14': 'cup'}
# ADR D18: photo 10 is a foam tray, so an 11-class model may also answer styrofoam.
ALSO = {'10': 'styrofoam'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--weights', type=Path)
    ap.add_argument('--imgsz', type=int, default=960)
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(args.weights or ROOT / 'runs/waste_pilot' / args.run / 'weights/best.pt'))
    rows = []
    for photo in sorted(p for p in PHOTOS.glob('*.jpg') if p.name[:2] in EXPECTED):
        r = model.predict(str(photo), imgsz=args.imgsz, conf=0.25, device='cpu', verbose=False)[0]
        found = sorted({r.names[int(c)] for c in r.boxes.cls.tolist()})
        rows.append({'photo': photo.name, 'expected': EXPECTED[photo.name[:2]], 'found': found, 'hit': bool({EXPECTED[photo.name[:2]], ALSO.get(photo.name[:2])} & set(found))})
    out = ROOT / 'eval/demo_checks' / f'{args.run}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'run': args.run, 'imgsz': args.imgsz, 'hits': sum(r['hit'] for r in rows), 'total': len(rows), 'photos': rows}, indent=1))
    print(f"{args.run}: {sum(r['hit'] for r in rows)}/{len(rows)} " + ''.join('✓' if r['hit'] else '·' for r in rows))


if __name__ == '__main__':
    main()
