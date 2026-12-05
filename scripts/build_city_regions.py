"""Build configs/city_regions.json: simplified administrative boundaries of the cities with a rule set.

Run by hand only when a city is added or a boundary changes (ADR D11). The app never calls this or any
outside service: the browser maps coordinates to a city offline with the committed file.
Source: OpenStreetMap through Nominatim /lookup (polygon_threshold simplifies to ~300 m).
Data (c) OpenStreetMap contributors, ODbL 1.0: the attribution travels with the file and is shown in the UI.

  backend/.venv-linux/bin/python scripts/build_city_regions.py
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'configs/city_regions.json'
RELATIONS = {'danang': 1891418, 'nagasaki': 4011885, 'yokkaichi': 4538624}   # OSM relation ids (admin boundary)
THRESHOLD = 0.003
USER_AGENT = 'waste-sorting-thesis-boundary-build/1.0'


def fetch() -> list[dict]:
    query = urllib.parse.urlencode({'osm_ids': ','.join(f'R{r}' for r in RELATIONS.values()), 'format': 'json',
                                    'polygon_geojson': 1, 'polygon_threshold': THRESHOLD})
    request = urllib.request.Request(f'https://nominatim.openstreetmap.org/lookup?{query}', headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def build(rows: list[dict]) -> dict:
    by_id = {int(r['osm_id']): r for r in rows}
    cities = {}
    for city, relation in RELATIONS.items():
        row = by_id[relation]
        geometry = row['geojson']
        polygons = [geometry['coordinates']] if geometry['type'] == 'Polygon' else geometry['coordinates']
        polygons = [[[[round(x, 5), round(y, 5)] for x, y in ring] for ring in polygon] for polygon in polygons]
        xs = [x for p in polygons for x, _ in p[0]]
        ys = [y for p in polygons for _, y in p[0]]
        cities[city] = {'osm_relation': relation, 'osm_name': row['display_name'],
                        'bbox': [min(xs), min(ys), max(xs), max(ys)], 'polygons': polygons}
    return {'version': 1, 'built': date.today().isoformat(),
            'source': f'OpenStreetMap administrative boundaries via Nominatim /lookup, polygon_threshold {THRESHOLD}',
            'license': 'Data © OpenStreetMap contributors, ODbL 1.0, https://www.openstreetmap.org/copyright',
            'coordinates': '[longitude, latitude], WGS84; polygons = [outer ring, holes...]',
            'cities': cities}


def main() -> int:
    data = build(fetch())
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print(f"{OUT.relative_to(ROOT)}: " + ', '.join(f"{c} {sum(len(r) for p in v['polygons'] for r in p)} điểm" for c, v in data['cities'].items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
