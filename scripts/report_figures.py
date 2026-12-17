"""Figures for the report chapter on model comparison (docs/report/). Numbers come from eval/scorecards and
eval/training_runs.csv; bin outcomes and data counts are the measured values recorded in docs (ADR D16/D17/D19).

  backend/.venv-linux/bin/python scripts/report_figures.py
"""
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/report/figures'
plt.rcParams.update({'font.family': 'Noto Sans', 'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.spines.top': False, 'axes.spines.right': False})
TEXT, MUTED, GRID, HILITE, OTHER = '#191919', '#666666', '#e5e5e5', '#257de0', '#b8b8b8'
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']   # validated, adjacent
GOOD, WARN, CRIT, NEUTRAL = '#0aac23', '#fbb315', '#dc3c3d', '#c9c9c9'

RUNS = [('yolo26n_multisource30_v1', 'v1.0'), ('yolo26n_v4_640', 'v4-640'), ('yolo26n_v4_960', 'v4-960'),
        ('yolo26n_v5a_960_e80', 'v5a'), ('yolo26s_v5b_960_e60', 'v5b (26s)'), ('yolo26n_v6_960', 'v6'),
        ('yolo26n_v7a_960', 'v7a'), ('yolo26n_v7b_960', 'v7b'), ('yolo26n_v7c_960', 'v7c')]
SETS = [('smoke_v3_val', 'Smoke (267 ảnh, chủ yếu băng chuyền)'), ('plitter_test_v1', 'Lề đường (122 ảnh)'),
        ('closeup_test_v1', 'Chụp cận (160 ảnh)')]


def micro(v):
    tp = fp = gt = 0
    for c in v['per_class'].values():
        p, r, g = c.get('precision@0.25'), c.get('recall@0.25'), c['gt']
        if not g:
            continue
        t = (r or 0) * g
        tp, gt = tp + t, gt + g
        fp += (t / p - t) if p else 0
    return tp / gt, (tp / (tp + fp) if tp + fp else 0.0)


def metrics():
    runs = {r['run']: r for r in csv.DictReader(open(ROOT / 'eval/training_runs.csv', encoding='utf-8'))}
    cards = {}
    for f in glob.glob(str(ROOT / 'eval/scorecards/*.json')):
        d = json.load(open(f, encoding='utf-8'))
        for k, v in d['test_sets'].items():
            cards.setdefault(d['model'].get('sha256'), {}).setdefault(k, v)
    out = {}
    for run, short in RUNS:
        sets = cards.get(runs[run]['sha256'], {})
        out[short] = {'demo': runs[run]['demo_photos']}
        for s, _ in SETS:
            if s in sets:
                rec, pre = micro(sets[s])
                out[short][s] = {'map50': sets[s]['map50'], 'map50_95': sets[s]['map50_95'], 'recall': rec, 'precision': pre}
    return out


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fig_map(m):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    names = [s for _, s in RUNS][::-1]
    for ax, (key, title) in zip(axes, SETS):
        vals = [m[n].get(key, {}).get('map50_95') for n in names]
        best = max(v for v in vals if v is not None)
        for i, (n, v) in enumerate(zip(names, vals)):
            if v is None:
                ax.text(0.005, i, 'chưa đo', va='center', fontsize=8, color=MUTED)
                continue
            ax.barh(i, v, height=0.62, color=HILITE if n == 'v1.0' else OTHER)
            if n == 'v1.0' or v == best:
                ax.text(v + 0.008, i, f'{v:.3f}', va='center', fontsize=8, color=TEXT)
        ax.set_title(title, fontsize=9, color=TEXT, loc='left')
        ax.set_yticks(range(len(names)), names)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(0.25, best * 1.25))
        ax.set_xlabel('mAP50-95')
    fig.suptitle('mAP50-95 trên 3 tập test đã khóa (xanh: v1.0, model demo; có ghi số: v1.0 và model cao nhất)',
                 fontsize=10, color=TEXT, x=0.01, ha='left')
    fig.tight_layout()
    save(fig, 'h1_map50_95.png')


# points that overlap get one shared label; the street cluster is described in one note (tables carry exact values)
LABELS = {'plitter_test_v1': {'v1.0': ('v1.0', (5, 3)), 'v4-640': ('v4-640', (5, 3))},
          'closeup_test_v1': {'v1.0': ('v1.0, v7a (trùng nhau)', (6, 2)), 'v4-960': ('v4-960', (6, -9)), 'v5a': ('v5a', (6, 2)),
                              'v5b (26s)': ('v5b (26s)', (6, -9)), 'v6': ('v6 (cùng nguồn)', (-6, -10)),
                              'v7b': ('v7b', (6, 2)), 'v7c': ('v7c', (6, 2))}}


def fig_pr(m):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes, SETS[1:]):
        for n, row in m.items():
            if key not in row:
                continue
            r, p = row[key]['recall'], row[key]['precision']
            ax.scatter(r, p, s=46, color=HILITE if n == 'v1.0' else OTHER, edgecolor='white', linewidth=2, zorder=4 if n == 'v1.0' else 3)
            if n in LABELS[key]:
                text, off = LABELS[key][n]
                ax.annotate(text, (r, p), xytext=off, textcoords='offset points', fontsize=7.5,
                            color=TEXT if n == 'v1.0' else MUTED, ha='right' if off[0] < 0 else 'left')
        if key == 'plitter_test_v1':
            ax.text(0.56, 0.43, 'cụm v4-960 … v7c:\nrecall 0,46–0,53', fontsize=7.5, color=MUTED)
        ax.set_title(title, fontsize=9, color=TEXT, loc='left')
        ax.set_xlabel('Recall (tìm thấy bao nhiêu vật)')
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0.1, 1.0)
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel('Precision (box đúng loại)')
    fig.suptitle('Recall và precision ở ngưỡng tin cậy 0,25 (ngưỡng ứng dụng dùng)', fontsize=10, color=TEXT, x=0.01, ha='left')
    fig.tight_layout()
    save(fig, 'h2_recall_precision.png')


def fig_data():
    # train-split image counts per dataset version, from data/processed/<version>/manifest.json (17/12/2026)
    versions = [('v1.0 (bộ v3)', [1000, 600, 0, 0, 0, 0, 55]),
                ('v4-*, v5a, v5b (bộ v4)', [1000, 309, 1087, 0, 0, 0, 55]),
                ('v6 (bộ v5)', [900, 556, 978, 800, 0, 0, 49]),
                ('v7a', [869, 274, 961, 0, 3365, 0, 49]),
                ('v7b', [869, 274, 961, 0, 3521, 1469, 49]),
                ('v7c', [869, 274, 961, 0, 2006, 1469, 49])]
    cats = ['WaRP (băng chuyền)', 'TACO', 'pLitterStreet (lề đường)', 'Drinking Waste (chai, lon cận)',
            'Ảnh nhóm tự gắn nhãn', 'Roboflow (đầu lọc, rác VN)', 'Ảnh không rác']
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, (name, counts) in enumerate(versions[::-1]):
        left = 0
        for c, (cat, n) in enumerate(zip(cats, counts)):
            if n:
                ax.barh(i, n, left=left, height=0.62, color=SERIES[c], edgecolor='white', linewidth=2)
            left += n
        ax.text(left + 60, i, f'{left:,}'.replace(',', '.'), va='center', fontsize=8, color=TEXT)
    ax.set_yticks(range(len(versions)), [v for v, _ in versions[::-1]])
    ax.set_xlabel('Số ảnh train')
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SERIES[c]) for c in range(len(cats))], cats, ncol=4, fontsize=7.5,
              frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0))
    ax.set_xlim(0, 7900)
    save(fig, 'h3_du_lieu_train.png')


def fig_demo(m):
    names = [s for _, s in RUNS]
    vals = [int(m[n]['demo'].split('/')[0]) for n in names]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(len(names)), vals, width=0.62, color=[HILITE if n == 'v1.0' else OTHER for n in names])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, f'{v}/12', ha='center', fontsize=8, color=TEXT)
    ax.axhline(10, color=MUTED, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(len(names) - 0.5, 10.2, 'yêu cầu: từ 10/12 trở lên (D15)', ha='right', fontsize=8, color=MUTED)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 13)
    ax.set_ylabel('Ảnh nhận đúng nhóm')
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title('12 ảnh demo chụp cận: số ảnh model nhận đúng nhóm vật', fontsize=10, color=TEXT, loc='left')
    save(fig, 'h4_anh_demo.png')


def fig_bins():
    # 182 objects with a known right bin; scripts/diag_bins_lockset.py (ADR D16, D17, D19)
    rows = {'Chụp cận': [('v1.0', 98, 0, 56, 28), ('v4-960', 87, 0, 59, 36), ('v7a', 105, 0, 40, 37),
                         ('v7b', 97, 0, 26, 59), ('v7c', 85, 2, 29, 66)],
            'Lề đường': [('v1.0', 5, 0, 43, 134), ('v4-960', 37, 0, 72, 73), ('v7a', 42, 0, 77, 63),
                         ('v7b', 44, 0, 72, 66), ('v7c', 42, 0, 76, 64)]}
    labels = ['Đúng thùng', 'Sai thùng', 'Hỏi lại (REVIEW)', 'Bỏ sót']
    colors = [GOOD, CRIT, WARN, NEUTRAL]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    for ax, (title, data) in zip(axes, rows.items()):
        for i, (name, *vals) in enumerate(data[::-1]):
            left = 0
            for v, c in zip(vals, colors):
                if v:
                    ax.barh(i, v, left=left, height=0.62, color=c, edgecolor='white', linewidth=2)
                left += v
            ax.text(vals[0] / 2, i, str(vals[0]), ha='center', va='center', fontsize=7.5, color='white')
            if vals[1]:
                ax.text(vals[0] + vals[1] + 2, i - 0.42, f'{vals[1]} sai', fontsize=7, color=CRIT)
        ax.set_yticks(range(len(data)), [d[0] for d in data[::-1]])
        ax.set_title(f'{title} (182 vật)', fontsize=9, color=TEXT, loc='left')
        ax.set_xlim(0, 182)
        ax.set_xlabel('Số vật')
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], labels, ncol=4, fontsize=7.5, frameon=False,
                   loc='lower left', bbox_to_anchor=(0, 1.08))
    fig.tight_layout()
    save(fig, 'h5_ket_qua_thung.png')


if __name__ == '__main__':
    m = metrics()
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / 'metrics.json').write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding='utf-8')
    fig_map(m)
    fig_pr(m)
    fig_data()
    fig_demo(m)
    fig_bins()
    print('figures ->', OUT)
