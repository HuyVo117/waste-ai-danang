"""Design diagrams for the thesis report (docs/report/BAO_CAO_DO_AN.md, chương 2–3).

Graphviz (`dot`) draws the architecture, activity, database and pipeline diagrams; matplotlib draws the
use-case and sequence diagrams (UML shapes graphviz cannot lay out) and the v1.0 training curve.

  backend/.venv-linux/bin/python scripts/report_diagrams.py
"""
import csv
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/report/figures'
FONT = 'Noto Sans'
INK, MUTED, GREEN, SEA, RED, AMBER = '#1f2a24', '#56665d', '#2f7d4f', '#2a6f97', '#b3261e', '#9a6b00'
plt.rcParams.update({'font.family': FONT, 'font.size': 9})


def dot(name, src):
    head = (f'graph [fontname="{FONT}", fontsize=11, bgcolor=white, pad=0.2, dpi=170];'
            f'node [fontname="{FONT}", fontsize=10, color="{INK}", fontcolor="{INK}"];'
            f'edge [fontname="{FONT}", fontsize=9, color="{MUTED}", fontcolor="{MUTED}"];')
    src = src.replace('{', '{' + head, 1)
    subprocess.run(['dot', '-Tpng', '-o', str(OUT / f'{name}.png')], input=src.encode(), check=True)


def architecture():
    dot('h6_kien_truc', f'''digraph G {{ rankdir=TB; compound=true; node [shape=box, style="rounded"];
  subgraph cluster_client {{ label="Thiết bị người dùng (trình duyệt)"; color="{SEA}"; fontcolor="{SEA}";
    phone [label="Điện thoại\\n(camera, GPS/EXIF)"]; screen [label="Màn hình lớn\\n#/display (mã QR)"];
    unit [label="Đơn vị xử lý\\n#/xu-ly"]; labeler [label="Nhóm gắn nhãn\\n#/label"]; }}
  subgraph cluster_server {{ label="Laptop máy chủ (FastAPI + Uvicorn, mạng LAN / Tailscale)"; color="{GREEN}"; fontcolor="{GREEN}";
    spa [label="Giao diện React 19 + Vite\\n(frontend/dist)"]; mw [label="AccessCodeMiddleware\\n(mã truy cập)"];
    api [label="API /api/decision, /api/pair,\\n/api/litter-reports, /api/label"];
    yolo [label="YOLO26n v1.0\\n9 nhóm vật (640 px)", style="rounded,filled", fillcolor="#e5f1e7"];
    bat [label="YOLO26n-cls\\nsàng lọc pin (224 px)", style="rounded,filled", fillcolor="#e5f1e7"];
    de [label="Decision Engine v1\\nnhóm → vật liệu → thùng", style="rounded,filled", fillcolor="#e5f1e7"];
    cfg [label="configs/*.yaml, *.json\\n(taxonomy, quy định thành phố,\\nđơn vị xử lý)", shape=note];
    db [label="SQLite\\nlitter_reports,\\nprediction_history", shape=cylinder];
    cache [label="Bộ nhớ đệm phân tích\\n(RAM, 3 giờ)", shape=cylinder]; }}
  osm [label="OpenStreetMap\\n(bản đồ nền, cần Internet)", shape=box, style="dashed"];
  city [label="Kênh chính thức của thành phố\\n(Tổng đài 1022 Đà Nẵng)", shape=box, style="dashed"];
  phone -> spa; screen -> spa; unit -> spa; labeler -> spa; spa -> mw -> api;
  api -> yolo; api -> bat; yolo -> de; bat -> de; cfg -> de [style=dashed]; api -> db; api -> cache;
  phone -> osm [style=dashed]; phone -> city [style=dashed, label="người dân tự chuyển tiếp"]; }}''')


def pipeline():
    dot('h12_quy_trinh_du_lieu', f'''digraph G {{ rankdir=LR; node [shape=box, style="rounded"];
  src [label="Nguồn ảnh công khai\\nWaRP, TACO, pLitterStreet,\\nDrinking Waste, Roboflow, ..."];
  team [label="Ảnh nhóm tự gắn nhãn\\n(công cụ #/label)"];
  map [label="Ánh xạ nhãn về\\n9 nhóm (v7: 11 nhóm)"]; dedup [label="Loại ảnh gần trùng\\nvới tập test (dHash,\\n4 góc xoay + lật)"];
  split [label="Chia train / val\\ntheo nhóm (video,\\ncamera, cảnh)"]; train [label="Huấn luyện YOLO26\\n(Ultralytics 8.4.208,\\nRTX 4050 6 GB)"];
  lock [label="Tập test đã khóa\\n(hash trong eval/locks)", shape=cylinder];
  ev [label="eval/run_eval.py\\nmAP + CI95, kết quả\\ntheo thùng, ảnh demo"];
  gate [label="Đạt mọi điều kiện\\nADR D15 so với v1.0?", shape=diamond];
  swap [label="Đổi model demo\\n(khi nhóm duyệt)"]; keep [label="Giữ v1.0,\\nghi TRAINING_LOG"];
  src -> map; team -> map; map -> dedup -> split -> train -> ev; lock -> ev; lock -> dedup [style=dashed];
  ev -> gate; gate -> swap [label="có"]; gate -> keep [label="không"]; }}''')


def activity():
    dot('h10_hoat_dong_decision_engine', f'''digraph G {{ rankdir=TB; nodesep=0.35; ranksep=0.3;
  node [shape=box, style="rounded"];
  start [shape=circle, label="", width=0.2, style=filled, fillcolor="{INK}"];
  det [label="Detector trả về các vật: nhóm, độ tin cậy, box"]; adapt [label="Ánh xạ nhóm v1 → nhóm taxonomy v2"];
  q1 [shape=diamond, label="Nhánh pin nghi\\nlà pin?"]; q2 [shape=diamond, label="Nhóm thuộc\\nđường HAZARD\\n(medical)?"];
  q2b [shape=diamond, label="Độ tin cậy\\n≥ 0,50?"];
  q3 [shape=diamond, label="other_litter, độ tin cậy < 0,50,\\ncạnh box < 32 px\\nhoặc ảnh kém?"];
  q4 [shape=diamond, label="Vật liệu chưa chắc\\nhoặc cần hỏi\\n“dính thức ăn?”"];
  hz [label="HAZARD\\ncảnh báo, giữ riêng", style="rounded,filled", fillcolor="#fde7e5", color="{RED}"];
  rv [label="REVIEW\\nkhông chỉ thùng, hỏi lại", style="rounded,filled", fillcolor="#fdf3dc", color="{AMBER}"];
  cf [label="CONFIRM\\nhỏi người dùng", style="rounded,filled", fillcolor="#e3eff6", color="{SEA}"];
  ac [label="ACCEPT\\nchỉ thùng ngay", style="rounded,filled", fillcolor="#e5f1e7", color="{GREEN}"];
  ans [label="Người dùng trả lời\\n(POST /api/decision/resolve)"];
  city [label="Áp quy định thành phố đã chọn\\n(Đà Nẵng: Luật BVMT 2020, Điều 75)"];
  end [shape=doublecircle, label="", width=0.15, style=filled, fillcolor="{INK}"];
  start -> det -> adapt -> q1; q1 -> hz [label="có"]; q1 -> q2 [label="không"];
  q2 -> q2b [label="có"]; q2b -> hz [label="có"]; q2b -> rv [label="không"];
  q2 -> q3 [label="không"]; q3 -> rv [label="có"]; q3 -> q4 [label="không"];
  q4 -> cf [label="có"]; q4 -> ac [label="không"]; cf -> ans -> city; ac -> city; city -> end; hz -> end; rv -> end; }}''')


def database():
    def table(name, rows):
        cells = ''.join(f'<tr><td align="left">{c}</td><td align="left">{f'<font color="{MUTED}">{t}</font>' if t else ' '}</td></tr>' for c, t in rows)
        return (f'{name} [shape=plain, label=<<table border="1" cellborder="0" cellspacing="0" cellpadding="3" color="{INK}">'
                f'<tr><td colspan="2" bgcolor="#e5f1e7"><b>{name}</b></td></tr>{cells}</table>>];')
    lr = [('id (PK)', 'INTEGER'), ('created_at', 'TEXT'), ('latitude, longitude', 'REAL'), ('address', 'TEXT'),
          ('description', 'TEXT'), ('image_base64', 'TEXT'), ('detected_waste_classes', 'TEXT (JSON)'),
          ('severity', 'TEXT'), ('status', 'TEXT'), ('resolved_at, resolved_note', 'TEXT'), ('upvotes', 'INTEGER'),
          ('reported_by', 'TEXT'), ('source_type, source_name', 'TEXT'), ('source_url, title', 'TEXT'), ('city_id', 'TEXT')]
    ph = [('id (PK)', 'INTEGER'), ('created_at', 'TEXT'), ('filename', 'TEXT'), ('predicted_class, label_vi', 'TEXT'),
          ('confidence', 'REAL'), ('is_uncertain', 'INTEGER'), ('probabilities_json', 'TEXT'),
          ('quality_assessment_json', 'TEXT'), ('feedback_is_correct', 'INTEGER'), ('feedback_correct_class', 'TEXT'),
          ('detection_status', 'TEXT'), ('...', '')]
    cu = [('cities.&lt;city_id&gt;', ''), ('unit_vi', 'chuỗi'), ('channels[]', 'label, value, href'),
          ('source_url, source_checked_on', 'chuỗi'), ('verification_status', 'chuỗi')]
    dot('h11_csdl', f'''digraph G {{ rankdir=LR; nodesep=0.6;
  {table('litter_reports', lr)} {table('prediction_history', ph)}
  cleanup_units [shape=plain, label=<<table border="1" cellborder="0" cellspacing="0" cellpadding="3" color="{SEA}" style="dashed">
    <tr><td colspan="2" bgcolor="#e3eff6"><b>cleanup_units.json</b> (tệp cấu hình)</td></tr>
    {''.join(f'<tr><td align="left">{c}</td><td align="left">{f'<font color="{MUTED}">{t}</font>' if t else ' '}</td></tr>' for c, t in cu)}</table>>];
  litter_reports -> cleanup_units [label="city_id → cities.<city_id>", style=dashed]; }}''')


def actor(ax, x, y, name):
    ax.add_patch(plt.Circle((x, y + 0.42), 0.12, fill=False, lw=1.2, color=INK))
    ax.plot([x, x], [y + 0.3, y - 0.05], color=INK, lw=1.2)
    ax.plot([x - 0.2, x + 0.2], [y + 0.18, y + 0.18], color=INK, lw=1.2)
    ax.plot([x, x - 0.16], [y - 0.05, y - 0.32], color=INK, lw=1.2)
    ax.plot([x, x + 0.16], [y - 0.05, y - 0.32], color=INK, lw=1.2)
    ax.text(x, y - 0.5, name, ha='center', va='top', fontsize=9, color=INK)


def use_cases():
    fig, ax = plt.subplots(figsize=(10, 8.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 11); ax.axis('off')
    ax.add_patch(Rectangle((2.3, 0.3), 7.4, 10.4, fill=False, lw=1.2, color=GREEN))
    ax.text(6, 10.45, 'Hệ thống phân loại rác và phản ánh điểm rác', ha='center', fontsize=10, color=GREEN, weight='bold')
    cases = {
        'uc1': (6, 9.7, 'UC01 Phân loại rác bằng ảnh'), 'uc2': (6, 8.95, 'UC02 Trả lời câu hỏi xác nhận'),
        'uc3': (6, 8.2, 'UC03 Chọn thành phố / quy định'), 'uc4': (6, 7.45, 'UC04 Tra cứu theo tên vật'),
        'uc5': (6, 6.7, 'UC05 Báo điểm rác (ảnh + vị trí)'), 'uc6': (6, 5.95, 'UC06 Xem bản đồ điểm rác'),
        'uc7': (6, 5.2, 'UC07 Xem thu gom và rác nguy hại'), 'uc8': (6, 4.45, 'UC08 Ghép điện thoại với màn hình lớn'),
        'uc9': (6, 3.7, 'UC09 Gửi ảnh góp ý cho nhóm'), 'uc10': (6, 2.95, 'UC10 Xử lý phản ánh'),
        'uc11': (6, 2.2, 'UC11 Gắn nhãn ảnh huấn luyện'), 'uc12': (6, 1.45, 'UC12 Xem đánh giá và thông tin model'),
        'uc13': (6, 0.75, 'UC13 Xem lịch sử phân loại'),
    }
    for x, y, t in cases.values():
        ax.add_patch(Ellipse((x, y), 6.6, 0.62, fill=True, facecolor='#f4f8f2', edgecolor=INK, lw=1))
        ax.text(x, y, t, ha='center', va='center', fontsize=8.6, color=INK)
    actors = {'dan': (1.0, 7.3, 'Người dân'), 'man': (1.0, 3.3, 'Người trình bày\n(màn hình lớn)'),
              'unit': (11.0, 3.2, 'Đơn vị xử lý'), 'lab': (11.0, 1.3, 'Nhóm phát triển\n(gắn nhãn)')}
    for x, y, n in actors.values():
        actor(ax, x, y, n)
    links = {'dan': ['uc1', 'uc2', 'uc3', 'uc4', 'uc5', 'uc6', 'uc7', 'uc9', 'uc13'], 'man': ['uc8', 'uc12'],
             'unit': ['uc10', 'uc6'], 'lab': ['uc11', 'uc12']}
    for a, ucs in links.items():
        ax0, ay0, _ = actors[a]
        for u in ucs:
            ux, uy, _ = cases[u]
            sx = ax0 + (0.3 if ax0 < 6 else -0.3)
            ex = ux + (-3.3 if ax0 < 6 else 3.3)
            ax.plot([sx, ex], [ay0 + 0.15, uy], color=MUTED, lw=0.7)
    # «include»: báo điểm rác dùng kết quả phân loại
    ax.annotate('', xy=(8.6, 9.55), xytext=(8.9, 6.85), arrowprops=dict(arrowstyle='->', ls='--', color=SEA, lw=0.9,
                                                                         connectionstyle='arc3,rad=0.3'))
    ax.text(9.25, 8.2, '«extend»', fontsize=8, color=SEA, rotation=90, va='center')
    fig.savefig(OUT / 'h7_use_case.png', dpi=170, bbox_inches='tight'); plt.close(fig)


LABEL_BOX = dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none')


def sequence(name, parts, msgs, height):
    fig, ax = plt.subplots(figsize=(10, height))
    n = len(parts); xs = [1 + i * (10 / (n - 1)) * 0.9 for i in range(n)]
    top = len(msgs) + 1.2
    ax.set_xlim(0, 11); ax.set_ylim(-0.5, top + 0.8); ax.axis('off')
    for x, p in zip(xs, parts):
        ax.add_patch(FancyBboxPatch((x - 0.8, top - 0.2), 1.6, 0.95, boxstyle='round,pad=0.02', facecolor='#e5f1e7', edgecolor=GREEN))
        ax.text(x, top + 0.27, p, ha='center', va='center', fontsize=8.6, color=INK, linespacing=1.1)
        ax.plot([x, x], [top - 0.2, 0], color=MUTED, lw=0.8, ls='--')
    for i, (a, b, text, kind) in enumerate(msgs):
        y = top - 0.8 - i
        if a == b:
            x = xs[a]
            ax.annotate('', xy=(x + 0.05, y - 0.35), xytext=(x + 0.05, y), arrowprops=dict(arrowstyle='->', color=INK,
                        connectionstyle='arc,angleA=0,angleB=0,armA=40,armB=40,rad=4', lw=0.9))
            ax.text(x + 0.5, y - 0.15, text, fontsize=8, color=INK, va='center', bbox=LABEL_BOX, zorder=3)
            continue
        ax.annotate('', xy=(xs[b], y), xytext=(xs[a], y),
                    arrowprops=dict(arrowstyle='->', color=SEA if kind == 'r' else INK, lw=0.9, ls='--' if kind == 'r' else '-'))
        ax.text((xs[a] + xs[b]) / 2, y + 0.1, text, ha='center', va='bottom', fontsize=8, color=INK, bbox=LABEL_BOX, zorder=3)
    fig.savefig(OUT / f'{name}.png', dpi=170, bbox_inches='tight'); plt.close(fig)


def sequences():
    sequence('h8_tuan_tu_phan_loai', ['Người dân', 'Giao diện\n(điện thoại)', 'API FastAPI', 'YOLO v1.0 +\nnhánh pin', 'Decision\nEngine'], [
        (0, 1, 'Chụp / chọn ảnh', 's'), (1, 1, 'Thu nhỏ cạnh dài tối đa 1.920 px, JPEG 0,9', 's'),
        (1, 2, 'POST /api/decision/analyze (ảnh, city)', 's'), (2, 2, 'Kiểm tra mã truy cập, chất lượng ảnh', 's'),
        (2, 3, 'Phát hiện vật (ngưỡng 0,25)', 's'), (3, 2, 'Box, nhóm, độ tin cậy, điểm nghi pin', 'r'),
        (2, 4, 'decide() cho từng vật', 's'), (4, 2, 'ACCEPT / CONFIRM / REVIEW / HAZARD', 'r'),
        (2, 1, 'Kết quả + analysis_id (ảnh không lưu)', 'r'), (1, 0, 'Khoanh vật, chỉ thùng, câu hỏi', 'r'),
        (0, 1, 'Trả lời câu hỏi (vd. “không dính thức ăn”)', 's'), (1, 2, 'POST /api/decision/resolve', 's'),
        (2, 4, 'resolve()', 's'), (4, 2, 'Thùng cuối cùng', 'r'), (2, 1, 'Thùng + hướng dẫn bỏ rác', 'r')], 7.6)
    sequence('h9_tuan_tu_bao_diem_rac', ['Người dân', 'Giao diện\n(ReportPanel)', 'API FastAPI', 'SQLite', 'Đơn vị xử lý\n(#/xu-ly)'], [
        (0, 1, 'Bấm “Báo điểm rác này”', 's'), (1, 2, 'GET regions, units, cities', 's'), (2, 1, 'Ranh giới thành phố, kênh tiếp nhận', 'r'),
        (1, 1, 'Lấy vị trí: EXIF / vị trí hiện tại / bản đồ', 's'), (1, 1, 'cityAt(lat, lon) ra city_id', 's'),
        (0, 1, 'Nhập mô tả, mức độ, bấm “Gửi phản ánh”', 's'), (1, 2, 'POST /api/litter-reports (ảnh, tọa độ, city_id)', 's'),
        (2, 2, 'Thu nhỏ ảnh, bỏ EXIF; kiểm tra city_id', 's'), (2, 3, 'INSERT litter_reports', 's'),
        (2, 1, 'Mã phản ánh #id', 'r'), (1, 0, 'Kênh chính thức + nội dung để chuyển tiếp', 'r'),
        (4, 2, 'GET /api/litter-reports?source_type=citizen', 's'), (4, 2, 'PATCH /api/litter-reports/{id}/status', 's'),
        (2, 3, 'UPDATE status, resolved_note', 's')], 7.2)


def training_curve():
    rows = list(csv.DictReader(open(ROOT / 'runs/waste_pilot/yolo26n_multisource30_v1/results.csv')))
    ep = [int(r['epoch']) for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    for key, label, c in (('train/box_loss', 'box loss (train)', GREEN), ('val/box_loss', 'box loss (val)', SEA),
                          ('train/cls_loss', 'cls loss (train)', AMBER), ('val/cls_loss', 'cls loss (val)', RED)):
        a.plot(ep, [float(r[key]) for r in rows], label=label, color=c, lw=1.6)
    a.set_xlabel('Epoch'); a.set_ylabel('Giá trị loss (không đơn vị)'); a.legend(frameon=False, fontsize=8)
    for key, label, c in (('metrics/mAP50(B)', 'mAP50', SEA), ('metrics/mAP50-95(B)', 'mAP50-95', GREEN)):
        b.plot(ep, [float(r[key]) for r in rows], label=label, color=c, lw=1.6)
    b.set_xlabel('Epoch'); b.set_ylabel('Điểm trên tập val (0–1)'); b.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        ax.spines[['top', 'right']].set_visible(False); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(OUT / 'h13_duong_hoc_v1.png', dpi=170); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    architecture(); pipeline(); activity(); database(); use_cases(); sequences(); training_curve()
    print('Wrote', sorted(p.name for p in OUT.glob('h[0-9]*_*.png')))
