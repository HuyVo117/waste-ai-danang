import { useEffect, useState } from 'react';
import { api } from './api.js';

function useData(path) {
  const [state, setState] = useState({ data: null, error: '' });
  useEffect(() => {
    const controller = new AbortController();
    api(path, { signal: controller.signal }).then((data) => setState({ data, error: '' }))
      .catch((err) => { if (!controller.signal.aborted) setState({ data: null, error: err.message }); });
    return () => controller.abort();
  }, [path]);
  return state;
}

const pct = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);
const ci = (c) => (Array.isArray(c) ? `[${pct(c[0])}; ${pct(c[1])}]` : '');

export function EvalPage() {
  const { data, error } = useData('/api/demo/scorecards');
  return <section className="page info">
    <h2>Đánh giá</h2>
    <div className="banner tone-confirm">
      <b>Chưa có số đánh giá chính thức.</b> Các tập test đóng băng ngày 07/12; baseline chính thức đo 08–10/12 trên
      <code>test_cross_v1</code> (PlastOPol), <code>test_hazard_v1</code>, <code>test_negative_v1</code>{' '}
      và <code>test_local_v1</code> nếu có. Mọi con số kèm khoảng tin cậy 95% (bootstrap theo ảnh).
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    {data?.scorecards?.map((card) => <article key={card.file} className="card">
      <h3>{card.file}</h3>
      <p className="small mono">model {card.model_sha256?.slice(0, 12)} · commit {card.git_commit?.slice(0, 8)} · {card.created_at}</p>
      {Object.entries(card.test_sets).map(([name, s]) => <div key={name}>
        <p><b>{name}</b> {s.official ? '' : <span className="badge tone-review">smoke — không phải test chính thức</span>}</p>
        <p>{s.images} ảnh · {s.objects} vật · mAP50 <b>{pct(s.map50)}</b> {ci(s.map50_ci95)} · mAP50-95 {pct(s.map50_95)} {ci(s.map50_95_ci95)}</p>
        <table className="table"><thead><tr><th>Nhóm</th><th>Số vật</th><th>AP50</th></tr></thead>
          <tbody>{Object.entries(s.per_class).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.gt}</td><td>{pct(v.ap50)}</td></tr>)}</tbody></table>
      </div>)}
    </article>)}
    {data && data.scorecards.length === 0 && <p>Chưa có scorecard nào trong <code>eval/scorecards/</code>.</p>}
    <h3>Thư viện lỗi</h3>
    <p>Sau đánh giá chính thức, trang này liệt kê 20 ca báo nhầm và 20 ca bỏ sót trên test, mỗi ca có ghi chú nguyên nhân
      (vật nhỏ, che khuất, nhầm nhóm, ánh sáng…), theo quy trình review ở mục 7 của kế hoạch.</p>
  </section>;
}

export function ModelPage() {
  const engine = useData('/api/decision/info');
  const yolo = useData('/api/yolo/capabilities');
  const battery = useData('/api/safety/capabilities');
  const t = engine.data?.thresholds;
  return <section className="page info">
    <h2>Về model</h2>
    <article className="card">
      <h3>Detector nhóm vật thể</h3>
      {yolo.error && <p className="error">{yolo.error}</p>}
      {yolo.data && <>
        <p>Trạng thái: <b>{yolo.data.status}</b> {yolo.data.runtime_ready ? '' : `— ${yolo.data.reason}`}</p>
        {yolo.data.model && <>
          <p className="small mono">{yolo.data.model.model_version} · {yolo.data.model.architecture} · ảnh {yolo.data.model.input_size}px · sha256 {yolo.data.model.checkpoint_sha256.slice(0, 16)}…</p>
          <p>Nhóm: {yolo.data.model.class_mapping.map((c) => c.label_vi).join(' · ')}</p>
        </>}
      </>}
    </article>
    <article className="card">
      <h3>Nhánh pin</h3>
      {battery.data && <p>Trạng thái: <b>{battery.data.readiness_status}</b> — {battery.data.readiness_reason}</p>}
      {battery.data?.limitations && <ul>{battery.data.limitations.map((l) => <li key={l}>{l}</li>)}</ul>}
    </article>
    <article className="card">
      <h3>Decision Engine</h3>
      {engine.data && <>
        <p className="small mono">{engine.data.engine_version} · config {engine.data.config_sha256.slice(0, 12)}</p>
        <p>Ngưỡng: tự quyết ≥ {t.accept_confidence}, nguy hại y tế ≥ {t.hazard_confidence}, vật nhỏ hơn {t.min_box_side_px}px → kiểm tra.
          <span className="badge tone-confirm">tạm thời — chưa chỉnh trên val_dev</span></p>
        <p>Detector hiện tại chưa có nhóm: {Object.values(engine.data.detector_adapters).flatMap((a) => a.missing_v2_groups).join(', ') || '—'}.</p>
        <p>Màu thùng: không hiển thị (chưa tìm thấy quy định màu thùng của Đà Nẵng). Thùng theo Khoản 1 Điều 75 Luật BVMT 2020.</p>
      </>}
    </article>
    <article className="card">
      <h3>Giới hạn & license</h3>
      <ul>
        <li>Bản thử nghiệm của đồ án; chưa kiểm định độc lập tại Đà Nẵng.</li>
        <li>Không xác nhận an toàn: không phát hiện được không có nghĩa là không có pin hay vật nguy hại.</li>
        <li>Camera không đo được phóng xạ, nhiễm khuẩn hay thành phần hóa học.</li>
        <li>YOLO (Ultralytics) phát hành theo AGPL-3.0.</li>
      </ul>
    </article>
  </section>;
}
