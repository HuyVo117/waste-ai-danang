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
  return <div className="page info">
    <header className="page-head">
      <h1>Đánh giá model</h1>
      <p className="lead">Các tập kiểm thử đóng băng ngày 07/12; số đo chính thức đầu tiên có trong khoảng 08–10/12, trên ảnh rác từ nguồn khác (PlastOPol), ảnh pin và rác y tế, ảnh không có rác, và ảnh chụp tại Đà Nẵng nếu kịp. Mọi con số đi kèm khoảng tin cậy 95%.</p>
    </header>
    <p className="notice tone-confirm">Chưa có số đánh giá chính thức. Bảng dưới đây chỉ là các lần chạy thử công cụ đánh giá.</p>
    {error && <p role="alert" className="error">{error}</p>}
    {data?.scorecards?.map((card) => <article key={card.file} className="panel">
      <h2>{card.file}</h2>
      <p className="muted small">Model {card.model_sha256?.slice(0, 12)}, mã nguồn {card.git_commit?.slice(0, 8)}, chạy lúc {card.created_at}</p>
      {Object.entries(card.test_sets).map(([name, s]) => <div key={name}>
        <p><b>{name}</b>{s.official ? '' : <span className="muted"> (chạy thử, không phải tập kiểm thử chính thức)</span>}</p>
        <p>{s.images} ảnh, {s.objects} vật. mAP50 <b>{pct(s.map50)}</b> {ci(s.map50_ci95)}; mAP50-95 {pct(s.map50_95)} {ci(s.map50_95_ci95)}.</p>
        <table className="table"><thead><tr><th>Nhóm</th><th>Số vật</th><th>AP50</th></tr></thead>
          <tbody>{Object.entries(s.per_class).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.gt}</td><td>{pct(v.ap50)}</td></tr>)}</tbody></table>
      </div>)}
    </article>)}
    {data && data.scorecards.length === 0 && <p>Chưa có scorecard nào trong <code>eval/scorecards/</code>.</p>}
    <h2>Thư viện lỗi</h2>
    <p>Sau đánh giá chính thức, trang này liệt kê 20 ca báo nhầm và 20 ca bỏ sót trên test, mỗi ca có ghi chú nguyên nhân
      (vật nhỏ, che khuất, nhầm nhóm, ánh sáng…), theo quy trình review ở mục 7 của kế hoạch.</p>
  </div>;
}

export function ModelPage() {
  const engine = useData('/api/decision/info');
  const yolo = useData('/api/yolo/capabilities');
  const battery = useData('/api/safety/capabilities');
  const t = engine.data?.thresholds;
  return <div className="page info">
    <header className="page-head">
      <h1>Về model</h1>
      <p className="lead">Các thành phần đang chạy, phiên bản và giới hạn đã biết.</p>
    </header>
    <article className="panel">
      <h2>Detector nhóm vật thể</h2>
      {yolo.error && <p className="error">{yolo.error}</p>}
      {yolo.data && <>
        <p>{yolo.data.runtime_ready ? 'Đang chạy được trên máy này.' : yolo.data.reason}</p>
        {yolo.data.model && <>
          <p className="muted small">{yolo.data.model.architecture}, ảnh vào {yolo.data.model.input_size} px, phiên bản {yolo.data.model.model_version}, mã băm {yolo.data.model.checkpoint_sha256.slice(0, 16)}</p>
          <p>Nhận ra {yolo.data.model.class_mapping.length} nhóm: {yolo.data.model.class_mapping.map((c) => c.label_vi.toLowerCase()).join(', ')}.</p>
        </>}
      </>}
    </article>
    <article className="panel">
      <h2>Nhánh pin</h2>
      {battery.data && <p>{battery.data.readiness_reason}</p>}
      {battery.data?.limitations && <ul>{battery.data.limitations.map((l) => <li key={l}>{l}</li>)}</ul>}
    </article>
    <article className="panel">
      <h2>Decision Engine</h2>
      {engine.data && <>
        <p className="muted small">{engine.data.engine_version}, cấu hình {engine.data.config_sha256.slice(0, 12)}</p>
        <p>Ngưỡng: tự quyết ≥ {t.accept_confidence}, nguy hại y tế ≥ {t.hazard_confidence}, vật nhỏ hơn {t.min_box_side_px}px → kiểm tra.
 Các ngưỡng này là tạm thời, chưa chọn trên tập val_dev.</p>
        <p>Detector hiện tại chưa có nhóm: {Object.values(engine.data.detector_adapters).flatMap((a) => a.missing_v2_groups).join(', ') || '—'}.</p>
        <p>Màu thùng: không hiển thị (chưa tìm thấy quy định màu thùng của Đà Nẵng). Thùng theo Khoản 1 Điều 75 Luật BVMT 2020.</p>
      </>}
    </article>
    <article className="panel">
      <h2>Giới hạn & license</h2>
      <ul>
        <li>Bản thử nghiệm của đồ án; chưa kiểm định độc lập tại Đà Nẵng.</li>
        <li>Không xác nhận an toàn: không phát hiện được không có nghĩa là không có pin hay vật nguy hại.</li>
        <li>Camera không đo được phóng xạ, nhiễm khuẩn hay thành phần hóa học.</li>
        <li>YOLO (Ultralytics) phát hành theo AGPL-3.0.</li>
      </ul>
    </article>
  </div>;
}
