import { useEffect, useState } from "react";
import api from "./api";

function Bars({ rows }) {
  const max = Math.max(1, ...rows.map((r) => r.count));
  return rows.map((r) => (
    <div className="hbar" key={r.name}>
      <span>{r.name}</span>
      <div className="hbar-track"><div className="hbar-fill"
           style={{ width: `${(r.count / max) * 100}%` }} /></div>
      <b>{r.count}</b>
    </div>
  ));
}

function Table({ rows }) {
  if (!rows || rows.length === 0)
    return <p className="muted">No data yet. Run compare_models.py to create it.</p>;
  const cols = Object.keys(rows[0]);
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="table">
        <thead><tr>{cols.map((c) => <th key={c}>{c.replaceAll("_", " ")}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>{cols.map((c) => <td key={c}>{c === "model" ? <b>{r[c]}</b> : r[c]}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Stats() {
  const [s, setS] = useState(null);
  useEffect(() => { api.get("/research/stats").then((r) => setS(r.data)); }, []);
  if (!s) return <p className="muted">Loading...</p>;
  return (
    <>
      <h1>Prediction statistics</h1>
      <p className="muted">Aggregated across all analyses. No patient data is shown.</p>
      <div className="tiles">
        <div className="tile"><b>{s.total_analyses}</b><span>Total analyses</span></div>
        <div className="tile"><b>{s.avg_confidence !== null ? `${Math.round(s.avg_confidence * 100)}%` : "n/a"}</b>
          <span>Average confidence</span></div>
      </div>
      <div className="card"><h3>Predicted condition</h3>
        {s.distribution.length ? <Bars rows={s.distribution} /> : <p className="muted">No analyses yet.</p>}</div>
      <div className="card"><h3>Risk category</h3>
        {s.risk.length ? <Bars rows={s.risk} /> : <p className="muted">No analyses yet.</p>}</div>
      <div className="card"><h3>Image quality</h3>
        {s.quality.length ? <Bars rows={s.quality} /> : <p className="muted">No images yet.</p>}</div>
      <div className="card"><h3>Review status</h3>
        {s.review.length ? <Bars rows={s.review} /> : <p className="muted">No analyses yet.</p>}</div>
    </>
  );
}

function Models() {
  const [m, setM] = useState(null);
  useEffect(() => { api.get("/research/models").then((r) => setM(r.data)); }, []);
  if (!m) return <p className="muted">Loading...</p>;
  return (
    <>
      <h1>Model comparison</h1>
      <p className="muted">{m.note}</p>
      <div className="card"><h3>Overall metrics</h3><Table rows={m.summary} /></div>
      <div className="card"><h3>Per-class recall</h3><Table rows={m.per_class} /></div>
      <div className="card"><h3>Deployed model</h3>
        <p>ensemble-resnet50+efficientnet_b0-v1</p>
        <p className="muted">Two ImageNet-pretrained CNNs, softmax probabilities averaged.</p></div>
    </>
  );
}

export default function Research({ page }) {
  return page === "models" ? <Models /> : <Stats />;
}