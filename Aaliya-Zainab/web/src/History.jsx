
import { useEffect, useState } from "react";
import api from "./api";
import { BlobImg, Ring, RiskBadge } from "./ui";

const dateOf = (value) => {
  const d = new Date(value);
  return Number.isNaN(d.getTime()) ? new Date(value + "Z") : d;
};

const fmt = (value) => dateOf(value).toLocaleString(undefined, {
  day: "numeric", month: "short", year: "numeric",
  hour: "2-digit", minute: "2-digit"
});

export default function History() {
  const [rows, setRows] = useState(null);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [selected, setSelected] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    api.get("/analyses/mine")
      .then((r) => setRows(Array.isArray(r.data) ? r.data : []))
      .catch(() => {
        setError("Could not load your analysis history. Please try again.");
        setRows([]);
      });
  }, []);

  if (rows === null) return <p className="muted">Loading history...</p>;

  const shown = rows.filter((a) => {
    const d = dateOf(a.created_at);
    return (!from || d >= new Date(from + "T00:00:00")) &&
      (!to || d <= new Date(to + "T23:59:59"));
  });

  const toggle = (id) => {
    setSelected((s) =>
      s.includes(id) ? s.filter((x) => x !== id) :
      s.length === 2 ? [s[1], id] : [...s, id]
    );
  };

  const pair = selected
    .map((id) => rows.find((a) => a.id === id))
    .filter(Boolean)
    .sort((a, b) => dateOf(a.created_at) - dateOf(b.created_at));

  return (
    <>
      <h1>Analysis History</h1>

      {error && <div className="notice">{error}</div>}

      <div className="card">
        <h3>Filter by date</h3>
        <div className="form-grid">
          <div>
            <label className="muted">From</label>
            <input type="date" value={from}
              onChange={(e) => setFrom(e.target.value)} />
          </div>
          <div>
            <label className="muted">To</label>
            <input type="date" value={to}
              onChange={(e) => setTo(e.target.value)} />
          </div>
        </div>

        <p className="muted">
          Select up to two analyses to compare them.
        </p>

        {shown.length === 0 && (
          <p className="muted">No analyses found for this period.</p>
        )}

        {shown.map((a) => (
          <div key={a.id} className="list-item"
            style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <input type="checkbox" style={{ width: "auto" }}
              checked={selected.includes(a.id)}
              onChange={() => toggle(a.id)} />

            <BlobImg path={`/images/${a.image_id}/file`}
              alt="Lesion" className="thumb" />

            <div style={{ flex: 1 }}>
              <b>{a.predicted_name}</b>
              <div className="muted">{fmt(a.created_at)}</div>
              <div className="muted">
                Confidence: {(a.confidence * 100).toFixed(1)}%
              </div>
            </div>

            <RiskBadge risk={a.risk_category} />
          </div>
        ))}
      </div>

      {pair.length === 2 && (
        <div className="card">
          <h2>Analysis comparison</h2>
          <div className="compare">
            {pair.map((a, i) => (
              <div key={a.id}>
                <h3>{i === 0 ? "Previous analysis" : "Latest analysis"}</h3>
                <p className="muted">{fmt(a.created_at)}</p>
                <BlobImg path={`/images/${a.image_id}/file`}
                  alt="Analysis image" />
                <h3>{a.predicted_name}</h3>
                <RiskBadge risk={a.risk_category} />
                <div style={{ marginTop: 12 }}>
                  <Ring value={a.confidence} size={90}
                    label="confidence" />
                </div>
              </div>
            ))}
          </div>
          <p className="muted">
            Compare these AI analysis results as historical information.
            Differences do not establish disease progression or a diagnosis.
          </p>
          <button className="btn btn-line"
            onClick={() => setSelected([])}>
            Clear comparison
          </button>
        </div>
      )}
    </>
  );
}
