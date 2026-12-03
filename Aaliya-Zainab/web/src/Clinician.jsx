
import { useEffect, useState } from "react";
import api, { errorText } from "./api";
import { BlobImg, Ring, ReviewBox, RiskBadge } from "./ui";
import Explain from "./Explain";

const fmt = (d) =>
  new Date(d + "Z").toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit"
  });

// ---------- Clinical dashboard ----------

function Dashboard({ onOpen }) {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [allCases, setAllCases] = useState([]);
  const [model, setModel] = useState(null);
  const [modelError, setModelError] = useState("");

  useEffect(() => {
    // Load dashboard statistics
    api.get("/clinician/stats")
      .then((r) => setStats(r.data))
      .catch(console.error);

    // Load clinician cases
    api.get("/clinician/queue", {
      params: { status: "all" }
    })
      .then((r) => {
        setAllCases(r.data);
        setRecent(r.data.slice(0, 8));
      })
      .catch(console.error);

    // Load model comparison CSV
    api.get("/clinician/model-comparison", {
      responseType: "text"
    })
      .then((r) => {
        const lines = r.data.trim().split(/\r?\n/);

        if (lines.length < 2) {
          throw new Error("CSV contains no model results.");
        }

        const headers = lines[0].split(",").map((h) => h.trim());

        const rows = lines.slice(1)
          .filter((line) => line.trim())
          .map((line) => {
            const values = line.split(",");

            return Object.fromEntries(
              headers.map((h, i) => [h, values[i]?.trim()])
            );
          });

        if (!rows.length) {
          throw new Error("No model comparison rows found.");
        }

        // Select the model with the highest validation Macro F1
        const best = rows.reduce((a, b) =>
          Number(b.macro_f1) > Number(a.macro_f1) ? b : a
        );

        setModel(best);
      })
      .catch((err) => {
        setModelError("Unable to load model comparison CSV.");
        console.error("Model comparison error:", err);
      });
  }, []);

  if (!stats) {
    return <p className="muted">Loading...</p>;
  }

  const max = Math.max(
    1,
    ...stats.distribution.map((d) => d.count)
  );

  // Five confidence ranges
  const bins = [
    { label: "0–20%", min: 0, max: 0.2 },
    { label: "20–40%", min: 0.2, max: 0.4 },
    { label: "40–60%", min: 0.4, max: 0.6 },
    { label: "60–80%", min: 0.6, max: 0.8 },
    { label: "80–100%", min: 0.8, max: 1.01 }
  ];

  const histogram = bins.map((bin) => ({
    ...bin,
    count: allCases.filter((a) => {
      const confidence = Number(a.confidence);

      return (
        Number.isFinite(confidence) &&
        confidence >= bin.min &&
        confidence < bin.max
      );
    }).length
  }));

  const histogramMax = Math.max(
    1,
    ...histogram.map((b) => b.count)
  );

  return (
    <>
      <h1>Clinical dashboard</h1>

      {/* Dashboard statistics */}
      <div className="tiles">
        <div className="tile">
          <b>{stats.total_cases}</b>
          <span>Total cases</span>
        </div>

        <div className="tile alert">
          <b>{stats.needs_review}</b>
          <span>Awaiting review</span>
        </div>

        <div className="tile">
          <b>{stats.reviewed}</b>
          <span>Reviewed</span>
        </div>

        <div className="tile">
          <b>{stats.today}</b>
          <span>Analyses today</span>
        </div>
      </div>

      {/* Model performance */}
      <div className="card">
        <h3>Model performance</h3>

        {model && (
          <>
            <h2>
              {(Number(model.macro_f1) * 100).toFixed(1)}% Macro F1
            </h2>

            <p className="muted">{model.model}</p>

            <div className="tiles">
              <div className="tile">
                <b>
                  {(Number(model.accuracy) * 100).toFixed(1)}%
                </b>
                <span>Accuracy</span>
              </div>

              <div className="tile">
                <b>
                  {(Number(model.balanced_acc) * 100).toFixed(1)}%
                </b>
                <span>Balanced accuracy</span>
              </div>

              <div className="tile">
                <b>
                  {(Number(model.macro_auc) * 100).toFixed(1)}%
                </b>
                <span>Macro AUC</span>
              </div>
            </div>
          </>
        )}

        {!model && !modelError && (
          <p className="muted">Loading model results...</p>
        )}

        {modelError && (
          <p className="muted">{modelError}</p>
        )}

        <p className="muted">
          Validation metrics from model_comparison_val.csv.
          Best model selected by Macro F1.
        </p>
      </div>

      {/* Prediction confidence histogram */}
      <div className="card">
        <h3>Prediction confidence distribution</h3>

        {allCases.length === 0 && (
          <p className="muted">
            No prediction records available.
          </p>
        )}

        {histogram.map((b) => (
          <div className="hbar" key={b.label}>
            <span>{b.label}</span>

            <div className="hbar-track">
              <div
                className="hbar-fill"
                style={{
                  width: `${(b.count / histogramMax) * 100}%`
                }}
              />
            </div>

            <b>{b.count}</b>
          </div>
        ))}

        <p className="muted">
          Based on {allCases.length} prediction records returned
          by the clinician queue.
        </p>
      </div>

      {/* Predicted condition distribution */}
      <div className="card">
        <h3>Predicted condition distribution</h3>

        {stats.distribution.length === 0 && (
          <p className="muted">No analyses yet.</p>
        )}

        {stats.distribution.map((d) => (
          <div className="hbar" key={d.class}>
            <span>{d.name}</span>

            <div className="hbar-track">
              <div
                className="hbar-fill"
                style={{
                  width: `${(d.count / max) * 100}%`
                }}
              />
            </div>

            <b>{d.count}</b>
          </div>
        ))}
      </div>

      {/* Recent cases */}
      <div className="card">
        <h3>Recent cases</h3>

        {recent.length === 0 && (
          <p className="muted">Nothing yet.</p>
        )}

        <table className="table">
          <tbody>
            {recent.map((a) => (
              <tr
                key={a.id}
                style={{ cursor: "pointer" }}
                onClick={() => onOpen(a.id)}
              >
                <td>
                  <b>{a.patient_code || `#${a.case_id}`}</b>
                </td>

                <td>{a.predicted_name}</td>

                <td>
                  {(a.confidence * 100).toFixed(0)}%
                </td>

                <td>
                  <RiskBadge risk={a.risk_category} />
                </td>

                <td>
                  <span className="pill">
                    {a.review_status}
                  </span>
                </td>

                <td className="muted">
                  {fmt(a.created_at)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

// ---------- Analysis detail ----------

function Detail({ id, onSaved }) {
  const [a, setA] = useState(null);
  const [notes, setNotes] = useState("");
  const [msg, setMsg] = useState("");

  useEffect(() => {
    setA(null);
    setMsg("");

    api.get(`/analyses/${id}`).then((r) => {
      setA(r.data);
      setNotes(r.data.clinician_notes || "");
    });
  }, [id]);

  const save = async () => {
    try {
      const r = await api.post(
        `/clinician/analyses/${id}/review`,
        { notes }
      );

      setA(r.data);
      setMsg("Saved. Marked as reviewed.");
      onSaved();

    } catch (err) {
      setMsg(errorText(err));
    }
  };

  if (!a) {
    return (
      <div className="card">
        <p className="muted">Loading case...</p>
      </div>
    );
  }

  return (
    <div className="card">
      <h2 style={{ marginBottom: 4 }}>
        {a.patient_code || `Case #${a.case_id}`}
      </h2>

      <p className="muted" style={{ marginTop: 0 }}>
        Analysis #{a.id} · {fmt(a.created_at)}
      </p>

      <div className="facts">
        <div><small>Age</small>{a.age ?? "n/a"}</div>
        <div><small>Gender</small>{a.gender || "n/a"}</div>
        <div><small>Location</small>{a.body_location || "n/a"}</div>
        <div><small>Image quality</small>{a.quality || "n/a"}</div>
        <div><small>Allergies</small>{a.allergies || "none noted"}</div>
        <div><small>History</small>{a.medical_history || "none noted"}</div>
      </div>

      {/* Original image and lesion outline */}
      <div className="img-row">
        <div>
          <p className="muted">Original</p>
          <BlobImg
            path={`/images/${a.image_id}/file`}
            alt="Original"
          />
        </div>

        <div>
          <p className="muted">Lesion outline (baseline)</p>
          <BlobImg
            path={`/images/${a.image_id}/lesion`}
            alt="Lesion outline"
          />
        </div>
      </div>

      {/* Explainability */}
      <Explain imageId={a.image_id} />

      <div className="result" style={{ marginTop: 22 }}>
        <Ring
          value={a.confidence}
          size={110}
          label="confidence"
        />

        <div>
          <h3 style={{ margin: "0 0 8px" }}>
            {a.predicted_name}
          </h3>

          <RiskBadge risk={a.risk_category} />
        </div>
      </div>

      <ReviewBox r={a} staff />

      <h4 style={{ marginBottom: 8 }}>Top predictions</h4>

      {a.top_n.map((t) => (
        <div className="hbar" key={t.class}>
          <span>{t.name}</span>

          <div className="hbar-track">
            <div
              className="hbar-fill"
              style={{ width: `${t.prob * 100}%` }}
            />
          </div>

          <b>{(t.prob * 100).toFixed(0)}%</b>
        </div>
      ))}

      <p className="muted">
        Model: {a.model_version}
      </p>

      <h4 style={{ marginBottom: 8 }}>Clinical notes</h4>

      <textarea
        value={notes}
        onChange={(e) => setNotes(e.target.value)}
        placeholder="Findings, follow-up plan, referral..."
      />

      <button className="btn" onClick={save}>
        {a.review_status === "reviewed"
          ? "Update review"
          : "Mark as reviewed"}
      </button>

      {msg && <p className="muted">{msg}</p>}

      <p className="muted" style={{ marginTop: 16 }}>
        AI-assisted analysis. Not a standalone medical diagnosis.
      </p>
    </div>
  );
}

// ---------- Review queue ----------

function Queue({ selected, setSelected }) {
  const [filter, setFilter] = useState("pending");
  const [rows, setRows] = useState(null);

  const load = () =>
    api.get("/clinician/queue", {
      params: { status: filter }
    })
      .then((r) => setRows(r.data));

  useEffect(() => {
    setRows(null);
    load();
  }, [filter]);

  return (
    <>
      <h1>Review queue</h1>

      <div className="tabs">
        {[
          ["pending", "Needs review"],
          ["reviewed", "Reviewed"],
          ["all", "All cases"]
        ].map(([k, label]) => (
          <button
            key={k}
            className={`tab ${filter === k ? "active" : ""}`}
            onClick={() => setFilter(k)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="split">
        <div>
          {!rows && (
            <p className="muted">Loading...</p>
          )}

          {rows && rows.length === 0 && (
            <p className="muted">
              No cases in this list.
            </p>
          )}

          {rows && rows.map((a) => (
            <div
              key={a.id}
              className={`list-item ${selected === a.id ? "active" : ""}`}
              onClick={() => setSelected(a.id)}
            >
              <h4>
                {a.patient_code || `Case #${a.case_id}`}
              </h4>

              <div className="muted">
                {a.predicted_name} · {(a.confidence * 100).toFixed(0)}%
              </div>

              <div style={{ marginTop: 6 }}>
                <RiskBadge risk={a.risk_category} />
              </div>
            </div>
          ))}
        </div>

        <div>
          {selected ? (
            <Detail
              id={selected}
              onSaved={load}
            />
          ) : (
            <div className="card">
              <p className="muted">
                Select a case to open it.
              </p>
            </div>
          )}
        </div>
      </div>
    </>
  );
}

// ---------- Main clinician component ----------

export default function Clinician({ page, setPage }) {
  const [selected, setSelected] = useState(null);

  if (page === "queue") {
    return (
      <Queue
        selected={selected}
        setSelected={setSelected}
      />
    );
  }

  return (
    <Dashboard
      onOpen={(id) => {
        setSelected(id);
        setPage("queue");
      }}
    />
  );
}
