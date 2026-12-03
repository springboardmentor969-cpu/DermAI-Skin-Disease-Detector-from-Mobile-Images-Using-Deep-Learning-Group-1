
import { useEffect, useState } from "react";
import api, { errorText, fetchBlobUrl } from "./api";
import {
  BlobImg,
  QualityCard,
  ReviewBox,
  Ring,
  RiskBadge
} from "./ui";
import Explain from "./Explain";

const LOCATIONS = [
  "Back", "Chest", "Abdomen", "Arm", "Hand", "Leg",
  "Foot", "Face", "Neck", "Scalp", "Other"
];

const GENDERS = ["", "Female", "Male", "Other", "Prefer not to say"];

const fmt = (d) =>
  new Date(d + "Z").toLocaleDateString(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric"
  });

const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "Back");


// ---------- Result display ----------

function PlainResult({ r, onAgain }) {
  const others = r.top_n.slice(1);

  return (
    <div className="card">
      <h2>Your result</h2>

      <div className="result">
        <Ring value={r.confidence} size={130} label="confidence" />

        <div>
          <p className="muted" style={{ margin: 0 }}>
            Our analysis suggests
          </p>

          <h2 style={{ fontSize: 30, margin: "4px 0 10px" }}>
            {r.predicted_name}
          </h2>

          <RiskBadge risk={r.risk_category} />

          <p className="muted" style={{ margin: "8px 0 0" }}>
            Photo quality: {r.quality}
          </p>
        </div>
      </div>

      <ReviewBox r={r} />

      {others.length > 0 && (
        <ul className="other">
          {others.map((o) => (
            <li key={o.class}>
              Also possible: {o.name} ({(o.prob * 100).toFixed(0)}%)
            </li>
          ))}
        </ul>
      )}

      {/* Original image and lesion outline */}
      <div className="img-row">
        <div>
          <p className="muted">Your photo</p>
          <BlobImg
            path={`/images/${r.image_id}/file`}
            alt="Your photo"
          />
        </div>

        {r.lesion?.overlay_b64 && (
          <div>
            <p className="muted">
              {r.lesion.found
                ? "Area our system looked at"
                : "No clear area found"}
            </p>

            <img
              alt="Lesion outline"
              src={`data:image/jpeg;base64,${r.lesion.overlay_b64}`}
            />
          </div>
        )}
      </div>

      {/* Explainability panel */}
      <Explain imageId={r.image_id} />

      <p className="muted" style={{ marginTop: 18 }}>
        {r.disclaimer}
      </p>

      <button className="btn btn-line" onClick={onAgain}>
        Start another check
      </button>
    </div>
  );
}


// ---------- New skin check ----------

function NewCheck({ user }) {
  const [location, setLocation] = useState("Back");
  const [age, setAge] = useState("");
  const [gender, setGender] = useState("");
  const [history, setHistory] = useState("");
  const [allergies, setAllergies] = useState("");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [caseId, setCaseId] = useState(null);
  const [quality, setQuality] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const pick = (f) => {
    if (!f) return;

    setFile(f);
    setPreview(URL.createObjectURL(f));
    setQuality(null);
    setError("");
  };

  const checkQuality = async () => {
    setError("");
    setQuality(null);

    try {
      setBusy("Checking photo quality...");

      let id = caseId;

      if (!id) {
        const c = await api.post("/cases", {
          patient_code: `PT-${user.id}`,
          body_location: location.toLowerCase(),
          age: age ? Number(age) : null,
          gender: gender || null,
          medical_history: history || null,
          allergies: allergies || null
        });

        id = c.data.id;
        setCaseId(id);
      }

      const data = new FormData();
      data.append("file", file);

      const up = await api.post(`/cases/${id}/images`, data);
      setQuality(up.data.quality);

    } catch (err) {
      setError(errorText(err));
    }

    setBusy("");
  };

  const analyze = async () => {
    setError("");

    try {
      setBusy("Analyzing your photo, this can take a few seconds...");

      const an = await api.post(`/cases/${caseId}/analyze`);
      setResult(an.data);

    } catch (err) {
      setError(errorText(err));
    }

    setBusy("");
  };

  const differentPhoto = () => {
    setFile(null);
    setPreview(null);
    setQuality(null);
    setError("");
  };

  const again = () => {
    differentPhoto();
    setCaseId(null);
    setResult(null);
  };

  if (result) {
    return <PlainResult r={result} onAgain={again} />;
  }

  return (
    <div className="card">
      <h2>New skin check</h2>

      <p className="muted">
        Take or upload a clear, well-lit, close-up photo of the spot.
      </p>

      <div className="form-grid">
        <div>
          <label className="muted">Where on the body is it?</label>

          <select
            value={location}
            onChange={(e) => setLocation(e.target.value)}
            disabled={!!caseId}
          >
            {LOCATIONS.map((l) => (
              <option key={l}>{l}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="muted">Age (optional)</label>

          <input
            type="number"
            min="0"
            max="120"
            value={age}
            disabled={!!caseId}
            onChange={(e) => setAge(e.target.value)}
          />
        </div>

        <div>
          <label className="muted">Gender (optional)</label>

          <select
            value={gender}
            onChange={(e) => setGender(e.target.value)}
            disabled={!!caseId}
          >
            {GENDERS.map((g) => (
              <option key={g} value={g}>
                {g || "Select"}
              </option>
            ))}
          </select>
        </div>
      </div>

      <label className="muted">
        Relevant medical history (optional)
      </label>

      <textarea
        value={history}
        disabled={!!caseId}
        style={{ minHeight: 70 }}
        placeholder="For example: family history of skin cancer, previous skin conditions"
        onChange={(e) => setHistory(e.target.value)}
      />

      <label className="muted">Known allergies (optional)</label>

      <input
        value={allergies}
        disabled={!!caseId}
        onChange={(e) => setAllergies(e.target.value)}
      />

      <label
        className="drop"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          pick(e.dataTransfer.files[0]);
        }}
      >
        <input
          type="file"
          accept="image/jpeg,image/png"
          onChange={(e) => {
            pick(e.target.files[0]);
            e.target.value = "";
          }}
        />

        {preview ? (
          <img src={preview} alt="Preview" />
        ) : (
          <>
            <h3>Drop a photo here</h3>
            <p className="muted">
              or click to choose a file (JPEG or PNG)
            </p>
          </>
        )}
      </label>

      {error && (
        <div className="qcard q-poor">
          <div className="qhead">
            <span className="qdot" />
            <b>Photo not accepted</b>
          </div>

          <p>{error}</p>

          <p>
            Please take a new photo with steady hands, good light and the spot in focus.
          </p>
        </div>
      )}

      {quality && <QualityCard q={quality} />}

      {busy && <p className="muted">{busy}</p>}

      <div className="btn-row">
        {!quality && (
          <button
            className="btn"
            disabled={!file || !!busy}
            onClick={checkQuality}
          >
            Check photo quality
          </button>
        )}

        {quality && (
          <>
            <button
              className="btn"
              disabled={!!busy}
              onClick={analyze}
            >
              Analyze this photo
            </button>

            <button
              className="btn btn-line"
              disabled={!!busy}
              onClick={differentPhoto}
            >
              Choose a different photo
            </button>
          </>
        )}
      </div>
    </div>
  );
}


// ---------- Existing case card ----------


function CaseCard({ c, reload, notify, onOpen }) {
  const a = c.analysis;
  const reviewed = a?.review_status === "reviewed";

  const [editing, setEditing] = useState(false);

  const [f, setF] = useState({
    body_location: cap(c.body_location),
    age: c.patient?.age ?? "",
    gender: c.patient?.gender || "",
    medical_history: c.patient?.medical_history || "",
    allergies: c.patient?.allergies || ""
  });

  const set = (k) => (e) =>
    setF({ ...f, [k]: e.target.value });

  const save = async () => {
    try {
      await api.patch(`/cases/${c.id}`, {
        body_location: f.body_location.toLowerCase(),
        age: f.age === "" ? null : Number(f.age),
        gender: f.gender,
        medical_history: f.medical_history,
        allergies: f.allergies
      });

      setEditing(false);
      notify("Details updated.");
      reload();

    } catch (err) {
      notify(errorText(err));
    }
  };

  const remove = async () => {
    if (
      !window.confirm(
        "Delete this check and its photo permanently? This cannot be undone."
      )
    ) return;

    try {
      await api.delete(`/cases/${c.id}`);
      notify("Check deleted.");
      reload();

    } catch (err) {
      notify(errorText(err));
    }
  };

  const analyze = async () => {
    try {
      notify("Analyzing, this can take a few seconds...");
      await api.post(`/cases/${c.id}/analyze`);
      notify("Analysis complete.");
      reload();

    } catch (err) {
      notify(errorText(err));
    }
  };

  return (
    <div
      className="card"
      onClick={() => {
        if (!editing) onOpen(c);
      }}
      style={{ cursor: "pointer" }}
    >
      <div className="item">
        {c.image_id ? (
          <BlobImg
            path={`/images/${c.image_id}/file`}
            className="thumb"
          />
        ) : (
          <div className="img-ph thumb" />
        )}

        <div>
          <h3 style={{ margin: 0 }}>
            {a ? a.predicted_name : "Not analyzed yet"}
          </h3>

          <p className="muted" style={{ margin: "4px 0 8px" }}>
            Check #{c.id} · {fmt(c.created_at)} · {cap(c.body_location)} ·{" "}
            {c.images} photo{c.images === 1 ? "" : "s"}
            {c.quality ? ` · quality: ${c.quality}` : ""}
          </p>

          {a && <RiskBadge risk={a.risk_category} />}

          {reviewed && (
            <div className="note">
              <b>Reviewed by a clinician.</b>
              {a.clinician_notes ? ` ${a.clinician_notes}` : ""}
            </div>
          )}

          <div className="actions">
            {!a && c.image_id && (
              <button
                className="btn btn-sm"
                onClick={(e) => {
                  e.stopPropagation();
                  analyze();
                }}
              >
                Analyze
              </button>
            )}

            {!reviewed && (
              <button
                className="btn btn-sm btn-line"
                onClick={(e) => {
                  e.stopPropagation();
                  setEditing(!editing);
                }}
              >
                {editing ? "Cancel" : "Edit details"}
              </button>
            )}

            {!reviewed && (
              <button
                className="btn btn-sm btn-danger"
                onClick={(e) => {
                  e.stopPropagation();
                  remove();
                }}
              >
                Delete
              </button>
            )}

            {reviewed && (
              <span className="muted">
                Kept as a medical record, so it cannot be edited or deleted.
              </span>
            )}
          </div>
        </div>

        {a ? <Ring value={a.confidence} size={84} /> : <span />}
      </div>

      {editing && (
        <div className="edit-panel">
          <div className="form-grid">
            <div>
              <label className="muted">Body location</label>
              <select
                value={f.body_location}
                onChange={set("body_location")}
              >
                {LOCATIONS.map((l) => (
                  <option key={l}>{l}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="muted">Age</label>
              <input
                type="number"
                min="0"
                max="120"
                value={f.age}
                onChange={set("age")}
              />
            </div>

            <div>
              <label className="muted">Gender</label>
              <select value={f.gender} onChange={set("gender")}>
                {GENDERS.map((g) => (
                  <option key={g} value={g}>
                    {g || "Select"}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <label className="muted">Relevant medical history</label>
          <textarea
            value={f.medical_history}
            style={{ minHeight: 70 }}
            onChange={set("medical_history")}
          />

          <label className="muted">Known allergies</label>
          <input
            value={f.allergies}
            onChange={set("allergies")}
          />

          <button
            className="btn btn-sm"
            onClick={(e) => {
              e.stopPropagation();
              save();
            }}
          >
            Save changes
          </button>
        </div>
      )}
    </div>
  );
}

function CaseDetails({ c, onBack }) {
  const a = c.analysis;

  if (!a) {
    return (
      <div className="card">
        <h2>Analysis details</h2>
        <p className="muted">
          This case has not been analyzed yet.
        </p>
        <button className="btn btn-line" onClick={onBack}>
          Back to My Results
        </button>
      </div>
    );
  }

  const downloadReport = async (format) => {
    try {
      const url = await fetchBlobUrl(
        `/reports/analyses/${a.id}/${format}`
      );

      const link = document.createElement("a");
      link.href = url;
      link.download = `DermAI_Report_${c.id}.${format}`;
      document.body.appendChild(link);
      link.click();
      link.remove();

      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      console.error("Report download failed:", error);
      alert("Unable to download the report. Please try again.");
    }
  };

  return (
    <div className="card">
      <button className="btn btn-line" onClick={onBack}>
        ← Back to My Results
      </button>

      <h2>Analysis Details — Check #{c.id}</h2>

      <h3>Patient Information</h3>
      <p>Age: {c.patient?.age ?? "Not provided"}</p>
      <p>Gender: {c.patient?.gender || "Not provided"}</p>
      <p>Body location: {cap(c.body_location)}</p>
      <p>Photo quality: {c.quality || "Not available"}</p>

      <hr />

      <h3>Uploaded Skin Image</h3>
      {c.image_id && (
        <BlobImg
          path={`/images/${c.image_id}/file`}
          alt="Uploaded skin image"
        />
      )}

      <hr />

      <h3>AI Prediction</h3>
      <div className="result">
        <Ring
          value={a.confidence}
          size={130}
          label="confidence"
        />
        <div>
          <h2>{a.predicted_name}</h2>
          <RiskBadge risk={a.risk_category} />
          <p>
            Confidence: {(a.confidence * 100).toFixed(2)}%
          </p>
        </div>
      </div>

      <h3>Top Predictions</h3>
      <ul className="other">
        {(a.top_n || []).map((item) => (
          <li key={item.class}>
            {item.name}: {(item.prob * 100).toFixed(2)}%
          </li>
        ))}
      </ul>

      <hr />

      <h3>Risk Assessment</h3>
      <RiskBadge risk={a.risk_category} />
      <ul>
        {(a.risk_reasons || []).map((reason, index) => (
          <li key={index}>{reason}</li>
        ))}
      </ul>

      <hr />

      <h3>AI Explainability</h3>
      {c.image_id && <Explain imageId={c.image_id} />}

      <hr />

      <h3>Clinical Review</h3>
      <p>Status: {a.review_status || "Pending"}</p>
      <p>Clinician notes: {a.clinician_notes || "No notes yet"}</p>

      <hr />

      <h3>Model Information</h3>
      <p>Model: {a.model_version}</p>
      <p>Analysis date: {fmt(a.created_at)}</p>

      <hr />

      <h3>Download Analysis Report</h3>

      <div className="actions">
        <button
          className="btn"
          onClick={() => downloadReport("pdf")}
        >
          Download PDF
        </button>

        <button
          className="btn btn-line"
          onClick={() => downloadReport("csv")}
        >
          Download CSV
        </button>

        <button
          className="btn btn-line"
          onClick={() => downloadReport("json")}
        >
          Download JSON
        </button>
      </div>
    </div>
  );
}
// ---------- Patient history ----------

function MyChecks() {
  const [rows, setRows] = useState(null);
  const [msg, setMsg] = useState("");
  const [selectedCase, setSelectedCase] = useState(null);

  const load = () =>
    api.get("/cases/mine").then((r) => setRows(r.data));

  useEffect(() => {
    load();
  }, []);

  if (!rows) return <p className="muted">Loading...</p>;
  if (selectedCase) {
  return (
    <CaseDetails
      c={selectedCase}
      onBack={() => setSelectedCase(null)}
    />
  );
}
  return (
    <>
      <h2>My results</h2>

      {msg && <div className="notice">{msg}</div>}

      {rows.length === 0 && (
        <div className="card">
          <p className="muted">
            No checks yet. Start your first one from "New check".
          </p>
        </div>
      )}

      {rows.map((c) => (
        <CaseCard
          key={c.id}
          c={c}
          reload={load}
          notify={setMsg}
          onOpen={setSelectedCase}
        />
      ))}
    </>
  );
}


// ---------- Main patient component ----------

export default function Patient({ user, page }) {
  return page === "results"
    ? <MyChecks />
    : <NewCheck user={user} />;
}
