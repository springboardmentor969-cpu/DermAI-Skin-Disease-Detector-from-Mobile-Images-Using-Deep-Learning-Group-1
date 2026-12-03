import { useEffect, useState } from "react";
import api from "./api";

export default function Cases() {
  const [cases, setCases] = useState([]);
  const [form, setForm] = useState({ patient_code: "", age: "", gender: "", body_location: "" });
  const [msg, setMsg] = useState("");
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const res = await api.get("/cases");
    setCases(res.data);
  };
  useEffect(() => { load(); }, []);

  const createCase = async (e) => {
    e.preventDefault();
    try {
      await api.post("/cases", {
        patient_code: form.patient_code,
        age: form.age ? Number(form.age) : null,
        gender: form.gender || null,
        body_location: form.body_location || null,
      });
      setForm({ patient_code: "", age: "", gender: "", body_location: "" });
      setMsg("Case created");
      load();
    } catch (err) {
      setMsg(err.response?.data?.detail?.toString() || "Failed to create case");
    }
  };

  const upload = async (caseId, file) => {
    if (!file) return;
    const data = new FormData();
    data.append("file", file);
    try {
      const res = await api.post(`/cases/${caseId}/images`, data);
      const q = res.data.quality;
      const note = q && q.problems.length ? ` (${q.problems.join(", ")})` : "";
      setMsg(`Image uploaded to case ${caseId}. Quality: ${q ? q.label : "not checked"}${note}`);
      load();
    } catch (err) {
      setMsg(err.response?.data?.detail?.toString() || "Upload failed");
    }
  };

  const analyze = async (caseId) => {
    setBusy(true);
    setMsg(`Analyzing case ${caseId}...`);
    try {
      const res = await api.post(`/cases/${caseId}/analyze`);
      setResult({ caseId, ...res.data });
      setMsg(`Analysis complete for case ${caseId}`);
    } catch (err) {
      setMsg(err.response?.data?.detail?.toString() || "Analysis failed");
    }
    setBusy(false);
  };

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });

  return (
    <>
      <div className="card">
        <h3>New case</h3>
        <form onSubmit={createCase}>
          <div className="grid">
            <input placeholder="Patient code (e.g. P001)" value={form.patient_code}
                   onChange={set("patient_code")} required />
            <input placeholder="Age" type="number" value={form.age} onChange={set("age")} />
            <input placeholder="Gender" value={form.gender} onChange={set("gender")} />
            <input placeholder="Body location" value={form.body_location}
                   onChange={set("body_location")} />
          </div>
          <button type="submit">Create case</button>
        </form>
        {msg && <p className="msg">{msg}</p>}
      </div>

      {result && (
        <div className="card">
          <h3>Analysis result: case #{result.caseId}</h3>
          <div className="result-grid">
            <div>
              <p><b>Predicted condition:</b> {result.predicted_name}</p>
              <p><b>Confidence:</b> {(result.confidence * 100).toFixed(1)}%</p>
              <p><b>Image quality:</b> {result.quality}</p>
              <p><b>Risk category:</b> <span className="badge">{result.risk_category}</span></p>
              <p><b>Top predictions</b></p>
              {result.top_n.map((t) => (
                <div key={t.class} className="bar-row">
                  <span className="bar-label">{t.name}</span>
                  <div className="bar"><div className="bar-fill"
                       style={{ width: `${t.prob * 100}%` }} /></div>
                  <span>{(t.prob * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
            {result.lesion && (
              <div>
                <p><b>Lesion detection</b> (baseline)</p>
                {result.lesion.overlay_b64 && (
                  <img className="lesion-img" alt="Lesion outline"
                       src={`data:image/jpeg;base64,${result.lesion.overlay_b64}`} />
                )}
                <p className="disclaimer">
                  {result.lesion.found
                    ? `Lesion outlined (green) with region of interest (blue). Area ${(result.lesion.area_fraction * 100).toFixed(0)}% of the image.`
                    : "No reliable lesion region found by the baseline detector."}
                </p>
              </div>
            )}
          </div>
          <p className="disclaimer">Model: {result.model_version}</p>
          <p className="disclaimer">{result.disclaimer}</p>
        </div>
      )}

      <div className="card">
        <h3>Cases</h3>
        <table>
          <thead>
            <tr><th>ID</th><th>Location</th><th>Status</th><th>Images</th>
                <th>Quality</th><th>Upload</th><th>Analyze</th></tr>
          </thead>
          <tbody>
            {cases.map((c) => (
              <tr key={c.id}>
                <td>#{c.id}</td>
                <td>{c.body_location}</td>
                <td><span className="badge">{c.status}</span></td>
                <td>{c.images}</td>
                <td>{c.last_quality || "-"}</td>
                <td>
                  <input type="file" accept="image/jpeg,image/png" style={{ margin: 0 }}
                         onChange={(e) => {
                           const f = e.target.files[0];
                           e.target.value = "";
                           upload(c.id, f);
                         }} />
                </td>
                <td>
                  <button disabled={busy || !c.images} onClick={() => analyze(c.id)}>
                    Analyze
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}