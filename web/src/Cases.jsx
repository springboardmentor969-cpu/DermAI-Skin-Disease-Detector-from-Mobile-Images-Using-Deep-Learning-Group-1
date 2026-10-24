import { useEffect, useState } from "react";
import api from "./api";

export default function Cases() {
  const [cases, setCases] = useState([]);
  const [form, setForm] = useState({ patient_code: "", age: "", gender: "", body_location: "" });
  const [msg, setMsg] = useState("");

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
      await api.post(`/cases/${caseId}/images`, data);
      setMsg(`Image uploaded to case ${caseId}`);
      load();
    } catch (err) {
      setMsg(err.response?.data?.detail?.toString() || "Upload failed");
    }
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

      <div className="card">
        <h3>Cases</h3>
        <table>
          <thead>
            <tr><th>ID</th><th>Location</th><th>Status</th><th>Images</th><th>Upload</th></tr>
          </thead>
          <tbody>
            {cases.map((c) => (
              <tr key={c.id}>
                <td>#{c.id}</td>
                <td>{c.body_location}</td>
                <td><span className="badge">{c.status}</span></td>
                <td>{c.images}</td>
                <td>
                  <input type="file" accept="image/jpeg,image/png" style={{ margin: 0 }}
                         onChange={(e) => upload(c.id, e.target.files[0])} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}