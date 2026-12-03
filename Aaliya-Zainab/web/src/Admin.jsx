import { useEffect, useState } from "react";
import api, { errorText } from "./api";

const ROLES = ["patient", "clinician", "researcher", "ml_engineer", "admin"];
const fmt = (d) => new Date(d + "Z").toLocaleString(undefined,
  { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

function Bars({ rows, labelKey }) {
  const max = Math.max(1, ...rows.map((r) => r.count));
  return rows.map((r) => (
    <div className="hbar" key={r[labelKey]}>
      <span>{r[labelKey]}</span>
      <div className="hbar-track"><div className="hbar-fill"
           style={{ width: `${(r.count / max) * 100}%` }} /></div>
      <b>{r.count}</b>
    </div>
  ));
}

function Overview() {
  const [s, setS] = useState(null);
  useEffect(() => { api.get("/admin/stats").then((r) => setS(r.data)); }, []);
  if (!s) return <p className="muted">Loading...</p>;
  return (
    <>
      <h1>System overview</h1>
      <div className="tiles">
        <div className="tile"><b>{s.users}</b><span>Registered users</span></div>
        <div className={`tile ${s.pending_clinicians ? "alert" : ""}`}>
          <b>{s.pending_clinicians}</b><span>Clinician requests pending</span></div>
        <div className="tile"><b>{s.cases}</b><span>Cases</span></div>
        <div className="tile"><b>{s.analyses}</b><span>Total analyses</span></div>
        <div className="tile"><b>{s.analyses_7d}</b><span>Analyses, last 7 days</span></div>
      </div>
      <div className="card"><h3>Users by role</h3><Bars rows={s.by_role} labelKey="role" /></div>
      <div className="card"><h3>Model usage</h3>
        {s.model_usage.length === 0 ? <p className="muted">No analyses yet.</p>
          : <Bars rows={s.model_usage} labelKey="model" />}
      </div>
      <div className="card"><h3>Platform health</h3>
        <p>API: <span className="pill">online</span> · Database: <span className="pill">connected</span></p>
      </div>
    </>
  );
}

const isPending = (u) => u.requested_role === "clinician" && u.role !== "clinician";

function Users({ me }) {
  const [rows, setRows] = useState(null);
  const [msg, setMsg] = useState("");
  const load = () => api.get("/admin/users").then((r) => setRows(r.data));
  useEffect(() => { load(); }, []);

  const patch = async (id, body, okMsg = "Updated") => {
    try {
      await api.patch(`/admin/users/${id}`, body);
      setMsg(okMsg);
      load();
    } catch (err) {
      setMsg(errorText(err));
    }
  };

  if (!rows) return <p className="muted">Loading...</p>;
  const sorted = [...rows].sort((a, b) => Number(isPending(b)) - Number(isPending(a)));
  return (
    <>
      <h1>Users</h1>
      <p className="muted">Public registration creates patients only. Clinician access is
        granted here, after you verify the person.</p>
      {msg && <div className="notice">{msg}</div>}
      <div className="card">
        <table className="table">
          <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>Status</th><th>Joined</th><th></th></tr></thead>
          <tbody>
            {sorted.map((u) => (
              <tr key={u.id}>
                <td><b>{u.full_name}</b></td>
                <td>{u.email}</td>
                <td>
                  {u.id === me.id ? <span className="pill">{u.role} (you)</span> : (
                    <select value={u.role}
                            onChange={(e) => patch(u.id, { role: e.target.value }, "Role updated")}>
                      {ROLES.map((r) => <option key={r}>{r}</option>)}
                    </select>
                  )}
                  {isPending(u) && (
                    <div className="req">
                      <span className="pill pill-req">requests clinician</span>
                      <button className="ghost"
                              onClick={() => patch(u.id, { role: "clinician" }, "Clinician access approved")}>
                        Approve</button>
                      <button className="ghost"
                              onClick={() => patch(u.id, { clear_request: true }, "Request rejected")}>
                        Reject</button>
                    </div>
                  )}
                </td>
                <td><span className={`pill ${u.is_active ? "" : "pill-off"}`}>
                  {u.is_active ? "active" : "disabled"}</span></td>
                <td className="muted">{fmt(u.created_at)}</td>
                <td>
                  {u.id !== me.id && (
                    <button className="ghost"
                            onClick={() => patch(u.id, { is_active: !u.is_active })}>
                      {u.is_active ? "Disable" : "Enable"}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function Activity() {
  const [rows, setRows] = useState(null);
  useEffect(() => { api.get("/admin/activity").then((r) => setRows(r.data)); }, []);
  if (!rows) return <p className="muted">Loading...</p>;
  return (
    <>
      <h1>Activity log</h1>
      <div className="card">
        <table className="table">
          <thead><tr><th>When</th><th>User</th><th>Action</th><th>Detail</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td className="muted">{fmt(r.created_at)}</td>
                <td>{r.user || "system"}</td>
                <td><span className="pill">{r.action}</span></td>
                <td className="muted">{r.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export default function Admin({ user, page }) {
  if (page === "users") return <Users me={user} />;
  if (page === "activity") return <Activity />;
  return <Overview />;
}