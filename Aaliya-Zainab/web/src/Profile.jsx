import { useState } from "react";
import api, { errorText, saveTokens } from "./api";

const fmt = (d) => (d ? new Date(d + "Z").toLocaleString(undefined,
  { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" })
  : "n/a");
const ROLE = { patient: "Patient", clinician: "Clinician", admin: "Administrator",
               researcher: "Medical researcher", ml_engineer: "Data scientist / ML engineer" };

export default function Profile({ user, onUpdated, onLoggedOutEverywhere }) {
  const [name, setName] = useState(user.full_name || "");
  const [phone, setPhone] = useState(user.phone || "");
  const [org, setOrg] = useState(user.organization || "");
  const [profileMsg, setProfileMsg] = useState("");
  const [cur, setCur] = useState("");
  const [next, setNext] = useState("");
  const [next2, setNext2] = useState("");
  const [pwMsg, setPwMsg] = useState("");
  const [pwErr, setPwErr] = useState("");

  const saveProfile = async (e) => {
    e.preventDefault();
    setProfileMsg("");
    try {
      await api.patch("/auth/me", { full_name: name, phone, organization: org });
      setProfileMsg("Profile saved.");
      onUpdated();
    } catch (err) {
      setProfileMsg(errorText(err));
    }
  };

  const changePassword = async (e) => {
    e.preventDefault();
    setPwMsg("");
    setPwErr("");
    if (next !== next2) { setPwErr("The new passwords do not match."); return; }
    try {
      const r = await api.post("/auth/change-password",
        { current_password: cur, new_password: next });
      saveTokens(r.data);                 // this device stays signed in
      setCur(""); setNext(""); setNext2("");
      setPwMsg("Password changed. Other devices have been signed out.");
    } catch (err) {
      setPwErr(errorText(err));
    }
  };

  const logoutAll = async () => {
    if (!window.confirm("Sign out of every device, including this one?")) return;
    try { await api.post("/auth/logout-all"); } catch { /* ignore */ }
    onLoggedOutEverywhere();
  };

  return (
    <>
      <h1>Profile</h1>
      <div className="card">
        <h3>Account</h3>
        <div className="facts">
          <div><small>Email</small>{user.email}</div>
          <div><small>Role</small>{ROLE[user.role] || user.role}</div>
          <div><small>Member since</small>{fmt(user.created_at)}</div>
          <div><small>Last login</small>{fmt(user.last_login_at)}</div>
        </div>
        {user.requested_role && user.role !== "clinician" && (
          <div className="notice">Your clinician access request is waiting for administrator approval.</div>
        )}
      </div>

      <div className="card">
        <h3>Personal details</h3>
        <form onSubmit={saveProfile}>
          <label className="muted">Full name</label>
          <input value={name} onChange={(e) => setName(e.target.value)} required />
          <label className="muted">Phone (optional)</label>
          <input value={phone} onChange={(e) => setPhone(e.target.value)} />
          <label className="muted">Organization or clinic (optional)</label>
          <input value={org} onChange={(e) => setOrg(e.target.value)} />
          <button className="btn btn-sm" type="submit">Save profile</button>
          {profileMsg && <span className="muted" style={{ marginLeft: 12 }}>{profileMsg}</span>}
        </form>
      </div>

      <div className="card">
        <h3>Change password</h3>
        <form onSubmit={changePassword} autoComplete="off">
          <label className="muted">Current password</label>
          <input type="password" value={cur} autoComplete="new-password"
                 onChange={(e) => setCur(e.target.value)} required />
          <label className="muted">New password (at least 8 characters, with a letter and a number)</label>
          <input type="password" value={next} autoComplete="new-password"
                 onChange={(e) => setNext(e.target.value)} required />
          <label className="muted">Repeat new password</label>
          <input type="password" value={next2} autoComplete="new-password"
                 onChange={(e) => setNext2(e.target.value)} required />
          <button className="btn btn-sm" type="submit">Change password</button>
          {pwMsg && <p className="muted">{pwMsg}</p>}
          {pwErr && <p className="error">{pwErr}</p>}
        </form>
      </div>

      <div className="card">
        <h3>Sessions</h3>
        <p className="muted">Sign-in lasts while you use the app. Ending all sessions logs you out
          everywhere, which is useful if you lost a device.</p>
        <button className="btn btn-sm btn-danger" onClick={logoutAll}>Sign out of all devices</button>
      </div>
    </>
  );
}