import { useEffect, useState } from "react";
import Admin from "./Admin";
import api, { clearTokens } from "./api";
import Clinician from "./Clinician";
import Login from "./Login";
import Patient from "./Patient";
import Profile from "./Profile";
import Research from "./Research";
import { Shell } from "./ui";
import History from "./History";

const PROFILE = { id: "profile", label: "Profile" };
const MENUS = {
  patient: [{ id: "check", label: "New check" }, { id: "results", label: "My results" },{ id: "history", label: "History" }, PROFILE],
  clinician: [{ id: "dash", label: "Dashboard" }, { id: "queue", label: "Review queue" }, PROFILE],
  admin: [{ id: "overview", label: "Overview" }, { id: "users", label: "Users" },
          { id: "activity", label: "Activity" }, PROFILE],
  researcher: [{ id: "stats", label: "Prediction statistics" },
               { id: "models", label: "Model comparison" }, PROFILE],
  ml_engineer: [{ id: "models", label: "Model comparison" },
                { id: "stats", label: "Prediction statistics" }, PROFILE],
};

export default function App() {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(!!localStorage.getItem("token"));
  const [page, setPage] = useState("");

  const loadUser = async () => {
    try {
      const res = await api.get("/auth/me");
      setUser(res.data);
      setPage((MENUS[res.data.role] || MENUS.patient)[0].id);
    } catch {
      clearTokens();
      setUser(null);
    }
    setLoading(false);
  };

  const refreshUser = async () => {
    try { setUser((await api.get("/auth/me")).data); } catch { /* ignore */ }
  };

  useEffect(() => { if (localStorage.getItem("token")) loadUser(); }, []);

  const endSession = () => { clearTokens(); setUser(null); };
  const logout = async () => {
    const refresh = localStorage.getItem("refresh");
    try { if (refresh) await api.post("/auth/logout", { refresh_token: refresh }); } catch { /* ignore */ }
    endSession();
  };

  if (loading) return <p style={{ padding: 40 }}>Loading...</p>;
  if (!user) return <Login onLogin={loadUser} />;

  const role = MENUS[user.role] ? user.role : "patient";
  let body;
  if (page === "profile") {
    body = <Profile user={user} onUpdated={refreshUser} onLoggedOutEverywhere={endSession} />;
  } else if (role === "patient" && page === "history") {
  body = <History user={user} />;
  } else if (role === "patient") {
    body = <Patient user={user} page={page} />;
  } else if (role === "clinician") {
    body = <Clinician page={page} setPage={setPage} />;
  } else if (role === "admin") {
    body = <Admin user={user} page={page} />;
  } else {
    body = <Research page={page} />;
  }

  return (
    <Shell role={role} user={user} menu={MENUS[role]} page={page}
           setPage={setPage} onLogout={logout}>
      {body}
    </Shell>
  );
}