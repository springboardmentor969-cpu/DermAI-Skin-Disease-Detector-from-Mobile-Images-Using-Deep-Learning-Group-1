import { useState } from "react";
import api from "./api";

export default function Login({ onLogin }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [role, setRole] = useState("patient");
  const [error, setError] = useState("");

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    try {
      if (mode === "register") {
        await api.post("/auth/register", {
          email, full_name: fullName, password, role,
        });
      }
      const body = new URLSearchParams({ username: email, password });
      const res = await api.post("/auth/login", body);
      localStorage.setItem("token", res.data.access_token);
      onLogin();
    } catch (err) {
      setError(err.response?.data?.detail?.toString() || "Something went wrong");
    }
  };

    return (
    <div className="login-wrap">
      <form onSubmit={submit} className="card">
        <h2>DermAI {mode === "login" ? "Login" : "Register"}</h2>
        {mode === "register" && (
          <>
            <input placeholder="Full name" value={fullName}
                   onChange={(e) => setFullName(e.target.value)} required />
            <select value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="patient">Patient</option>
              <option value="clinician">Clinician</option>
              <option value="researcher">Researcher</option>
              <option value="ml_engineer">ML Engineer</option>
            </select>
          </>
        )}
        <input placeholder="Email" type="email" value={email}
               onChange={(e) => setEmail(e.target.value)} required />
        <input placeholder="Password (min 8 characters)" type="password" value={password}
               onChange={(e) => setPassword(e.target.value)} required />
        <button type="submit" style={{ width: "100%" }}>
          {mode === "login" ? "Login" : "Register"}
        </button>
        {error && <p className="error">{error}</p>}
        <p className="link" onClick={() => setMode(mode === "login" ? "register" : "login")}>
          {mode === "login" ? "No account? Register" : "Have an account? Login"}
        </p>
      </form>
    </div>
  );
}