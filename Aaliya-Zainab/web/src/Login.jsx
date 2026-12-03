
import { useState } from "react";
import api, { saveTokens } from "./api";

const TITLES = {
  login: "Welcome back",
  register: "Create your account",
  forgot: "Reset your password",
  reset: "Choose a new password",
};

const BUTTONS = {
  login: "Sign in",
  register: "Create account",
  forgot: "Send reset code",
  reset: "Update password",
};

export default function Login({ onLogin }) {
  const [mode, setMode] = useState("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [token, setToken] = useState("");
  const [wantsClinician, setWantsClinician] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(false);

  const go = (m) => {
    setMode(m);
    setError("");
    setNotice("");
  };

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    setNotice("");
    setLoading(true);

    try {
      if (mode === "register") {
        await api.post("/auth/register", {
          email,
          full_name: fullName,
          password,
          request_clinician: wantsClinician,
        });

        setMode("login");
        setPassword("");
        setNotice(
          wantsClinician
            ? "Account created. Your clinician access request is waiting for administrator approval. Until then you have patient access. Please log in."
            : "Account created. Please log in."
        );
        return;
      }

      if (mode === "forgot") {
        const r = await api.post("/auth/forgot-password", { email });
        setToken(r.data.reset_token || "");
        setPassword("");
        setMode("reset");
        setNotice(
          r.data.message +
            (r.data.reset_token
              ? " Demo mode: no email service is connected, so the code is filled in below."
              : " Enter the code you received.")
        );
        return;
      }

      if (mode === "reset") {
        await api.post("/auth/reset-password", {
          token,
          new_password: password,
        });

        setMode("login");
        setPassword("");
        setNotice("Password updated. Please log in with your new password.");
        return;
      }

      const body = new URLSearchParams({
        username: email,
        password,
      });

      const res = await api.post("/auth/login", body);
      saveTokens(res.data);
      onLogin();
    } catch (err) {
      const d = err.response?.data?.detail;
      setError(
        typeof d === "string"
          ? d
          : "Please check your details and try again."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="dermai-auth">
      <section className="dermai-auth-intro">
        <div className="dermai-brand">
          <span className="dermai-brand-mark">D</span>
          <span>DermAI</span>
        </div>

        <div className="dermai-intro-content">
          <span className="dermai-eyebrow">DERMATOLOGY SCREENING PLATFORM</span>

          <h1>
            A clearer view.
            <br />
            A careful approach.
          </h1>

          <p>
            Review skin images, understand AI-assisted results and support
            informed clinical decisions.
          </p>

          <div className="dermai-intro-note">
            <span className="dermai-note-dot" />
            Designed for preliminary screening and clinical review
          </div>
        </div>

        <div className="dermai-intro-footer">
          DERM AI <span>•</span> SKIN HEALTH SUPPORT
        </div>
      </section>

      <section className="dermai-auth-panel">
        <div className="dermai-auth-form-wrap">
          <div className="dermai-mobile-brand">
            <span className="dermai-brand-mark">D</span>
            DermAI
          </div>

          <div className="dermai-form-heading">
            <span className="dermai-eyebrow">YOUR ACCOUNT</span>
            <h2>{TITLES[mode]}</h2>
            <p>
              {mode === "login" && "Sign in to continue to your workspace."}
              {mode === "register" && "Create an account to get started."}
              {mode === "forgot" && "Enter your email to request a reset code."}
              {mode === "reset" && "Enter your reset code and choose a new password."}
            </p>
          </div>

          {notice && (
            <div className="dermai-message derm ai-notice">
              {notice}
            </div>
          )}

          {error && (
            <div className="dermai-message derm ai-error" role="alert">
              {error}
            </div>
          )}

          <form onSubmit={submit} className="dermai-form" autoComplete="off">
            {mode === "register" && (
              <label className="dermai-field">
                <span>Full name</span>
                <input
                  placeholder="Enter your full name"
                  value={fullName}
                  autoComplete="off"
                  onChange={(e) => setFullName(e.target.value)}
                  required
                />
              </label>
            )}

            {mode !== "reset" && (
              <label className="dermai-field">
                <span>Email address</span>
                <input
                  placeholder="you@example.com"
                  type="email"
                  name="dermai-email"
                  value={email}
                  autoComplete="off"
                  onChange={(e) => setEmail(e.target.value)}
                  required
                />
              </label>
            )}

            {mode === "reset" && (
              <label className="dermai-field">
                <span>Reset code</span>
                <input
                  placeholder="Enter your reset code"
                  value={token}
                  autoComplete="off"
                  onChange={(e) => setToken(e.target.value)}
                  required
                />
              </label>
            )}

            {mode !== "forgot" && (
              <label className="dermai-field">
                <span>{mode === "login" ? "Password" : "New password"}</span>
                <input
                  placeholder="Enter your password"
                  type="password"
                  name="dermai-password"
                  value={password}
                  autoComplete="new-password"
                  onChange={(e) => setPassword(e.target.value)}
                  required
                />
              </label>
            )}

            {(mode === "register" || mode === "reset") && (
              <p className="dermai-password-hint">
                Use at least 8 characters, including a letter and a number.
              </p>
            )}

            {mode === "register" && (
              <label className="dermai-clinician-option">
                <input
                  type="checkbox"
                  checked={wantsClinician}
                  onChange={(e) => setWantsClinician(e.target.checked)}
                />
                <span>
                  I am a clinician and request clinician access. An
                  administrator must approve this request before I can view
                  patient data.
                </span>
              </label>
            )}

            <button
              className="dermai-submit"
              type="submit"
              disabled={loading}
            >
              {loading ? "Please wait..." : BUTTONS[mode]}
            </button>
          </form>

          <div className="dermai-auth-links">
            {mode === "login" ? (
              <>
                <button type="button" onClick={() => go("forgot")}>
                  Forgot password?
                </button>
                <p>
                  New to DermAI?{" "}
                  <button type="button" onClick={() => go("register")}>
                    Create an account
                  </button>
                </p>
              </>
            ) : (
              <button type="button" onClick={() => go("login")}>
                ← Back to sign in
              </button>
            )}
          </div>

          <p className="dermai-disclaimer">
            DermAI supports preliminary screening and clinical review. It
            does not replace professional medical diagnosis.
          </p>
        </div>
      </section>
    </main>
  );
}
