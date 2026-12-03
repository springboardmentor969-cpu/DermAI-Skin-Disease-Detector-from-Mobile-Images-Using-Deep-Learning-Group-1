import { useEffect, useState } from "react";
import api, { fetchBlobUrl } from "./api";

export function Ring({ value, size = 120, label }) {
  const r = size / 2 - 10;
  const c = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(1, value));
  return (
    <div className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <circle cx={size / 2} cy={size / 2} r={r} className="ring-bg" />
        <circle cx={size / 2} cy={size / 2} r={r} className="ring-fg"
                strokeDasharray={`${c * pct} ${c}`}
                transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      </svg>
      <div className="ring-text">
        <b style={{ fontSize: size / 4.5 }}>{Math.round(pct * 100)}%</b>
        {label && <small>{label}</small>}
      </div>
    </div>
  );
}

export function RiskBadge({ risk }) {
  const cls = { "Requires clinical review": "risk-review", "High risk": "risk-high",
                "Moderate risk": "risk-mod", "Low risk": "risk-low" }[risk] || "risk-low";
  return <span className={`risk ${cls}`}>{risk}</span>;
}

export function BlobImg({ path, alt = "", className = "" }) {
  const [src, setSrc] = useState(null);
  useEffect(() => {
    let url;
    let alive = true;
    fetchBlobUrl(path)
      .then((u) => { url = u; if (alive) setSrc(u); })
      .catch(() => {});
    return () => { alive = false; if (url) URL.revokeObjectURL(url); };
  }, [path]);
  return src ? <img src={src} alt={alt} className={className} />
             : <div className={`img-ph ${className}`} />;
}

// ---- image quality feedback ----
const TIPS = {
  "blurry": "Hold the phone steady and tap the screen to focus before taking the photo.",
  "too dark": "Move to brighter, even light (near a window works well).",
  "overexposed": "Avoid flash and strong glare; soft daylight is best.",
  "low contrast": "Use even lighting and keep the skin and the spot clearly in frame.",
  "low resolution": "Move a little closer, or use your camera's full-quality setting.",
};
const QUALITY_TEXT = {
  good: ["Good quality", "This photo is suitable for analysis."],
  acceptable: ["Acceptable quality",
    "This photo can be analyzed, but a better photo may give a more reliable result."],
  poor: ["Poor quality", "This photo is not suitable. Please retake it."],
};

export function QualityCard({ q }) {
  const [title, text] = QUALITY_TEXT[q.label] || [q.label, ""];
  return (
    <div className={`qcard q-${q.label}`}>
      <div className="qhead"><span className="qdot" /><b>{title}</b></div>
      <p>{text}</p>
      {q.problems.length > 0 && (
        <ul className="tips">
          {q.problems.map((p) => <li key={p}><b>{p}</b>: {TIPS[p] || ""}</li>)}
        </ul>
      )}
      <div className="facts">
        <div><small>Sharpness</small>{q.blur}</div>
        <div><small>Brightness</small>{q.brightness}</div>
        <div><small>Contrast</small>{q.contrast}</div>
        <div><small>Size</small>{q.width} x {q.height}</div>
      </div>
    </div>
  );
}

// ---- clinical review explanation (mirrors the rule in ml/inference/predict.py) ----
const REVIEW_CLASSES = ["mel", "bcc", "akiec"];

export function reviewReasons(r) {
  const out = [];
  const mel = (r.top_n || []).find((t) => t.class === "mel");
  if (REVIEW_CLASSES.includes(r.predicted_class))
    out.push(`The most likely condition (${r.predicted_name}) is one that is always flagged for review.`);
  if (mel && mel.prob >= 0.15 && r.predicted_class !== "mel")
    out.push(`Melanoma probability is ${(mel.prob * 100).toFixed(0)}%, above the 15% screening threshold.`);
  if (r.confidence < 0.5)
    out.push(`The system is not confident in this result (${(r.confidence * 100).toFixed(0)}%).`);
  return out;
}

export function ReviewBox({ r, staff = false }) {
  const needs = ["Requires clinical review", "High risk"].includes(r.risk_category);
  const reasons = r.risk_reasons && r.risk_reasons.length ? r.risk_reasons : reviewReasons(r);
  return (
    <div className={`reviewbox ${needs ? "review-yes" : "review-no"}`}>
      <h3>
        {needs
          ? (staff ? "Flagged for clinical review" : "Clinical review: recommended")
          : (staff ? "Not flagged for clinical review" : "Clinical review: not flagged")}
      </h3>
      {needs && reasons.length > 0 && (
        <>
          <p className="muted">Why:</p>
          <ul>{reasons.map((x) => <li key={x}>{x}</li>)}</ul>
        </>
      )}
      {!needs && (
        <p className="muted">
          {staff
            ? "None of the screening triggers fired. This is not a clinical conclusion."
            : "None of our screening triggers fired. If the spot changes, bleeds, itches or worries you, please see a doctor anyway."}
        </p>
      )}
      <p className="muted">This is a screening rule, not a diagnosis.</p>
    </div>
  );
}


export function Shell({ role, user, menu, page, setPage, onLogout, children }) {
  const [notifications, setNotifications] = useState([]);
  const [showNotifications, setShowNotifications] = useState(false);

  const loadNotifications = async () => {
    try {
      const res = await api.get("/notifications/");
      setNotifications(res.data);
    } catch (err) {
      console.error("Could not load notifications", err);
    }
  };

  const unreadCount = notifications.filter(
    (n) => !n.is_read
  ).length;

  const markAsRead = async (id) => {
    try {
      await api.patch(`/notifications/${id}/read`);
      await loadNotifications();
    } catch (err) {
      console.error("Could not mark notification as read", err);
    }
  };

  const deleteNotification = async (id) => {
    try {
      await api.delete(`/notifications/${id}`);
      await loadNotifications();
    } catch (err) {
      console.error("Could not delete notification", err);
    }
  };

  const markAllAsRead = async () => {
    try {
      await api.patch("/notifications/read-all");
      await loadNotifications();
    } catch (err) {
      console.error("Could not mark notifications as read", err);
    }
  };

  useEffect(() => {
    if (role === "patient" || role === "clinician") {
      loadNotifications();

      const interval = setInterval(loadNotifications, 30000);
      return () => clearInterval(interval);
    }
  }, [role]);

  const label = {
    patient: "Patient",
    clinician: "Clinician",
    admin: "Administrator",
    researcher: "Researcher",
    ml_engineer: "ML Engineer"
  }[role] || role;

  const nav = menu.map((m) => (
    <button
      key={m.id}
      className={`nav-btn ${page === m.id ? "active" : ""}`}
      onClick={() => setPage(m.id)}
    >
      {m.label}
    </button>
  ));

  const disclaimer =
    "AI-assisted analysis. Not a standalone medical diagnosis.";
  const notificationWidget = (
    <div className="notification-area">
      <button
        className="notification-bell"
        onClick={() => setShowNotifications(!showNotifications)}
        title="Notifications"
      >
        🔔
        {unreadCount > 0 && (
          <span className="notification-count">
            {unreadCount}
          </span>
        )}
      </button>

      {showNotifications && (
        <div className="notification-panel">
          <div className="notification-header">
            <b>Notifications</b>
            {unreadCount > 0 && (
              <button onClick={markAllAsRead}>
                Mark all as read
              </button>
            )}
          </div>

          {notifications.length === 0 && (
            <p className="muted">No notifications yet.</p>
          )}

          {notifications.map((n) => (
            <div
              key={n.id}
              className={`notification-item ${!n.is_read ? "unread" : ""}`}
            >
              <b>{n.title}</b>
              <p>{n.message}</p>

              <div className="notification-actions">
                {!n.is_read && (
                  <button onClick={() => markAsRead(n.id)}>
                    Mark as read
                  </button>
                )}

                <button onClick={() => deleteNotification(n.id)}>
                  Delete
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );


  if (role === "patient") {
    return (
      <div className={`app role-${role} layout-top`}>
        <header className="topnav">
          <span className="brand">DermAI</span>
          <nav>{nav}</nav>
          <div className="spacer" />
          {notificationWidget}
          <span className="who">{user.full_name}</span>
          <button className="ghost" onClick={onLogout}>
            Log out
          </button>
        </header>

        <main>{children}</main>
        <footer className="foot">{disclaimer}</footer>
      </div>
    );
  }

  return (
    <div className={`app role-${role} layout-side`}>
      <aside>
        <div className="brand">DermAI</div>
        <span className="chip">{label}</span>
        <nav>{nav}</nav>
        {notificationWidget}
        <div className="spacer" />
        <div className="who">{user.full_name}</div>
        <button className="ghost-light" onClick={onLogout}>
          Log out
        </button>
      </aside>

      <main>
        {children}
        <footer className="foot">{disclaimer}</footer>
      </main>
    </div>
  );
}
