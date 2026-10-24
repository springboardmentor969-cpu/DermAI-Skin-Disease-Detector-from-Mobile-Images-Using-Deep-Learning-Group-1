import { useState } from "react";
import Login from "./Login";
import Cases from "./Cases";

export default function App() {
  const [loggedIn, setLoggedIn] = useState(!!localStorage.getItem("token"));

  if (!loggedIn) return <Login onLogin={() => setLoggedIn(true)} />;

  return (
    <>
      <div className="topbar">
        <div>
          <h2>DermAI</h2>
          <small>AI-assisted analysis. Not a medical diagnosis.</small>
        </div>
        <button className="ghost"
                onClick={() => { localStorage.removeItem("token"); setLoggedIn(false); }}>
          Logout
        </button>
      </div>
      <Cases />
    </>
  );
}