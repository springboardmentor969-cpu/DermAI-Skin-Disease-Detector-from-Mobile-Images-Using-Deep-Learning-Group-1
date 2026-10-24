import { useState } from "react";
import Login from "./Login";

export default function App() {
  const [loggedIn, setLoggedIn] = useState(!!localStorage.getItem("token"));

  if (!loggedIn) return <Login onLogin={() => setLoggedIn(true)} />;

  return (
    <div style={{ padding: 24 }}>
      <h2>DermAI Dashboard</h2>
      <p>You are logged in.</p>
      <button onClick={() => { localStorage.removeItem("token"); setLoggedIn(false); }}>
        Logout
      </button>
    </div>
  );
}