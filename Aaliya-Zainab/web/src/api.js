import axios from "axios";

const BASE = "http://127.0.0.1:8000";
const api = axios.create({ baseURL: BASE });

export function saveTokens(t) {
  localStorage.setItem("token", t.access_token);
  if (t.refresh_token) localStorage.setItem("refresh", t.refresh_token);
}

export function clearTokens() {
  localStorage.removeItem("token");
  localStorage.removeItem("refresh");
}

api.interceptors.request.use((config) => {
  const token = localStorage.getItem("token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

// When the access token expires, quietly get a new one with the refresh token.
let refreshing = null;
async function refreshTokens() {
  const refresh = localStorage.getItem("refresh");
  if (!refresh) throw new Error("no refresh token");
  const r = await axios.post(`${BASE}/auth/refresh`, { refresh_token: refresh });
  saveTokens(r.data);
}

api.interceptors.response.use(
  (r) => r,
  async (err) => {
    const original = err.config;
    const url = original?.url || "";
    const isAuthCall = url.startsWith("/auth/login") || url.startsWith("/auth/refresh");
    if (err.response?.status === 401 && localStorage.getItem("token")
        && !original._retry && !isAuthCall) {
      original._retry = true;
      try {
        refreshing = refreshing || refreshTokens().finally(() => { refreshing = null; });
        await refreshing;
        original.headers.Authorization = `Bearer ${localStorage.getItem("token")}`;
        return api(original);
      } catch {
        clearTokens();
        window.location.reload();
      }
    }
    return Promise.reject(err);
  }
);

export async function fetchBlobUrl(path) {
  const r = await api.get(path, { responseType: "blob" });
  return URL.createObjectURL(r.data);
}

export function errorText(err, fallback = "Something went wrong") {
  const d = err.response?.data?.detail;
  return typeof d === "string" ? d : fallback;
}

export default api;