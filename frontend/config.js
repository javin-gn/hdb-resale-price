// Backend API base URL (no trailing slash).
// Local development talks to uvicorn on :8000; everything else uses the Render service.
// Replace the URL below with your Render service URL if it differs.
window.API_BASE_URL =
  ["localhost", "127.0.0.1"].includes(window.location.hostname)
    ? "http://localhost:8000"
    : "https://hdb-resale-api.onrender.com";
