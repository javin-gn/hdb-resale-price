// Backend API base URL (no trailing slash).
// Local development talks to uvicorn on :8000; everything else uses the Render service.
// Render service URL (the name hdb-resale-api was taken, so Render added a suffix).
window.API_BASE_URL =
  ["localhost", "127.0.0.1"].includes(window.location.hostname)
    ? "http://localhost:8000"
    : "https://hdb-resale-price-gs1j.onrender.com";
