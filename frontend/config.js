// Backend API base URL (no trailing slash).
// Local development talks to uvicorn on :8000; everything else uses the Hugging Face Space.
// Space URL format: https://<hf-username>-<space-name>.hf.space (lowercase, "_" and "." become "-")
window.API_BASE_URL =
  ["localhost", "127.0.0.1"].includes(window.location.hostname)
    ? "http://localhost:8000"
    : "https://javapro88-hdb-resale-api.hf.space";
