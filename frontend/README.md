# SmartAgri Phase 7 — React frontend

Copy this frontend folder into your existing SmartAgri-Portal project. Keep your backend/models and Python environment. Run FastAPI separately on port 8000.

From the root in a new terminal:

    cd frontend
    npm ci
    npm run dev

Open http://localhost:5173. The Vite dev proxy routes /health and /api requests to http://127.0.0.1:8000. For a deployed environment set VITE_API_BASE_URL to your backend base URL, or use a same-origin reverse proxy. Use a matching CORS origin in the backend.

Pages: dashboard; yield prediction; crop recommendation; historical analytics and model comparison; about/methodology. Results are real API responses, not fixtures. AgriBot is intentionally added in Phase 8.
