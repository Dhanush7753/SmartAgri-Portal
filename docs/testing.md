# Local acceptance testing

Keep FastAPI and Vite running for browser tests.

| Test | Action | Expected |
|---|---|---|
| Startup | GET /health | inference_ready true; three loaded models |
| Dashboard | Open localhost:5173 | Models connected; real dataset stats and charts |
| General yield | Rice, Karnataka, Kharif, 2019, area 1000, rainfall 1200 | Finite numerical source-unit estimate, model and history |
| Coconut yield | Coconut, Karnataka, Whole Year, 2019, area 1000, rainfall 1200 | Separate coconut estimator; warnings if outside training range |
| Crop recommendation | N 90, P 42, K 43, temp 25, humidity 82, pH 6.5, rainfall 200 | Three distinct crops with ranked model scores |
| Invalid input | Try pH 15 or zero area | Validation rejects the request |
| Extrapolation | Yield year 2026 | Scenario estimate with dataset coverage warning |
| Analytics | Change crop/state/season | Matching charts and observation counts update |
| Model performance | Open analytics | Values from actual local training metadata |
| Responsive UI | Resize browser | Navigation and forms remain usable |
| Offline behavior | Stop backend, refresh browser | Clear connection/error message; restart backend |

## Automated tests

From backend with the Python environment active:

```cmd
python -m unittest discover -s tests -p test_api.py -v
```

From frontend:

```cmd
npm run build
```

## Optional portfolio screenshots

Capture a dashboard, one successful yield result and one crop recommendation in a full browser window. Ensure screenshots exclude account details and unrelated tabs. Place them in `docs/images/`, then add relative Markdown image links to the README. Do not claim browser, deployment or advisory validations that were not performed.
