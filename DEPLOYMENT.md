# Deploy CaptionDub

## Option A — Render only (recommended, one service)
1. Push repo to GitHub.
2. Render → New → Blueprint → select repo (`render.yaml` is auto-detected),
   or New Web Service → Docker, free plan, health check `/api/health`.
3. Optional env vars in Render dashboard: `GEMINI_API_KEY` or `GROQ_API_KEY`
   (LLM translation). Without them demo/glossary mode runs.
4. Live at `https://captiondub.onrender.com` (name may differ if taken —
   update `vercel.json` destination to match).
   Note: free Render sleeps after inactivity (cold start ~50s) and the
   filesystem is ephemeral — `jobs.db`/`outputs/` reset on redeploy.

## Option B — Vercel frontend + Render backend
1. Deploy backend on Render as above.
2. Vercel → Import repo, root directory `frontend`, preset Other, no build.
   Root `vercel.json` rewrites `/api/*` to the Render backend so the
   browser only talks to the Vercel domain.
3. If your Render URL differs, edit the rewrite destination first.

## Verify
- `GET /api/health` → `{"status":"ok",...}`
- `GET /api/models/metrics` → training/eval metrics
- Paste a YouTube link in the UI → captions SRT/VTT download.

## Train / evaluate
```bash
python training/train.py   # writes models/*.json + reports/metrics.json
```
