# Cadence

Private Windows teaching studio. Commands run from this directory with Python 3.13 x64 and the local virtual environment.

| Task | Command | Check |
|---|---|---|
| Start | `.venv\Scripts\python.exe run.py --no-browser` | Loopback port 8764, /health ready |
| Dev stack | `docker compose up -d --wait postgres minio`, then `alembic -c service/db/alembic.ini upgrade head` | Postgres and MinIO healthy; settings in .env (see .env.example) |
| Tests | `.venv\Scripts\python.exe -m pytest -q` | Temporary databases and model checks |
| Pose smoke test | `.venv\Scripts\python.exe -m tests.gestures` | Three public MediaPipe fixtures |
| Frontend | `npm.cmd --prefix ui run build` | TypeScript and Vite production bundle |

Keep health, session, ownership and job-recovery checks intact. Do not store recordings, credentials, labels or local work files in Git. Use isolated CADENCE_HOME directories for browser tests. Read notes/DECISIONS.md before changing model inputs or recommendations. Never rank staff or infer learner emotion from video. Keep signed-off class wording, text tone estimates, self-reports and quiz outcomes distinct.