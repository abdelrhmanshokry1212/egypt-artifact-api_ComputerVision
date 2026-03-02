# main.py — Vercel entrypoint
# Vercel looks for a FastAPI 'app' object in main.py, app.py, etc.
# This file simply re-exports the app from api.py.
from api import app  # noqa: F401
