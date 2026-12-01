# Ele_ID

Elephant re-identification demo app with:

- **FastAPI backend** for detection + embedding + Supabase matching
- **Static frontend** for camera/photo upload and result display

## Project structure

- `backend/main.py`: API server (`/api/v1/identify`) and static file serving
- `backend/seed_gallery.py`: script to seed sample elephants into Supabase
- `frontend/index.html`: mobile-friendly web UI
- `backend/requirements.txt`: runtime dependencies for backend

## Quick start

1. Create/activate a virtual environment
2. Install backend dependencies:
   - `pip install -r backend/requirements.txt`
3. Create `backend/.env` with:
   - `SUPABASE_URL=...`
   - `SUPABASE_KEY=...`
4. Run API from project root:
   - `uvicorn backend.main:app --reload`
5. Open:
   - `http://127.0.0.1:8000`

## Git setup

This folder is now initialized as a Git repository.

To make your first commit:

- `git add .`
- `git commit -m "Initial commit"`

## About multiple requirements files

Having two `requirements.txt` files is **not required** unless you intentionally separate dependency scopes.

Suggested approach for this project:

- Keep `backend/requirements.txt` as the main runtime dependency file.
- If root `requirements.txt` is only a full environment export, rename it to something explicit like `requirements-dev.txt` or remove it.
