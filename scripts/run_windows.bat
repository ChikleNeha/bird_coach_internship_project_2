@echo off
REM Windows equivalent of the Makefile (no `make` needed). Run from the repo root with your venv active.
python -m pip install -e ".[dev]"
python scripts\build_lexicons.py
python -m birdcoach.data.build --synthetic
python -m birdcoach.models.trainer
python -m birdcoach.rag.index
echo.
echo Done. Start the app with:  uvicorn birdcoach.api.main:app --port 8000   then open http://localhost:8000
