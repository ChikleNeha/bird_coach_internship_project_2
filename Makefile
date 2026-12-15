PY ?= python
.PHONY: all data train eval index serve test lint ui
all: data train eval index
data:   ; $(PY) -m birdcoach.data.build --synthetic
train:  ; $(PY) -m birdcoach.models.trainer
eval:   ; $(PY) -m birdcoach.evaluation.model_eval && $(PY) -m birdcoach.evaluation.tutor_eval
index:  ; $(PY) -m birdcoach.rag.index
serve:  ; uvicorn birdcoach.api.main:app --host 0.0.0.0 --port 8000
test:   ; pytest -q --cov=birdcoach
lint:   ; ruff check . && ruff format --check . && mypy birdcoach
ui:     ; cd frontend && npm install && npm run build
