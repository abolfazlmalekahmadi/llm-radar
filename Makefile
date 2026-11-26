.PHONY: help up down logs migrate api scheduler test lint fmt init ingest

help:
	@echo "up        - docker compose up --build (db + migrate + api + scheduler)"
	@echo "down      - docker compose down"
	@echo "logs      - follow compose logs"
	@echo "init      - local: create tables + sync sources.yaml"
	@echo "ingest    - local: one OpenRouter ingest pass"
	@echo "api       - local: run the FastAPI dev server"
	@echo "scheduler - local: run the continuous crawler"
	@echo "test      - pytest"
	@echo "lint      - ruff check"
	@echo "fmt       - ruff format"

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f

migrate:
	cd backend && alembic upgrade head

init:
	cd backend && llmradar init-db

ingest:
	cd backend && llmradar ingest openrouter

api:
	cd backend && uvicorn llmradar.api.app:app --reload

scheduler:
	cd backend && python -m llmradar.scheduler

test:
	cd backend && pytest -q

lint:
	cd backend && ruff check .

fmt:
	cd backend && ruff format .
