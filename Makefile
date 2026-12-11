# Будет расти по ходу курса. Правило: команду, которую приходится
# вспоминать по истории терминала, оформляем целью здесь.
.PHONY: help install check data prepare train eval pipeline test lint leaderboard promote

PY := python

help:            ## Показать список команд
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install:         ## Установить зависимости
	$(PY) -m pip install -U pip
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

check:           ## Проверить окружение
	$(PY) -m src.smoke_check

data:            ## Сгенерировать сырой датасет
	$(PY) -m src.data.generate

prepare:         ## Подготовить train/val/test
	$(PY) -m src.data.prepare

train:           ## Обучить модель
	$(PY) -m src.train

eval:            ## Оценить модель на test и проверить порог качества
	$(PY) -m src.evaluate

leaderboard:     ## Собрать таблицу лидеров из MLflow
	$(PY) -m scripts.leaderboard

promote:         ## Перевести последнюю версию в champion, если она лучше на test
	$(PY) -m scripts.promote

pipeline:        ## Воспроизвести пайплайн
	dvc repro

test:           ## Прогнать тесты
	pytest

lint:            ## Проверить стиль
	ruff check src tests scripts

serve:           ## Запустить сервис локально
	uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:    ## Собрать образ
	docker build -f docker/Dockerfile -t churn-service:local .

docker-run:      ## Запустить контейнер
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro churn-service:local

up:              ## Поднять стенд
	docker compose -f docker/docker-compose.yml --profile full up -d

down:            ## Погасить стенд
	docker compose -f docker/docker-compose.yml --profile full down

drift:           ## Отчёт о дрейфе
	$(PY) -m src.data.generate --drift --out data/raw/fresh.csv --n 5000
	$(PY) -m src.monitoring.drift --current data/raw/fresh.csv
