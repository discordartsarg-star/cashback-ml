# cashback-ml

Публичная версия ML-сервиса персонализированного кэшбэка.

Проект рассчитывает рекомендуемый процент кэшбэка для пользователя и возвращает персональные рекомендации категорий с учетом бюджетных ограничений.

## Что внутри

- `app/server.py` — FastAPI API (основной вход).
- `ml/` — признаки, инференс, обучение и схемы.
- `tests/` — unit и API-тесты.
- `Dockerfile`, `docker-compose.yml` — контейнерный запуск.

## API

- `POST /api/v1/cashback/percent` — процент кэшбэка для `client_id` и `category_id`.
- `POST /api/v1/recommendations` — топ категорий для пользователя.
- `GET /health` — healthcheck.
- `GET /docs` — Swagger UI.

## Быстрый старт

### 1) Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2) Запуск локально

```bash
python -m uvicorn app.server:app --host 0.0.0.0 --port 3002
```

### 3) Запуск в Docker

```bash
docker compose up -d --build
```

## Данные и артефакты

Из публичной версии удалены приватные/соревновательные данные и локальные артефакты.

- Для обучения положите исходные файлы в `data/`.
- Для инференса положите модель в `ml/artifacts/model.pkl`.

## Тесты

```bash
pytest tests -v
```

## Технологии

- Python, FastAPI, Pydantic
- LightGBM / scikit-learn
- pandas, numpy
- Docker

## Публичная санитизация

В репозитории удалены:
- локальные кэши и временные директории;
- приватные датасеты и бинарные артефакты;
- внутренние служебные файлы разработки.
