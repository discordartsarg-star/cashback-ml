<div align="center">

# 💳 cashback-ml

### End-to-end Machine Learning Service for Personalized Cashback

`LightGBM` · `scikit-learn` · `pandas` · `FastAPI` · `Docker`

</div>

> **Portfolio release:** private competition datasets, trained model binaries and environment-specific deployment data are intentionally excluded.

[English](#-english) · [Русский](#-русская-версия)

---

## 🇬🇧 English

### Overview

`cashback-ml` is an **end-to-end ML service** for personalized cashback decisions and category recommendations.

The system takes client/category information, builds a feature vector, estimates selection probability and expected financial effects, combines these signals with business constraints and returns a ranked recommendation through an HTTP API.

The main idea is simple:

```text
Data
  ↓
Feature construction
  ↓
ML scoring
  ↓
Business constraints
  ↓
Recommendation
  ↓
FastAPI response
```

### Why this project

A machine-learning model is only one part of a real product. This project focuses on the entire inference path: **feature preparation, model loading, prediction, fallback behavior, observability and API contracts**.

### 🧠 ML approach

The predictor contains two model components:

- **Selection model** — estimates the probability that a client will spend in a category.
- **Cost model** — estimates expected cashback-related cost.

The service then computes a category-level value score and ranks candidate categories.

When a trained model artifact is unavailable, the predictor can switch to a deterministic **fallback heuristic** rather than making the service unusable.

### 🏗 Architecture

```text
                         ┌───────────────────────┐
                         │      Client / App      │
                         └───────────┬───────────┘
                                     │ HTTP
                                     ▼
                         ┌───────────────────────┐
                         │       FastAPI         │
                         │  request validation   │
                         │     + API contract    │
                         └───────────┬───────────┘
                                     │
                                     ▼
                         ┌───────────────────────┐
                         │   CashbackPredictor   │
                         └───────────┬───────────┘
                                     │
                   ┌─────────────────┼─────────────────┐
                   ▼                 ▼                 ▼
             Feature build      Selection model   Cost model
                   │                 │                 │
                   └─────────────────┼─────────────────┘
                                     ▼
                             Value / business score
                                     │
                                     ▼
                         Ranked cashback response
```

### 🔌 API

| Method | Endpoint | Description |
|:--:|---|---|
| `POST` | `/api/v1/cashback/percent` | Calculates a cashback rate for a client/category pair |
| `POST` | `/api/v1/recommendations` | Returns ranked category recommendations |
| `GET` | `/health` | Service and model health information |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc |

### 📁 Project structure

```text
cashback-ml/
├── app/
│   └── server.py              # FastAPI application
├── ml/
│   ├── features.py            # feature construction
│   ├── predictor.py            # ML inference + fallback logic
│   ├── schemas.py              # domain / API schemas
│   └── artifacts/              # local model artifacts (ignored)
├── data/                       # local datasets (ignored)
├── tests/                      # tests
├── Dockerfile
├── docker-compose.yml
├── openapi.yaml
├── requirements.txt
└── README.md
```

### 🚀 Quick start

#### 1. Create an environment

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

#### 2. Install dependencies

```bash
pip install -r requirements.txt
```

#### 3. Start the API

```bash
python -m uvicorn app.server:app --host 0.0.0.0 --port 3002
```

Then open:

- Swagger: `http://localhost:3002/docs`
- ReDoc: `http://localhost:3002/redoc`
- Health: `http://localhost:3002/health`

#### Docker

```bash
docker compose up -d --build
```

### 🧪 Tests

```bash
pytest tests -v
```

### 🔐 Public-release boundaries

This repository intentionally does **not** include:

- private competition datasets;
- trained binary model artifacts;
- environment-specific secrets;
- internal deployment configuration.

The public code keeps the main **inference architecture and service layer** so that the project can be inspected without exposing private data.

### 📌 Notes

The public release is designed primarily as a **portfolio / engineering showcase**. Reproducing the original competition training result requires data and model artifacts that are not part of this repository.

---

## 🇷🇺 Русская версия

### Обзор

`cashback-ml` — это **полноценный ML-сервис** для персонального кэшбэка и рекомендаций категорий трат.

Система получает информацию о клиенте и категории, строит признаки, оценивает вероятность выбора категории и финансовый эффект, учитывает бизнес-ограничения и возвращает рекомендации через HTTP API.

Основной pipeline:

```text
Данные
  ↓
Построение признаков
  ↓
ML-скоринг
  ↓
Бизнес-ограничения
  ↓
Рекомендация
  ↓
Ответ FastAPI
```

### Зачем сделан проект

В реальной системе ML-модель — только одна часть решения. Здесь показан весь inference path: **подготовка признаков, загрузка модели, предсказание, fallback, наблюдаемость и API-контракт**.

### 🧠 ML-подход

В предикторе используются два модельных компонента:

- **Selection model** — оценивает вероятность того, что клиент будет тратить в категории.
- **Cost model** — оценивает ожидаемую стоимость кэшбэка.

После этого рассчитывается value score и формируется рейтинг категорий.

Если обученный артефакт модели недоступен, сервис может перейти к детерминированной **fallback-эвристике**, вместо того чтобы полностью перестать работать.

### 🏗 Архитектура

```text
                         ┌───────────────────────┐
                         │      Клиент / App      │
                         └───────────┬───────────┘
                                     │ HTTP
                                     ▼
                         ┌───────────────────────┐
                         │       FastAPI         │
                         │ валидация + контракт  │
                         └───────────┬───────────┘
                                     │
                                     ▼
                         ┌───────────────────────┐
                         │   CashbackPredictor   │
                         └───────────┬───────────┘
                                     │
                   ┌─────────────────┼─────────────────┐
                   ▼                 ▼                 ▼
             Feature build      Selection model   Cost model
                   │                 │                 │
                   └─────────────────┼─────────────────┘
                                     ▼
                              Value / business score
                                     │
                                     ▼
                           Рейтинг рекомендаций
```

### 🔌 API

| Метод | Endpoint | Назначение |
|:--:|---|---|
| `POST` | `/api/v1/cashback/percent` | Расчёт ставки кэшбэка для клиента и категории |
| `POST` | `/api/v1/recommendations` | Получение рейтинга категорий |
| `GET` | `/health` | Состояние сервиса и модели |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc |

### 📁 Структура

```text
cashback-ml/
├── app/
│   └── server.py              # FastAPI-приложение
├── ml/
│   ├── features.py            # построение признаков
│   ├── predictor.py            # ML-инференс + fallback
│   ├── schemas.py              # схемы домена / API
│   └── artifacts/              # локальные модели (не публикуются)
├── data/                       # локальные данные (не публикуются)
├── tests/                      # тесты
├── Dockerfile
├── docker-compose.yml
├── openapi.yaml
├── requirements.txt
└── README.md
```

### 🚀 Быстрый запуск

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Установить зависимости:

```bash
pip install -r requirements.txt
```

Запустить API:

```bash
python -m uvicorn app.server:app --host 0.0.0.0 --port 3002
```

После запуска:

- Swagger: `http://localhost:3002/docs`
- ReDoc: `http://localhost:3002/redoc`
- Health: `http://localhost:3002/health`

### 🧪 Тесты

```bash
pytest tests -v
```

### 🔐 Границы публичной версии

В репозитории намеренно отсутствуют:

- приватные датасеты соревнования;
- бинарные артефакты обученных моделей;
- секреты;
- внутренняя deployment-конфигурация.

При этом сохранены основные **inference и service-компоненты**, чтобы проект можно было нормально изучать.

### 📌 Примечание

Публичная версия в первую очередь является **портфолио / engineering showcase**. Воспроизвести исходный соревновательный результат без оригинальных данных и обученных артефактов невозможно, поэтому они не включены в репозиторий.
