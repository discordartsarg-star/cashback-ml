"""
cashback-ml · ML-сервис персонального кэшбэка

  POST /api/v1/cashback/percent    — процент кэшбэка для клиента в категории
  POST /api/v1/recommendations     — топ категорий для пользователя
  GET  /health                     — статус сервиса
  GET  /docs                       — Swagger UI
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse

from ml.predictor import CashbackPredictor
from ml.schemas import (
    HealthResponse,
    CashbackPercentRequest,
    CashbackPercentResponse,
    CashbackExplanation,
    RecommendationsRequest,
    RecommendationsResponse,
)
from ml.features import CATEGORY_MAP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("cashback-ml")

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "ml" / "artifacts" / "model.pkl"
META_PATH = ROOT / "ml" / "artifacts" / "feature_meta.json"
CB_PATH = ROOT / "data" / "cb.csv"
OPENAPI_YAML_PATH = ROOT / "openapi.yaml"

VERSION = "2.0.0"

CASHBACK_MIN_RATE = 1.0
CASHBACK_MAX_RATE = 8.0

predictor: CashbackPredictor | None = None
cb_data: pd.DataFrame | None = None
cb_client_ids: set | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, cb_data, cb_client_ids

    log.info("Запуск cashback-ml v%s", VERSION)

    log.info("Загружаем модели из %s ...", MODEL_PATH)
    predictor = CashbackPredictor(MODEL_PATH, META_PATH)
    mode = "fallback (эвристики)" if predictor._fallback_mode else "ML-модель"
    log.info("Модель готова. Режим: %s", mode)

    if CB_PATH.exists():
        log.info("Загружаем датасет из %s ...", CB_PATH)
        raw = pd.read_csv(CB_PATH, low_memory=False)
        cols = [
            "party_rk",
            "loyalty_cashback_category_nm",
            "hcash_cashback_prev_3m",
            "gmv_prev_3m",
            "num_trnx_prev_3m",
            "gmv_with_cb_prev_3m",
            "offer_score",
            "hcb_month",
        ]
        cb_data = raw[[c for c in cols if c in raw.columns]]
        if "hcb_month" in cb_data.columns:
            cb_data = (
                cb_data.sort_values("hcb_month")
                .groupby(["party_rk", "loyalty_cashback_category_nm"], as_index=False)
                .last()
            )
        cb_client_ids = set(cb_data["party_rk"].astype(str).unique())
        log.info(
            "Датасет загружен: %d пар клиент+категория, %d клиентов",
            len(cb_data),
            len(cb_client_ids),
        )
    else:
        log.warning("cb.csv не найден: %s", CB_PATH)
        cb_data = pd.DataFrame()
        cb_client_ids = set()

    yield
    log.info("Останавливаем сервис.")


# ─────────────────────────────────────────────
# Приложение
# ─────────────────────────────────────────────
app = FastAPI(
    title="Cashback ML Service",
    version=VERSION,
    lifespan=lifespan,
    docs_url=None,
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    log.info(
        "%s %s → %d [%.1fms]",
        request.method,
        request.url.path,
        response.status_code,
        ms,
    )
    return response


# ─────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────


def _client_exists(client_id: str) -> bool:
    if cb_client_ids is None:
        return False
    return str(client_id) in cb_client_ids


def _get_client_features(client_id: str, category_name: str) -> dict[str, Any] | None:
    """
    Достаёт признаки клиента из cb.csv по client_id + category_name.
    None — клиент не найден, {} — клиент есть но категории нет.
    """
    if cb_data is None or cb_data.empty:
        return None
    try:
        client_id_str = str(client_id)
        if not _client_exists(client_id_str):
            return None
        mask = (cb_data["party_rk"].astype(str) == client_id_str) & (
            cb_data["loyalty_cashback_category_nm"] == category_name
        )
        row = cb_data[mask]
        if row.empty:
            return {}
        return {
            k: (None if pd.isna(v) else v) for k, v in row.iloc[0].to_dict().items()
        }
    except Exception as e:
        log.warning("Ошибка поиска клиента %s: %s", client_id, e)
        return None


def _get_all_client_features(client_id: str) -> dict[str, dict]:
    """
    Достаёт ВСЕ категории клиента за один запрос.
    Возвращает словарь {category_name: features_dict}.
    """
    result = {}
    if cb_data is None or cb_data.empty:
        return result
    try:
        mask = cb_data["party_rk"].astype(str) == str(client_id)
        for _, row in cb_data[mask].iterrows():
            cat = row.get("loyalty_cashback_category_nm", "")
            result[cat] = {
                k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()
            }
    except Exception as e:
        log.warning("Ошибка получения всех категорий клиента %s: %s", client_id, e)
    return result


def _calc_budget_factor(budget: float, cashback_prev_3m: float | None) -> float:
    if cashback_prev_3m is not None and cashback_prev_3m > 0:
        avg_monthly = cashback_prev_3m / 3.0
        if budget >= avg_monthly * 1.2:
            return 1.0
        elif budget >= avg_monthly * 0.8:
            return 0.95
        elif budget >= avg_monthly * 0.5:
            return 0.8
        else:
            return 0.6
    else:
        if budget <= 1000:
            return 0.5
        elif budget <= 3000:
            return 0.7
        elif budget <= 5000:
            return 0.85
        elif budget <= 7000:
            return 0.95
        else:
            return 1.0


def _ensure_ready():
    if predictor is None or not predictor.is_ready:
        raise HTTPException(503, "Модель ещё загружается, подождите")


def _current_month() -> int:
    from datetime import datetime

    return datetime.now().month


# ─────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    if predictor is None:
        raise HTTPException(503, "Сервис инициализируется")
    metrics = predictor.get_metrics()
    return HealthResponse(
        status="ok",
        model_loaded=predictor.is_ready,
        fallback_mode=predictor._fallback_mode,
        version=VERSION,
        uptime_seconds=metrics.get("uptime_seconds", 0.0),
    )


# ─────────────────────────────────────────────
# POST /api/v1/cashback/percent
# ─────────────────────────────────────────────


@app.post(
    "/api/v1/cashback/percent",
    response_model=CashbackPercentResponse,
    tags=["ML"],
    summary="Процент кэшбэка для клиента в категории",
)
async def get_cashback_percent(req: CashbackPercentRequest):
    """
    **Вход:** `client_id`, `category_id`, `budget`

    **Выход:** процент кэшбэка от **1% до 8%**

    - `404` — клиент или категория не найдены
    - `503` — модель загружается
    """
    _ensure_ready()

    category_name = req.category_id

    if category_name not in CATEGORY_MAP:
        raise HTTPException(
            status_code=404,
            detail=f"Категория '{category_name}' не найдена. Доступные: {list(CATEGORY_MAP.keys())}",
        )

    client_features = _get_client_features(req.client_id, category_name)

    if client_features is None:
        raise HTTPException(
            status_code=404,
            detail=f"Клиент '{req.client_id}' не найден",
        )

    try:
        from ml.schemas import AvailableCategory

        cashback_prev_3m = client_features.get("hcash_cashback_prev_3m")
        budget_factor = _calc_budget_factor(req.budget, cashback_prev_3m)

        dummy_cat = AvailableCategory(
            category_id=req.category_id,
            category_name=category_name,
            recommended_rate=CASHBACK_MAX_RATE,
            budget_remaining=req.budget,
        )

        scored = predictor.score_categories(
            client_features=client_features,
            categories=[dummy_cat],
            month=_current_month(),
        )

        if not scored:
            raise ValueError("Модель вернула пустой результат")

        p = scored[0].selection_probability
        raw_rate = CASHBACK_MIN_RATE + (CASHBACK_MAX_RATE - CASHBACK_MIN_RATE) * p
        final_rate = round(
            max(CASHBACK_MIN_RATE, min(CASHBACK_MAX_RATE, raw_rate * budget_factor)), 1
        )

        log.info(
            "client=%s category=%s p=%.3f → %.1f%%",
            req.client_id,
            category_name,
            p,
            final_rate,
        )

        # ── Объяснение расчёта ──
        gmv = client_features.get("gmv_prev_3m")
        num_trnx = client_features.get("num_trnx_prev_3m")
        offer_score = client_features.get("offer_score")
        cb_prev = client_features.get("hcash_cashback_prev_3m")

        formula = (
            f"percent = (1% + 7% × {p:.2f}) × {budget_factor:.2f} = {final_rate}%"
        )

        # Строим читаемое объяснение из реальных данных клиента
        parts = []
        if gmv and float(gmv) > 0:
            parts.append(f"траты {float(gmv):,.0f} руб за 3 мес")
        if num_trnx and float(num_trnx) > 0:
            parts.append(f"{int(float(num_trnx))} транзакций")
        if offer_score and float(offer_score) > 0:
            parts.append(f"скоринг {float(offer_score):.2f}")
        if budget_factor < 1.0:
            parts.append(f"бюджет снижен (×{budget_factor:.2f})")

        summary = (
            (", ".join(parts) + f" → {final_rate}%") if parts
            else f"расчёт по профилю клиента → {final_rate}%"
        )

        explanation = CashbackExplanation(
            gmv_prev_3m=float(gmv) if gmv is not None else None,
            num_trnx_prev_3m=float(num_trnx) if num_trnx is not None else None,
            cashback_prev_3m=float(cb_prev) if cb_prev is not None else None,
            offer_score=float(offer_score) if offer_score is not None else None,
            budget_factor=round(budget_factor, 2),
            model_probability=round(p, 4),
            formula=formula,
            summary=summary,
        )

        return CashbackPercentResponse(
            client_id=req.client_id,
            category_id=req.category_id,
            percent=final_rate,
            fallback=False,
            reason=None,
            explanation=explanation,
        )

    except Exception as e:
        log.warning("Ошибка расчёта для client=%s: %s → fallback 1%%", req.client_id, e)
        return CashbackPercentResponse(
            client_id=req.client_id,
            category_id=req.category_id,
            percent=CASHBACK_MIN_RATE,
            fallback=True,
            reason="Ошибка модели, применён минимальный процент",
        )


# ─────────────────────────────────────────────
# POST /api/v1/recommendations
# ─────────────────────────────────────────────


@app.post(
    "/api/v1/recommendations",
    response_model=RecommendationsResponse,
    tags=["ML"],
    summary="Топ категорий для пользователя",
)
async def get_recommendations(req: RecommendationsRequest):
    """
    **Вход:** `user_id`, `top_n`

    **Выход:** топ-N категорий от лучшей к худшей

    Скор = 50% вероятность трат (ML) + 30% GMV за 3 мес + 20% кол-во транзакций

    **Идемпотентность:** одинаковый запрос всегда даёт одинаковый результат.

    - `404` — пользователь не найден
    """
    _ensure_ready()

    if not _client_exists(req.user_id):
        raise HTTPException(
            status_code=404,
            detail=f"Пользователь '{req.user_id}' не найден",
        )

    try:
        from ml.schemas import AvailableCategory

        # Достаём базовые признаки клиента
        client_features_base = {}
        if cb_data is not None and not cb_data.empty:
            mask = cb_data["party_rk"].astype(str) == str(req.user_id)
            client_rows = cb_data[mask]
            if not client_rows.empty:
                base_row = client_rows.iloc[0]
                client_features_base = {
                    k: (None if pd.isna(v) else v)
                    for k, v in base_row.to_dict().items()
                }

        # Скорим все 21 категорию через модель
        all_categories = [
            AvailableCategory(
                category_id=cat_name,
                category_name=cat_name,
                recommended_rate=5.0,
                budget_remaining=10000,
            )
            for cat_name in CATEGORY_MAP.keys()
        ]

        scored = predictor.score_categories(
            client_features=client_features_base,
            categories=all_categories,
            month=_current_month(),
        )

        # Достаём ВСЕ категории клиента за один запрос (быстро)
        client_all = _get_all_client_features(req.user_id)

        # Считаем комбинированный скор для каждой категории
        category_scores = []
        for s in scored:
            cat_features = client_all.get(s.category_name, {})
            gmv = float(cat_features.get("gmv_prev_3m") or 0)
            trnx = float(cat_features.get("num_trnx_prev_3m") or 0)
            p = s.selection_probability

            # Нормализуем через логарифм чтобы большие значения не доминировали
            gmv_score = math.log1p(gmv) / math.log1p(100_000)
            trnx_score = math.log1p(trnx) / math.log1p(100)

            # 50% модель + 30% gmv + 20% транзакции
            combined = round(0.5 * p + 0.3 * gmv_score + 0.2 * trnx_score, 4)
            category_scores.append((s.category_name, combined))

        category_scores.sort(key=lambda x: x[1], reverse=True)
        top = category_scores[: req.top_n]

        log.info("user=%s top-%d: %s", req.user_id, req.top_n, [x[0] for x in top])

        return RecommendationsResponse(
            user_id=req.user_id,
            categories=[name for name, _ in top],
            scores=[score for _, score in top],
        )

    except HTTPException:
        raise
    except Exception as e:
        log.warning("Ошибка recommendations для user=%s: %s", req.user_id, e)
        raise HTTPException(500, f"Ошибка при подборе категорий: {str(e)}")


# ─────────────────────────────────────────────
# Главная страница
# ─────────────────────────────────────────────


def _swagger_ui():
    openapi_url = "/openapi.yaml" if OPENAPI_YAML_PATH.exists() else app.openapi_url
    if not openapi_url:
        raise HTTPException(500, "OpenAPI не настроен")
    return get_swagger_ui_html(
        openapi_url=openapi_url,
        title="Cashback ML API Docs",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
    )


@app.get("/docs", include_in_schema=False)
async def docs():
    return _swagger_ui()


@app.get("/openapi.yaml", include_in_schema=False)
async def openapi_yaml():
    if OPENAPI_YAML_PATH.exists():
        return FileResponse(OPENAPI_YAML_PATH, media_type="application/yaml")
    raise HTTPException(404, "openapi.yaml не найден")


@app.get("/swagger", include_in_schema=False)
async def swagger_ui():
    return _swagger_ui()


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    return HTMLResponse(f"""
    <html><body style="font-family:sans-serif;padding:2rem">
    <h1>Cashback ML Service v{VERSION}</h1>
    <p><a href="/docs">📖 API Документация (Swagger)</a> · <a href="/swagger">/swagger</a></p>
    <p><a href="/health">💚 Health Check</a></p>
    </body></html>
    """)


if __name__ == "__main__":
    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "8000"))
    reload = os.getenv("APP_RELOAD", "false").lower() == "true"
    uvicorn.run("app.server:app", host=host, port=port, reload=reload, log_level="info")
