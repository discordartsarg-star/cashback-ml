"""
Схемы данных для cashback-ml.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Вспомогательные (используются внутри predictor)
# ─────────────────────────────────────────────


class AvailableCategory(BaseModel):
    category_id: str
    category_name: str
    recommended_rate: float = Field(..., ge=0.1, le=50.0)
    budget_remaining: float = Field(..., ge=0.0)


class CategoryScore(BaseModel):
    category_id: str
    category_name: str
    selection_probability: float = Field(..., ge=0.0, le=1.0)
    expected_spend: float = Field(..., ge=0.0)
    expected_cashback: float = Field(..., ge=0.0)
    recommended_rate: float
    value_score: float
    explanation: str = ""


# ─────────────────────────────────────────────
# GET /health
# ─────────────────────────────────────────────


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    fallback_mode: bool
    version: str
    uptime_seconds: float


# ─────────────────────────────────────────────
# POST /api/v1/cashback/percent
# ─────────────────────────────────────────────


class CashbackPercentRequest(BaseModel):
    client_id: str = Field(..., description="ID клиента")
    category_id: str = Field(
        ..., description="Название категории (например 'Супермаркеты')"
    )
    budget: float = Field(..., gt=0, description="Бюджет на клиента на месяц (руб)")

    model_config = {
    "json_schema_extra": {
        "example": {
            "client_id": "6",
            "category_id": "Аптеки",
            "percent": 4.9,
            "fallback": False,
            "reason": None,
            "explanation": {
                "gmv_prev_3m": 3320.1,
                "num_trnx_prev_3m": 4.0,
                "cashback_prev_3m": 164.0,
                "offer_score": 5.0,
                "budget_factor": 1.0,
                "model_probability": 0.5599,
                "formula": "percent = (MIN% + (MAX% - MIN%) × P_model) × budget_factor  →  (1% + 7% × [0.56]) × 1.00 = 4.9%",
                "summary": "траты 3,320 руб за 3 мес, 4 транзакций, скоринг 5.00 → 4.9%",
            },
        }
    }
}


class CashbackExplanation(BaseModel):
    """Объяснение почему выдан именно такой процент кэшбэка."""

    gmv_prev_3m: Optional[float] = Field(None, description="Траты за 3 месяца (руб)")
    num_trnx_prev_3m: Optional[float] = Field(None, description="Транзакций за 3 месяца")
    cashback_prev_3m: Optional[float] = Field(None, description="Кэшбэк за 3 месяца (руб)")
    offer_score: Optional[float] = Field(None, description="Скоринговый балл клиента (0–1)")
    budget_factor: Optional[float] = Field(
        None, description="Коэффициент бюджета (0.5–1.0)"
    )
    model_probability: Optional[float] = Field(
        None, description="Вероятность трат по модели (0–1)"
    )
    formula: str = Field(
        "",
        description="Формула расчёта процента",
    )
    summary: str = Field("", description="Итоговое объяснение в одну строку")


class CashbackPercentResponse(BaseModel):
    client_id: str
    category_id: str
    percent: float = Field(..., ge=1.0, le=8.0, description="Процент кэшбэка (1–8%)")
    fallback: bool = Field(False, description="True если применился резервный режим")
    reason: Optional[str] = None
    explanation: Optional[CashbackExplanation] = Field(
        None, description="Объяснение расчёта кэшбэка"
    )

    model_config = {
    "json_schema_extra": {
        "example": {
            "client_id": "6",
            "category_id": "Аптеки",
            "percent": 4.9,
            "fallback": False,
            "reason": None,
            "explanation": {
                "gmv_prev_3m": 3320.1,
                "num_trnx_prev_3m": 4.0,
                "cashback_prev_3m": 164.0,
                "offer_score": 5.0,
                "budget_factor": 1.0,
                "model_probability": 0.5599,
                "formula": "percent = (MIN% + (MAX% - MIN%) × P_model) × budget_factor  →  (1% + 7% × [0.56]) × 1.00 = 4.9%",
                "summary": "траты 3,320 руб за 3 мес, 4 транзакций, скоринг 5.00 → 4.9%",
            },
        }
    }
}


# ─────────────────────────────────────────────
# POST /api/v1/recommendations
# ─────────────────────────────────────────────


class RecommendationsRequest(BaseModel):
    user_id: str = Field(..., description="ID пользователя")
    top_n: int = Field(3, ge=1, le=21, description="Сколько категорий вернуть (1–21)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "92174",
                "top_n": 3,
            }
        }
    }


class RecommendationsResponse(BaseModel):
    user_id: str
    categories: list[str] = Field(..., description="Топ категорий от лучшей к худшей")
    scores: list[float] = Field(..., description="Скор каждой категории (0–1)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": "92174",
                "categories": ["Супермаркеты", "Аптеки", "Такси"],
                "scores": [0.82, 0.71, 0.65],
            }
        }
    }