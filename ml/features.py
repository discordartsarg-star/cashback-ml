"""
Feature Engineering для cashback-ml.

Принимает сырые client_features (dict) + параметры категории
и возвращает numpy-вектор для инференса.

Порядок признаков ЗАФИКСИРОВАН — изменять нельзя без переобучения модели.

v2 изменения:
  - добавлен offer_score (был в train но отсутствовал в инференсе)
  - добавлен category_enc (название категории → числовой код)
  - убраны super_* / fuel_* / air_* / afisha_* (специфичны для Супермаркетов)
  - исправлен баг: category_rate больше не берёт offer_score как fallback
  - CATEGORY_MAP содержит только 21 реальную категорию из cb.csv
    (модель обучена только на них — остальные категории не поддерживаются)
"""

from __future__ import annotations

import numpy as np
from typing import Any

# ─────────────────────────────────────────────────────────
# 21 категория из cb.csv — только на них обучена модель
# Запросы с другими категориями вернут 404
# ─────────────────────────────────────────────────────────
CATEGORY_MAP: dict[str, int] = {
    "Образование": 0,
    "Рестораны": 1,
    "Аптеки": 2,
    "Развлечения": 3,
    "Ж/д билеты": 4,
    "Книги и канцтовары": 5,
    "Ремонт и мебель": 6,
    "Красота": 7,
    "Такси": 8,
    "Одежда и обувь": 9,
    "Цветы": 10,
    "Искусство": 11,
    "Спорттовары": 12,
    "Музыка": 13,
    "Каршеринг": 14,
    "Супермаркеты": 15,
    "Подарки и творчество": 16,
    "Автоуслуги": 17,
    "Животные": 18,
    "Фастфуд": 19,
    "Заправки": 20,
}

FEATURE_NAMES = [
    # 0–5: История трат клиента в данной категории (из cb.csv)
    "gmv_prev_3m",  # оборот за 3 мес (руб)
    "num_trnx_prev_3m",  # кол-во транзакций за 3 мес
    "cashback_prev_3m",  # сумма кэшбэка за 3 мес (руб)
    "gmv_with_cb_prev_3m",  # оборот с кэшбэком за 3 мес (руб)
    "has_prev_history",  # 1 если есть хоть одна транзакция
    "avg_trnx_size",  # средний чек = gmv_prev_3m / num_trnx
    # 6–9: Мобильная активность (из dano.xlsx)
    "mb_session_cnt_90",  # кол-во сессий за 90 дней
    "mb_duration_sec_90",  # суммарное время (сек) за 90 дней
    "mb_last_session_days",  # дней с последней сессии
    "is_mobile_active",  # 1 если mb_last_session_days <= 7
    # 10–14: Демография
    "gender_enc",  # пол: cat_4=0, cat_6=1, -1=неизвестно
    "age_enc",  # возрастная группа (0–5)
    "income_enc",  # уровень дохода (0–5)
    "marital_enc",  # семейное положение (0/1/-1)
    "children_cnt",  # кол-во детей
    # 15–19: Параметры оффера и категории
    "offer_score",  # скоринговый признак вероятности покупки (из cb.csv)
    "category_enc",  # название категории → числовой код (см. CATEGORY_MAP)
    "category_rate",  # ставка кэшбэка (%)
    "category_budget_remaining",  # остаток бюджета (руб)
    "log_budget_remaining",  # log1p(budget_remaining)
    # 20–21: Сезонность
    "month_sin",
    "month_cos",
    # 22–23: Производные
    "gmv_per_month",  # gmv_prev_3m / 3
    "cashback_rate_eff",  # cashback_prev_3m / gmv_prev_3m
]

AGE_BUCKET_MAP = {
    "<=25": 0,
    "26-35": 1,
    "36-45": 2,
    "46-55": 3,
    "56-65": 4,
    "65+": 5,
}
INCOME_BUCKET_MAP = {
    "<=30k": 0,
    "30-50k": 1,
    "50-100k": 2,
    "100-150k": 3,
    "150-250k": 4,
    "250k+": 5,
}
GENDER_MAP = {"cat_4": 0, "cat_6": 1}
MARITAL_MAP = {"cat_2": 0, "cat_7": 1}


def build_feature_vector(
    client_features: dict[str, Any],
    category_name: str,
    category_rate: float,
    category_budget_remaining: float,
    month: int = 6,
) -> np.ndarray:
    """
    Собирает вектор признаков из client_features + параметров категории.

    Аргументы:
        client_features: словарь с признаками клиента
        category_name: название категории (только из CATEGORY_MAP — 21 штука)
        category_rate: ставка кэшбэка (%)
        category_budget_remaining: остаток бюджета (руб)
        month: текущий месяц (1–12)
    """
    cf = client_features

    # --- История трат ---
    gmv_prev = _float(cf, "gmv_prev_3m", 0)
    num_trnx = _float(cf, "num_trnx_prev_3m", 0)
    cashback_prev = _float(cf, ["cashback_prev_3m", "hcash_cashback_prev_3m"], 0)
    gmv_with_cb = _float(cf, "gmv_with_cb_prev_3m", 0)
    has_history = 1.0 if gmv_prev > 0 else 0.0
    avg_trnx = gmv_prev / num_trnx if num_trnx > 0 else 0.0

    # --- Мобильная активность ---
    mb_cnt = _float(cf, ["mb_session_cnt_90", "mb_session___cnt_90"], 0)
    mb_dur = _float(cf, ["mb_duration_sec_90", "mb_session___duration_sec_sum_90"], 0)
    mb_last = _float(cf, ["mb_last_session_days", "mb_session___min_days_ago"], 999)
    is_mobile_active = 1.0 if mb_last <= 7 else 0.0

    # --- Демография ---
    gender_enc = float(GENDER_MAP.get(str(cf.get("soc_dem___gender_cd", "")), -1))
    age_enc = float(AGE_BUCKET_MAP.get(str(cf.get("soc_dem___age_bucket", "")), -1))
    income_enc = float(
        INCOME_BUCKET_MAP.get(str(cf.get("soc_dem___income_bucket", "")), -1)
    )
    marital_enc = float(
        MARITAL_MAP.get(str(cf.get("soc_dem___marital_status_cd", "")), -1)
    )
    children = _float(cf, "soc_dem___children_cnt", 0)

    # --- Оффер и категория ---
    offer_score = _float(cf, "offer_score", 0.0)
    category_enc = float(CATEGORY_MAP.get(category_name, -1))
    log_budget = float(np.log1p(max(category_budget_remaining, 0)))

    # --- Сезонность ---
    month_clamped = max(1, min(12, int(month)))
    angle = 2 * np.pi * month_clamped / 12
    month_sin = float(np.sin(angle))
    month_cos = float(np.cos(angle))

    # --- Производные ---
    gmv_per_month = gmv_prev / 3.0
    cb_rate_eff = cashback_prev / gmv_prev if gmv_prev > 0 else 0.0

    vec = np.array(
        [
            gmv_prev,
            num_trnx,
            cashback_prev,
            gmv_with_cb,
            has_history,
            avg_trnx,
            mb_cnt,
            mb_dur,
            mb_last,
            is_mobile_active,
            gender_enc,
            age_enc,
            income_enc,
            marital_enc,
            children,
            offer_score,
            category_enc,
            float(category_rate),
            float(category_budget_remaining),
            log_budget,
            month_sin,
            month_cos,
            gmv_per_month,
            cb_rate_eff,
        ],
        dtype=np.float32,
    )

    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    assert len(vec) == len(FEATURE_NAMES), (
        f"Несоответствие признаков: {len(vec)} vs {len(FEATURE_NAMES)}"
    )
    return vec


def feature_names() -> list[str]:
    return list(FEATURE_NAMES)


def _float(d: dict, keys: str | list[str], default: float) -> float:
    if isinstance(keys, str):
        keys = [keys]
    for k in keys:
        v = d.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return float(default)
