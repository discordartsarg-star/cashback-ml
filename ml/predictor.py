"""
CashbackPredictor — движок ML-предсказаний.

При старте загружает обученные модели из ml/artifacts/model.pkl.
Если файл не найден — автоматически включается fallback-режим (эвристики).
Это гарантирует, что сервис ВСЕГДА работает, даже без обученной модели.

v2 изменения:
  - score_categories принимает category_name и передаёт его в build_feature_vector
  - _heuristic обновлён под новые индексы признаков (убраны super_*, добавлен offer_score)
  - _human_label обновлён под новые признаки
  - explain тоже принимает category_name
"""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml.features import build_feature_vector, feature_names, CATEGORY_MAP
from ml.schemas import AvailableCategory

log = logging.getLogger("cashback-ml.predictor")

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    log.info("SHAP не установлен — объяснения будут на основе правил")


# ─────────────────────────────────────────────
# Датаклассы результатов
# ─────────────────────────────────────────────


@dataclass
class ScoredCategory:
    """Результат оценки одной категории."""

    category_id: str
    category_name: str
    selection_probability: float  # P(клиент потратит в этой категории) ∈ [0, 1]
    expected_spend: float  # прогноз трат за месяц (руб)
    expected_cashback: float  # прогноз кэшбэка за месяц (руб)
    recommended_rate: float  # итоговая ставка (%)
    value_score: float  # выгодность для банка = GMV-эффект / стоимость
    shap_values: Optional[list[float]] = field(default=None, repr=False)
    explanation: str = ""


@dataclass
class Explanation:
    """SHAP-объяснение решения модели."""

    selection_probability: float
    top_factors: list[dict]
    human_readable: str


# ─────────────────────────────────────────────
# Главный класс
# ─────────────────────────────────────────────


class CashbackPredictor:
    """
    Скоринг категорий для персонального кэшбэка.

    Две модели:
      • selection_model  → P(клиент потратит в категории)  [классификатор]
      • cost_model       → ожидаемый кэшбэк в рублях       [регрессор]

    Работает с LightGBM и sklearn-моделями одинаково.
    В fallback-режиме использует бизнес-эвристики вместо ML.
    """

    def __init__(self, model_path: Path, meta_path: Path):
        self.is_ready = False
        self._fallback_mode = False
        self._selection_model = None
        self._cost_model = None
        self._feature_names = feature_names()
        self._metrics: dict[str, Any] = {
            "requests_total": 0,
            "fallback_total": 0,
            "model_auc": None,
            "model_type": "none",
            "fallback_mode": False,
            "uptime_start": time.time(),
        }
        self._load(model_path, meta_path)

    # ──────────────────────────────────────────
    # Загрузка модели
    # ──────────────────────────────────────────

    def _load(self, model_path: Path, meta_path: Path) -> None:
        if not model_path.exists():
            log.warning(
                "Файл модели не найден: %s → включён fallback-режим", model_path
            )
            self._activate_fallback()
            return

        try:
            with open(model_path, "rb") as f:
                bundle = pickle.load(f)

            self._selection_model = bundle.get("selection_model")
            self._cost_model = bundle.get("cost_model")

            module = (
                type(self._selection_model).__module__ if self._selection_model else ""
            )
            model_type = "lightgbm" if "lgb" in module else "sklearn"
            self._metrics["model_type"] = model_type

            if meta_path.exists():
                import json

                with open(meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                auc = meta.get("metrics", {}).get("oof_auc")
                self._metrics["model_auc"] = auc

            log.info(
                "Модели загружены (тип: %s, AUC: %s)",
                model_type,
                self._metrics["model_auc"],
            )

        except Exception as e:
            log.warning("Ошибка загрузки модели: %s → fallback-режим", e)
            self._activate_fallback()
            return

        self.is_ready = True

    def _activate_fallback(self) -> None:
        self._fallback_mode = True
        self._metrics["fallback_mode"] = True
        self.is_ready = True
        log.info("Предиктор работает в fallback-режиме (эвристики)")

    # ──────────────────────────────────────────
    # Публичные методы
    # ──────────────────────────────────────────

    def score_categories(
        self,
        client_features: dict[str, Any],
        categories: list[AvailableCategory],
        month: int = 6,
    ) -> list[ScoredCategory]:
        """
        Оценивает каждую категорию для данного клиента.

        Возвращает список, отсортированный по value_score (убывание).
        Никогда не бросает исключений — при ошибке возвращает эвристику.
        """
        self._metrics["requests_total"] += 1
        results = []

        for cat in categories:
            vec = build_feature_vector(
                client_features=client_features,
                category_name=cat.category_name,  # ← передаём имя категории
                category_rate=cat.recommended_rate,
                category_budget_remaining=cat.budget_remaining,
                month=month,
            )

            try:
                if self._fallback_mode or self._selection_model is None:
                    p_select, exp_spend, exp_cb, shap_vals = self._heuristic(vec, cat)
                    self._metrics["fallback_total"] += 1
                else:
                    p_select, exp_spend, exp_cb, shap_vals = self._model_predict(
                        vec, cat
                    )
            except Exception as e:
                log.warning(
                    "Ошибка скоринга категории %s: %s → эвристика", cat.category_id, e
                )
                p_select, exp_spend, exp_cb, shap_vals = self._heuristic(vec, cat)
                self._metrics["fallback_total"] += 1

            value_score = (exp_spend * p_select) / (exp_cb + 1e-6)
            explanation = self._make_explanation(client_features, cat, p_select)

            results.append(
                ScoredCategory(
                    category_id=cat.category_id,
                    category_name=cat.category_name,
                    selection_probability=round(float(p_select), 4),
                    expected_spend=round(float(exp_spend), 2),
                    expected_cashback=round(float(exp_cb), 2),
                    recommended_rate=round(float(cat.recommended_rate), 1),
                    value_score=round(float(value_score), 4),
                    shap_values=shap_vals,
                    explanation=explanation,
                )
            )

        results.sort(key=lambda x: x.value_score, reverse=True)
        return results

    def explain(
        self,
        client_features: dict[str, Any],
        category_name: str,
        category_rate: float = 5.0,
        category_budget: float = 100_000.0,
        month: int = 6,
    ) -> Explanation:
        """
        Генерирует объяснение: почему модель приняла такое решение.
        Использует SHAP-значения если доступны, иначе — правила.
        """
        vec = build_feature_vector(
            client_features=client_features,
            category_name=category_name,
            category_rate=category_rate,
            category_budget_remaining=category_budget,
            month=month,
        )

        dummy_cat = AvailableCategory(
            category_id=category_name,
            category_name=category_name,
            recommended_rate=category_rate,
            budget_remaining=category_budget,
        )

        try:
            if self._fallback_mode or self._selection_model is None:
                p_select, _, _, shap_vals = self._heuristic(vec, dummy_cat)
            else:
                p_select, _, _, shap_vals = self._model_predict(vec, dummy_cat)
        except Exception as e:
            log.warning("Ошибка explain: %s → эвристика", e)
            p_select, _, _, shap_vals = self._heuristic(vec, dummy_cat)

        top_factors = self._build_top_factors(vec, shap_vals)
        human_text = self._build_human_text(p_select, top_factors)

        return Explanation(
            selection_probability=round(float(p_select), 4),
            top_factors=top_factors,
            human_readable=human_text,
        )

    def get_metrics(self) -> dict[str, Any]:
        return {
            **self._metrics,
            "uptime_seconds": round(time.time() - self._metrics["uptime_start"], 1),
        }

    # ──────────────────────────────────────────
    # Предсказание модели
    # ──────────────────────────────────────────

    def _model_predict(
        self, vec: np.ndarray, cat: AvailableCategory
    ) -> tuple[float, float, float, list[float]]:
        x = vec.reshape(1, -1)

        try:
            p_select = float(self._selection_model.predict_proba(x)[0, 1])
        except AttributeError:
            raw = float(self._selection_model.predict(x)[0])
            p_select = max(0.0, min(1.0, raw))

        p_select = max(0.01, min(0.99, p_select))

        # gmv_prev_3m — индекс 0
        exp_spend = float(vec[0]) * p_select

        if self._cost_model is not None:
            try:
                exp_cb = float(self._cost_model.predict(x)[0])
                exp_cb = max(0.0, exp_cb)
            except Exception:
                exp_cb = exp_spend * cat.recommended_rate / 100
        else:
            exp_cb = exp_spend * cat.recommended_rate / 100

        shap_vals: list[float] = []
        if HAS_SHAP and self._selection_model is not None:
            try:
                explainer = shap.TreeExplainer(self._selection_model)
                sv = explainer.shap_values(x)
                if isinstance(sv, list):
                    sv = sv[1]
                shap_vals = sv[0].tolist()
            except Exception:
                shap_vals = [0.0] * len(self._feature_names)
        else:
            shap_vals = [0.0] * len(self._feature_names)

        return p_select, exp_spend, exp_cb, shap_vals

    # ──────────────────────────────────────────
    # Эвристический fallback
    # ──────────────────────────────────────────

    def _heuristic(
        self, vec: np.ndarray, cat: AvailableCategory
    ) -> tuple[float, float, float, list[float]]:
        """
        Правила-эвристики вместо ML-модели.

        Индексы признаков (из FEATURE_NAMES v2):
          0  gmv_prev_3m
          1  num_trnx_prev_3m
          4  has_prev_history
          6  mb_session_cnt_90
          9  is_mobile_active
          12 income_enc
          15 offer_score
        """
        gmv_prev = float(vec[0])  # gmv_prev_3m
        num_trnx = float(vec[1])  # num_trnx_prev_3m
        has_history = float(vec[4])  # has_prev_history
        is_mobile = float(vec[9])  # is_mobile_active
        income_enc = float(vec[12])  # income_enc
        offer_score = float(vec[15])  # offer_score

        p = 0.25
        if has_history > 0:
            p += 0.30
        if num_trnx > 3:
            p += 0.10
        if num_trnx > 10:
            p += 0.05
        if gmv_prev > 10_000:
            p += 0.10
        if gmv_prev > 30_000:
            p += 0.05
        if is_mobile > 0:
            p += 0.05
        if income_enc >= 3:
            p += 0.05
        if offer_score > 0.5:
            p += 0.10  # высокий offer_score — сильный сигнал
        if offer_score > 0.8:
            p += 0.05
        p = min(p, 0.95)

        exp_spend = max(gmv_prev, 500.0) * p
        exp_cb = exp_spend * cat.recommended_rate / 100

        shap_vals = [0.0] * len(self._feature_names)
        shap_vals[4] = has_history * 0.30
        shap_vals[0] = np.log1p(gmv_prev) * 0.01
        shap_vals[1] = num_trnx * 0.005
        shap_vals[9] = is_mobile * 0.05
        shap_vals[12] = max(income_enc, 0) * 0.015
        shap_vals[15] = offer_score * 0.15

        return float(p), float(exp_spend), float(exp_cb), shap_vals

    # ──────────────────────────────────────────
    # Генерация объяснений
    # ──────────────────────────────────────────

    def _make_explanation(
        self,
        client_features: dict[str, Any],
        cat: AvailableCategory,
        p: float,
    ) -> str:
        gmv = float(client_features.get("gmv_prev_3m", 0) or 0)
        has_history = gmv > 0

        if p >= 0.70:
            if has_history:
                return f"Вы часто покупаете в этой категории — предлагаем {cat.recommended_rate:.0f}% кэшбэка"
            return f"Популярная категория для вашего профиля — {cat.recommended_rate:.0f}% кэшбэка"
        elif p >= 0.40:
            return f"Хорошее совпадение с вашими покупками — {cat.recommended_rate:.0f}% кэшбэка"
        else:
            return f"Новая для вас категория — попробуйте и получите {cat.recommended_rate:.0f}% кэшбэка"

    def _build_top_factors(self, vec: np.ndarray, shap_vals: list[float]) -> list[dict]:
        names = self._feature_names

        if shap_vals and any(v != 0.0 for v in shap_vals):
            pairs = sorted(
                zip(names, vec, shap_vals),
                key=lambda x: abs(x[2]),
                reverse=True,
            )[:5]
            return [
                {
                    "feature": name,
                    "value": round(float(val), 2),
                    "contribution": round(float(sv), 4),
                    "human_label": _human_label(name, float(val)),
                }
                for name, val, sv in pairs
            ]

        pairs = sorted(
            [(names[i], float(vec[i])) for i in range(len(names))],
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]
        return [
            {
                "feature": p[0],
                "value": round(p[1], 2),
                "contribution": round(p[1] * 0.001, 4),
                "human_label": _human_label(p[0], p[1]),
            }
            for p in pairs
        ]

    def _build_human_text(self, p: float, factors: list[dict]) -> str:
        pct = int(p * 100)
        lines = [f"Вероятность трат в этой категории — {pct}%."]
        if factors:
            lines.append(f"Ключевой фактор: {factors[0]['human_label']}.")
        if len(factors) > 1:
            lines.append(f"Дополнительно учитывалось: {factors[1]['human_label']}.")
        return " ".join(lines)


# ─────────────────────────────────────────────
# Человекочитаемые метки признаков
# ─────────────────────────────────────────────


def _human_label(feature: str, value: float) -> str:
    labels = {
        "gmv_prev_3m": f"оборот за 3 мес: {value:,.0f} руб",
        "num_trnx_prev_3m": f"транзакций за 3 мес: {int(value)}",
        "has_prev_history": "есть история покупок"
        if value > 0
        else "нет истории покупок",
        "is_mobile_active": "активен в приложении"
        if value > 0
        else "редко пользуется приложением",
        "offer_score": f"скоринг вероятности: {value:.2f}",
        "income_enc": f"уровень дохода: {_income_label(int(value))}",
        "age_enc": f"возрастная группа: {_age_label(int(value))}",
        "mb_session_cnt_90": f"сессий в приложении: {int(value)} за 90 дней",
        "mb_last_session_days": f"дней с последнего входа: {int(value)}",
        "cashback_prev_3m": f"получил кэшбэк: {value:,.0f} руб за 3 мес",
        "avg_trnx_size": f"средний чек: {value:,.0f} руб",
        "gmv_per_month": f"средние траты в месяц: {value:,.0f} руб",
        "category_rate": f"ставка кэшбэка: {value:.1f}%",
        "cashback_rate_eff": f"реальная ставка кэшбэка: {value * 100:.1f}%",
        "category_enc": f"категория #{int(value)}",
        "category_budget_remaining": f"остаток бюджета: {value:,.0f} руб",
    }
    return labels.get(feature, f"{feature}: {value:.2f}")


def _income_label(enc: int) -> str:
    return {
        0: "до 30k",
        1: "30–50k",
        2: "50–100k",
        3: "100–150k",
        4: "150–250k",
        5: "250k+",
    }.get(enc, "неизвестно")


def _age_label(enc: int) -> str:
    return {0: "до 25", 1: "26–35", 2: "36–45", 3: "46–55", 4: "56–65", 5: "65+"}.get(
        enc, "неизвестно"
    )
