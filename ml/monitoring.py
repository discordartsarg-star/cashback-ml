"""
monitoring.py — мониторинг качества ML-сервиса.

Отслеживает:
  - деградацию модели (drift входных данных)
  - реальный take_rate (клиент выбрал vs. не выбрал)
  - использование бюджета
  - fallback_rate (как часто включается запасной режим)

Данные хранятся в памяти (можно заменить на Redis/БД).
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

log = logging.getLogger("cashback-ml.monitoring")

# Сколько последних предсказаний хранить в памяти
WINDOW_SIZE = 1000


@dataclass
class PredictionEvent:
    """Одно предсказание модели (для мониторинга)."""

    timestamp: float
    client_id: str
    category_id: str
    predicted_probability: float
    recommended_rate: float
    expected_cashback: float
    fallback_used: bool
    actual_selected: Optional[bool] = None  # заполняется позже бэкендом


class ModelMonitor:
    """
    Хранит историю предсказаний и считает метрики качества.

    Что отслеживаем:
    1. take_rate — доля реально выбранных категорий vs. предсказанных
    2. cashback_accuracy — насколько точно предсказываем сумму
    3. fallback_rate — как часто включается запасной режим
    4. data_drift — изменились ли входные данные (среднее/дисперсия)
    5. budget_utilization — использование бюджета по категориям
    """

    def __init__(self, window: int = WINDOW_SIZE):
        self._events: deque[PredictionEvent] = deque(maxlen=window)
        self._feature_stats: dict[str, list[float]] = defaultdict(list)
        self._budget_usage: dict[str, float] = defaultdict(float)
        self._start_time = time.time()

    # ──────────────────────────────────────────
    # Запись событий
    # ──────────────────────────────────────────

    def record_prediction(
        self,
        client_id: str,
        category_id: str,
        predicted_probability: float,
        recommended_rate: float,
        expected_cashback: float,
        fallback_used: bool,
    ) -> str:
        """Записывает предсказание. Возвращает event_id для обратной связи."""
        event = PredictionEvent(
            timestamp=time.time(),
            client_id=client_id,
            category_id=category_id,
            predicted_probability=predicted_probability,
            recommended_rate=recommended_rate,
            expected_cashback=expected_cashback,
            fallback_used=fallback_used,
        )
        self._events.append(event)
        return f"{client_id}_{category_id}_{int(event.timestamp)}"

    def record_selection(
        self, client_id: str, category_id: str, selected: bool
    ) -> None:
        """
        Бэкенд сообщает о реальном выборе клиента.
        Используется для расчёта реального take_rate.
        """
        for event in reversed(self._events):
            if event.client_id == client_id and event.category_id == category_id:
                event.actual_selected = selected
                if selected:
                    self._budget_usage[category_id] += event.expected_cashback
                break

    def record_features(self, features: dict[str, Any]) -> None:
        """Записывает числовые признаки для drift-detection."""
        numeric_keys = [
            "gmv_prev_3m",
            "num_trnx_prev_3m",
            "mb_session_cnt_90",
            "super_cnt_365",
        ]
        for k in numeric_keys:
            v = features.get(k)
            if v is not None:
                try:
                    self._feature_stats[k].append(float(v))
                    # Держим только последние 1000
                    if len(self._feature_stats[k]) > WINDOW_SIZE:
                        self._feature_stats[k] = self._feature_stats[k][-WINDOW_SIZE:]
                except (TypeError, ValueError):
                    pass

    # ──────────────────────────────────────────
    # Метрики
    # ──────────────────────────────────────────

    def get_metrics(self) -> dict[str, Any]:
        """Возвращает все текущие метрики для /api/v1/metrics."""
        events = list(self._events)

        return {
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "total_predictions": len(events),
            "take_rate": self._calc_take_rate(events),
            "fallback_rate": self._calc_fallback_rate(events),
            "avg_predicted_probability": self._calc_avg_probability(events),
            "avg_recommended_rate": self._calc_avg_rate(events),
            "data_drift": self._detect_drift(),
            "budget_usage_by_category": dict(self._budget_usage),
            "recent_predictions_1h": self._count_recent(events, 3600),
        }

    def check_health(self) -> dict[str, Any]:
        """Быстрая проверка: нет ли критичных проблем."""
        events = list(self._events)
        issues = []

        fallback_rate = self._calc_fallback_rate(events)
        if fallback_rate and fallback_rate > 0.3:
            issues.append(f"Высокий fallback_rate: {fallback_rate:.1%} (норма < 30%)")

        take_rate = self._calc_take_rate(events)
        if take_rate is not None and take_rate < 0.05:
            issues.append(f"Низкий take_rate: {take_rate:.1%} (норма > 5%)")

        drift = self._detect_drift()
        for feature, info in drift.items():
            if info.get("drift_detected"):
                issues.append(f"Drift в признаке '{feature}': {info['description']}")

        return {
            "healthy": len(issues) == 0,
            "issues": issues,
            "checked_at": time.time(),
        }

    # ──────────────────────────────────────────
    # Вспомогательные вычисления
    # ──────────────────────────────────────────

    def _calc_take_rate(self, events: list[PredictionEvent]) -> Optional[float]:
        """Доля предсказаний, где клиент реально выбрал категорию."""
        labeled = [e for e in events if e.actual_selected is not None]
        if not labeled:
            return None
        return round(sum(1 for e in labeled if e.actual_selected) / len(labeled), 4)

    def _calc_fallback_rate(self, events: list[PredictionEvent]) -> Optional[float]:
        if not events:
            return None
        return round(sum(1 for e in events if e.fallback_used) / len(events), 4)

    def _calc_avg_probability(self, events: list[PredictionEvent]) -> Optional[float]:
        if not events:
            return None
        return round(float(np.mean([e.predicted_probability for e in events])), 4)

    def _calc_avg_rate(self, events: list[PredictionEvent]) -> Optional[float]:
        if not events:
            return None
        return round(float(np.mean([e.recommended_rate for e in events])), 2)

    def _count_recent(self, events: list[PredictionEvent], seconds: int) -> int:
        cutoff = time.time() - seconds
        return sum(1 for e in events if e.timestamp > cutoff)

    def _detect_drift(self) -> dict[str, Any]:
        """
        Простое обнаружение дрейфа данных:
        если среднее за последние 100 запросов отличается от базового
        более чем на 2 стандартных отклонения — это drift.
        """
        result = {}
        for feature, values in self._feature_stats.items():
            if len(values) < 100:
                continue

            all_vals = np.array(values)
            baseline = all_vals[:-100]  # старые данные
            recent = all_vals[-100:]  # последние 100

            if len(baseline) < 50:
                continue

            baseline_mean = float(np.mean(baseline))
            baseline_std = float(np.std(baseline)) + 1e-6
            recent_mean = float(np.mean(recent))

            z_score = abs(recent_mean - baseline_mean) / baseline_std
            drift_detected = z_score > 2.0

            result[feature] = {
                "drift_detected": drift_detected,
                "z_score": round(z_score, 2),
                "baseline_mean": round(baseline_mean, 2),
                "recent_mean": round(recent_mean, 2),
                "description": (
                    f"среднее {baseline_mean:.1f} → {recent_mean:.1f}"
                    f" (z={z_score:.1f}{'⚠' if drift_detected else ''})"
                ),
            }

        return result


# Глобальный экземпляр монитора (синглтон)
monitor = ModelMonitor()
