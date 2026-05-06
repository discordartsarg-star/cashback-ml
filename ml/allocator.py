"""
BudgetAllocator — бюджетный аллокатор.

Принимает отскоренные категории и собирает итоговый оффер,
строго соблюдая все бюджетные ограничения.

Алгоритм: жадный отбор по value_score с двойной проверкой бюджетов.
При исчерпании бюджета — явный fallback-сценарий (не 500-я ошибка!).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from ml.predictor import ScoredCategory
from ml.schemas import CategoryScore

log = logging.getLogger("cashback-ml.allocator")

# Насколько снижаем ставку в fallback-режиме
FALLBACK_RATE_MULTIPLIER = 0.5  # 50% от рекомендуемой ставки

# Пороги оценки риска
RISK_MEDIUM = 0.50  # utilization > 50% → medium risk
RISK_HIGH = 0.85  # utilization > 85% → high risk


@dataclass
class AllocationResult:
    """Результат аллокации — готовый оффер для клиента."""

    categories: list[CategoryScore]
    fallback_applied: bool
    fallback_reason: Optional[str]
    total_expected_cashback: float


@dataclass
class BudgetCheckResult:
    """Результат проверки бюджета перед подтверждением выбора."""

    allowed: bool
    expected_cashback: float
    expected_spend: float
    budget_risk: str  # "low" / "medium" / "high"
    reason: Optional[str]


class BudgetAllocator:
    """
    Формирует итоговый оффер из списка отскоренных категорий.

    Главные инварианты (проверяются на сервере, не только в UI!):
      1. Суммарный кэшбэк ≤ budget_per_client (персональный лимит)
      2. Суммарный кэшбэк ≤ global_budget_remaining (общий бюджет)
      3. Кэшбэк по каждой категории ≤ budget_remaining этой категории

    Если категория не проходит проверку — пробуем снизить ставку (fallback).
    Если и это не помогает — пропускаем категорию, берём следующую.
    Если вообще ничего нет — возвращаем безопасный минимум (1% для лучшей).
    """

    def allocate(
        self,
        scored_categories: list[ScoredCategory],
        budget_per_client: float,
        global_budget_remaining: Optional[float],
        top_k: int = 3,
    ) -> AllocationResult:
        """
        Жадный отбор категорий с соблюдением бюджетных ограничений.

        Аргументы:
            scored_categories: категории, отсортированные по value_score desc
            budget_per_client: максимальный кэшбэк на клиента за месяц (руб)
            global_budget_remaining: общий остаток бюджета (None = без ограничений)
            top_k: сколько категорий вернуть
        """
        if not scored_categories:
            return AllocationResult(
                categories=[],
                fallback_applied=False,
                fallback_reason=None,
                total_expected_cashback=0.0,
            )

        selected: list[CategoryScore] = []
        accumulated_cashback = 0.0
        fallback_applied = False
        fallback_reason: Optional[str] = None

        for cat in scored_categories:
            if len(selected) >= top_k:
                break

            projected_cb = cat.expected_cashback
            projected_rate = cat.recommended_rate

            # ── Проверка 1: персональный лимит клиента ──
            remaining_personal = budget_per_client - accumulated_cashback
            if projected_cb > remaining_personal:
                # Пробуем снизить ставку
                fallback_rate = cat.recommended_rate * FALLBACK_RATE_MULTIPLIER
                fallback_cb = cat.expected_spend * fallback_rate / 100

                if fallback_cb <= remaining_personal and fallback_cb > 0:
                    projected_cb = fallback_cb
                    projected_rate = fallback_rate
                    fallback_applied = True
                    fallback_reason = (
                        f"Ставка снижена {cat.recommended_rate:.1f}%→{fallback_rate:.1f}% "
                        f"(персональный лимит {budget_per_client:.0f}₽)"
                    )
                    log.info(
                        "Fallback ставка для %s: %.1f%%", cat.category_id, fallback_rate
                    )
                else:
                    log.debug("Категория %s пропущена (лимит клиента)", cat.category_id)
                    continue

            # ── Проверка 2: глобальный бюджет ──
            if global_budget_remaining is not None:
                remaining_global = global_budget_remaining - accumulated_cashback
                if projected_cb > remaining_global:
                    if not fallback_applied:
                        fallback_applied = True
                        fallback_reason = "Категория недоступна: исчерпан общий бюджет"
                    log.debug(
                        "Категория %s пропущена (глобальный бюджет)", cat.category_id
                    )
                    continue

            # ── Проверка 3: бюджет конкретной категории ──
            if projected_cb > cat.budget_remaining:
                # Снижаем ставку чтобы вписаться в бюджет категории
                max_cb_by_cat = cat.budget_remaining
                if cat.expected_spend > 0:
                    adjusted_rate = (max_cb_by_cat / cat.expected_spend) * 100
                    if adjusted_rate >= 0.5:  # минимальная осмысленная ставка
                        projected_cb = max_cb_by_cat
                        projected_rate = adjusted_rate
                        fallback_applied = True
                        fallback_reason = (
                            f"Ставка скорректирована до {adjusted_rate:.1f}% "
                            f"(бюджет категории: {cat.budget_remaining:.0f}₽)"
                        )
                    else:
                        log.debug(
                            "Категория %s пропущена (исчерпан бюджет категории)",
                            cat.category_id,
                        )
                        continue

            accumulated_cashback += projected_cb

            selected.append(
                CategoryScore(
                    category_id=cat.category_id,
                    category_name=cat.category_name,
                    selection_probability=cat.selection_probability,
                    expected_spend=cat.expected_spend,
                    expected_cashback=round(projected_cb, 2),
                    recommended_rate=round(projected_rate, 1),
                    value_score=cat.value_score,
                    explanation=cat.explanation,
                )
            )

        # ── Fallback последнего шанса: хоть что-то предложить ──
        if not selected and scored_categories:
            first = scored_categories[0]
            safe_rate = 1.0  # 1% — всегда безопасно
            safe_cb = min(
                first.expected_spend * safe_rate / 100,
                budget_per_client,
                first.budget_remaining,
            )
            fallback_applied = True
            fallback_reason = (
                f"Все категории превысили бюджет {budget_per_client:.0f}₽. "
                f"Предложена базовая ставка 1%."
            )
            selected.append(
                CategoryScore(
                    category_id=first.category_id,
                    category_name=first.category_name,
                    selection_probability=first.selection_probability,
                    expected_spend=first.expected_spend,
                    expected_cashback=round(safe_cb, 2),
                    recommended_rate=safe_rate,
                    value_score=first.value_score,
                    explanation=f"Базовый кэшбэк 1% — в рамках доступного бюджета",
                )
            )
            accumulated_cashback = safe_cb

        return AllocationResult(
            categories=selected,
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
            total_expected_cashback=round(accumulated_cashback, 2),
        )

    def check_budget(
        self,
        category_id: str,
        client_features: dict,
        rate: float,
        category_budget_remaining: float,
    ) -> BudgetCheckResult:
        """
        Серверная проверка: можно ли подтвердить выбор клиента.
        Вызывается бэкендом ПЕРЕД фиксацией выбора (идемпотентно).

        Прогноз трат = gmv_prev_3m (клиент потратит примерно столько же).
        """
        gmv_prev = float(client_features.get("gmv_prev_3m", 0) or 0)
        exp_spend = max(gmv_prev, 200.0)  # минимум 200 руб для расчёта
        exp_cb = exp_spend * (rate / 100)

        allowed = exp_cb <= category_budget_remaining

        # Оценка риска: какой процент бюджета категории потребляется
        utilization = exp_cb / (category_budget_remaining + 1e-6)
        if utilization > RISK_HIGH:
            risk = "high"
        elif utilization > RISK_MEDIUM:
            risk = "medium"
        else:
            risk = "low"

        reason: Optional[str] = None
        if not allowed:
            reason = (
                f"Прогнозируемый кэшбэк {exp_cb:.0f}₽ "
                f"превышает остаток бюджета категории {category_budget_remaining:.0f}₽"
            )

        return BudgetCheckResult(
            allowed=allowed,
            expected_cashback=round(exp_cb, 2),
            expected_spend=round(exp_spend, 2),
            budget_risk=risk,
            reason=reason,
        )
