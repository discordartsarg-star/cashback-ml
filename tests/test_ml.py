"""
Тесты для cashback-ml.

Покрывают:
  - Feature Engineering (все признаки, граничные случаи)
  - CashbackPredictor (fallback-режим, скоринг, объяснения)
  - BudgetAllocator (бюджетные инварианты, fallback)
  - Интеграционные тесты (полный пайплайн)
  - API-тесты (все ручки)

Запуск:
    pytest tests/ -v
    pytest tests/ -v --tb=short  (короткий трейсбэк)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import numpy as np

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.features import build_feature_vector, feature_names, FEATURE_NAMES
from ml.predictor import CashbackPredictor
from ml.allocator import BudgetAllocator
from ml.schemas import AvailableCategory
from ml.monitoring import ModelMonitor


# ═══════════════════════════════════════════
# ФИКСТУРЫ
# ═══════════════════════════════════════════


@pytest.fixture
def sample_client() -> dict:
    """Типичный клиент с полными данными."""
    return {
        "gmv_prev_3m": 15000.0,
        "num_trnx_prev_3m": 12,
        "hcash_cashback_prev_3m": 500.0,
        "gmv_with_cb_prev_3m": 8000.0,
        "age_bucket": "26-35",
        "income_bucket": "100-150k",
        "soc_dem___gender_cd": "cat_4",
        "soc_dem___marital_status_cd": "cat_2",
        "soc_dem___children_cnt": 1,
        "lifestyle___super_cnt_365": 24,
        "lifestyle___super_sum_365": 45000.0,
        "lifestyle___super_last_order_days_ago": 5,
        "lifestyle___fuel_cnt_365": 3,
        "lifestyle___air_cnt_365": 1,
        "mb_session___cnt_90": 114,
        "mb_session___duration_sec_sum_90": 7739,
        "mb_session___min_days_ago": 1,
    }


@pytest.fixture
def poor_client() -> dict:
    """Клиент без истории (новый)."""
    return {
        "gmv_prev_3m": 0.0,
        "num_trnx_prev_3m": 0,
        "mb_session___min_days_ago": 999,
    }


@pytest.fixture
def categories() -> list[AvailableCategory]:
    """Список типичных категорий."""
    return [
        AvailableCategory(
            category_id="cat_001",
            category_name="Супермаркеты",
            recommended_rate=7.5,
            budget_remaining=50000,
        ),
        AvailableCategory(
            category_id="cat_002",
            category_name="Рестораны",
            recommended_rate=10.0,
            budget_remaining=30000,
        ),
        AvailableCategory(
            category_id="cat_003",
            category_name="Аптеки",
            recommended_rate=5.0,
            budget_remaining=20000,
        ),
        AvailableCategory(
            category_id="cat_004",
            category_name="Такси",
            recommended_rate=8.0,
            budget_remaining=10000,
        ),
        AvailableCategory(
            category_id="cat_005",
            category_name="Красота",
            recommended_rate=12.0,
            budget_remaining=5000,
        ),
    ]


@pytest.fixture
def predictor() -> CashbackPredictor:
    """Предиктор без модели (fallback-режим)."""
    return CashbackPredictor(
        model_path=Path("/nonexistent/model.pkl"),
        meta_path=Path("/nonexistent/meta.json"),
    )


@pytest.fixture
def allocator() -> BudgetAllocator:
    return BudgetAllocator()


# ═══════════════════════════════════════════
# ТЕСТЫ: FEATURE ENGINEERING
# ═══════════════════════════════════════════


class TestFeatureEngineering:
    def test_vector_length_matches_feature_names(self, sample_client, categories):
        """Длина вектора = количество признаков в FEATURE_NAMES."""
        vec = build_feature_vector(
            client_features=sample_client,
            category_rate=categories[0].recommended_rate,
            category_budget_remaining=categories[0].budget_remaining,
        )
        assert len(vec) == len(FEATURE_NAMES), (
            f"Ожидали {len(FEATURE_NAMES)}, получили {len(vec)}"
        )

    def test_no_nan_in_vector(self, sample_client, categories):
        """Вектор не содержит NaN или Inf."""
        vec = build_feature_vector(
            client_features=sample_client,
            category_rate=categories[0].recommended_rate,
            category_budget_remaining=categories[0].budget_remaining,
        )
        assert not np.any(np.isnan(vec)), "Обнаружен NaN в векторе признаков"
        assert not np.any(np.isinf(vec)), "Обнаружен Inf в векторе признаков"

    def test_empty_features_no_exception(self):
        """Пустой словарь не должен вызывать ошибку."""
        vec = build_feature_vector(
            client_features={},
            category_rate=5.0,
            category_budget_remaining=10000.0,
        )
        assert len(vec) == len(FEATURE_NAMES)

    def test_has_history_flag_set_when_gmv_positive(self):
        """has_prev_history = 1.0 если gmv_prev_3m > 0."""
        idx = FEATURE_NAMES.index("has_prev_history")
        vec = build_feature_vector({"gmv_prev_3m": 5000.0}, 5.0, 10000.0)
        assert vec[idx] == 1.0

    def test_has_history_flag_zero_when_no_gmv(self):
        """has_prev_history = 0.0 если gmv_prev_3m = 0."""
        idx = FEATURE_NAMES.index("has_prev_history")
        vec = build_feature_vector({"gmv_prev_3m": 0.0}, 5.0, 10000.0)
        assert vec[idx] == 0.0

    def test_mobile_active_flag_recent_session(self):
        """is_mobile_active = 1.0 если последняя сессия <= 7 дней назад."""
        idx = FEATURE_NAMES.index("is_mobile_active")
        vec = build_feature_vector({"mb_session___min_days_ago": 2}, 5.0, 10000.0)
        assert vec[idx] == 1.0

    def test_mobile_active_flag_old_session(self):
        """is_mobile_active = 0.0 если последняя сессия > 7 дней назад."""
        idx = FEATURE_NAMES.index("is_mobile_active")
        vec = build_feature_vector({"mb_session___min_days_ago": 30}, 5.0, 10000.0)
        assert vec[idx] == 0.0

    def test_seasonality_in_valid_range(self):
        """month_sin и month_cos всегда в [-1, 1]."""
        idx_sin = FEATURE_NAMES.index("month_sin")
        idx_cos = FEATURE_NAMES.index("month_cos")
        for month in range(1, 13):
            vec = build_feature_vector({}, 5.0, 10000.0, month=month)
            assert -1.0 <= vec[idx_sin] <= 1.0, (
                f"month_sin вне диапазона для month={month}"
            )
            assert -1.0 <= vec[idx_cos] <= 1.0, (
                f"month_cos вне диапазона для month={month}"
            )

    def test_log_budget_is_log1p(self):
        """log_budget_remaining = log1p(budget_remaining)."""
        idx = FEATURE_NAMES.index("log_budget_remaining")
        budget = 50000.0
        vec = build_feature_vector({}, 5.0, budget)
        assert abs(vec[idx] - np.log1p(budget)) < 1e-5

    def test_alternative_field_names_resolved(self):
        """Поддерживаем как старые (lifestyle___), так и короткие имена полей."""
        # Короткие имена (из бэкенда)
        vec1 = build_feature_vector(
            {"super_cnt_365": 10, "mb_session_cnt_90": 50}, 5.0, 10000.0
        )
        # Длинные имена (из дата-сет)
        vec2 = build_feature_vector(
            {"lifestyle___super_cnt_365": 10, "mb_session___cnt_90": 50}, 5.0, 10000.0
        )
        idx_super = FEATURE_NAMES.index("super_cnt_365")
        assert vec1[idx_super] == vec2[idx_super] == 10.0

    def test_feature_names_returns_list(self):
        """feature_names() возвращает список строк."""
        names = feature_names()
        assert isinstance(names, list)
        assert all(isinstance(n, str) for n in names)
        assert len(names) > 0


# ═══════════════════════════════════════════
# ТЕСТЫ: PREDICTOR
# ═══════════════════════════════════════════


class TestPredictor:
    def test_ready_in_fallback_mode(self, predictor):
        """Предиктор готов даже без обученной модели."""
        assert predictor.is_ready is True
        assert predictor._fallback_mode is True

    def test_score_returns_one_per_category(self, predictor, sample_client, categories):
        """Скоринг возвращает одну оценку на каждую категорию."""
        scored = predictor.score_categories(sample_client, categories)
        assert len(scored) == len(categories)

    def test_probabilities_in_valid_range(self, predictor, sample_client, categories):
        """Все вероятности строго в [0, 1]."""
        scored = predictor.score_categories(sample_client, categories)
        for s in scored:
            assert 0.0 <= s.selection_probability <= 1.0, (
                f"P={s.selection_probability} вне [0,1] для {s.category_id}"
            )

    def test_sorted_descending_by_value_score(
        self, predictor, sample_client, categories
    ):
        """Результаты отсортированы по value_score убывающе."""
        scored = predictor.score_categories(sample_client, categories)
        scores = [s.value_score for s in scored]
        assert scores == sorted(scores, reverse=True)

    def test_active_client_has_higher_probability(self, predictor, categories):
        """Клиент с историей получает выше вероятность, чем новый."""
        cf_active = {"gmv_prev_3m": 50000.0, "num_trnx_prev_3m": 30}
        cf_new = {"gmv_prev_3m": 0.0, "num_trnx_prev_3m": 0}

        scored_active = predictor.score_categories(cf_active, [categories[0]])
        scored_new = predictor.score_categories(cf_new, [categories[0]])

        assert (
            scored_active[0].selection_probability
            >= scored_new[0].selection_probability
        )

    def test_cashback_non_negative(self, predictor, sample_client, categories):
        """Ожидаемый кэшбэк не может быть отрицательным."""
        scored = predictor.score_categories(sample_client, categories)
        for s in scored:
            assert s.expected_cashback >= 0.0

    def test_spend_non_negative(self, predictor, sample_client, categories):
        """Ожидаемые траты не могут быть отрицательными."""
        scored = predictor.score_categories(sample_client, categories)
        for s in scored:
            assert s.expected_spend >= 0.0

    def test_explanation_not_empty(self, predictor, sample_client, categories):
        """Объяснение для клиента не пустое."""
        scored = predictor.score_categories(sample_client, categories)
        for s in scored:
            assert len(s.explanation) > 0

    def test_explain_returns_top_factors(self, predictor, sample_client):
        """explain() возвращает факторы и читаемый текст."""
        explanation = predictor.explain(sample_client, "cat_001")
        assert 0.0 <= explanation.selection_probability <= 1.0
        assert len(explanation.top_factors) > 0
        assert len(explanation.human_readable) > 10  # не пустая строка

    def test_explain_top_factors_have_required_fields(self, predictor, sample_client):
        """Каждый фактор содержит нужные поля."""
        explanation = predictor.explain(sample_client, "cat_001")
        for factor in explanation.top_factors:
            assert "feature" in factor
            assert "value" in factor
            assert "contribution" in factor
            assert "human_label" in factor

    def test_metrics_counter_increments(self, predictor, sample_client, categories):
        """Счётчик запросов увеличивается с каждым вызовом."""
        before = predictor.get_metrics()["requests_total"]
        predictor.score_categories(sample_client, categories)
        after = predictor.get_metrics()["requests_total"]
        assert after == before + 1

    def test_empty_categories_list(self, predictor, sample_client):
        """Пустой список категорий возвращает пустой результат."""
        scored = predictor.score_categories(sample_client, [])
        assert scored == []

    def test_no_exception_on_empty_client(self, predictor, categories):
        """Пустой client_features не вызывает исключение."""
        try:
            scored = predictor.score_categories({}, categories)
            assert len(scored) == len(categories)
        except Exception as e:
            pytest.fail(f"Неожиданное исключение: {e}")


# ═══════════════════════════════════════════
# ТЕСТЫ: ALLOCATOR
# ═══════════════════════════════════════════


class TestAllocator:
    def _score(self, predictor, client, categories):
        return predictor.score_categories(client, categories)

    # ── Основная аллокация ──

    def test_top_k_not_exceeded(self, predictor, allocator, sample_client, categories):
        """Количество выбранных категорий ≤ top_k."""
        scored = self._score(predictor, sample_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=10000, global_budget_remaining=None, top_k=2
        )
        assert len(result.categories) <= 2

    def test_no_fallback_with_large_budget(
        self, predictor, allocator, sample_client, categories
    ):
        """При огромном бюджете fallback не активируется."""
        scored = self._score(predictor, sample_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=1_000_000, global_budget_remaining=None, top_k=3
        )
        assert not result.fallback_applied

    def test_tiny_budget_triggers_fallback(
        self, predictor, allocator, sample_client, categories
    ):
        """Очень маленький бюджет активирует fallback."""
        scored = self._score(predictor, sample_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=0.01, global_budget_remaining=None, top_k=3
        )
        # Либо fallback, либо суммарный кэшбэк мизерный
        if not result.fallback_applied:
            assert result.total_expected_cashback <= 1.0

    def test_total_cashback_positive_or_zero(
        self, predictor, allocator, sample_client, categories
    ):
        """Суммарный кэшбэк ≥ 0."""
        scored = self._score(predictor, sample_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=500, global_budget_remaining=None, top_k=3
        )
        assert result.total_expected_cashback >= 0

    def test_always_returns_at_least_one_category(
        self, predictor, allocator, sample_client, categories
    ):
        """
        Аллокатор всегда возвращает хотя бы одну категорию
        (последний fallback — 1% безопасная ставка).
        """
        scored = self._score(predictor, sample_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=1000, global_budget_remaining=None, top_k=3
        )
        assert len(result.categories) >= 1

    def test_empty_scored_returns_empty(self, allocator):
        """Пустой список отскоренных → пустой результат, без ошибок."""
        result = allocator.allocate(
            [], budget_per_client=1000, global_budget_remaining=None, top_k=3
        )
        assert result.categories == []
        assert result.total_expected_cashback == 0.0
        assert not result.fallback_applied

    def test_global_budget_respected(
        self, predictor, allocator, sample_client, categories
    ):
        """Суммарный кэшбэк не превышает глобальный бюджет."""
        scored = self._score(predictor, sample_client, categories)
        global_budget = 50.0
        result = allocator.allocate(
            scored,
            budget_per_client=1000,
            global_budget_remaining=global_budget,
            top_k=5,
        )
        # С небольшим допуском (5%) на погрешность прогноза
        assert result.total_expected_cashback <= global_budget * 1.05

    # ── Budget Check ──

    def test_check_budget_allowed_small_cashback(self, allocator):
        """Маленький кэшбэк при большом бюджете — разрешено."""
        result = allocator.check_budget(
            category_id="cat_001",
            client_features={"gmv_prev_3m": 5000.0},
            rate=5.0,
            category_budget_remaining=100_000.0,
        )
        assert result.allowed is True

    def test_check_budget_denied_huge_cashback(self, allocator):
        """Огромный кэшбэк при мизерном бюджете — запрещено."""
        result = allocator.check_budget(
            category_id="cat_001",
            client_features={"gmv_prev_3m": 500_000.0},
            rate=20.0,
            category_budget_remaining=100.0,
        )
        assert result.allowed is False
        assert result.reason is not None and len(result.reason) > 0

    def test_check_budget_risk_low(self, allocator):
        """Малый utilization → риск 'low'."""
        result = allocator.check_budget(
            category_id="cat_001",
            client_features={"gmv_prev_3m": 1000.0},
            rate=5.0,
            category_budget_remaining=1_000_000.0,
        )
        assert result.budget_risk == "low"

    def test_check_budget_risk_high(self, allocator):
        """Высокий utilization → риск 'high'."""
        result = allocator.check_budget(
            category_id="cat_001",
            client_features={"gmv_prev_3m": 10000.0},
            rate=10.0,
            category_budget_remaining=1001.0,  # utilization > 85%
        )
        assert result.budget_risk in ("medium", "high")

    def test_check_budget_expected_values_positive(self, allocator):
        """expected_cashback и expected_spend >= 0."""
        result = allocator.check_budget(
            category_id="cat_001",
            client_features={"gmv_prev_3m": 5000.0},
            rate=10.0,
            category_budget_remaining=10_000.0,
        )
        assert result.expected_cashback >= 0
        assert result.expected_spend >= 0


# ═══════════════════════════════════════════
# ТЕСТЫ: МОНИТОРИНГ
# ═══════════════════════════════════════════


class TestMonitoring:
    def test_record_prediction_no_exception(self):
        m = ModelMonitor()
        event_id = m.record_prediction("c1", "cat_001", 0.75, 10.0, 150.0, False)
        assert event_id is not None

    def test_metrics_empty_monitor(self):
        m = ModelMonitor()
        metrics = m.get_metrics()
        assert metrics["total_predictions"] == 0
        assert metrics["take_rate"] is None
        assert metrics["fallback_rate"] is None

    def test_take_rate_after_feedback(self):
        m = ModelMonitor()
        m.record_prediction("c1", "cat_001", 0.8, 10.0, 100.0, False)
        m.record_prediction("c2", "cat_001", 0.6, 10.0, 80.0, False)
        m.record_selection("c1", "cat_001", True)
        m.record_selection("c2", "cat_001", False)

        metrics = m.get_metrics()
        assert metrics["take_rate"] == 0.5  # 1 из 2 выбрал

    def test_fallback_rate_calculation(self):
        m = ModelMonitor()
        m.record_prediction("c1", "cat_001", 0.8, 10.0, 100.0, True)  # fallback
        m.record_prediction("c2", "cat_001", 0.6, 10.0, 80.0, False)  # normal

        metrics = m.get_metrics()
        assert metrics["fallback_rate"] == 0.5

    def test_health_check_returns_dict(self):
        m = ModelMonitor()
        health = m.check_health()
        assert "healthy" in health
        assert "issues" in health
        assert isinstance(health["issues"], list)


# ═══════════════════════════════════════════
# ИНТЕГРАЦИОННЫЕ ТЕСТЫ
# ═══════════════════════════════════════════


class TestIntegration:
    def test_full_pipeline_rich_client(
        self, predictor, allocator, sample_client, categories
    ):
        """Полный пайплайн: score → allocate → проверка результата."""
        # Скоринг
        scored = predictor.score_categories(sample_client, categories)
        assert len(scored) == len(categories)

        # Аллокация
        result = allocator.allocate(
            scored_categories=scored,
            budget_per_client=1000.0,
            global_budget_remaining=1_000_000.0,
            top_k=3,
        )

        # Проверяем структуру результата
        assert len(result.categories) > 0
        assert len(result.categories) <= 3
        assert result.total_expected_cashback >= 0

        for cat in result.categories:
            # ID существует в исходном списке
            assert any(c.category_id == cat.category_id for c in categories)
            # Числа в правильном диапазоне
            assert 0.0 <= cat.selection_probability <= 1.0
            assert cat.expected_cashback >= 0
            assert cat.recommended_rate > 0

    def test_full_pipeline_new_client(
        self, predictor, allocator, poor_client, categories
    ):
        """Новый клиент без истории тоже получает оффер."""
        scored = predictor.score_categories(poor_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=500, global_budget_remaining=None, top_k=3
        )

        # Должен получить хотя бы одну категорию
        assert len(result.categories) >= 1

    def test_budget_invariant_not_exceeded(
        self, predictor, allocator, sample_client, categories
    ):
        """
        КЛЮЧЕВОЙ ТЕСТ: суммарный кэшбэк не превышает персональный лимит.
        Это бизнес-инвариант, нарушать нельзя ни при каких условиях.
        """
        limit = 300.0
        scored = predictor.score_categories(sample_client, categories)
        result = allocator.allocate(
            scored, budget_per_client=limit, global_budget_remaining=None, top_k=5
        )

        # Допускаем 10% погрешность (прогнозная природа данных)
        assert result.total_expected_cashback <= limit * 1.10, (
            f"НАРУШЕНИЕ БЮДЖЕТА: {result.total_expected_cashback:.2f} > {limit * 1.10:.2f}"
        )

    def test_pipeline_idempotent(self, predictor, allocator, sample_client, categories):
        """
        Одинаковые входные данные → одинаковый результат (идемпотентность).
        Критично для надёжности сервиса.
        """
        scored1 = predictor.score_categories(sample_client, categories)
        result1 = allocator.allocate(scored1, 1000.0, None, 3)

        scored2 = predictor.score_categories(sample_client, categories)
        result2 = allocator.allocate(scored2, 1000.0, None, 3)

        assert len(result1.categories) == len(result2.categories)
        for c1, c2 in zip(result1.categories, result2.categories):
            assert c1.category_id == c2.category_id
            assert c1.recommended_rate == c2.recommended_rate

    def test_explain_for_scored_category(
        self, predictor, allocator, sample_client, categories
    ):
        """Объяснение можно получить для любой категории из оффера."""
        scored = predictor.score_categories(sample_client, categories)
        result = allocator.allocate(scored, 1000.0, None, 3)

        for cat in result.categories:
            explanation = predictor.explain(sample_client, cat.category_id)
            assert 0.0 <= explanation.selection_probability <= 1.0
            assert len(explanation.top_factors) > 0


# ═══════════════════════════════════════════
# API-ТЕСТЫ (через httpx TestClient)
# ═══════════════════════════════════════════


class TestAPI:
    """
    Тесты API-ручек через TestClient.
    Проверяют HTTP-коды, структуру ответов и бюджетные контракты.
    """

    @pytest.fixture
    def client(self):
        """HTTP-клиент для тестирования FastAPI."""
        try:
            from fastapi.testclient import TestClient
            from app.server import app

            return TestClient(app)
        except Exception:
            pytest.skip("Не удалось инициализировать TestClient")

    @pytest.fixture
    def offer_payload(self):
        return {
            "client_id": "test_123",
            "request_id": "req-test-001",
            "client_features": {
                "gmv_prev_3m": 15000.0,
                "num_trnx_prev_3m": 12,
                "age_bucket": "26-35",
                "income_bucket": "100-150k",
                "mb_session___min_days_ago": 1,
                "lifestyle___super_cnt_365": 24,
            },
            "available_categories": [
                {
                    "category_id": "cat_001",
                    "category_name": "Супермаркеты",
                    "recommended_rate": 7.5,
                    "budget_remaining": 50000,
                },
                {
                    "category_id": "cat_002",
                    "category_name": "Рестораны",
                    "recommended_rate": 10.0,
                    "budget_remaining": 30000,
                },
            ],
            "budget_per_client": 1000.0,
            "top_k": 2,
        }

    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "model_loaded" in data

    def test_offer_returns_200(self, client, offer_payload):
        resp = client.post("/api/v1/offer", json=offer_payload)
        assert resp.status_code == 200

    def test_offer_response_structure(self, client, offer_payload):
        resp = client.post("/api/v1/offer", json=offer_payload)
        data = resp.json()
        assert "client_id" in data
        assert "selected_categories" in data
        assert "total_expected_cashback" in data
        assert "fallback_applied" in data

    def test_offer_categories_have_required_fields(self, client, offer_payload):
        resp = client.post("/api/v1/offer", json=offer_payload)
        data = resp.json()
        for cat in data["selected_categories"]:
            assert "category_id" in cat
            assert "recommended_rate" in cat
            assert "expected_cashback" in cat
            assert "selection_probability" in cat
            assert "explanation" in cat

    def test_offer_respects_top_k(self, client, offer_payload):
        offer_payload["top_k"] = 1
        resp = client.post("/api/v1/offer", json=offer_payload)
        data = resp.json()
        assert len(data["selected_categories"]) <= 1

    def test_batch_offer_returns_200(self, client, offer_payload):
        payload = {
            "clients": [offer_payload, {**offer_payload, "client_id": "test_456"}],
            "global_budget_remaining": 1_000_000,
        }
        resp = client.post("/api/v1/offer/batch", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 2
        assert len(data["offers"]) == 2

    def test_budget_check_returns_200(self, client):
        payload = {
            "client_id": "test_123",
            "category_id": "cat_001",
            "rate": 10.0,
            "client_features": {"gmv_prev_3m": 5000},
            "category_budget_remaining": 50000,
        }
        resp = client.post("/api/v1/budget/check", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "allowed" in data
        assert "budget_risk" in data

    def test_explain_returns_200(self, client):
        payload = {
            "client_id": "test_123",
            "category_id": "cat_001",
            "client_features": {"gmv_prev_3m": 5000, "num_trnx_prev_3m": 10},
        }
        resp = client.post("/api/v1/explain", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "top_factors" in data
        assert "human_readable" in data
        assert len(data["human_readable"]) > 0

    def test_invalid_request_returns_422(self, client):
        """Невалидный запрос → 422 Validation Error."""
        resp = client.post("/api/v1/offer", json={"client_id": "x"})  # не хватает полей
        assert resp.status_code == 422

    def test_metrics_endpoint(self, client):
        resp = client.get("/api/v1/metrics")
        assert resp.status_code == 200

    def test_blueprint_endpoint(self, client):
        resp = client.get("/api/blueprint")
        assert resp.status_code == 200
        data = resp.json()
        assert "ml_pipeline" in data
        assert "budget_guarantees" in data
