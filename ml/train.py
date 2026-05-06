"""
train.py — скрипт обучения моделей cashback-ml.

Что делает:
  1. Загружает cb.csv (история предложений и реакций) + dano.xlsx (профили клиентов)
  2. Строит признаки (feature engineering)
  3. Обучает две модели:
     - selection_model: P(клиент потратит в категории) — классификатор
     - cost_model: сколько кэшбэка ожидать — регрессор
  4. Проверяет качество через кросс-валидацию
  5. Сохраняет модели в ml/artifacts/model.pkl

Запуск:
    python ml/train.py --cb data/cb.csv --dano data/dano.xlsx

v2 изменения:
  - таргет: active_flg → target_spent = (gmv_month > 0)
    active_flg имел корреляцию -0.0001 с реальными тратами — бесполезен
  - добавлены признаки: offer_score, category_enc
  - убраны super_* / fuel_* / air_* / afisha_* (шум на не-супермаркетных категориях)
  - исправлен баг: category_rate больше не берёт offer_score как fallback
  - синхронизировано с features.py — порядок признаков идентичен
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, log_loss, mean_absolute_percentage_error
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("ml/artifacts/train.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("train")

try:
    import lightgbm as lgb

    HAS_LGB = True
    log.info("✓ LightGBM найден")
except ImportError:
    HAS_LGB = False
    log.warning("LightGBM не установлен → используем sklearn GradientBoosting")

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "ml" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Маппинги (должны совпадать с features.py)
# ─────────────────────────────────────────────
AGE_MAP = {"<=25": 0, "26-35": 1, "36-45": 2, "46-55": 3, "56-65": 4, "65+": 5}
INCOME_MAP = {
    "<=30k": 0,
    "30-50k": 1,
    "50-100k": 2,
    "100-150k": 3,
    "150-250k": 4,
    "250k+": 5,
}
GENDER_MAP = {"cat_4": 0, "cat_6": 1}
MARITAL_MAP = {"cat_2": 0, "cat_7": 1}

CATEGORY_MAP = {
    "Супермаркеты": 0,
    "Фастфуд": 1,
    "Аптеки": 2,
    "Местный транспорт": 3,
    "Различные товары": 4,
    "Красота": 5,
    "Маркетплейсы": 6,
    "Рестораны": 7,
    "Такси": 8,
    "Цифровые товары": 9,
    "Сервис": 10,
    "Заправки": 11,
    "Связь": 12,
    "Ремонт и мебель": 13,
    "Одежда и обувь": 14,
    "Медицина": 15,
    "Экосистема Яндекс": 16,
    "Автоуслуги": 17,
    "Финансы": 18,
    "Госуслуги": 19,
    "Тренировки": 20,
    "Различные услуги": 21,
    "ЖКХ": 22,
    "Цветы": 23,
    "Детские товары": 24,
    "Книги и канцтовары": 25,
    "Животные": 26,
    "Искусство": 27,
    "Ж/д билеты": 28,
    "Развлечения": 29,
    "Мобильная связь": 30,
    "Образование": 31,
    "НКО": 32,
    "Другое": 33,
    "Онлайн-кинотеатры": 34,
    "Турагентства": 35,
    "Кино": 36,
    "Фото и копицентры": 37,
    "Металлы в слитках": 38,
    "Спорттовары": 39,
    "Отели": 40,
    "Подарки и творчество": 41,
    "Авиабилеты": 42,
    "Лотереи": 43,
    "Платные дороги": 44,
    "Каршеринг": 45,
    "Гаджеты и техника": 46,
    "Автосалоны": 47,
    "Наличные": 48,
    "Duty Free": 49,
    "Самокаты": 50,
    "Штрафы": 51,
    "Охрана": 52,
    "Экосистема Сбер": 53,
    "Музыка": 54,
    "Переводы": 55,
    "Интернет": 56,
    "Ювелирные изделия и часы": 57,
    "Парковки": 58,
}

# ─────────────────────────────────────────────
# Параметры моделей
# ─────────────────────────────────────────────
LGBM_CLF_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "verbose": -1,
    "n_jobs": -1,
    "random_state": 42,
}

LGBM_REG_PARAMS = {
    "objective": "regression",
    "metric": "mape",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbose": -1,
    "n_jobs": -1,
    "random_state": 42,
}


# ─────────────────────────────────────────────
# 1. Загрузка данных
# ─────────────────────────────────────────────


def load_data(cb_path: str, dano_path: str) -> pd.DataFrame:
    log.info("═══ Загрузка данных ═══")

    log.info("Читаю cb.csv: %s", cb_path)
    cb = pd.read_csv(cb_path, low_memory=False)
    log.info("cb.csv: %d строк, %d колонок", *cb.shape)

    log.info("Читаю dano.xlsx: %s", dano_path)
    dano = pd.read_excel(dano_path, engine="openpyxl")
    log.info("dano.xlsx: %d строк, %d колонок", *dano.shape)

    key_cb = "party_rk"
    key_dano = "client_id" if "client_id" in dano.columns else dano.columns[0]
    log.info("Join: cb.%s → dano.%s", key_cb, key_dano)

    merged = cb.merge(
        dano, left_on=key_cb, right_on=key_dano, how="left", suffixes=("_cb", "_dano")
    )
    log.info("После join: %d строк, %d колонок", *merged.shape)

    # Восстанавливаем hcb_month если нужно
    if "hcb_month" not in merged.columns:
        for col in merged.columns:
            if "month" in col.lower():
                merged["hcb_month"] = merged[col]
                log.info("Восстановил hcb_month из %s", col)
                break
        else:
            merged["hcb_month"] = "2027-05-01"
            log.warning("hcb_month не найден → используем 2027-05-01 по умолчанию")

    return merged


# ─────────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────────


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    log.info("═══ Feature Engineering ═══")
    f = pd.DataFrame(index=df.index)

    def get(col_variants, default=0):
        if isinstance(col_variants, str):
            col_variants = [col_variants]
        for c in col_variants:
            if c in df.columns:
                result = df[c]
                if result.dtype == object:
                    return result.fillna(str(default))
                return result.fillna(default)
        return pd.Series(default, index=df.index)

    # ── История трат клиента в категории (из cb.csv) ──
    f["gmv_prev_3m"] = get("gmv_prev_3m", 0).astype(float)
    f["num_trnx_prev_3m"] = get("num_trnx_prev_3m", 0).astype(float)
    f["cashback_prev_3m"] = get(
        ["hcash_cashback_prev_3m", "cashback_prev_3m"], 0
    ).astype(float)
    f["gmv_with_cb_prev_3m"] = get("gmv_with_cb_prev_3m", 0).astype(float)
    f["has_prev_history"] = (f["gmv_prev_3m"] > 0).astype(float)
    f["avg_trnx_size"] = (
        f["gmv_prev_3m"] / f["num_trnx_prev_3m"].replace(0, np.nan)
    ).fillna(0)

    # ── Мобильная активность (из dano.xlsx) ──
    f["mb_session_cnt_90"] = get("mb_session___cnt_90", 0).astype(float)
    f["mb_duration_sec_90"] = get("mb_session___duration_sec_sum_90", 0).astype(float)
    f["mb_last_session_days"] = get("mb_session___min_days_ago", 999).astype(float)
    f["is_mobile_active"] = (f["mb_last_session_days"] <= 7).astype(float)

    # ── Демография (из dano.xlsx) ──
    f["gender_enc"] = get("soc_dem___gender_cd", "unknown").map(GENDER_MAP).fillna(-1)
    f["age_enc"] = get("soc_dem___age_bucket", "unknown").map(AGE_MAP).fillna(-1)
    f["income_enc"] = (
        get("soc_dem___income_bucket", "unknown").map(INCOME_MAP).fillna(-1)
    )
    f["marital_enc"] = (
        get("soc_dem___marital_status_cd", "unknown").map(MARITAL_MAP).fillna(-1)
    )
    f["children_cnt"] = get("soc_dem___children_cnt", 0).astype(float)

    # ── Параметры оффера и категории ──
    # offer_score: скоринговый признак из cb.csv — самый сильный сигнал (corr=0.086)
    f["offer_score"] = get("offer_score", 0.0).astype(float)
    # category_enc: название категории → числовой код
    cat_col = "loyalty_cashback_category_nm"
    if cat_col in df.columns:
        f["category_enc"] = df[cat_col].map(CATEGORY_MAP).fillna(-1)
    else:
        f["category_enc"] = -1.0
    # category_rate: процент кэшбэка из cb_percent (НЕ offer_score как fallback — это был баг)
    f["category_rate"] = get("cb_percent", 5.0).astype(float)
    f["category_budget_remaining"] = pd.Series(100_000.0, index=df.index)
    f["log_budget_remaining"] = np.log1p(f["category_budget_remaining"])

    # ── Сезонность ──
    try:
        month_series = pd.to_datetime(get(["hcb_month"], "2027-05-01"), errors="coerce")
        month = month_series.dt.month.fillna(5).astype(int)
    except Exception:
        month = pd.Series(5, index=df.index)

    angle = 2 * np.pi * month / 12
    f["month_sin"] = np.sin(angle)
    f["month_cos"] = np.cos(angle)

    # ── Производные ──
    f["gmv_per_month"] = f["gmv_prev_3m"] / 3.0
    f["cashback_rate_eff"] = (
        f["cashback_prev_3m"] / f["gmv_prev_3m"].replace(0, np.nan)
    ).fillna(0)

    feature_cols = f.columns.tolist()
    log.info("Итого признаков: %d", len(feature_cols))
    log.info("Признаки: %s", feature_cols)

    return f, feature_cols


# ─────────────────────────────────────────────
# 3. Обучение: Selection model
# ─────────────────────────────────────────────


def train_selection_model(X: pd.DataFrame, y: pd.Series):
    log.info("═══ Обучение Selection Model ═══")
    log.info("Данных: %d строк | Активных: %.1f%%", len(y), 100 * y.mean())

    if HAS_LGB:
        return _train_lgbm_clf(X, y)
    return _train_sklearn_clf(X, y)


def _train_lgbm_clf(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        model = lgb.LGBMClassifier(**LGBM_CLF_PARAMS)
        model.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
        fold_auc = roc_auc_score(y.iloc[val_idx], oof[val_idx])
        log.info("  Fold %d AUC: %.4f", fold + 1, fold_auc)

    oof_auc = roc_auc_score(y, oof)
    oof_ll = log_loss(y, oof)
    log.info("Selection Model | OOF AUC: %.4f | OOF LogLoss: %.4f", oof_auc, oof_ll)

    # Финальная модель на всех данных
    final = lgb.LGBMClassifier(**LGBM_CLF_PARAMS)
    final.fit(X, y)
    return final, {
        "model": "lightgbm_clf",
        "oof_auc": round(oof_auc, 4),
        "oof_logloss": round(oof_ll, 4),
    }


def _train_sklearn_clf(X, y):
    from sklearn.ensemble import GradientBoostingClassifier

    log.info("Используем GradientBoostingClassifier (sklearn)")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        m = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
        )
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
        log.info(
            "  Fold %d AUC: %.4f",
            fold + 1,
            roc_auc_score(y.iloc[val_idx], oof[val_idx]),
        )

    oof_auc = roc_auc_score(y, oof)
    log.info("Selection Model OOF AUC: %.4f", oof_auc)

    final = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
    )
    final.fit(X, y)
    return final, {"model": "sklearn_gbm_clf", "oof_auc": round(oof_auc, 4)}


# ─────────────────────────────────────────────
# 4. Обучение: Cost model
# ─────────────────────────────────────────────


def train_cost_model(X: pd.DataFrame, y: pd.Series):
    log.info("═══ Обучение Cost Model ═══")

    mask = y > 0
    X_pos, y_pos = X[mask], y[mask]
    log.info("Строк с cashback > 0: %d / %d", len(X_pos), len(X))

    if len(X_pos) < 50:
        mean_cb = float(y_pos.mean()) if len(y_pos) > 0 else 100.0
        log.warning("Мало данных → DummyRegressor (mean=%.2f)", mean_cb)
        return _DummyRegressor(mean_cb), {"model": "dummy_regressor", "oof_mape": 1.0}

    if HAS_LGB:
        return _train_lgbm_reg(X_pos, y_pos)
    return _train_sklearn_reg(X_pos, y_pos)


def _train_lgbm_reg(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        m = lgb.LGBMRegressor(**LGBM_REG_PARAMS)
        m.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
        )
        oof[val_idx] = np.maximum(m.predict(X.iloc[val_idx]), 0)

    oof_mape = mean_absolute_percentage_error(y, oof)
    log.info("Cost Model OOF MAPE: %.4f", oof_mape)

    final = lgb.LGBMRegressor(**LGBM_REG_PARAMS)
    final.fit(X, y)
    return final, {"model": "lightgbm_reg", "oof_mape": round(oof_mape, 4)}


def _train_sklearn_reg(X, y):
    from sklearn.ensemble import GradientBoostingRegressor

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        m = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        )
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[val_idx] = np.maximum(m.predict(X.iloc[val_idx]), 0)

    oof_mape = mean_absolute_percentage_error(y, oof)
    log.info("Cost Model OOF MAPE: %.4f", oof_mape)

    final = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
    )
    final.fit(X, y)
    return final, {"model": "sklearn_gbm_reg", "oof_mape": round(oof_mape, 4)}


class _DummyRegressor:
    def __init__(self, mean_y: float):
        self.mean_y = mean_y

    def predict(self, X):
        n = len(X) if hasattr(X, "__len__") else 1
        return np.full(n, self.mean_y)


# ─────────────────────────────────────────────
# 5. Сохранение
# ─────────────────────────────────────────────


def save_artifacts(
    selection_model, cost_model, feature_cols: list[str], metrics: dict
) -> None:
    bundle = {
        "selection_model": selection_model,
        "cost_model": cost_model,
        "feature_names": feature_cols,
        "metrics": metrics,
    }

    model_path = ARTIFACTS_DIR / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    size_mb = model_path.stat().st_size / 1e6
    log.info("Модель сохранена: %s (%.1f MB)", model_path, size_mb)

    meta_path = ARTIFACTS_DIR / "feature_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"feature_names": feature_cols, "metrics": metrics},
            f,
            ensure_ascii=False,
            indent=2,
        )
    log.info("Метаданные сохранены: %s", meta_path)


# ─────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Обучение cashback-ml моделей")
    parser.add_argument("--cb", required=True, help="Путь к cb.csv")
    parser.add_argument("--dano", required=True, help="Путь к dano.xlsx")
    parser.add_argument(
        "--train-months",
        nargs="+",
        default=["2027-04-01", "2027-05-01", "2027-06-01"],
        help="Месяцы для обучения (остальное — тест)",
    )
    args = parser.parse_args()

    # Загрузка
    df = load_data(args.cb, args.dano)

    # Train/test split по времени
    log.info("═══ Разбивка train/test ═══")
    try:
        df["hcb_month"] = pd.to_datetime(df["hcb_month"], errors="coerce")
        train_mask = (
            df["hcb_month"]
            .dt.strftime("%Y-%m-%d")
            .isin(args.train_months)
            .fillna(False)
        )
    except Exception as e:
        log.warning("Ошибка split по дате: %s → случайный split 80/20", e)
        np.random.seed(42)
        train_mask = np.random.rand(len(df)) < 0.80

    df_train = df[train_mask].copy()
    df_test = df[~train_mask].copy()
    log.info("Train: %d строк | Test: %d строк", len(df_train), len(df_test))

    if len(df_train) == 0:
        log.error("Train выборка пустая! Проверь --train-months")
        sys.exit(1)

    # Feature engineering
    X_train, feature_cols = build_features(df_train)

    # ── ТАРГЕТ ──
    # v2: используем target_spent = (gmv_month > 0) вместо active_flg
    # active_flg имел корреляцию -0.0001 с реальными тратами — бесполезен как таргет
    # target_spent коррелирует с offer_score (0.086) и num_trnx_prev_3m (0.105)
    gmv_month_col = _find_col(df_train, ["gmv_month", "gmv_month_cb", "gmv"])
    if gmv_month_col:
        y_selection = (df_train[gmv_month_col].fillna(0) > 0).astype(float)
        log.info("✓ Таргет: target_spent = (gmv_month > 0) via '%s'", gmv_month_col)
    else:
        # крайний fallback — active_flg если gmv_month нет
        y_selection = _find_target(
            df_train, ["active_flg", "active_flg_x", "active_flg_cb"], "active_flg"
        )
        log.warning(
            "gmv_month не найден → fallback на active_flg (качество может быть хуже)"
        )

    log.info("Целевая (selection): %.1f%% активных", 100 * y_selection.mean())

    # Cost model таргет — кэшбэк в рублях
    y_cashback = _find_target(
        df_train,
        [
            "cashback",
            "cashback_x",
            "cashback_cb",
            "cashback_amt",
            "hcash_cashback_prev_3m",
        ],
        "cashback",
    )
    log.info(
        "Целевая (cashback): median=%.2f, max=%.2f",
        y_cashback.median(),
        y_cashback.max(),
    )

    # Обучение
    selection_model, sel_metrics = train_selection_model(X_train, y_selection)
    cost_model, cost_metrics = train_cost_model(X_train, y_cashback)

    # Итоговые метрики
    all_metrics = {
        **sel_metrics,
        **{f"cost_{k}": v for k, v in cost_metrics.items()},
    }
    log.info("═══ ИТОГОВЫЕ МЕТРИКИ ═══")
    for k, v in all_metrics.items():
        log.info("  %s: %s", k, v)

    save_artifacts(selection_model, cost_model, feature_cols, all_metrics)
    log.info("═══ Обучение завершено! ═══")


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Возвращает первую найденную колонку из списка, или None."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _find_target(df: pd.DataFrame, candidates: list[str], name: str) -> pd.Series:
    """Находит первую существующую колонку из списка кандидатов."""
    for col in candidates:
        if col in df.columns:
            log.info("✓ Целевая переменная '%s' → колонка '%s'", name, col)
            return df[col].fillna(0).astype(float)
    similar = [
        c
        for c in df.columns
        if any(k in c.lower() for k in ["active", "flg", "cash", "cb"])
    ]
    log.error("Целевая переменная '%s' не найдена. Похожие: %s", name, similar[:10])
    raise KeyError(
        f"Целевая переменная '{name}' не найдена. Доступные: {df.columns.tolist()[:20]}"
    )


if __name__ == "__main__":
    main()
