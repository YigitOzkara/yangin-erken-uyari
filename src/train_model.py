"""Ege Bölgesi Orman Yangını Risk Tahmini — Kontrollü LightGBM Deneyi ve Model Seçimi.

Sıfır veri sızıntısı ilkeleri:
- Kronolojik 3'lü bölme: Train (2019–2023), Validation (2024), Test (2025).
- Early stopping, eşik seçimi, %6.7 alarm bütçesi eşiği ve kazanan model seçimi
  YALNIZCA 2024 Validation seti üzerinde yapılır.
- 2025 Test seti seçimde kesinlikle kullanılmaz, yalnızca raporlanır.

Deneyde karşılaştırılan modeller:
- Logistic Regression (Baseline)
- mevcut_lgbm        : num_leaves=31, max_depth=-1, min_child_samples=40, scale_pos_weight=neg/pos
- reg_full_weight    : max_depth=4, num_leaves=12, min_child_samples=100, alpha=1.0, lambda=10.0, spw=neg/pos
- reg_sqrt_weight    : max_depth=4, num_leaves=12, min_child_samples=100, alpha=1.0, lambda=10.0, spw=sqrt(neg/pos)
- reg_unweighted     : max_depth=4, num_leaves=12, min_child_samples=100, alpha=1.0, lambda=10.0, spw=1.0

Kazanan model 2024 Validation PR-AUC'ye göre seçilir. Kazanan mevcut_lgbm'den daha iyi
2024 Val PR-AUC üretirse model, metadata ve 4 grafik güncellenir; geçemiyorsa mevcut
dosyalar korunur.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "ege_yangin_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
MODEL_PATH = MODELS_DIR / "lgbm_fire_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

FEATURES = [
    "temp_max",
    "humidity_min",
    "wind_max",
    "vpd_max",
    "soil_moisture",
    "rain_mm",
    "rain_7d",
    "rain_14d",
    "rain_30d",
    "temp_mean_7d",
    "dry_spell_days",
    "month_sin",
    "month_cos",
]
FORBIDDEN_FEATURES = {"grid_lat", "grid_lon", "tarih", "yangin"}
TARGET = "yangin"

FEATURE_LABELS_TR = {
    "temp_max": "Maks. Sıcaklık (°C)",
    "humidity_min": "Min. Bağıl Nem (%)",
    "wind_max": "Maks. Rüzgar (km/s)",
    "vpd_max": "Maks. VPD (kPa)",
    "soil_moisture": "Toprak Nemi (0–7 cm)",
    "rain_mm": "Günlük Yağış (mm)",
    "rain_7d": "7 Günlük Yağış (mm)",
    "rain_14d": "14 Günlük Yağış (mm)",
    "rain_30d": "30 Günlük Yağış (mm)",
    "temp_mean_7d": "7 Günlük Ort. Maks. Sıcaklık (°C)",
    "dry_spell_days": "Ardışık Kurak Gün Sayısı",
    "month_sin": "Ay (sin)",
    "month_cos": "Ay (cos)",
}

FIXED_ALARM_BUDGET = 0.067  # ~%6.7 sabit alarm bütçesi


def ensure_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def split_summary(name: str, df: pd.DataFrame) -> dict[str, Any]:
    total = int(len(df))
    fires = int(df[TARGET].sum())
    non_fires = total - fires
    rate_pct = (fires / total * 100.0) if total else 0.0
    return {
        "name": name,
        "start_date": df["tarih"].min().strftime("%Y-%m-%d"),
        "end_date": df["tarih"].max().strftime("%Y-%m-%d"),
        "rows": total,
        "fire_days": fires,
        "non_fire_days": non_fires,
        "fire_rate_pct": round(rate_pct, 4),
    }


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray | None,
    threshold: float | None = 0.50,
    y_pred_override: np.ndarray | None = None,
) -> dict[str, Any]:
    if y_pred_override is not None:
        y_pred = y_pred_override.astype(int)
    else:
        assert y_prob is not None and threshold is not None
        y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    alarm_rate_pct = float(y_pred.mean() * 100.0) if len(y_pred) else 0.0
    result: dict[str, Any] = {
        "threshold": round(float(threshold), 4) if threshold is not None else None,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 6),
        "alarm_rate_pct": round(alarm_rate_pct, 2),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    if y_prob is not None:
        result["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 6)
        result["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 6)
    else:
        result["pr_auc"] = None
        result["roc_auc"] = None
    return result


def optimize_thresholds(y_val: np.ndarray, val_prob: np.ndarray) -> dict[str, Any]:
    """2024 Validation üzerinde ince eşik taraması (0.001–0.95 arası)."""
    thresholds = np.unique(
        np.concatenate(
            [
                np.round(np.arange(0.001, 0.01, 0.0005), 4),
                np.round(np.arange(0.01, 0.951, 0.005), 4),
            ]
        )
    )
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        preds = (val_prob >= thr).astype(int)
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_val, preds, zero_division=0)),
                "recall": float(recall_score(y_val, preds, zero_division=0)),
                "f1": float(f1_score(y_val, preds, zero_division=0)),
                "f2": float(fbeta_score(y_val, preds, beta=2.0, zero_division=0)),
            }
        )
    scan_df = pd.DataFrame(rows)

    best_f1_row = scan_df.sort_values(
        ["f1", "recall", "threshold"], ascending=[False, False, False]
    ).iloc[0]
    best_f2_row = scan_df.sort_values(
        ["f2", "recall", "threshold"], ascending=[False, False, False]
    ).iloc[0]

    return {
        "optimal_threshold_f1": round(float(best_f1_row["threshold"]), 4),
        "val_best_f1": round(float(best_f1_row["f1"]), 6),
        "val_best_f1_recall": round(float(best_f1_row["recall"]), 6),
        "val_best_f1_precision": round(float(best_f1_row["precision"]), 6),
        "optimal_threshold_f2": round(float(best_f2_row["threshold"]), 4),
        "val_best_f2": round(float(best_f2_row["f2"]), 6),
        "val_best_f2_recall": round(float(best_f2_row["recall"]), 6),
        "val_best_f2_precision": round(float(best_f2_row["precision"]), 6),
    }


def extract_positive_shap_values(raw_shap: Any, n_samples: int, n_features: int) -> np.ndarray:
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1])
    elif hasattr(raw_shap, "values"):
        arr = np.asarray(raw_shap.values)
    else:
        arr = np.asarray(raw_shap)

    if arr.ndim == 3:
        arr = arr[:, :, -1]

    if arr.shape != (n_samples, n_features):
        raise ValueError(
            f"Beklenmeyen SHAP matris boyutu: {arr.shape}, beklenen: ({n_samples}, {n_features})"
        )
    return arr


def build_risk_levels(selected_threshold: float, val_prob: np.ndarray) -> list[dict[str, Any]]:
    """Kazanan modelin olasılık dağılımına uyumlu monoton 4 risk bandı üretir."""
    if selected_threshold >= 0.25:
        low_max = round(max(0.15, min(selected_threshold * 0.5, selected_threshold - 0.10)), 2)
        medium_max = round(float(selected_threshold), 2)
        high_max = round(min(0.95, max(medium_max + 0.12, (medium_max + 1.0) / 2.0)), 2)
        fmt = ".2f"
    else:
        medium_max = round(max(float(selected_threshold), 0.002), 4)
        low_max = round(max(0.0005, medium_max * 0.5), 4)
        p99 = float(np.quantile(val_prob, 0.99))
        high_max = round(min(0.95, max(medium_max * 1.5, p99)), 4)
        if not (0.0 < low_max < medium_max < high_max < 1.0):
            high_max = round(min(0.95, medium_max + max(0.002, medium_max * 0.5)), 4)
        fmt = ".4f"

    assert 0.0 < low_max < medium_max < high_max < 1.0, (
        f"Risk bandı monotonluk hatası: {low_max}, {medium_max}, {high_max}"
    )

    return [
        {
            "level": "Düşük",
            "min_prob": 0.0,
            "max_prob": low_max,
            "range_label": f"{0.0:{fmt}} – <{low_max:{fmt}}",
            "color": "#2e7d32",
            "action": "Rutin izleme.",
        },
        {
            "level": "Orta",
            "min_prob": low_max,
            "max_prob": medium_max,
            "range_label": f"{low_max:{fmt}} – <{medium_max:{fmt}}",
            "color": "#f9a825",
            "action": "Saha dikkati ve meteorolojik takip.",
        },
        {
            "level": "Yüksek",
            "min_prob": medium_max,
            "max_prob": high_max,
            "range_label": f"{medium_max:{fmt}} – <{high_max:{fmt}}",
            "color": "#ef6c00",
            "action": "Erken uyarı aktif; devriye ve müdahale hazırlığı.",
        },
        {
            "level": "Kritik",
            "min_prob": high_max,
            "max_prob": 1.0,
            "range_label": f"{high_max:{fmt}} – {1.0:{fmt}}",
            "color": "#c62828",
            "action": "En üst alarm; yangın riski kısıtlamaları ve teyakkuz.",
        },
    ]


def save_pr_curve(
    y_test: np.ndarray,
    baseline_prob: np.ndarray,
    baseline_pr_auc: float,
    lgbm_prob: np.ndarray,
    metrics_default: dict[str, Any],
    metrics_selected: dict[str, Any],
    selected_thr: float,
    model_label: str,
    out_path: Path,
) -> None:
    p_base, r_base, _ = precision_recall_curve(y_test, baseline_prob)
    p_lgbm, r_lgbm, _ = precision_recall_curve(y_test, lgbm_prob)
    no_skill = float(y_test.mean())

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.plot(
        r_lgbm,
        p_lgbm,
        color="#d84315",
        linewidth=2.3,
        label=f"LightGBM [{model_label}] (PR-AUC = {metrics_selected['pr_auc']:.4f})",
    )
    ax.plot(
        r_base,
        p_base,
        color="#1565c0",
        linewidth=2.0,
        linestyle="--",
        label=f"Logistic Regression Baseline (PR-AUC = {baseline_pr_auc:.4f})",
    )
    ax.axhline(
        no_skill,
        color="#757575",
        linestyle=":",
        linewidth=1.5,
        label=f"Rastgele / No-Skill ({no_skill:.4f})",
    )
    ax.scatter(
        [metrics_default["recall"]],
        [metrics_default["precision"]],
        color="#455a64",
        s=75,
        zorder=5,
        marker="s",
        label=(
            f"LightGBM @ 0.50 (R={metrics_default['recall']:.2f}, "
            f"P={metrics_default['precision']:.3f})"
        ),
    )
    ax.scatter(
        [metrics_selected["recall"]],
        [metrics_selected["precision"]],
        color="#b71c1c",
        s=105,
        zorder=6,
        marker="o",
        edgecolor="white",
        linewidth=1.2,
        label=(
            f"LightGBM @ {selected_thr:.4g} [Seçilen F2] "
            f"(R={metrics_selected['recall']:.2f}, P={metrics_selected['precision']:.3f})"
        ),
    )

    ax.set_title("2025 Final Test Seti — Precision-Recall Eğrisi", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Duyarlılık / Yakalanan Yangın Oranı)", fontsize=11)
    ax.set_ylabel("Precision (Kesinlik)", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, max(0.25, min(1.02, float(max(p_lgbm.max(), p_base.max())) * 1.1)))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.2, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    metrics_selected: dict[str, Any], selected_thr: float, model_label: str, out_path: Path
) -> None:
    tn = metrics_selected["tn"]
    fp = metrics_selected["fp"]
    fn = metrics_selected["fn"]
    tp = metrics_selected["tp"]
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    ) * 100.0

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm_pct, cmap="YlOrRd", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Satır İçi Yüzde (%)", fontsize=10)

    labels = np.array([["TN", "FP"], ["FN", "TP"]])
    for i in range(2):
        for j in range(2):
            pct = cm_pct[i, j]
            text_color = "white" if pct >= 55 else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{labels[i, j]}\n{cm[i, j]:,}\n(%{pct:.1f})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Tahmin: Yangın Yok (0)", "Tahmin: Yangın Var (1)"], fontsize=10)
    ax.set_yticklabels(["Gerçek: Yangın Yok (0)", "Gerçek: Yangın Var (1)"], fontsize=10)
    ax.set_title(
        f"2025 Test Confusion Matrix — {model_label} (Eşik = {selected_thr:.4g})\n"
        f"Recall={metrics_selected['recall']:.3f} | Precision={metrics_selected['precision']:.3f} | "
        f"F1={metrics_selected['f1']:.3f} | F2={metrics_selected['f2']:.3f}",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_shap_plots(
    shap_pos: np.ndarray, X_test: pd.DataFrame, bar_path: Path, beeswarm_path: Path
) -> None:
    plt.figure(figsize=(8.8, 6.0))
    shap.summary_plot(shap_pos, X_test, plot_type="bar", show=False)
    plt.title(
        "Global Özellik Önemi — Ortalama |SHAP| Değeri (2025 Test)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("Ortalama |SHAP değeri| (log-odds katkısı)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9.2, 6.4))
    shap.summary_plot(shap_pos, X_test, show=False)
    plt.title(
        "SHAP Beeswarm — Özellik Yönü ve Yangın Riski Etkisi (2025 Test)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("SHAP değeri (yangın riskine log-odds etkisi)", fontsize=10.5)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()


def print_table_a(records: list[dict[str, Any]]) -> None:
    header = (
        f"{'Model':<22} {'Iter':>4} {'Eşik':>7} {'Val PR':>8} {'Test PR':>8} "
        f"{'Test ROC':>8} {'Recall':>7} {'Prec':>7} {'F1':>7} {'F2':>7} "
        f"{'TP':>3} {'FP':>5} {'FN':>3} {'Alarm%':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        tm = r["test_f2"]
        iter_s = str(r["best_iteration"]) if r["best_iteration"] is not None else "-"
        print(
            f"{r['name']:<22} {iter_s:>4} {tm['threshold']:>7.4f} {r['val_pr_auc']:>8.5f} "
            f"{tm['pr_auc']:>8.5f} {tm['roc_auc']:>8.4f} {tm['recall']:>7.4f} "
            f"{tm['precision']:>7.4f} {tm['f1']:>7.4f} {tm['f2']:>7.4f} "
            f"{tm['tp']:>3} {tm['fp']:>5} {tm['fn']:>3} {tm['alarm_rate_pct']:>6.2f}%"
        )


def print_table_b(records: list[dict[str, Any]]) -> None:
    header = (
        f"{'Model':<22} {'Val%6.7 Eşik':>12} {'ValAlr%':>8} {'TstAlr%':>8} "
        f"{'TP/54':>7} {'Recall':>7} {'Prec':>7} {'F1':>7} {'F2':>7} {'FP':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        bm = r["test_budget"]
        vb = r["val_budget"]
        print(
            f"{r['name']:<22} {r['budget_threshold']:>12.5f} {vb['alarm_rate_pct']:>7.2f}% "
            f"{bm['alarm_rate_pct']:>7.2f}% {bm['tp']:>2}/54  {bm['recall']:>7.4f} "
            f"{bm['precision']:>7.4f} {bm['f1']:>7.4f} {bm['f2']:>7.4f} {bm['fp']:>5}"
        )


def build_candidate_specs(scale_pos_weight: float) -> list[tuple[str, dict[str, Any]]]:
    common = {
        "objective": "binary",
        "learning_rate": 0.02,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_estimators": 1500,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    return [
        (
            "mevcut_lgbm",
            {
                **common,
                "num_leaves": 31,
                "max_depth": -1,
                "min_child_samples": 40,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "boost_from_average": False,
            },
        ),
        (
            "reg_full_weight",
            {
                **common,
                "max_depth": 4,
                "num_leaves": 12,
                "min_child_samples": 100,
                "reg_alpha": 1.0,
                "reg_lambda": 10.0,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "boost_from_average": False,
            },
        ),
        (
            "reg_sqrt_weight",
            {
                **common,
                "max_depth": 4,
                "num_leaves": 12,
                "min_child_samples": 100,
                "reg_alpha": 1.0,
                "reg_lambda": 10.0,
                "scale_pos_weight": round(float(np.sqrt(scale_pos_weight)), 4),
                "boost_from_average": False,
            },
        ),
        (
            "reg_unweighted",
            {
                **common,
                "max_depth": 4,
                "num_leaves": 12,
                "min_child_samples": 100,
                "reg_alpha": 1.0,
                "reg_lambda": 10.0,
                "scale_pos_weight": 1.0,
                "boost_from_average": True,
            },
        ),
    ]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ensure_directories()
    assert len(set(FEATURES) & FORBIDDEN_FEATURES) == 0, "Yasak kolon feature listesinde!"

    print("=" * 108)
    print("ADIM 1: VERİ YÜKLEME VE KRONOLOJİK 3'LÜ BÖLME (SIFIR VERİ SIZINTISI)")
    print("=" * 108)
    df = pd.read_csv(DATASET_PATH)
    df["tarih"] = pd.to_datetime(df["tarih"])
    years = df["tarih"].dt.year
    train_df = df[(years >= 2019) & (years <= 2023)].copy()
    val_df = df[years == 2024].copy()
    test_df = df[years == 2025].copy()

    assert train_df["tarih"].max() < val_df["tarih"].min() <= val_df["tarih"].max() < test_df["tarih"].min()
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    train_info = split_summary("Train (2019-2023)", train_df)
    val_info = split_summary("Validation (2024)", val_df)
    test_info = split_summary("Test (2025)", test_df)
    for info in (train_info, val_info, test_info):
        print(
            f"  - {info['name']:<18}: {info['start_date']} .. {info['end_date']} | "
            f"{info['rows']:>6,} satır | {info['fire_days']:>3} yangın (%{info['fire_rate_pct']:.4f})"
        )

    X_train, y_train = train_df[FEATURES], train_df[TARGET].astype(int).to_numpy()
    X_val, y_val = val_df[FEATURES], val_df[TARGET].astype(int).to_numpy()
    X_test, y_test = test_df[FEATURES], test_df[TARGET].astype(int).to_numpy()

    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"  Train neg/pos oranı (scale_pos_weight): {scale_pos_weight:.2f}")
    print(f"  sqrt(neg/pos): {np.sqrt(scale_pos_weight):.2f}\n")

    records: list[dict[str, Any]] = []

    # Baseline (Logistic Regression)
    baseline_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    baseline_model.fit(X_train, y_train)
    base_val_prob = baseline_model.predict_proba(X_val)[:, 1]
    base_test_prob = baseline_model.predict_proba(X_test)[:, 1]
    base_thr_info = optimize_thresholds(y_val, base_val_prob)
    base_budget_thr = float(np.quantile(base_val_prob, 1.0 - FIXED_ALARM_BUDGET))

    records.append(
        {
            "name": "LogisticRegression",
            "is_lgbm": False,
            "model": baseline_model,
            "params": {"class_weight": "balanced", "max_iter": 1000},
            "best_iteration": None,
            "val_prob": base_val_prob,
            "test_prob": base_test_prob,
            "val_pr_auc": float(average_precision_score(y_val, base_val_prob)),
            "thr_info": base_thr_info,
            "budget_threshold": base_budget_thr,
            "val_budget": compute_metrics(y_val, base_val_prob, threshold=base_budget_thr),
            "test_budget": compute_metrics(y_test, base_test_prob, threshold=base_budget_thr),
            "test_f2": compute_metrics(
                y_test, base_test_prob, threshold=base_thr_info["optimal_threshold_f2"]
            ),
            "val_default": compute_metrics(y_val, base_val_prob, threshold=0.50),
            "test_default": compute_metrics(y_test, base_test_prob, threshold=0.50),
        }
    )

    # 4 LightGBM adayı
    for name, params in build_candidate_specs(scale_pos_weight):
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        best_iter = int(model.best_iteration_ or params["n_estimators"])
        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]
        thr_info = optimize_thresholds(y_val, val_prob)
        budget_thr = float(np.quantile(val_prob, 1.0 - FIXED_ALARM_BUDGET))

        records.append(
            {
                "name": name,
                "is_lgbm": True,
                "model": model,
                "params": params,
                "best_iteration": best_iter,
                "val_prob": val_prob,
                "test_prob": test_prob,
                "val_pr_auc": float(average_precision_score(y_val, val_prob)),
                "thr_info": thr_info,
                "budget_threshold": budget_thr,
                "val_budget": compute_metrics(y_val, val_prob, threshold=budget_thr),
                "test_budget": compute_metrics(y_test, test_prob, threshold=budget_thr),
                "test_f2": compute_metrics(
                    y_test, test_prob, threshold=thr_info["optimal_threshold_f2"]
                ),
                "val_default": compute_metrics(y_val, val_prob, threshold=0.50),
                "test_default": compute_metrics(y_test, test_prob, threshold=0.50),
            }
        )

    print("=" * 108)
    print("TABLO A: 2024 VALIDATION VE 2025 TEST ÖZETİ (2024 VAL OPTİMAL F2 EŞİĞİ)")
    print("=" * 108)
    print_table_a(records)

    print("\n" + "=" * 108)
    print("TABLO B: ADİL KIYAS — SABİT ~%6.7 ALARM BÜTÇESİ (EŞİK 2024 VAL'DEN ALINMIŞTIR)")
    print("=" * 108)
    print_table_b(records)

    # Sadece 2024 Validation PR-AUC'ye göre LightGBM kazanan seçimi
    lgbm_records = [r for r in records if r["is_lgbm"]]
    mevcut_rec = next(r for r in lgbm_records if r["name"] == "mevcut_lgbm")
    winner_rec = max(lgbm_records, key=lambda r: r["val_pr_auc"])

    print("\n" + "=" * 108)
    print("KAZANAN MODEL SEÇİMİ (YALNIZCA 2024 VALIDATION PR-AUC KRİTERİ)")
    print("=" * 108)
    print(f"  En yüksek 2024 Val PR-AUC: {winner_rec['name']} ({winner_rec['val_pr_auc']:.5f})")
    print(f"  mevcut_lgbm 2024 Val PR-AUC: {mevcut_rec['val_pr_auc']:.5f}")

    should_update = (
        winner_rec["name"] != "mevcut_lgbm"
        and winner_rec["val_pr_auc"] > mevcut_rec["val_pr_auc"]
    )

    if not should_update:
        print(
            "\n  KARAR: Yeni düzenli adaylardan hiçbiri 'mevcut_lgbm' modelinin "
            "2024 Validation PR-AUC skorunu geçemedi."
        )
        print(
            "  Mevcut models/lgbm_fire_model.joblib, models/model_metadata.json ve "
            "models/artifacts/*.png dosyaları DEĞİŞTİRİLMEDEN KORUNDU.\n"
        )
        return

    print(
        f"\n  KARAR: '{winner_rec['name']}' modeli 'mevcut_lgbm' modelini geçti "
        f"(+{winner_rec['val_pr_auc'] - mevcut_rec['val_pr_auc']:.5f} Val PR-AUC). "
        "Model, metadata ve 4 grafik güncelleniyor..."
    )

    win_model = winner_rec["model"]
    win_val_prob = winner_rec["val_prob"]
    win_test_prob = winner_rec["test_prob"]
    win_thr_info = winner_rec["thr_info"]
    thr_f1 = win_thr_info["optimal_threshold_f1"]
    thr_f2 = win_thr_info["optimal_threshold_f2"]
    selected_thr = thr_f2

    dummy_test_metrics = compute_metrics(
        y_test, y_prob=None, threshold=None, y_pred_override=np.zeros_like(y_test)
    )
    win_val_selected = compute_metrics(y_val, win_val_prob, threshold=selected_thr)
    win_test_default = winner_rec["test_default"]
    win_test_f1 = compute_metrics(y_test, win_test_prob, threshold=thr_f1)
    win_test_selected = winner_rec["test_f2"]
    base_rec = next(r for r in records if not r["is_lgbm"])

    explainer = shap.TreeExplainer(win_model)
    raw_shap = explainer.shap_values(X_test)
    shap_pos = extract_positive_shap_values(raw_shap, len(X_test), len(FEATURES))

    mean_abs_shap = np.abs(shap_pos).mean(axis=0)
    total_shap = float(mean_abs_shap.sum()) or 1.0
    shap_importance = sorted(
        [
            {
                "rank": 0,
                "feature": feat,
                "label_tr": FEATURE_LABELS_TR.get(feat, feat),
                "mean_abs_shap": round(float(val), 6),
                "share_pct": round(float(val / total_shap * 100.0), 2),
            }
            for feat, val in zip(FEATURES, mean_abs_shap)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )
    for idx, item in enumerate(shap_importance, start=1):
        item["rank"] = idx

    save_pr_curve(
        y_test,
        base_rec["test_prob"],
        base_rec["test_default"]["pr_auc"],
        win_test_prob,
        win_test_default,
        win_test_selected,
        selected_thr,
        winner_rec["name"],
        ARTIFACTS_DIR / "pr_curve_2025.png",
    )
    save_confusion_matrix(
        win_test_selected,
        selected_thr,
        winner_rec["name"],
        ARTIFACTS_DIR / "confusion_matrix_2025.png",
    )
    save_shap_plots(
        shap_pos,
        X_test,
        ARTIFACTS_DIR / "shap_summary_bar.png",
        ARTIFACTS_DIR / "shap_beeswarm.png",
    )

    joblib.dump(win_model, MODEL_PATH)
    risk_levels = build_risk_levels(selected_thr, win_val_prob)

    experiment_summary = [
        {
            "name": r["name"],
            "best_iteration": r["best_iteration"],
            "val_pr_auc": round(r["val_pr_auc"], 6),
            "test_pr_auc": r["test_f2"]["pr_auc"],
            "test_roc_auc": r["test_f2"]["roc_auc"],
            "optimal_f2_threshold": r["thr_info"]["optimal_threshold_f2"],
            "test_f2_metrics": r["test_f2"],
            "fixed_budget_threshold": round(r["budget_threshold"], 6),
            "fixed_budget_test_metrics": r["test_budget"],
        }
        for r in records
    ]

    metadata: dict[str, Any] = {
        "model_type": "LightGBMClassifier",
        "selected_candidate": winner_rec["name"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/processed/ege_yangin_dataset.csv",
        "model_path": "models/lgbm_fire_model.joblib",
        "feature_names": FEATURES,
        "excluded_columns": ["grid_lat", "grid_lon", "tarih"],
        "target_name": TARGET,
        "splits": {
            "train": train_info,
            "validation": val_info,
            "test": test_info,
        },
        "lgbm_params": {
            **winner_rec["params"],
            "best_iteration": winner_rec["best_iteration"],
            "early_stopping_metric": "average_precision",
            "early_stopping_rounds": 50,
        },
        "thresholds": {
            "default": 0.50,
            "optimal_threshold_f1": thr_f1,
            "optimal_threshold_f2": thr_f2,
            "secilen_threshold": selected_thr,
            "selection_criterion": "2024 Validation setinde F2-Score maksimizasyonu (erken uyarı için Recall öncelikli)",
            "val_best_f1_metrics": {
                "f1": win_thr_info["val_best_f1"],
                "recall": win_thr_info["val_best_f1_recall"],
                "precision": win_thr_info["val_best_f1_precision"],
            },
            "val_best_f2_metrics": {
                "f2": win_thr_info["val_best_f2"],
                "recall": win_thr_info["val_best_f2_recall"],
                "precision": win_thr_info["val_best_f2_precision"],
            },
        },
        "metrics": {
            "dummy_2025_test": dummy_test_metrics,
            "baseline_2024_val": base_rec["val_default"],
            "baseline_2025_test": base_rec["test_default"],
            "lightgbm_2024_val_default": winner_rec["val_default"],
            "lightgbm_2024_val_selected": win_val_selected,
            "lightgbm_2025_test_default": win_test_default,
            "lightgbm_2025_test_f1": win_test_f1,
            "lightgbm_2025_test_selected": win_test_selected,
        },
        "experiment_summary": experiment_summary,
        "shap_feature_importance": shap_importance,
        "risk_levels": risk_levels,
        "artifacts": {
            "pr_curve_2025": "models/artifacts/pr_curve_2025.png",
            "confusion_matrix_2025": "models/artifacts/confusion_matrix_2025.png",
            "shap_summary_bar": "models/artifacts/shap_summary_bar.png",
            "shap_beeswarm": "models/artifacts/shap_beeswarm.png",
        },
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  Güncellendi: {MODEL_PATH}, {METADATA_PATH} ve 4 SHAP/değerlendirme grafiği.\n")


if __name__ == "__main__":
    main()
