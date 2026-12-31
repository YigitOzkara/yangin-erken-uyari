"""Ege Bölgesi Orman Yangını Risk Tahmini — Platt Scaling (Sigmoid) Olasılık Kalibrasyonu.

Bu script mevcut models/lgbm_fire_model.joblib modelini ve 4 kademeli risk bantlarını
BOZMADAN, raw margin (log-odds) üzerinden Platt Scaling uygular:
- Kalibratör (LogisticRegression(C=1e6, solver="lbfgs")) SADECE 2024 Validation setinde fit edilir.
- 2025 Test setinde Ham vs Kalibre Brier Score, Log-Loss, ECE, Ortalama Olasılık,
  ROC-AUC ve PR-AUC karşılaştırılır.
- Kalibratör models/platt_calibrator.joblib olarak kaydedilir.
- models/artifacts/calibration_curve_2025.png Reliability Diagram grafiği oluşturulur.
- models/model_metadata.json mevcut alanlar korunarak "calibration" bloğuyla güncellenir.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "ege_yangin_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
MODEL_PATH = MODELS_DIR / "lgbm_fire_model.joblib"
CALIBRATOR_PATH = MODELS_DIR / "platt_calibrator.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
CURVE_PATH = ARTIFACTS_DIR / "calibration_curve_2025.png"
TARGET = "yangin"


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Eşit genişlikli bin'lerle Expected Calibration Error (ECE) hesaplar."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=False)
    n_total = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        bin_acc = float(y_true[mask].mean())
        bin_conf = float(y_prob[mask].mean())
        ece += (float(mask.sum()) / n_total) * abs(bin_acc - bin_conf)
    return ece


def save_reliability_diagram(
    y_test: np.ndarray,
    raw_prob: np.ndarray,
    cal_prob: np.ndarray,
    metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """2 panelli Türkçe Reliability Diagram (Genel 0–1 ve Yakınlaştırılmış Kalibreli ölçek)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))

    # --- Sol panel: Genel ölçek (0–1) Ham vs Kalibreli ---
    ax0 = axes[0]
    frac_raw, mean_raw = calibration_curve(y_test, raw_prob, n_bins=10, strategy="uniform")
    frac_cal_u, mean_cal_u = calibration_curve(y_test, cal_prob, n_bins=10, strategy="quantile")

    ax0.plot([0, 1], [0, 1], linestyle="--", color="#475569", linewidth=1.6, label="Mükemmel Kalibrasyon (y = x)")
    ax0.plot(
        mean_raw,
        frac_raw,
        marker="s",
        linewidth=2.2,
        markersize=6.5,
        color="#d84315",
        label=f"Ham LightGBM (Brier={metrics['raw_brier']:.5f})",
    )
    ax0.plot(
        mean_cal_u,
        frac_cal_u,
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        color="#0284c7",
        label=f"Platt Kalibreli (Brier={metrics['calibrated_brier']:.5f})",
    )

    summary_text = (
        f"2025 Test Özeti (n={len(y_test):,})\n"
        f"Gerçek oran: %{metrics['baseline_prevalence_2025']*100:.2f}\n"
        f"Ham Brier: {metrics['raw_brier']:.5f}\n"
        f"Kal. Brier: {metrics['calibrated_brier']:.5f} (-%{metrics['brier_improvement_pct']:.1f})\n"
        f"Ham Log-Loss: {metrics['raw_logloss']:.4f}\n"
        f"Kal. Log-Loss: {metrics['calibrated_logloss']:.4f} (-%{metrics['logloss_improvement_pct']:.1f})\n"
        f"Ham ECE: {metrics['raw_ece']:.4f} → Kal. ECE: {metrics['calibrated_ece']:.4f}"
    )
    ax0.text(
        0.04,
        0.60,
        summary_text,
        transform=ax0.transAxes,
        fontsize=8.6,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
    )

    ax0.set_title("Genel Ölçek (0–1): Ham vs Platt Kalibreli", fontsize=12, fontweight="bold", pad=10)
    ax0.set_xlabel("Ortalama Tahmin Edilen Olasılık", fontsize=10.5)
    ax0.set_ylabel("Gerçekleşen Yangın Oranı", fontsize=10.5)
    ax0.set_xlim(-0.02, 1.02)
    ax0.set_ylim(-0.02, 1.02)
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper left", fontsize=8.8, frameon=True)

    # --- Sağ panel: Yakınlaştırılmış görünüm (nadir olay aralığı, quantile 10 bin) ---
    ax1 = axes[1]
    frac_cal_q, mean_cal_q = calibration_curve(y_test, cal_prob, n_bins=10, strategy="quantile")
    axis_max = max(0.025, float(max(mean_cal_q.max(), frac_cal_q.max())) * 1.18)

    ax1.plot(
        [0, axis_max],
        [0, axis_max],
        linestyle="--",
        color="#475569",
        linewidth=1.6,
        label="Mükemmel Kalibrasyon (y = x)",
    )
    ax1.plot(
        mean_cal_q * 100.0,
        frac_cal_q * 100.0,
        marker="o",
        linewidth=2.3,
        markersize=7.0,
        color="#0284c7",
        label="Platt Kalibreli (10 Eşit Frekanslı Grup)",
    )
    # Diyagonal referans yüzde cinsinden doğru çizilsin
    ax1.lines[0].set_data([0, axis_max * 100.0], [0, axis_max * 100.0])

    ax1.axhline(
        metrics["baseline_prevalence_2025"] * 100.0,
        color="#16a34a",
        linestyle=":",
        linewidth=1.5,
        label=f"2025 Ortalama Oran (%{metrics['baseline_prevalence_2025']*100:.2f})",
    )

    ax1.set_title(
        "Yakınlaştırılmış Görünüm: Nadir Olay Kalibrasyonu (%)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Ortalama Kalibre Tahmin Olasılığı (%)", fontsize=10.5)
    ax1.set_ylabel("Gerçekleşen Yangın Oranı (%)", fontsize=10.5)
    ax1.set_xlim(0.0, axis_max * 100.0)
    ax1.set_ylim(0.0, axis_max * 100.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.suptitle(
        "2025 Final Test Seti — Olasılık Kalibrasyonu (Reliability Diagram, Platt Scaling)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    features: list[str] = metadata["feature_names"]

    df = pd.read_csv(DATASET_PATH)
    df["tarih"] = pd.to_datetime(df["tarih"])
    val_df = df[df["tarih"].dt.year == 2024].copy()
    test_df = df[df["tarih"].dt.year == 2025].copy()

    X_val, y_val = val_df[features], val_df[TARGET].astype(int).to_numpy()
    X_test, y_test = test_df[features], test_df[TARGET].astype(int).to_numpy()

    # Mevcut LightGBM modelini salt-okunur yükle (üzerine yazılmaz)
    model = joblib.load(MODEL_PATH)

    # Raw margin (log-odds) üzerinden Platt Scaling (SADECE 2024 Val üzerinde fit)
    val_logits = np.asarray(model.predict(X_val, raw_score=True)).reshape(-1, 1)
    test_logits = np.asarray(model.predict(X_test, raw_score=True)).reshape(-1, 1)

    calibrator = LogisticRegression(C=1e6, solver="lbfgs")
    calibrator.fit(val_logits, y_val)

    raw_prob_test = model.predict_proba(X_test)[:, 1]
    cal_prob_test = calibrator.predict_proba(test_logits)[:, 1]

    prevalence_2025 = float(y_test.mean())
    raw_brier = float(brier_score_loss(y_test, raw_prob_test))
    cal_brier = float(brier_score_loss(y_test, cal_prob_test))
    raw_ll = float(log_loss(y_test, raw_prob_test))
    cal_ll = float(log_loss(y_test, cal_prob_test))
    raw_ece = expected_calibration_error(y_test, raw_prob_test, n_bins=10)
    cal_ece = expected_calibration_error(y_test, cal_prob_test, n_bins=10)
    raw_mean = float(raw_prob_test.mean())
    cal_mean = float(cal_prob_test.mean())
    raw_roc = float(roc_auc_score(y_test, raw_prob_test))
    cal_roc = float(roc_auc_score(y_test, cal_prob_test))
    raw_pr = float(average_precision_score(y_test, raw_prob_test))
    cal_pr = float(average_precision_score(y_test, cal_prob_test))

    # Monoton dönüşüm olduğundan sıralama metrikleri değişmemeli
    assert np.isclose(raw_roc, cal_roc, atol=1e-10), f"ROC-AUC değişti: {raw_roc} vs {cal_roc}"
    assert np.isclose(raw_pr, cal_pr, atol=1e-10), f"PR-AUC değişti: {raw_pr} vs {cal_pr}"

    brier_imp = (raw_brier - cal_brier) / raw_brier * 100.0
    ll_imp = (raw_ll - cal_ll) / raw_ll * 100.0

    print("=" * 78)
    print("PLATT SCALING (SIGMOID) OLASILIK KALİBRASYONU — 2024 VAL -> 2025 TEST")
    print("=" * 78)
    print(f"  Fit verisi: 2024 Validation (n={len(y_val):,}, yangın={int(y_val.sum())})")
    print(f"  Test verisi: 2025 Final Test (n={len(y_test):,}, yangın={int(y_test.sum())}, gerçek oran=%{prevalence_2025*100:.4f})")
    print(f"  Platt parametreleri: coef={float(calibrator.coef_[0, 0]):.6f}, intercept={float(calibrator.intercept_[0]):.6f}\n")

    print(f"{'Metrik':<30} {'Ham LightGBM':>15} {'Platt Kalibreli':>16} {'Değişim':>14}")
    print("-" * 78)
    print(f"{'Brier Score (↓ iyi)':<30} {raw_brier:>15.6f} {cal_brier:>16.6f} {-brier_imp:>13.1f}%")
    print(f"{'Log-Loss (↓ iyi)':<30} {raw_ll:>15.6f} {cal_ll:>16.6f} {-ll_imp:>13.1f}%")
    print(f"{'ECE (10-bin, ↓ iyi)':<30} {raw_ece:>15.6f} {cal_ece:>16.6f} {cal_ece - raw_ece:>+14.6f}")
    print(f"{'Ortalama Tahmin Olasılığı':<30} {raw_mean*100:>14.4f}% {cal_mean*100:>15.4f}% {(cal_mean - raw_mean)*100:>+13.4f}p")
    print(f"{'ROC-AUC (değişmemeli)':<30} {raw_roc:>15.6f} {cal_roc:>16.6f} {cal_roc - raw_roc:>+14.6f}")
    print(f"{'PR-AUC (değişmemeli)':<30} {raw_pr:>15.6f} {cal_pr:>16.6f} {cal_pr - raw_pr:>+14.6f}")
    print(f"\n  Kalibre 2025 olasılık aralığı: [%{cal_prob_test.min()*100:.4f}, %{cal_prob_test.max()*100:.2f}] (gerçek oran: %{prevalence_2025*100:.2f})")

    joblib.dump(calibrator, CALIBRATOR_PATH)

    calibration_block: dict[str, Any] = {
        "method": "Platt Scaling (2024 Val)",
        "calibrator_path": "models/platt_calibrator.joblib",
        "platt_coef": round(float(calibrator.coef_[0, 0]), 6),
        "platt_intercept": round(float(calibrator.intercept_[0]), 6),
        "baseline_prevalence_2025": round(prevalence_2025, 6),
        "raw_brier": round(raw_brier, 6),
        "calibrated_brier": round(cal_brier, 6),
        "brier_improvement_pct": round(brier_imp, 2),
        "raw_logloss": round(raw_ll, 6),
        "calibrated_logloss": round(cal_ll, 6),
        "logloss_improvement_pct": round(ll_imp, 2),
        "raw_ece": round(raw_ece, 6),
        "calibrated_ece": round(cal_ece, 6),
        "raw_mean_prob": round(raw_mean, 6),
        "calibrated_mean_prob": round(cal_mean, 6),
        "raw_roc_auc": round(raw_roc, 6),
        "calibrated_roc_auc": round(cal_roc, 6),
        "raw_pr_auc": round(raw_pr, 6),
        "calibrated_pr_auc": round(cal_pr, 6),
        "curve_url": "/artifacts/calibration_curve_2025.png",
    }

    save_reliability_diagram(y_test, raw_prob_test, cal_prob_test, calibration_block, CURVE_PATH)

    # Mevcut tüm alanları (model, risk_levels, thresholds, metrics, shap) koru
    metadata["calibration"] = calibration_block
    artifacts_dict = dict(metadata.get("artifacts", {}))
    artifacts_dict["calibration_curve_2025"] = "models/artifacts/calibration_curve_2025.png"
    metadata["artifacts"] = artifacts_dict

    METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n  Kaydedildi: {CALIBRATOR_PATH}")
    print(f"  Kaydedildi: {CURVE_PATH}")
    print(f"  Güncellendi: {METADATA_PATH} (risk bantları ve mevcut metrikler korundu)\n")


if __name__ == "__main__":
    main()
