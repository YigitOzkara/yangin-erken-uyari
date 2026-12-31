"""Ege Bölgesi Orman Yangını Risk Tahmini ve Erken Uyarı Sistemi — Faz 3 FastAPI Backend.

Sağlanan endpoint'ler:
- GET  /                   : Etkileşimli web arayüzü (static/index.html)
- GET  /artifacts/*        : Faz 2'de üretilen 4 yüksek çözünürlüklü analiz grafiği
- GET  /api/live-risk      : 14 kritik Ege noktası için Open-Meteo Forecast + LightGBM + SHAP
- POST /api/simulate       : What-If senaryo simülatörü (anlık risk skoru + 13 özellik SHAP)
- GET  /api/model-info     : model_metadata.json içeriği ve /artifacts/ URL listesi
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
import shap
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
STATIC_DIR = PROJECT_ROOT / "static"
MODEL_PATH = MODELS_DIR / "lgbm_fire_model.joblib"
CALIBRATOR_PATH = MODELS_DIR / "platt_calibrator.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
SNAPSHOT_PATH = MODELS_DIR / "fallback_live_snapshot.json"

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")
CACHE_TTL_SECONDS = 7200  # 2 saat
REQUEST_TIMEOUT_SEC = 30
BACKOFF_SECONDS = [2, 5]
MAX_RETRY_AFTER_SEC = 10
RETRY_AFTER_BAIL_THRESHOLD_SEC = 15

STALE_CACHE_WARNING = (
    "Open-Meteo hız limiti nedeniyle önbellekteki son meteoroloji verisi gösteriliyor."
)
FALLBACK_SNAPSHOT_WARNING = (
    "Open-Meteo hız limiti nedeniyle son kayıtlı meteoroloji verisi gösteriliyor."
)

DAILY_RAW_COLUMNS = [
    "tarih",
    "temp_max",
    "humidity_min",
    "wind_max",
    "vpd_max",
    "soil_moisture",
    "rain_mm",
]

FORECAST_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "vapour_pressure_deficit",
    "soil_moisture_0_to_1cm",
    "soil_moisture_1_to_3cm",
    "soil_moisture_3_to_9cm",
    "precipitation",
]

SOIL_MOISTURE_CANDIDATES = [
    "soil_moisture_0_to_1cm",
    "soil_moisture_1_to_3cm",
    "soil_moisture_3_to_9cm",
    "soil_moisture_0_to_7cm",
]

DEFAULT_SOIL_MOISTURE = 0.22

FEATURE_LABELS_TR: dict[str, str] = {
    "temp_max": "Maks. Sıcaklık (°C)",
    "humidity_min": "Min. Bağıl Nem (%)",
    "wind_max": "Maks. Rüzgar (km/s)",
    "vpd_max": "Maks. VPD (kPa)",
    "soil_moisture": "Toprak Nemi (m³/m³)",
    "rain_mm": "Günlük Yağış (mm)",
    "rain_7d": "7 Günlük Yağış (mm)",
    "rain_14d": "14 Günlük Yağış (mm)",
    "rain_30d": "30 Günlük Yağış (mm)",
    "temp_mean_7d": "7G Ort. Sıcaklık (°C)",
    "dry_spell_days": "Kurak Gün Sayısı",
    "month_sin": "Mevsimsellik (Ay sin)",
    "month_cos": "Mevsimsellik (Ay cos)",
}

DAY_LABELS: dict[int, str] = {
    0: "Bugün",
    1: "+24 Saat",
    2: "+48 Saat",
}

MONITORING_POINTS: list[dict[str, Any]] = [
    {"id": "manisa_spil", "name": "Manisa Spil", "il": "Manisa", "lat": 38.55, "lon": 27.43},
    {"id": "izmir_yamanlar", "name": "İzmir Yamanlar", "il": "İzmir", "lat": 38.53, "lon": 27.17},
    {"id": "izmir_cesme", "name": "İzmir Çeşme", "il": "İzmir", "lat": 38.32, "lon": 26.37},
    {"id": "izmir_menderes", "name": "İzmir Menderes", "il": "İzmir", "lat": 38.25, "lon": 27.13},
    {"id": "izmir_seferihisar", "name": "İzmir Seferihisar", "il": "İzmir", "lat": 38.20, "lon": 26.84},
    {"id": "izmir_aliaga_foca", "name": "İzmir Aliağa/Foça", "il": "İzmir", "lat": 38.76, "lon": 26.92},
    {
        "id": "aydin_kusadasi",
        "name": "Aydın Kuşadası (Dilek Yarımadası)",
        "il": "Aydın",
        "lat": 37.68,
        "lon": 27.16,
    },
    {"id": "aydin_soke", "name": "Aydın Söke", "il": "Aydın", "lat": 37.75, "lon": 27.41},
    {"id": "mugla_marmaris", "name": "Muğla Marmaris", "il": "Muğla", "lat": 36.85, "lon": 28.27},
    {"id": "mugla_bodrum", "name": "Muğla Bodrum", "il": "Muğla", "lat": 37.04, "lon": 27.43},
    {"id": "mugla_milas", "name": "Muğla Milas", "il": "Muğla", "lat": 37.31, "lon": 27.78},
    {"id": "mugla_fethiye", "name": "Muğla Fethiye", "il": "Muğla", "lat": 36.65, "lon": 29.12},
    {"id": "denizli_honaz", "name": "Denizli Honaz", "il": "Denizli", "lat": 37.76, "lon": 29.27},
    {
        "id": "balikesir_kazdaglari",
        "name": "Balıkesir Kazdağları",
        "il": "Balıkesir",
        "lat": 39.69,
        "lon": 26.86,
    },
]

# Uygulama durumu (başlangıçta bir kez doldurulur)
APP_STATE: dict[str, Any] = {
    "model": None,
    "calibrator": None,
    "baseline_prevalence": 0.003699,
    "metadata": None,
    "explainer": None,
    "feature_names": [],
    "risk_levels": [],
    "threshold": 0.58,
}

# 30 dakikalık bellek içi Open-Meteo önbelleği
_CACHE_LOCK = threading.Lock()
_FORECAST_CACHE: dict[str, Any] = {
    "fetched_at_ts": 0.0,
    "updated_at": None,
    "point_frames": None,  # dict[point_id, pd.DataFrame]
}


class SimulateRequest(BaseModel):
    temp_max: float = Field(..., ge=-10.0, le=55.0)
    humidity_min: float = Field(..., ge=1.0, le=100.0)
    wind_max: float = Field(..., ge=0.0, le=150.0)
    vpd_max: float = Field(..., ge=0.0, le=12.0)
    soil_moisture: float = Field(..., ge=0.0, le=0.65)
    rain_mm: float = Field(default=0.0, ge=0.0, le=300.0)
    rain_7d: float = Field(..., ge=0.0, le=500.0)
    rain_14d: float | None = Field(default=None, ge=0.0, le=800.0)
    rain_30d: float = Field(..., ge=0.0, le=1200.0)
    temp_mean_7d: float | None = Field(default=None, ge=-10.0, le=55.0)
    dry_spell_days: int = Field(..., ge=0, le=180)
    month: int = Field(..., ge=1, le=12)


@asynccontextmanager
async def lifespan(_: FastAPI):
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    calibrator = joblib.load(CALIBRATOR_PATH)
    explainer = shap.TreeExplainer(model)
    cal_meta = metadata.get("calibration", {})

    APP_STATE["model"] = model
    APP_STATE["calibrator"] = calibrator
    APP_STATE["baseline_prevalence"] = float(cal_meta.get("baseline_prevalence_2025", 0.003699))
    APP_STATE["metadata"] = metadata
    APP_STATE["explainer"] = explainer
    APP_STATE["feature_names"] = metadata["feature_names"]
    APP_STATE["risk_levels"] = metadata["risk_levels"]
    APP_STATE["threshold"] = float(metadata["thresholds"]["secilen_threshold"])
    yield


app = FastAPI(
    title="Ege Bölgesi Orman Yangını Risk Tahmini ve Erken Uyarı API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if ARTIFACTS_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def extract_positive_shap(raw_shap: Any, n_samples: int, n_features: int) -> np.ndarray:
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
            f"Beklenmeyen SHAP boyutu: {arr.shape}, beklenen: ({n_samples}, {n_features})"
        )
    return arr


def classify_risk(prob: float) -> dict[str, Any]:
    risk_levels: list[dict[str, Any]] = APP_STATE["risk_levels"]
    for idx, band in enumerate(risk_levels):
        is_last = idx == len(risk_levels) - 1
        if (band["min_prob"] <= prob < band["max_prob"]) or (
            is_last and prob >= band["min_prob"]
        ):
            return {
                "risk_level": band["level"],
                "color": band["color"],
                "action": band["action"],
                "range_label": band["range_label"],
                "alarm_active": band["level"] in {"Yüksek", "Kritik"},
            }
    last = risk_levels[-1]
    return {
        "risk_level": last["level"],
        "color": last["color"],
        "action": last["action"],
        "range_label": last["range_label"],
        "alarm_active": True,
    }


def format_shap_factors(
    feature_row: pd.Series, shap_row: np.ndarray, top_k: int | None = None
) -> list[dict[str, Any]]:
    feature_names: list[str] = APP_STATE["feature_names"]
    factors = []
    for feat, s_val in zip(feature_names, shap_row):
        val = float(feature_row[feat])
        s_float = float(s_val)
        factors.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS_TR.get(feat, feat),
                "value": round(val, 4),
                "shap_value": round(s_float, 5),
                "abs_shap": abs(s_float),
                "direction": "artirici" if s_float >= 0 else "azaltici",
            }
        )
    factors.sort(key=lambda item: item["abs_shap"], reverse=True)
    if top_k is not None:
        factors = factors[:top_k]
    for item in factors:
        item.pop("abs_shap", None)
    return factors


def _aggregate_daily_from_hourly(hourly_dict: dict[str, Any]) -> pd.DataFrame:
    hourly_df = pd.DataFrame(hourly_dict)
    hourly_df["tarih"] = hourly_df["time"].astype(str).str.slice(0, 10)

    # Forecast API'de mevcut olan toprak nemi katmanlarını güvenli biçimde birleştir
    available_soil_cols = [c for c in SOIL_MOISTURE_CANDIDATES if c in hourly_df.columns]
    if available_soil_cols:
        soil_frame = hourly_df[available_soil_cols].apply(pd.to_numeric, errors="coerce")
        hourly_df["soil_moisture_combined"] = soil_frame.mean(axis=1)
        if hourly_df["soil_moisture_combined"].isna().all():
            hourly_df["soil_moisture_combined"] = DEFAULT_SOIL_MOISTURE
        else:
            hourly_df["soil_moisture_combined"] = hourly_df["soil_moisture_combined"].fillna(
                float(hourly_df["soil_moisture_combined"].median())
            )
    else:
        hourly_df["soil_moisture_combined"] = DEFAULT_SOIL_MOISTURE

    for col in [
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "vapour_pressure_deficit",
        "precipitation",
    ]:
        hourly_df[col] = pd.to_numeric(hourly_df[col], errors="coerce")

    daily = (
        hourly_df.groupby("tarih", as_index=False)
        .agg(
            temp_max=("temperature_2m", "max"),
            humidity_min=("relative_humidity_2m", "min"),
            wind_max=("wind_speed_10m", "max"),
            vpd_max=("vapour_pressure_deficit", "max"),
            soil_moisture=("soil_moisture_combined", "mean"),
            rain_mm=("precipitation", "sum"),
        )
        .sort_values("tarih")
        .reset_index(drop=True)
    )
    daily["rain_mm"] = daily["rain_mm"].round(4)

    # Eksik değer ihtimaline karşı ileri/geri doldurma
    numeric_cols = [
        "temp_max",
        "humidity_min",
        "wind_max",
        "vpd_max",
        "soil_moisture",
        "rain_mm",
    ]
    daily[numeric_cols] = daily[numeric_cols].ffill().bfill()
    daily["soil_moisture"] = daily["soil_moisture"].fillna(DEFAULT_SOIL_MOISTURE)
    daily["rain_mm"] = daily["rain_mm"].fillna(0.0)
    return daily[DAILY_RAW_COLUMNS].copy()


def _add_rolling_features(daily_raw: pd.DataFrame) -> pd.DataFrame:
    daily = daily_raw.sort_values("tarih").reset_index(drop=True).copy()
    numeric_cols = [
        "temp_max",
        "humidity_min",
        "wind_max",
        "vpd_max",
        "soil_moisture",
        "rain_mm",
    ]
    for col in numeric_cols:
        daily[col] = pd.to_numeric(daily[col], errors="coerce")
    daily[numeric_cols] = daily[numeric_cols].ffill().bfill()
    daily["soil_moisture"] = daily["soil_moisture"].fillna(DEFAULT_SOIL_MOISTURE)
    daily["rain_mm"] = daily["rain_mm"].fillna(0.0)

    # Faz 1 ile birebir aynı feature engineering
    daily["rain_7d"] = daily["rain_mm"].rolling(window=7, min_periods=1).sum()
    daily["rain_14d"] = daily["rain_mm"].rolling(window=14, min_periods=1).sum()
    daily["rain_30d"] = daily["rain_mm"].rolling(window=30, min_periods=1).sum()
    daily["temp_mean_7d"] = daily["temp_max"].rolling(window=7, min_periods=1).mean()

    is_dry = daily["rain_mm"] < 1.0
    dry_groups = (~is_dry).cumsum()
    daily["dry_spell_days"] = is_dry.groupby(dry_groups).cumsum().astype(int)

    month = pd.to_datetime(daily["tarih"]).dt.month
    daily["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    daily["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    return daily


def _save_fallback_snapshot(
    daily_raw_by_point: dict[str, pd.DataFrame], updated_at: str
) -> None:
    """Başarılı canlı çekimi diske atomik olarak yedek snapshot olarak yazar."""
    try:
        points_payload: dict[str, Any] = {}
        for point in MONITORING_POINTS:
            df_raw = daily_raw_by_point[point["id"]][DAILY_RAW_COLUMNS].copy()
            for col in ("temp_max", "humidity_min", "wind_max", "vpd_max", "rain_mm"):
                df_raw[col] = df_raw[col].round(3)
            df_raw["soil_moisture"] = df_raw["soil_moisture"].round(4)
            points_payload[point["id"]] = {
                "name": point["name"],
                "il": point["il"],
                "lat": point["lat"],
                "lon": point["lon"],
                "daily": df_raw.to_dict(orient="records"),
            }
        snapshot = {
            "updated_at": updated_at,
            "points": points_payload,
        }
        tmp_path = SNAPSHOT_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, SNAPSHOT_PATH)
    except OSError:
        # Snapshot yazılamasa da canlı yanıtı bozma
        pass


def _load_fallback_snapshot() -> tuple[dict[str, pd.DataFrame], str] | None:
    """Disk yedek snapshot'ını okuyup 0/+24/+48 saat özniteliklerini hesaplar."""
    if not SNAPSHOT_PATH.exists():
        return None
    try:
        snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        points_data = snapshot.get("points", {})
        point_frames: dict[str, pd.DataFrame] = {}
        for point in MONITORING_POINTS:
            entry = points_data.get(point["id"])
            if not entry or not entry.get("daily"):
                return None
            df_raw = pd.DataFrame(entry["daily"])[DAILY_RAW_COLUMNS]
            point_frames[point["id"]] = _add_rolling_features(df_raw)
        updated_at = str(snapshot.get("updated_at") or datetime.now(ISTANBUL_TZ).isoformat())
        return point_frames, updated_at
    except Exception:
        return None


def _parse_retry_after_seconds(response: Any) -> float | None:
    if response is None or not hasattr(response, "headers"):
        return None
    raw_val = response.headers.get("Retry-After")
    if raw_val is None:
        return None
    try:
        return float(str(raw_val).strip())
    except ValueError:
        return None


def _fetch_all_points_forecast() -> tuple[dict[str, pd.DataFrame], str]:
    """14 nokta için Open-Meteo Forecast API'ye TEK toplu (batch) GET isteği atar."""
    params = {
        "latitude": ",".join(f"{p['lat']:.4f}" for p in MONITORING_POINTS),
        "longitude": ",".join(f"{p['lon']:.4f}" for p in MONITORING_POINTS),
        "hourly": ",".join(FORECAST_HOURLY_VARS),
        "past_days": 35,
        "forecast_days": 3,
        "timezone": "Europe/Istanbul",
    }

    last_error: Exception | None = None
    payload: Any = None
    for attempt in range(len(BACKOFF_SECONDS) + 1):
        try:
            resp = requests.get(
                OPEN_METEO_FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT_SEC
            )
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            payload = resp.json()
            break
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.HTTPError,
        ) as exc:
            last_error = exc
            if attempt >= len(BACKOFF_SECONDS):
                raise RuntimeError(
                    f"Open-Meteo Forecast API verisi alınamadı: {exc}"
                ) from exc

            retry_after = (
                _parse_retry_after_seconds(exc.response)
                if isinstance(exc, requests.HTTPError)
                else None
            )
            if retry_after is not None and retry_after > RETRY_AFTER_BAIL_THRESHOLD_SEC:
                # Uzun Retry-After durumunda Render isteğini bekletmeden fallback'e geç
                raise RuntimeError(
                    f"Open-Meteo hız limiti (Retry-After: {retry_after:.0f}s): {exc}"
                ) from exc

            wait_sec = float(BACKOFF_SECONDS[attempt])
            if retry_after is not None and retry_after > 0:
                wait_sec = min(max(wait_sec, retry_after), float(MAX_RETRY_AFTER_SEC))
            time.sleep(wait_sec)

    if payload is None:
        raise RuntimeError(f"Open-Meteo Forecast API boş yanıt döndürdü: {last_error}")

    # Open-Meteo çoklu koordinatta list, tek koordinatta dict döndürür
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(MONITORING_POINTS):
        raise RuntimeError(
            f"Open-Meteo beklenen nokta sayısı ({len(MONITORING_POINTS)}) yerine {len(items)} döndürdü."
        )

    daily_raw_by_point: dict[str, pd.DataFrame] = {}
    point_frames: dict[str, pd.DataFrame] = {}
    for point, item in zip(MONITORING_POINTS, items):
        hourly_data = item.get("hourly")
        if not hourly_data or "time" not in hourly_data:
            raise RuntimeError(f"{point['name']} için saatlik Open-Meteo verisi eksik.")
        daily_raw = _aggregate_daily_from_hourly(hourly_data)
        daily_raw_by_point[point["id"]] = daily_raw
        point_frames[point["id"]] = _add_rolling_features(daily_raw)

    updated_at = datetime.now(ISTANBUL_TZ).isoformat()
    _save_fallback_snapshot(daily_raw_by_point, updated_at)
    return point_frames, updated_at


def get_forecast_frames(
    force_refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], str, bool, str, str | None]:
    """4 kademeli veri kaynağı: cache -> live -> stale_cache -> fallback_snapshot."""
    now_ts = time.time()
    with _CACHE_LOCK:
        cache_age = now_ts - float(_FORECAST_CACHE["fetched_at_ts"])
        has_any_cache = _FORECAST_CACHE["point_frames"] is not None
        has_fresh_cache = has_any_cache and cache_age < CACHE_TTL_SECONDS
        if has_fresh_cache and not force_refresh:
            return (
                _FORECAST_CACHE["point_frames"],
                _FORECAST_CACHE["updated_at"],
                True,
                "cache",
                None,
            )

    try:
        point_frames, updated_at = _fetch_all_points_forecast()
        with _CACHE_LOCK:
            _FORECAST_CACHE["fetched_at_ts"] = time.time()
            _FORECAST_CACHE["updated_at"] = updated_at
            _FORECAST_CACHE["point_frames"] = point_frames
        return point_frames, updated_at, False, "live", None
    except Exception as exc:
        with _CACHE_LOCK:
            if _FORECAST_CACHE["point_frames"] is not None:
                return (
                    _FORECAST_CACHE["point_frames"],
                    _FORECAST_CACHE["updated_at"],
                    True,
                    "stale_cache",
                    STALE_CACHE_WARNING,
                )

        fallback = _load_fallback_snapshot()
        if fallback is not None:
            fb_frames, fb_updated_at = fallback
            return (
                fb_frames,
                fb_updated_at,
                True,
                "fallback_snapshot",
                FALLBACK_SNAPSHOT_WARNING,
            )

        raise HTTPException(
            status_code=502,
            detail=f"Open-Meteo Forecast API verisi alınamadı ve yedek snapshot bulunamadı: {exc}",
        ) from exc


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html bulunamadı.")
    return FileResponse(str(index_path))


def compute_calibration_fields(X_df: pd.DataFrame) -> list[dict[str, float]]:
    logits = np.asarray(APP_STATE["model"].predict(X_df, raw_score=True)).reshape(-1, 1)
    cal_probs = APP_STATE["calibrator"].predict_proba(logits)[:, 1]
    base_prev = float(APP_STATE["baseline_prevalence"]) or 0.003699
    return [
        {
            "calibrated_prob_pct": round(float(p) * 100.0, 2),
            "relative_risk": round(float(p) / base_prev, 1),
        }
        for p in cal_probs
    ]


@app.get("/api/model-info")
def get_model_info() -> dict[str, Any]:
    metadata: dict[str, Any] = dict(APP_STATE["metadata"])
    metadata["artifact_urls"] = {
        "pr_curve_2025": "/artifacts/pr_curve_2025.png",
        "confusion_matrix_2025": "/artifacts/confusion_matrix_2025.png",
        "shap_summary_bar": "/artifacts/shap_summary_bar.png",
        "shap_beeswarm": "/artifacts/shap_beeswarm.png",
        "calibration_curve_2025": "/artifacts/calibration_curve_2025.png",
    }
    metadata["monitoring_points_count"] = len(MONITORING_POINTS)
    return metadata


@app.get("/api/live-risk")
def get_live_risk(
    day_offset: int = Query(default=0, ge=0, le=2),
    force_refresh: bool = Query(default=False),
) -> dict[str, Any]:
    point_frames, updated_at, from_cache, source, warning = get_forecast_frames(
        force_refresh=force_refresh
    )
    feature_names: list[str] = APP_STATE["feature_names"]
    model = APP_STATE["model"]
    explainer = APP_STATE["explainer"]

    desired_date = (datetime.now(ISTANBUL_TZ).date() + timedelta(days=day_offset)).strftime(
        "%Y-%m-%d"
    )
    selected_rows: list[pd.Series] = []
    actual_dates: list[str] = []

    for point in MONITORING_POINTS:
        df_pt = point_frames[point["id"]]
        match = df_pt[df_pt["tarih"] == desired_date]
        if len(match) > 0:
            row = match.iloc[0]
        else:
            fallback_idx = max(0, min(len(df_pt) - 1, len(df_pt) - 3 + day_offset))
            row = df_pt.iloc[fallback_idx]
        selected_rows.append(row)
        actual_dates.append(str(row["tarih"]))

    X_live = pd.DataFrame([row[feature_names].to_dict() for row in selected_rows])[feature_names]
    probs = model.predict_proba(X_live)[:, 1]
    cal_fields = compute_calibration_fields(X_live)
    raw_shap = explainer.shap_values(X_live)
    shap_pos = extract_positive_shap(raw_shap, len(X_live), len(feature_names))

    results: list[dict[str, Any]] = []
    level_counts = {"Düşük": 0, "Orta": 0, "Yüksek": 0, "Kritik": 0}

    for idx, point in enumerate(MONITORING_POINTS):
        prob = float(probs[idx])
        risk_score = round(prob * 100.0, 1)
        band = classify_risk(prob)
        level_counts[band["risk_level"]] = level_counts.get(band["risk_level"], 0) + 1
        row = selected_rows[idx]

        results.append(
            {
                "id": point["id"],
                "name": point["name"],
                "il": point["il"],
                "lat": point["lat"],
                "lon": point["lon"],
                "date": actual_dates[idx],
                "probability": round(prob, 4),
                "risk_score": risk_score,
                "calibrated_prob_pct": cal_fields[idx]["calibrated_prob_pct"],
                "relative_risk": cal_fields[idx]["relative_risk"],
                "risk_level": band["risk_level"],
                "color": band["color"],
                "action": band["action"],
                "alarm_active": band["alarm_active"],
                "weather": {
                    "temp_max": round(float(row["temp_max"]), 1),
                    "humidity_min": round(float(row["humidity_min"]), 1),
                    "wind_max": round(float(row["wind_max"]), 1),
                    "vpd_max": round(float(row["vpd_max"]), 2),
                    "soil_moisture": round(float(row["soil_moisture"]), 3),
                    "rain_mm": round(float(row["rain_mm"]), 1),
                    "rain_7d": round(float(row["rain_7d"]), 1),
                    "rain_14d": round(float(row["rain_14d"]), 1),
                    "rain_30d": round(float(row["rain_30d"]), 1),
                    "temp_mean_7d": round(float(row["temp_mean_7d"]), 1),
                    "dry_spell_days": int(row["dry_spell_days"]),
                },
                "top_shap": format_shap_factors(X_live.iloc[idx], shap_pos[idx], top_k=6),
            }
        )

    results_sorted = sorted(results, key=lambda r: r["probability"], reverse=True)
    highest = results_sorted[0]
    alarm_count = level_counts["Yüksek"] + level_counts["Kritik"]
    avg_score = round(float(np.mean([r["risk_score"] for r in results])), 1)

    return {
        "day_offset": day_offset,
        "day_label": DAY_LABELS.get(day_offset, f"+{day_offset} Gün"),
        "target_date": actual_dates[0],
        "updated_at": updated_at,
        "from_cache": from_cache,
        "source": source,
        "warning": warning,
        "cache_ttl_minutes": CACHE_TTL_SECONDS // 60,
        "threshold": APP_STATE["threshold"],
        "summary": {
            "total_points": len(results),
            "highest_point_id": highest["id"],
            "highest_point_name": highest["name"],
            "highest_risk_score": highest["risk_score"],
            "highest_risk_level": highest["risk_level"],
            "alarm_count": alarm_count,
            "avg_risk_score": avg_score,
            "level_counts": level_counts,
        },
        "points": results,
    }


@app.post("/api/simulate")
def simulate_risk(payload: SimulateRequest) -> dict[str, Any]:
    feature_names: list[str] = APP_STATE["feature_names"]
    model = APP_STATE["model"]
    explainer = APP_STATE["explainer"]

    rain_30d = max(float(payload.rain_30d), float(payload.rain_7d))
    if payload.rain_14d is not None:
        rain_14d = float(payload.rain_14d)
    else:
        rain_14d = round(min(rain_30d, payload.rain_7d + (rain_30d - payload.rain_7d) * 0.35), 2)

    temp_mean_7d = (
        float(payload.temp_mean_7d)
        if payload.temp_mean_7d is not None
        else round(payload.temp_max - 1.0, 2)
    )

    month_sin = float(np.sin(2.0 * np.pi * payload.month / 12.0))
    month_cos = float(np.cos(2.0 * np.pi * payload.month / 12.0))

    feature_values = {
        "temp_max": float(payload.temp_max),
        "humidity_min": float(payload.humidity_min),
        "wind_max": float(payload.wind_max),
        "vpd_max": float(payload.vpd_max),
        "soil_moisture": float(payload.soil_moisture),
        "rain_mm": float(payload.rain_mm),
        "rain_7d": float(payload.rain_7d),
        "rain_14d": float(rain_14d),
        "rain_30d": float(rain_30d),
        "temp_mean_7d": float(temp_mean_7d),
        "dry_spell_days": int(payload.dry_spell_days),
        "month_sin": month_sin,
        "month_cos": month_cos,
    }

    X_sim = pd.DataFrame([feature_values])[feature_names]
    prob = float(model.predict_proba(X_sim)[0, 1])
    cal_field = compute_calibration_fields(X_sim)[0]
    risk_score = round(prob * 100.0, 1)
    band = classify_risk(prob)

    raw_shap = explainer.shap_values(X_sim)
    shap_pos = extract_positive_shap(raw_shap, 1, len(feature_names))
    all_shap = format_shap_factors(X_sim.iloc[0], shap_pos[0], top_k=None)

    return {
        "probability": round(prob, 4),
        "risk_score": risk_score,
        "calibrated_prob_pct": cal_field["calibrated_prob_pct"],
        "relative_risk": cal_field["relative_risk"],
        "risk_level": band["risk_level"],
        "color": band["color"],
        "action": band["action"],
        "alarm_active": band["alarm_active"],
        "threshold": APP_STATE["threshold"],
        "month": payload.month,
        "derived_features": {
            "rain_14d": round(rain_14d, 2),
            "temp_mean_7d": round(temp_mean_7d, 2),
            "month_sin": round(month_sin, 4),
            "month_cos": round(month_cos, 4),
        },
        "shap_factors": all_shap,
    }
