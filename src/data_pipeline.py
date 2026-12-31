"""Ege Bölgesi Orman Yangını Risk Tahmini ve Erken Uyarı Sistemi — Faz 1 Veri Boru Hattı.

Bu script:
1. data/raw/ altındaki 2019–2025 NASA FIRMS *Turkey*.csv dosyalarını birleştirir.
2. Ege Bölgesi ve gürültü filtrelerini uygulayarak temizleme hunisini raporlar.
3. 0.1° grid bazında tekilleştirme yapıp en çok yangın günü görülen ilk 40 gridi seçer.
4. Her grid için Open-Meteo Archive API'den 2018-12-01..2025-12-31 saatlik veriyi çekip
   günlük özet olarak data/cache/grid_{lat}_{lon}.csv dosyasına önbellekler.
5. Rolling ve mevsimsellik özniteliklerini üretir, 2019–2025 FIRMS etiketleriyle birleştirir.
6. Final veri setini data/processed/ege_yangin_dataset.csv olarak kaydeder ve özet rapor basar.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_PATH = PROCESSED_DIR / "ege_yangin_dataset.csv"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
FETCH_START_DATE = "2018-12-01"
FETCH_END_DATE = "2025-12-31"
FINAL_START_DATE = "2019-01-01"
FINAL_END_DATE = "2025-12-31"

LAT_MIN, LAT_MAX = 36.5, 39.8
LON_MIN, LON_MAX = 26.0, 29.5
MIN_FRP = 10.0
TOP_N_GRIDS = 40

REQUEST_DELAY_SEC = 1.5
REQUEST_TIMEOUT_SEC = 60
BACKOFF_SECONDS = [5, 15, 30]

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "vapour_pressure_deficit",
    "soil_moisture_0_to_7cm",
    "precipitation",
]

CACHE_COLUMNS = [
    "grid_lat",
    "grid_lon",
    "tarih",
    "temp_max",
    "humidity_min",
    "wind_max",
    "vpd_max",
    "soil_moisture",
    "rain_mm",
]

FEATURE_COLUMNS = [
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

FINAL_COLUMNS = ["grid_lat", "grid_lon", "tarih", *FEATURE_COLUMNS, "yangin"]


def ensure_directories() -> None:
    """Gerekli proje klasörlerinin mevcut olmasını sağlar."""
    for directory in (RAW_DIR, CACHE_DIR, PROCESSED_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_firms_data() -> pd.DataFrame:
    """data/raw/ içindeki tüm *Turkey*.csv dosyalarını okuyup birleştirir."""
    csv_files = sorted(RAW_DIR.glob("*Turkey*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"{RAW_DIR} dizininde '*Turkey*.csv' desenine uyan dosya bulunamadı."
        )

    print("=" * 72)
    print("ADIM 1: NASA FIRMS HAM VERİ DOSYALARI OKUNUYOR")
    print("=" * 72)
    dataframes: list[pd.DataFrame] = []
    for file_path in csv_files:
        df_part = pd.read_csv(file_path)
        print(f"  - Okundu: {file_path.name} ({len(df_part):,} satır)")
        dataframes.append(df_part)

    combined = pd.concat(dataframes, ignore_index=True)
    print(f"Toplam birleştirilen satır: {len(combined):,} ({len(csv_files)} dosya)\n")
    return combined


def filter_firms_data(df: pd.DataFrame) -> pd.DataFrame:
    """Ege Bölgesi ve gürültü filtrelerini uygulayıp temizleme hunisini yazdırır."""
    print("=" * 72)
    print("ADIM 2: EGE BÖLGESİ VE GÜRÜLTÜ FİLTRELEME HUNİSİ")
    print("=" * 72)

    initial_count = len(df)
    print(f"  0) Başlangıç (tüm Türkiye):                 {initial_count:>10,} satır (100.00%)")

    def log_step(label: str, prev_count: int, curr_count: int) -> None:
        dropped = prev_count - curr_count
        pct_of_init = (curr_count / initial_count * 100.0) if initial_count else 0.0
        print(f"  {label:<42} {curr_count:>10,} satır ({pct_of_init:>6.2f}% | -{dropped:,})")

    prev = initial_count
    filtered = df[
        df["latitude"].between(LAT_MIN, LAT_MAX)
        & df["longitude"].between(LON_MIN, LON_MAX)
    ].copy()
    log_step(f"1) Ege Bölgesi ({LAT_MIN}-{LAT_MAX}, {LON_MIN}-{LON_MAX}):", prev, len(filtered))

    prev = len(filtered)
    filtered = filtered[filtered["type"] == 0].copy()
    log_step("2) Bitki örtüsü yangını (type == 0):", prev, len(filtered))

    prev = len(filtered)
    confidence_clean = filtered["confidence"].astype(str).str.strip().str.lower()
    filtered = filtered[confidence_clean.isin(["n", "h"])].copy()
    log_step("3) Güvenilirlik (confidence in ['n','h']):", prev, len(filtered))

    prev = len(filtered)
    filtered = filtered[pd.to_numeric(filtered["frp"], errors="coerce") >= MIN_FRP].copy()
    log_step(f"4) FRP eşiği (frp >= {MIN_FRP}):", prev, len(filtered))

    print()
    return filtered


def deduplicate_fire_days(df: pd.DataFrame) -> pd.DataFrame:
    """Koordinatları 0.1°'ye yuvarlayıp (grid_lat, grid_lon, tarih) bazında tekilleştirir."""
    print("=" * 72)
    print("ADIM 3: 0.1° GRID YUVARLAMA VE TEKİLLEŞTİRME")
    print("=" * 72)

    out = pd.DataFrame(
        {
            "grid_lat": df["latitude"].astype(float).round(1),
            "grid_lon": df["longitude"].astype(float).round(1),
            "tarih": df["acq_date"].astype(str).str.strip(),
        }
    )
    before_dedup = len(out)
    dedup = out.drop_duplicates(subset=["grid_lat", "grid_lon", "tarih"]).copy()
    dedup["yangin"] = 1
    dedup = dedup.sort_values(["grid_lat", "grid_lon", "tarih"]).reset_index(drop=True)

    print(f"  Tekilleştirme öncesi: {before_dedup:,} satır")
    print(f"  Tekilleştirme sonrası (yangin = 1): {len(dedup):,} (grid, tarih) çifti\n")
    return dedup


def select_top_grids(firms_dedup: pd.DataFrame, top_n: int = TOP_N_GRIDS) -> pd.DataFrame:
    """2019–2025 toplamında en çok yangın günü görülen ilk N grid hücresini seçer."""
    print("=" * 72)
    print(f"ADIM 4: EN ÇOK YANGIN GÜNÜ GÖRÜLEN İLK {top_n} EGE GRİDİ")
    print("=" * 72)

    counts = (
        firms_dedup.groupby(["grid_lat", "grid_lon"], as_index=False)
        .size()
        .rename(columns={"size": "yangin_gun_sayisi"})
        .sort_values(["yangin_gun_sayisi", "grid_lat", "grid_lon"], ascending=[False, True, True])
        .head(top_n)
        .reset_index(drop=True)
    )

    print(
        f"  Toplam farklı yangın gridi: {firms_dedup[['grid_lat', 'grid_lon']].drop_duplicates().shape[0]}"
    )
    print(f"  Seçilen grid sayısı: {len(counts)}")
    print(f"  Seçilen gridlerde toplam yangın günü: {int(counts['yangin_gun_sayisi'].sum())}")
    print(
        f"  Yangın günü aralığı (min / max): {int(counts['yangin_gun_sayisi'].min())} / {int(counts['yangin_gun_sayisi'].max())}"
    )
    print("  İlk 10 grid:")
    print(counts.head(10).to_string(index=False))
    print()
    return counts


def _is_valid_cache(cache_path: Path) -> bool:
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        return False
    try:
        cached_df = pd.read_csv(cache_path, nrows=5)
        return set(CACHE_COLUMNS).issubset(cached_df.columns) and len(cached_df) > 0
    except Exception:
        return False


def _save_cache_atomic(df: pd.DataFrame, cache_path: Path) -> None:
    tmp_path = cache_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, cache_path)


def fetch_grid_daily_weather(
    session: requests.Session, lat: float, lon: float
) -> tuple[pd.DataFrame, bool]:
    """Bir grid için günlük hava özetini cache'ten okur veya Open-Meteo API'den çeker.

    Dönen tuple: (günlük_df, api_kullanıldı_mı)
    """
    lat_r = round(float(lat), 1)
    lon_r = round(float(lon), 1)
    cache_path = CACHE_DIR / f"grid_{lat_r:.1f}_{lon_r:.1f}.csv"

    if _is_valid_cache(cache_path):
        cached = pd.read_csv(cache_path)
        cached["grid_lat"] = cached["grid_lat"].astype(float).round(1)
        cached["grid_lon"] = cached["grid_lon"].astype(float).round(1)
        cached["tarih"] = cached["tarih"].astype(str).str.strip()
        return cached[CACHE_COLUMNS].sort_values("tarih").reset_index(drop=True), False

    params = {
        "latitude": lat_r,
        "longitude": lon_r,
        "start_date": FETCH_START_DATE,
        "end_date": FETCH_END_DATE,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "Europe/Istanbul",
    }

    last_error: Exception | None = None
    max_attempts = len(BACKOFF_SECONDS) + 1
    payload = None

    for attempt in range(max_attempts):
        try:
            response = session.get(OPEN_METEO_URL, params=params, timeout=REQUEST_TIMEOUT_SEC)
            if response.status_code == 429 or 500 <= response.status_code < 600:
                raise requests.HTTPError(
                    f"HTTP {response.status_code}", response=response
                )
            response.raise_for_status()
            payload = response.json()
            if "hourly" not in payload or "time" not in payload["hourly"]:
                raise ValueError(f"Beklenmeyen Open-Meteo yanıt formatı: {list(payload.keys())}")
            break
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.HTTPError) as exc:
            last_error = exc
            is_retryable = isinstance(
                exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
            )
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                is_retryable = exc.response.status_code == 429 or 500 <= exc.response.status_code < 600

            if not is_retryable or attempt >= len(BACKOFF_SECONDS):
                raise RuntimeError(
                    f"Open-Meteo isteği başarısız ({lat_r:.1f}, {lon_r:.1f}): {exc}"
                ) from exc

            wait_sec = BACKOFF_SECONDS[attempt]
            print(
                f"    [Tekrar {attempt + 1}/{len(BACKOFF_SECONDS)}] ({lat_r:.1f}, {lon_r:.1f}) "
                f"hata: {exc}. {wait_sec}s bekleniyor...",
                flush=True,
            )
            time.sleep(wait_sec)

    if payload is None:
        raise RuntimeError(
            f"Open-Meteo verisi alınamadı ({lat_r:.1f}, {lon_r:.1f}): {last_error}"
        )

    hourly_df = pd.DataFrame(payload["hourly"])
    hourly_df["tarih"] = hourly_df["time"].astype(str).str.slice(0, 10)

    daily_df = (
        hourly_df.groupby("tarih", as_index=False)
        .agg(
            temp_max=("temperature_2m", "max"),
            humidity_min=("relative_humidity_2m", "min"),
            wind_max=("wind_speed_10m", "max"),
            vpd_max=("vapour_pressure_deficit", "max"),
            soil_moisture=("soil_moisture_0_to_7cm", "mean"),
            rain_mm=("precipitation", "sum"),
        )
        .sort_values("tarih")
        .reset_index(drop=True)
    )
    daily_df["rain_mm"] = daily_df["rain_mm"].round(4)
    daily_df.insert(0, "grid_lon", lon_r)
    daily_df.insert(0, "grid_lat", lat_r)
    daily_df = daily_df[CACHE_COLUMNS]

    _save_cache_atomic(daily_df, cache_path)
    return daily_df, True


def load_all_grid_weather(top_grids: pd.DataFrame) -> list[pd.DataFrame]:
    """Seçilen tüm gridler için günlük hava verilerini (cache destekli) yükler."""
    print("=" * 72)
    print("ADIM 5 & 6: OPEN-METEO ARCHIVE VERİ ÇEKİMİ, CACHE VE GÜNLÜK ÖZET")
    print("=" * 72)

    weather_list: list[pd.DataFrame] = []
    cache_hits = 0
    api_fetches = 0
    total = len(top_grids)

    with requests.Session() as session:
        for idx, row in enumerate(top_grids.itertuples(index=False), start=1):
            lat = float(row.grid_lat)
            lon = float(row.grid_lon)
            daily_df, fetched_from_api = fetch_grid_daily_weather(session, lat, lon)
            weather_list.append(daily_df)

            if fetched_from_api:
                api_fetches += 1
                null_total = int(daily_df.isna().sum().sum())
                print(
                    f"  [{idx:02d}/{total:02d}] API -> cache: grid_{lat:.1f}_{lon:.1f}.csv "
                    f"({len(daily_df)} gün, null={null_total})",
                    flush=True,
                )
                if idx < total:
                    time.sleep(REQUEST_DELAY_SEC)
            else:
                cache_hits += 1
                print(
                    f"  [{idx:02d}/{total:02d}] CACHE hit:    grid_{lat:.1f}_{lon:.1f}.csv "
                    f"({len(daily_df)} gün)",
                    flush=True,
                )

    print(f"\n  Özet: {cache_hits} grid cache'ten okundu, {api_fetches} grid API'den çekildi.\n")
    return weather_list


def engineer_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Tek bir gridin kronolojik günlük verisi üzerinde feature engineering uygular."""
    g = daily_df.sort_values("tarih").reset_index(drop=True).copy()

    g["rain_7d"] = g["rain_mm"].rolling(window=7, min_periods=7).sum()
    g["rain_14d"] = g["rain_mm"].rolling(window=14, min_periods=14).sum()
    g["rain_30d"] = g["rain_mm"].rolling(window=30, min_periods=30).sum()
    g["temp_mean_7d"] = g["temp_max"].rolling(window=7, min_periods=7).mean()

    is_dry = g["rain_mm"] < 1.0
    dry_groups = (~is_dry).cumsum()
    g["dry_spell_days"] = is_dry.groupby(dry_groups).cumsum().astype(int)

    month = pd.to_datetime(g["tarih"]).dt.month
    g["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    g["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    return g


def assemble_final_dataset(
    weather_list: list[pd.DataFrame], firms_dedup: pd.DataFrame
) -> pd.DataFrame:
    """Feature engineering, 2019–2025 filtresi, FIRMS etiket birleştirme ve temizlik."""
    print("=" * 72)
    print("ADIM 7 & 8: FEATURE ENGINEERING, ETİKET BİRLEŞTİRME VE TEMİZLİK")
    print("=" * 72)

    engineered_list = [engineer_features(df) for df in weather_list]
    full_df = pd.concat(engineered_list, ignore_index=True)

    full_df = full_df[
        (full_df["tarih"] >= FINAL_START_DATE) & (full_df["tarih"] <= FINAL_END_DATE)
    ].copy()

    full_df["grid_lat"] = full_df["grid_lat"].astype(float).round(1)
    full_df["grid_lon"] = full_df["grid_lon"].astype(float).round(1)
    full_df["tarih"] = full_df["tarih"].astype(str).str.strip()

    labels = firms_dedup[["grid_lat", "grid_lon", "tarih", "yangin"]].copy()
    labels["grid_lat"] = labels["grid_lat"].astype(float).round(1)
    labels["grid_lon"] = labels["grid_lon"].astype(float).round(1)
    labels["tarih"] = labels["tarih"].astype(str).str.strip()

    merged = full_df.merge(labels, on=["grid_lat", "grid_lon", "tarih"], how="left")
    merged["yangin"] = merged["yangin"].fillna(0).astype(int)

    null_counts = merged[FINAL_COLUMNS].isna().sum()
    null_nonzero = null_counts[null_counts > 0]
    before_drop = len(merged)
    if len(null_nonzero) > 0:
        print("  dropna() öncesi eksik değer bulunan kolonlar:")
        for col, cnt in null_nonzero.items():
            print(f"    - {col}: {int(cnt):,} eksik")
    else:
        print("  dropna() öncesi eksik değer bulunmadı (0).")

    cleaned = merged[FINAL_COLUMNS].dropna().copy()
    cleaned = cleaned.sort_values(["grid_lat", "grid_lon", "tarih"]).reset_index(drop=True)
    dropped = before_drop - len(cleaned)
    print(f"  Temizlik öncesi satır: {before_drop:,} | Silinen eksik satır: {dropped:,} | Final: {len(cleaned):,}\n")
    return cleaned


def save_and_report(df: pd.DataFrame) -> None:
    """Final veri setini kaydeder ve özet istatistik tablolarını yazdırır."""
    df.to_csv(OUTPUT_PATH, index=False)

    print("=" * 72)
    print("ADIM 9: FINAL VERİ SETİ KAYDEDİLDİ VE ÖZET RAPOR")
    print("=" * 72)
    print(f"  Kayıt yolu: {OUTPUT_PATH}")
    print(f"  Farklı grid sayısı: {df[['grid_lat', 'grid_lon']].drop_duplicates().shape[0]}")

    total_rows = len(df)
    total_fires = int(df["yangin"].sum())
    fire_rate = (total_fires / total_rows * 100.0) if total_rows else 0.0
    print(f"  Toplam satır:       {total_rows:,}")
    print(f"  Toplam yangın günü: {total_fires:,}")
    print(f"  Genel yangın oranı: %{fire_rate:.4f}")

    print("\n--- Yıllara Göre (2019–2025) Dağılım ---")
    yearly = df.assign(yil=df["tarih"].str.slice(0, 4).astype(int)).groupby("yil", as_index=False).agg(
        satir_sayisi=("yangin", "size"),
        yangin_sayisi=("yangin", "sum"),
    )
    yearly["yangin_orani_%"] = (yearly["yangin_sayisi"] / yearly["satir_sayisi"] * 100.0).round(4)
    print(yearly.to_string(index=False))

    print("\n--- yangin = 0 vs yangin = 1 Ortalama Feature Karşılaştırması ---")
    means = df.groupby("yangin")[FEATURE_COLUMNS].mean().T
    means.columns = [f"yangin_{int(c)}" for c in means.columns]
    if "yangin_0" in means.columns and "yangin_1" in means.columns:
        means["fark_(1-0)"] = means["yangin_1"] - means["yangin_0"]
    print(means.round(4).to_string())
    print()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ensure_directories()
    firms_raw = load_firms_data()
    firms_filtered = filter_firms_data(firms_raw)
    firms_dedup = deduplicate_fire_days(firms_filtered)
    top_grids = select_top_grids(firms_dedup, TOP_N_GRIDS)
    weather_list = load_all_grid_weather(top_grids)
    final_df = assemble_final_dataset(weather_list, firms_dedup)
    save_and_report(final_df)


if __name__ == "__main__":
    main()
