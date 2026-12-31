"use strict";

const MONTHS_TR = [
  "",
  "Ocak",
  "Şubat",
  "Mart",
  "Nisan",
  "Mayıs",
  "Haziran",
  "Temmuz",
  "Ağustos",
  "Eylül",
  "Ekim",
  "Kasım",
  "Aralık",
];

// Modele karşı doğrulanmış hazır test senaryoları
const SIM_PRESETS = {
  winter: {
    temp_max: 12,
    humidity_min: 65,
    wind_max: 14,
    vpd_max: 0.6,
    soil_moisture: 0.34,
    rain_mm: 4.0,
    rain_7d: 25,
    rain_14d: 55,
    rain_30d: 110,
    temp_mean_7d: 11.5,
    dry_spell_days: 0,
    month: 1,
  },
  summer_humid: {
    temp_max: 30,
    humidity_min: 33,
    wind_max: 18,
    vpd_max: 2.5,
    soil_moisture: 0.17,
    rain_mm: 0.0,
    rain_7d: 0,
    rain_14d: 5,
    rain_30d: 15,
    temp_mean_7d: 29.5,
    dry_spell_days: 11,
    month: 7,
  },
  august_extreme: {
    temp_max: 37,
    humidity_min: 18,
    wind_max: 32,
    vpd_max: 4.8,
    soil_moisture: 0.14,
    rain_mm: 0.0,
    rain_7d: 0,
    rain_14d: 0,
    rain_30d: 2,
    temp_mean_7d: 35.5,
    dry_spell_days: 35,
    month: 8,
  },
};

const state = {
  dayOffset: 0,
  liveData: null,
  selectedPointId: null,
  map: null,
  markers: {},
  liveChart: null,
  simChart: null,
  modelInfoLoaded: false,
  simDebounceTimer: null,
  activePresetOverride: null,
};

function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function fmtPct(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `%${(Number(val) * 100).toFixed(digits)}`;
}

function formatTimeTR(isoStr) {
  try {
    const dt = new Date(isoStr);
    return dt.toLocaleTimeString("tr-TR", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return isoStr || "—";
  }
}

function formatDateTR(dateStr) {
  try {
    const [y, m, d] = dateStr.split("-").map(Number);
    return `${String(d).padStart(2, "0")} ${MONTHS_TR[m]} ${y}`;
  } catch {
    return dateStr || "—";
  }
}

/* ==================== SEKMELER ==================== */
function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });

      if (target === "live" && state.map) {
        setTimeout(() => state.map.invalidateSize(), 120);
      } else if (target === "simulator") {
        if (!state.simChart) runSimulation();
      } else if (target === "report" && !state.modelInfoLoaded) {
        loadModelInfo();
      }
    });
  });
}

/* ==================== HARİTA (LEAFLET) ==================== */
function initMap() {
  state.map = L.map("ege-map", {
    center: [38.05, 27.65],
    zoom: 7,
    scrollWheelZoom: true,
  });

  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 14,
    attribution: "&copy; OpenStreetMap katkıda bulunanlar",
  }).addTo(state.map);
}

function renderMapMarkers(points) {
  if (!state.map) return;
  Object.values(state.markers).forEach((m) => state.map.removeLayer(m));
  state.markers = {};

  points.forEach((pt) => {
    const isSelected = pt.id === state.selectedPointId;
    const radius = isSelected ? 13 : 9 + Math.min(5, pt.risk_score / 25);
    const marker = L.circleMarker([pt.lat, pt.lon], {
      radius,
      fillColor: pt.color,
      color: isSelected ? "#0f172a" : "#ffffff",
      weight: isSelected ? 3.5 : 2,
      opacity: 1,
      fillOpacity: 0.9,
    }).addTo(state.map);

    marker.bindTooltip(
      `<strong>${pt.name}</strong><br/>Risk: %${pt.risk_score.toFixed(1)} (${pt.risk_level})`,
      { direction: "top", offset: [0, -8] }
    );

    marker.on("click", () => selectPoint(pt.id));
    state.markers[pt.id] = marker;
  });
}

/* ==================== CANLI VERİ (SEKME 1) ==================== */
function initLiveControls() {
  document.querySelectorAll(".day-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const offset = Number(btn.dataset.offset);
      if (offset === state.dayOffset) return;
      state.dayOffset = offset;
      document.querySelectorAll(".day-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      loadLiveRisk(false);
    });
  });

  document.getElementById("refresh-btn").addEventListener("click", () => {
    loadLiveRisk(true);
  });
}

async function loadLiveRisk(forceRefresh = false) {
  const errEl = document.getElementById("live-error");
  const warnEl = document.getElementById("live-warning");
  const refreshBtn = document.getElementById("refresh-btn");
  errEl.classList.add("hidden");
  warnEl.classList.add("hidden");
  refreshBtn.disabled = true;

  try {
    const url = `/api/live-risk?day_offset=${state.dayOffset}&force_refresh=${forceRefresh}`;
    const res = await fetch(url);
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    state.liveData = data;

    if (data.warning) {
      warnEl.textContent = `⚠ ${data.warning}`;
      warnEl.classList.remove("hidden");
    }

    document.getElementById("target-date-badge").textContent =
      `${data.day_label} • ${formatDateTR(data.target_date)}`;

    const cacheBadge = document.getElementById("cache-badge");
    const sourceLabels = {
      live: ["Canlı Güncellendi", "live"],
      cache: ["Önbellekten (2 sa)", "cache"],
      stale_cache: ["Eski Önbellek", "warn"],
      fallback_snapshot: ["Yedek Snapshot", "warn"],
    };
    const [badgeText, badgeClass] = sourceLabels[data.source] || [
      data.from_cache ? "Önbellekten" : "Canlı Güncellendi",
      data.from_cache ? "cache" : "live",
    ];
    cacheBadge.textContent = badgeText;
    cacheBadge.className = `status-pill ${badgeClass}`;

    const s = data.summary;
    document.getElementById("kpi-highest-name").textContent = s.highest_point_name;
    document.getElementById("kpi-highest-meta").textContent =
      `Risk Skoru: %${s.highest_risk_score.toFixed(1)} (${s.highest_risk_level})`;

    document.getElementById("kpi-alarm-count").textContent = `${s.alarm_count} / ${s.total_points}`;
    document.getElementById("kpi-avg-pill").textContent = `Ort. %${s.avg_risk_score.toFixed(1)}`;
    document.getElementById("kpi-band-summary").textContent =
      `Kritik: ${s.level_counts["Kritik"] || 0} • Yüksek: ${s.level_counts["Yüksek"] || 0} • ` +
      `Orta: ${s.level_counts["Orta"] || 0} • Düşük: ${s.level_counts["Düşük"] || 0}`;

    document.getElementById("kpi-updated-time").textContent = formatTimeTR(data.updated_at);
    document.getElementById("kpi-updated-sub").textContent =
      `Eşik: %${(data.threshold * 100).toFixed(0)} • Open-Meteo Forecast`;

    if (
      !state.selectedPointId ||
      !data.points.some((p) => p.id === state.selectedPointId)
    ) {
      state.selectedPointId = s.highest_point_id;
    }

    renderMapMarkers(data.points);
    renderPointsList(data.points);
    renderPointDetail(
      data.points.find((p) => p.id === state.selectedPointId),
      data.threshold
    );
  } catch (err) {
    errEl.textContent = `Canlı veri alınırken hata oluştu: ${err.message}`;
    errEl.classList.remove("hidden");
  } finally {
    refreshBtn.disabled = false;
  }
}

function renderPointsList(points) {
  const container = document.getElementById("points-list");
  const sorted = [...points].sort((a, b) => b.risk_score - a.risk_score);
  container.innerHTML = "";

  sorted.forEach((pt) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `point-row ${pt.id === state.selectedPointId ? "selected" : ""}`;
    btn.innerHTML = `
      <div>
        <span class="point-row-name">${pt.name}</span>
        <span class="point-row-il">${pt.il} • ${pt.risk_level}</span>
      </div>
      <span class="point-row-score" style="background:${pt.color}">%${pt.risk_score.toFixed(1)}</span>
    `;
    btn.addEventListener("click", () => selectPoint(pt.id));
    container.appendChild(btn);
  });
}

function selectPoint(pointId) {
  state.selectedPointId = pointId;
  if (!state.liveData) return;
  const pt = state.liveData.points.find((p) => p.id === pointId);
  if (!pt) return;
  renderMapMarkers(state.liveData.points);
  renderPointsList(state.liveData.points);
  renderPointDetail(pt, state.liveData.threshold);
}

function renderPointDetail(pt, threshold) {
  if (!pt) return;
  document.getElementById("detail-il").textContent = `${pt.il} • ${formatDateTR(pt.date)}`;
  document.getElementById("detail-name").textContent = pt.name;
  document.getElementById("detail-coords").textContent =
    `Koordinat: ${pt.lat.toFixed(2)}°K, ${pt.lon.toFixed(2)}°D`;

  const badge = document.getElementById("detail-badge");
  badge.textContent = pt.risk_level;
  badge.style.backgroundColor = pt.color;

  document.getElementById("detail-score").textContent = `%${pt.risk_score.toFixed(1)}`;
  const calEl = document.getElementById("detail-cal-info");
  if (calEl) {
    calEl.textContent =
      `Kalibre Günlük Olasılık: %${pt.calibrated_prob_pct.toFixed(2)}  |  ` +
      `Normal güne göre ${pt.relative_risk.toFixed(1)}x risk`;
  }
  const fill = document.getElementById("detail-score-fill");
  fill.style.width = `${Math.min(100, Math.max(0, pt.risk_score))}%`;
  fill.style.backgroundColor = pt.color;

  const thrPct = Math.round(threshold * 100);
  document.getElementById("detail-threshold-mark").style.left = `${thrPct}%`;
  document.getElementById("detail-threshold-label").textContent = `Eşik: %${thrPct}`;
  document.getElementById("detail-action").textContent = pt.action;

  const w = pt.weather;
  const tiles = [
    ["Maks. Sıcaklık", `${w.temp_max.toFixed(1)} °C`],
    ["Min. Bağıl Nem", `%${w.humidity_min.toFixed(1)}`],
    ["Maks. Rüzgar", `${w.wind_max.toFixed(1)} km/s`],
    ["Maks. VPD", `${w.vpd_max.toFixed(2)} kPa`],
    ["Toprak Nemi", `${w.soil_moisture.toFixed(3)}`],
    ["Kurak Gün", `${w.dry_spell_days} gün`],
    ["Günlük Yağış", `${w.rain_mm.toFixed(1)} mm`],
    ["7G Yağış", `${w.rain_7d.toFixed(1)} mm`],
    ["30G Yağış", `${w.rain_30d.toFixed(1)} mm`],
  ];

  const grid = document.getElementById("detail-weather-grid");
  grid.innerHTML = tiles
    .map(([label, val]) => `<div class="weather-tile"><span>${label}</span><strong>${val}</strong></div>`)
    .join("");

  renderShapBarChart("live-shap-chart", "liveChart", pt.top_shap);
}

function renderShapBarChart(canvasId, chartKey, factors) {
  const ctx = document.getElementById(canvasId).getContext("2d");
  const labels = factors.map((f) => `${f.label} (${formatFeatureValue(f.feature, f.value)})`);
  const values = factors.map((f) => f.shap_value);
  const colors = values.map((v) => (v >= 0 ? "#dc2626" : "#0284c7"));

  if (state[chartKey]) {
    state[chartKey].data.labels = labels;
    state[chartKey].data.datasets[0].data = values;
    state[chartKey].data.datasets[0].backgroundColor = colors;
    state[chartKey].update();
    return;
  }

  state[chartKey] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "SHAP Katkısı (log-odds)",
          data: values,
          backgroundColor: colors,
          borderRadius: 5,
          barThickness: 16,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 220 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (context) => {
              const v = context.parsed.x;
              const dir = v >= 0 ? "riski artırıyor" : "riski azaltıyor";
              return ` SHAP: ${v >= 0 ? "+" : ""}${v.toFixed(4)} (${dir})`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(148, 163, 184, 0.25)" },
          title: {
            display: true,
            text: "SHAP Katkısı (log-odds)",
            color: "#64748b",
            font: { size: 11, weight: "600" },
          },
        },
        y: {
          grid: { display: false },
          ticks: {
            color: "#1e293b",
            font: { size: 11, weight: "500" },
          },
        },
      },
    },
  });
}

function formatFeatureValue(feature, value) {
  if (feature === "soil_moisture") return value.toFixed(2);
  if (feature === "vpd_max" || feature === "month_sin" || feature === "month_cos") {
    return value.toFixed(2);
  }
  if (feature === "dry_spell_days") return `${Math.round(value)}g`;
  return value.toFixed(1);
}

/* ==================== SENARYO SİMÜLATÖRÜ (SEKME 2) ==================== */
const SLIDER_IDS = [
  "temp_max",
  "humidity_min",
  "wind_max",
  "vpd_max",
  "soil_moisture",
  "rain_7d",
  "rain_30d",
  "dry_spell_days",
  "month",
];

function updateSliderLabels() {
  const get = (id) => Number(document.getElementById(`sim-${id}`).value);
  document.getElementById("val-temp_max").textContent = `${get("temp_max")} °C`;
  document.getElementById("val-humidity_min").textContent = `${get("humidity_min")} %`;
  document.getElementById("val-wind_max").textContent = `${get("wind_max")} km/s`;
  document.getElementById("val-vpd_max").textContent = `${get("vpd_max").toFixed(1)} kPa`;
  document.getElementById("val-soil_moisture").textContent = `${get("soil_moisture").toFixed(2)} m³/m³`;
  document.getElementById("val-rain_7d").textContent = `${get("rain_7d")} mm`;
  document.getElementById("val-rain_30d").textContent = `${get("rain_30d")} mm`;
  document.getElementById("val-dry_spell_days").textContent = `${get("dry_spell_days")} gün`;
  const m = Math.round(get("month"));
  document.getElementById("val-month").textContent = `${m} — ${MONTHS_TR[m]}`;
}

function initSimulator() {
  SLIDER_IDS.forEach((id) => {
    const input = document.getElementById(`sim-${id}`);
    input.addEventListener("input", () => {
      state.activePresetOverride = null;
      // 30 günlük yağış 7 günlükten az olamasın
      if (id === "rain_7d") {
        const r30 = document.getElementById("sim-rain_30d");
        if (Number(r30.value) < Number(input.value)) r30.value = input.value;
      }
      if (id === "rain_30d") {
        const r7 = document.getElementById("sim-rain_7d");
        if (Number(input.value) < Number(r7.value)) r7.value = input.value;
      }
      updateSliderLabels();
      scheduleSimulation();
    });
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = SIM_PRESETS[btn.dataset.preset];
      if (!preset) return;
      SLIDER_IDS.forEach((id) => {
        document.getElementById(`sim-${id}`).value = preset[id];
      });
      state.activePresetOverride = {
        rain_mm: preset.rain_mm,
        rain_14d: preset.rain_14d,
        temp_mean_7d: preset.temp_mean_7d,
      };
      updateSliderLabels();
      runSimulation();
    });
  });

  updateSliderLabels();
}

function scheduleSimulation() {
  clearTimeout(state.simDebounceTimer);
  state.simDebounceTimer = setTimeout(runSimulation, 120);
}

async function runSimulation() {
  const get = (id) => Number(document.getElementById(`sim-${id}`).value);
  const ov = state.activePresetOverride || {};
  const payload = {
    temp_max: get("temp_max"),
    humidity_min: get("humidity_min"),
    wind_max: get("wind_max"),
    vpd_max: get("vpd_max"),
    soil_moisture: get("soil_moisture"),
    rain_mm: ov.rain_mm !== undefined ? ov.rain_mm : 0.0,
    rain_7d: get("rain_7d"),
    rain_14d: ov.rain_14d !== undefined ? ov.rain_14d : null,
    rain_30d: Math.max(get("rain_30d"), get("rain_7d")),
    temp_mean_7d: ov.temp_mean_7d !== undefined ? ov.temp_mean_7d : null,
    dry_spell_days: Math.round(get("dry_spell_days")),
    month: Math.round(get("month")),
  };

  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    document.getElementById("sim-score").textContent = `%${data.risk_score.toFixed(1)}`;
    const simCalEl = document.getElementById("sim-cal-info");
    if (simCalEl) {
      simCalEl.textContent =
        `Kalibre Günlük Olasılık: %${data.calibrated_prob_pct.toFixed(2)}  |  ` +
        `Normal güne göre ${data.relative_risk.toFixed(1)}x risk`;
    }
    const badge = document.getElementById("sim-badge");
    badge.textContent = data.risk_level;
    badge.style.backgroundColor = data.color;

    const fill = document.getElementById("sim-score-fill");
    fill.style.width = `${Math.min(100, Math.max(0, data.risk_score))}%`;
    fill.style.backgroundColor = data.color;

    const thrPct = Math.round(data.threshold * 100);
    document.getElementById("sim-threshold-mark").style.left = `${thrPct}%`;
    document.getElementById("sim-threshold-text").textContent = `%${thrPct}.0`;

    const alertBox = document.getElementById("sim-alert-box");
    alertBox.textContent = `${data.risk_level} Risk — ${data.action}`;
    alertBox.style.borderColor = data.color;
    alertBox.style.color = data.risk_level === "Orta" ? "#713f12" : data.color;
    alertBox.style.backgroundColor = `${data.color}14`;

    const d = data.derived_features;
    document.getElementById("sim-derived-row").innerHTML = [
      `14G Yağış (türetilen): ${d.rain_14d} mm`,
      `7G Ort. Sıcaklık: ${d.temp_mean_7d} °C`,
      `month_sin: ${d.month_sin}`,
      `month_cos: ${d.month_cos}`,
    ]
      .map((t) => `<span class="derived-chip">${t}</span>`)
      .join("");

    renderShapBarChart("sim-shap-chart", "simChart", data.shap_factors);
  } catch (err) {
    document.getElementById("sim-alert-box").textContent = `Simülasyon hatası: ${err.message}`;
  }
}

/* ==================== MODEL RAPORU (SEKME 3) ==================== */
async function loadModelInfo() {
  try {
    const res = await fetch("/api/model-info");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const info = await res.json();
    state.modelInfoLoaded = true;

    const sp = info.splits;
    document.getElementById("report-split-text").textContent =
      `Train: ${sp.train.start_date}–${sp.train.end_date} (${sp.train.rows.toLocaleString("tr-TR")} satır, ${sp.train.fire_days} yangın) • ` +
      `Validation: ${sp.validation.start_date}–${sp.validation.end_date} (${sp.validation.rows.toLocaleString("tr-TR")} satır, ${sp.validation.fire_days} yangın) • ` +
      `Final Test: ${sp.test.start_date}–${sp.test.end_date} (${sp.test.rows.toLocaleString("tr-TR")} satır, ${sp.test.fire_days} yangın)`;

    document.getElementById("report-meta-pills").innerHTML = [
      `Model: ${info.model_type}`,
      `Özellik: ${info.feature_names.length}`,
      `Seçilen Eşik (F2): ${info.thresholds.secilen_threshold.toFixed(2)}`,
      `scale_pos_weight: ${info.lgbm_params.scale_pos_weight.toFixed(1)}`,
      `Best Iter: ${info.lgbm_params.best_iteration}`,
    ]
      .map((t) => `<span class="meta-pill">${t}</span>`)
      .join("");

    const sel = info.metrics.lightgbm_2025_test_selected;
    const kpis = [
      ["Recall (2025)", fmtPct(sel.recall, 1), `${sel.tp} / ${sel.tp + sel.fn} yangın yakalandı`],
      ["Precision (2025)", fmtPct(sel.precision, 2), `${sel.fp} yanlış alarm`],
      ["F1-Score", fmtNum(sel.f1, 4), "Dengeli harmonik ortalama"],
      ["F2-Score", fmtNum(sel.f2, 4), "Recall öncelikli skor"],
      ["PR-AUC", fmtNum(sel.pr_auc, 4), "Baseline: " + fmtNum(info.metrics.baseline_2025_test.pr_auc, 4)],
      ["ROC-AUC", fmtNum(sel.roc_auc, 4), "Baseline: " + fmtNum(info.metrics.baseline_2025_test.roc_auc, 4)],
    ];
    document.getElementById("report-kpi-grid").innerHTML = kpis
      .map(
        ([label, value, sub]) => `
        <div class="kpi-card">
          <span class="kpi-label">${label}</span>
          <strong class="kpi-value">${value}</strong>
          <span class="kpi-sub">${sub}</span>
        </div>`
      )
      .join("");

    const rows = [
      ["Dummy (Her güne 0)", info.metrics.dummy_2025_test, false],
      ["Logistic Regression (Baseline)", info.metrics.baseline_2025_test, false],
      ["LightGBM (Varsayılan 0.50)", info.metrics.lightgbm_2025_test_default, false],
      ["LightGBM (Val F1 Eşiği)", info.metrics.lightgbm_2025_test_f1, false],
      ["LightGBM (Val F2 Eşiği — Seçilen)", info.metrics.lightgbm_2025_test_selected, true],
    ];
    const tbody = document.querySelector("#comparison-table tbody");
    tbody.innerHTML = rows
      .map(([name, m, hi]) => `
        <tr class="${hi ? "highlight-row" : ""}">
          <td>${name}</td>
          <td>${m.threshold === null ? "—" : m.threshold.toFixed(2)}</td>
          <td>${m.pr_auc === null ? "—" : m.pr_auc.toFixed(4)}</td>
          <td>${m.roc_auc === null ? "—" : m.roc_auc.toFixed(4)}</td>
          <td>${m.accuracy.toFixed(4)}</td>
          <td>${m.recall.toFixed(4)}</td>
          <td>${m.precision.toFixed(4)}</td>
          <td>${m.f1.toFixed(4)}</td>
          <td>${m.f2.toFixed(4)}</td>
          <td>${m.tp}</td>
          <td>${m.fp.toLocaleString("tr-TR")}</td>
          <td>${m.fn}</td>
          <td>${m.tn.toLocaleString("tr-TR")}</td>
        </tr>`)
      .join("");

    document.getElementById("risk-bands-grid").innerHTML = info.risk_levels
      .map(
        (b) => `
        <div class="band-card" style="border-top-color:${b.color}">
          <strong>${b.level}</strong>
          <span class="band-range">${b.range_label}</span>
          <p>${b.action}</p>
        </div>`
      )
      .join("");

    if (info.calibration) {
      const c = info.calibration;
      document.getElementById("cal-method-pill").textContent = c.method;
      document.getElementById("cal-summary-grid").innerHTML = [
        [
          "Brier Score (2025)",
          `${c.raw_brier.toFixed(5)} → ${c.calibrated_brier.toFixed(5)}`,
          `%${c.brier_improvement_pct.toFixed(1)} hata azalması`,
        ],
        [
          "Log-Loss (2025)",
          `${c.raw_logloss.toFixed(4)} → ${c.calibrated_logloss.toFixed(4)}`,
          `%${c.logloss_improvement_pct.toFixed(1)} iyileşme`,
        ],
        [
          "ECE (10-bin)",
          `${c.raw_ece.toFixed(4)} → ${c.calibrated_ece.toFixed(4)}`,
          "Beklenen kalibrasyon hatası",
        ],
        [
          "Ort. Olasılık (Gerçek: %" + (c.baseline_prevalence_2025 * 100).toFixed(2) + ")",
          `%${(c.raw_mean_prob * 100).toFixed(2)} → %${(c.calibrated_mean_prob * 100).toFixed(2)}`,
          `ROC-AUC & PR-AUC korundu`,
        ],
      ]
        .map(
          ([label, val, note]) => `
          <div class="cal-stat">
            <span>${label}</span>
            <strong>${val}</strong>
            <small>${note}</small>
          </div>`
        )
        .join("");
    }

    const urls = info.artifact_urls;
    document.getElementById("img-pr-curve").src = urls.pr_curve_2025;
    document.getElementById("img-cm").src = urls.confusion_matrix_2025;
    document.getElementById("img-shap-bar").src = urls.shap_summary_bar;
    document.getElementById("img-shap-beeswarm").src = urls.shap_beeswarm;
    if (urls.calibration_curve_2025) {
      document.getElementById("img-calibration-curve").src = urls.calibration_curve_2025;
    }
  } catch (err) {
    document.getElementById("report-split-text").textContent =
      `Model bilgileri yüklenemedi: ${err.message}`;
  }
}

/* ==================== LIGHTBOX ==================== */
function initLightbox() {
  const modal = document.getElementById("lightbox");
  const img = document.getElementById("lightbox-img");
  document.querySelectorAll(".artifact-card img").forEach((el) => {
    el.addEventListener("click", () => {
      img.src = el.src;
      modal.classList.remove("hidden");
    });
  });
  document.getElementById("lightbox-close").addEventListener("click", () => {
    modal.classList.add("hidden");
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.add("hidden");
  });
}

/* ==================== BAŞLAT ==================== */
document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initMap();
  initLiveControls();
  initSimulator();
  initLightbox();
  loadLiveRisk(false);
  loadModelInfo();
});
