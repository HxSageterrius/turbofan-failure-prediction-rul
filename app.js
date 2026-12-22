/* ============================================================
   TurboGuard AI — Interactive Frontend Engine
   Zero-build reactive state + inline editing + Chart.js v4
   ============================================================ */
(function () {
  "use strict";

  const STORAGE_KEY = "turboguard_fd001_v3";
  const DEFAULT = window.TURBOGUARD_DEFAULT_DATA;

  // Chart.js global monochrome aerospace defaults
  Chart.defaults.color = "#a1a1a6";
  Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
  Chart.defaults.font.size = 11.5;
  Chart.defaults.borderColor = "rgba(255,255,255,0.08)";
  Chart.defaults.plugins.tooltip.backgroundColor = "rgba(20, 20, 20, 0.94)";
  Chart.defaults.plugins.tooltip.borderColor = "rgba(255, 255, 255, 0.2)";
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.titleColor = "#f5f5f7";
  Chart.defaults.plugins.tooltip.bodyColor = "#c7c7cc";
  Chart.defaults.plugins.tooltip.cornerRadius = 8;

  const COLORS = {
    white: "#f5f5f7",
    grey: "#8e8e8e",
    greySoft: "rgba(142, 142, 142, 0.22)",
    dark: "#0a0a0a",
    dim: "#636366"
  };

  const VIEW_META = {
    overview: ["Overview", "NASA C-MAPSS FD001 · Remaining Useful Life Forecasting"],
    simulator: ["Live Simulator", "What-if RUL estimator powered by real FD001 Ridge weights"],
    regression: ["Regression Models", "Compare & edit 14 RUL regression algorithms"],
    classification: ["Classification & Health States", "Failure-within-30-cycles & 3-state health benchmarks"],
    engines: ["Engine Explorer", "Inspect & edit all 100 unseen test engines and thresholds"],
    pca: ["PCA & Sensor Analytics", "Real 2D projection, Pearson |r| & degradation trajectories"]
  };

  function clone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function loadInitialState() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && parsed.regression && parsed.engines && parsed.thresholds) {
          return {
            thresholds: parsed.thresholds,
            regression: parsed.regression,
            classification: parsed.classification,
            multiclass: parsed.multiclass,
            engines: parsed.engines,
            isEdited: true
          };
        }
      }
    } catch (_) {
      /* ignore corrupt storage */
    }
    return {
      thresholds: clone(DEFAULT.thresholds),
      regression: clone(DEFAULT.regression),
      classification: clone(DEFAULT.classification),
      multiclass: clone(DEFAULT.multiclass),
      engines: clone(DEFAULT.engines),
      isEdited: false
    };
  }

  let state = loadInitialState();
  let activeView = "overview";
  let regMetric = "RMSE";
  let clsMetric = "F1";
  let ovDriftSensor = "s4";
  let pcaDriftSensor = "s11";
  let selectedUnit = null;
  let simSensors = {};
  let simSourceText = "Engine #1 (real test reading)";
  let simTrueRul = null;

  const charts = {};

  function saveState() {
    state.isEdited = true;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) {}
    updateStatusBadge();
  }

  function updateStatusBadge() {
    const dot = document.getElementById("stateDot");
    const txt = document.getElementById("stateText");
    const meta = document.getElementById("stateMeta");
    if (state.isEdited) {
      dot.classList.add("edited");
      txt.textContent = "Custom Edits Saved";
      meta.textContent = "Stored locally in browser";
    } else {
      dot.classList.remove("edited");
      txt.textContent = "Default Dataset";
      meta.textContent = "Click any table cell to edit";
    }
    document.getElementById("navRegCount").textContent = state.regression.length;
    document.getElementById("navClsCount").textContent = state.classification.length;
    document.getElementById("navEngCount").textContent = state.engines.length;
  }

  function toast(msg) {
    const box = document.getElementById("toastContainer");
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 2400);
  }

  function healthOf(rul) {
    if (rul <= state.thresholds.criticalMax) return { key: "critical", label: "Critical", badge: "badge-rose", color: COLORS.grey };
    if (rul <= state.thresholds.warningMax) return { key: "warning", label: "Warning", badge: "badge-amber", color: COLORS.grey };
    return { key: "healthy", label: "Healthy", badge: "badge-emerald", color: COLORS.grey };
  }

  function engineStats(list) {
    if (!list.length) return { n: 0, rmse: 0, mae: 0, withinPct: 0, withinCount: 0, crit: 0, warn: 0, healthy: 0 };
    let sq = 0, ab = 0, w = 0, crit = 0, warn = 0, healthy = 0;
    const tol = state.thresholds.toleranceCycles;
    for (const e of list) {
      const err = e.predRul - e.trueRul;
      sq += err * err;
      ab += Math.abs(err);
      if (Math.abs(err) <= tol) w++;
      const h = healthOf(e.trueRul).key;
      if (h === "critical") crit++;
      else if (h === "warning") warn++;
      else healthy++;
    }
    return {
      n: list.length,
      rmse: Math.sqrt(sq / list.length),
      mae: ab / list.length,
      withinCount: w,
      withinPct: (w / list.length) * 100,
      crit, warn, healthy
    };
  }

  function upsertChart(id, config) {
    if (charts[id]) {
      charts[id].destroy();
    }
    const canvas = document.getElementById(id);
    if (!canvas) {
      console.warn(`Chart canvas not found: ${id}`);
      return null;
    }
    try {
      charts[id] = new Chart(canvas, config);
      return charts[id];
    } catch (e) {
      console.error(`Failed to create chart "${id}":`, e);
      return null;
    }
  }

  function makeEditableSpan({ value, display, isText = false, min, max, step, onCommit }) {
    const span = document.createElement("span");
    span.className = "edit-cell" + (isText ? " text-cell" : "");
    span.title = "Click to edit";
    span.textContent = display !== undefined ? display : value;
    span.addEventListener("click", (ev) => {
      ev.stopPropagation();
      if (span.querySelector("input")) return;
      const input = document.createElement("input");
      input.type = isText ? "text" : "number";
      input.className = "edit-input" + (isText ? " text-input" : "");
      input.value = value;
      if (!isText) {
        if (step !== undefined) input.step = step;
        if (min !== undefined) input.min = min;
        if (max !== undefined) input.max = max;
      }
      span.textContent = "";
      span.appendChild(input);
      input.focus();
      input.select();

      let done = false;
      const commit = (cancel) => {
        if (done) return;
        done = true;
        if (cancel) {
          span.textContent = display !== undefined ? display : value;
          return;
        }
        if (isText) {
          const next = input.value.trim();
          if (next && next !== value) onCommit(next);
          else span.textContent = display !== undefined ? display : value;
        } else {
          let next = parseFloat(input.value);
          if (Number.isNaN(next)) {
            span.textContent = display !== undefined ? display : value;
            return;
          }
          if (min !== undefined) next = Math.max(min, next);
          if (max !== undefined) next = Math.min(max, next);
          if (next !== value) onCommit(next);
          else span.textContent = display !== undefined ? display : value;
        }
      };

      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); commit(false); }
        else if (e.key === "Escape") { e.preventDefault(); commit(true); }
      });
      input.addEventListener("blur", () => commit(false));
    });
    return span;
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function escapeCsv(v) {
    const s = String(v ?? "");
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  /* ==================== NAVIGATION ==================== */
  function switchView(view) {
    activeView = view;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === view);
    });
    document.querySelectorAll(".view-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `view-${view}`);
    });
    const meta = VIEW_META[view] || VIEW_META.overview;
    document.getElementById("topbarTitle").textContent = meta[0];
    document.getElementById("topbarSub").textContent = meta[1];
    document.getElementById("sidebar").classList.remove("open");
    renderActiveView();
    // Charts render into containers that were just revealed (display:none -> block).
    // Force a resize so Chart.js measures them at their real dimensions.
    requestAnimationFrame(() => {
      Object.values(charts).forEach((c) => c.resize());
    });
  }

  function renderActiveView() {
    updateStatusBadge();
    if (activeView === "overview") renderOverview();
    else if (activeView === "simulator") renderSimulator();
    else if (activeView === "regression") renderRegression();
    else if (activeView === "classification") renderClassification();
    else if (activeView === "engines") renderEngines();
    else if (activeView === "pca") renderPcaView();
  }

  /* ==================== 1. OVERVIEW ==================== */
  function renderOverview() {
    const es = engineStats(state.engines);
    const sortedReg = state.regression.slice().sort((a, b) => a.RMSE - b.RMSE);
    const bestReg = sortedReg[0] || { model: "—", RMSE: 0, MAE: 0 };
    const sortedCls = state.classification.slice().sort((a, b) => b.F1 - a.F1);
    const bestCls = sortedCls[0] || { model: "—", F1: 0, ROC_AUC: 0 };
    const improvement = (((DEFAULT.meta.naiveRmse - bestReg.RMSE) / DEFAULT.meta.naiveRmse) * 100).toFixed(1);

    document.getElementById("overviewKpis").innerHTML = `
      <div class="kpi-card emerald">
        <div class="kpi-label"><span>Best Model RMSE</span><span>↓ cycles</span></div>
        <div class="kpi-value">${bestReg.RMSE.toFixed(2)}</div>
        <div class="kpi-sub"><span class="delta-good">-${improvement}%</span> vs naive ${DEFAULT.meta.naiveRmse} · ${bestReg.model}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Engine Set RMSE</span><span>live</span></div>
        <div class="kpi-value">${es.rmse.toFixed(2)}</div>
        <div class="kpi-sub">MAE ${es.mae.toFixed(2)} across ${es.n} engines</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label"><span>Within ±${state.thresholds.toleranceCycles} Cycles</span><span>↑</span></div>
        <div class="kpi-value">${es.withinPct.toFixed(1)}%</div>
        <div class="kpi-sub">${es.withinCount} of ${es.n} test engines</div>
      </div>
      <div class="kpi-card violet">
        <div class="kpi-label"><span>Best Classifier F1</span><span>≤30 cyc</span></div>
        <div class="kpi-value">${bestCls.F1.toFixed(3)}</div>
        <div class="kpi-sub">${bestCls.model} · AUC ${bestCls.ROC_AUC.toFixed(3)}</div>
      </div>
      <div class="kpi-card rose">
        <div class="kpi-label"><span>Critical Engines</span><span>≤${state.thresholds.criticalMax} cyc</span></div>
        <div class="kpi-value">${es.crit}</div>
        <div class="kpi-sub">${es.warn} warning · ${es.healthy} healthy</div>
      </div>
    `;

    document.getElementById("ovTolLabel").textContent = state.thresholds.toleranceCycles;
    document.getElementById("ovScatterBadge").textContent = `${es.n} Engines`;
    document.getElementById("ovResBadge").textContent = `MAE ${es.mae.toFixed(1)}`;

    // Scatter: True vs Pred with ±tolerance band
    const tol = state.thresholds.toleranceCycles;
    const ptsOk = [];
    const ptsMiss = [];
    state.engines.forEach((e) => {
      const pt = { x: e.trueRul, y: e.predRul, unit: e.unit, err: e.predRul - e.trueRul };
      if (Math.abs(pt.err) <= tol) ptsOk.push(pt);
      else ptsMiss.push(pt);
    });

    upsertChart("ovPredScatter", {
      type: "scatter",
      data: {
        datasets: [
          {
            label: `Within ±${tol}`,
            data: ptsOk,
            backgroundColor: COLORS.white,
            borderColor: "rgba(255,255,255,0.4)",
            borderWidth: 1,
            pointRadius: 4,
            pointHoverRadius: 6,
            pointHoverBackgroundColor: COLORS.white
          },
          {
            label: `Missed > ±${tol}`,
            data: ptsMiss,
            backgroundColor: COLORS.grey,
            borderColor: "rgba(142,142,142,0.5)",
            borderWidth: 1,
            pointRadius: 4,
            pointHoverRadius: 6,
            pointHoverBackgroundColor: COLORS.grey
          },
          {
            label: "Ideal (y = x)",
            data: [{ x: 0, y: 0 }, { x: 150, y: 150 }],
            borderColor: COLORS.whiteSoft,
            borderDash: [6, 5],
            borderWidth: 1.5,
            pointRadius: 0,
            showLine: true
          },
          {
            label: `+${tol} band`,
            data: [{ x: 0, y: tol }, { x: 150, y: 150 + tol }],
            borderColor: COLORS.whiteSoft2,
            borderDash: [3, 4],
            borderWidth: 1,
            pointRadius: 0,
            showLine: true
          },
          {
            label: `-${tol} band`,
            data: [{ x: tol, y: 0 }, { x: 150, y: 150 - tol }],
            borderColor: COLORS.whiteSoft2,
            borderDash: [3, 4],
            borderWidth: 1,
            pointRadius: 0,
            showLine: true
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, els) => {
          if (els.length && els[0].datasetIndex < 2) {
            const ds = charts.ovPredScatter.data.datasets[els[0].datasetIndex];
            openDrawer(ds.data[els[0].index].unit);
          }
        },
        scales: {
          x: { min: 0, max: 150, title: { display: true, text: "True RUL (cycles)", font: { size: 12, weight: 600 } } },
          y: { min: 0, max: 145, title: { display: true, text: "Predicted RUL (cycles)", font: { size: 12, weight: 600 } } }
        },
        plugins: {
          legend: { position: "top", labels: { boxWidth: 10, filter: (i) => !i.text.includes("band") } },
          tooltip: {
            filter: (item) => item.datasetIndex < 2,
            callbacks: {
              label: (ctx) => {
                const p = ctx.raw;
                return `Engine #${p.unit}: True ${p.x}, Pred ${p.y.toFixed(1)} (${p.err >= 0 ? "+" : ""}${p.err.toFixed(1)})`;
              }
            }
          }
        }
      }
    });

    // Residual histogram
    const binEdges = [-60, -45, -30, -15, 0, 15, 30, 45, 60];
    const binLabels = ["-60 to -45", "-45 to -30", "-30 to -15", "-15 to 0", "0 to +15", "+15 to +30", "+30 to +45", "+45 to +60"];
    const counts = new Array(binLabels.length).fill(0);
    state.engines.forEach((e) => {
      const err = e.predRul - e.trueRul;
      const idx = Math.max(0, Math.min(counts.length - 1, Math.floor((err + 60) / 15)));
      counts[idx]++;
    });
    upsertChart("ovResidualHist", {
      type: "bar",
      data: {
        labels: binLabels,
        datasets: [{
          label: "Engines",
          data: counts,
          backgroundColor: binEdges.slice(0, -1).map((edge) =>
            Math.abs(edge + 7.5) <= tol ? COLORS.white : edge < 0 ? COLORS.greySoft : COLORS.greySoft2
          ),
          borderColor: "rgba(255,255,255,0.3)",
          borderWidth: 1,
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { title: { display: true, text: "Error = Pred − True (cycles)", font: { size: 12, weight: 600 } }, ticks: { maxRotation: 35 } },
          y: { beginAtZero: true, title: { display: true, text: "Number of Engines", font: { size: 12, weight: 600 } } }
        }
      }
    });

    renderDriftChart("ovDriftChart", ovDriftSensor);

    // Health doughnut
    upsertChart("ovHealthDoughnut", {
      type: "doughnut",
      data: {
        labels: [
          `Critical (≤${state.thresholds.criticalMax})`,
          `Warning (${state.thresholds.criticalMax + 1}–${state.thresholds.warningMax})`,
          `Healthy (>${state.thresholds.warningMax})`
        ],
        datasets: [{
          data: [es.crit, es.warn, es.healthy],
          backgroundColor: [COLORS.white, COLORS.greySoft, COLORS.greySoft2],
          borderColor: "#0a0a0a",
          borderWidth: 4,
          hoverOffset: 8
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "70%",
        plugins: {
          legend: { position: "bottom", labels: { padding: 16, boxWidth: 14, font: { size: 12, weight: 500 } } }
        },
        animation: { animateScale: true, animateRotate: true }
      }
    });
      }
    });
  }

  function renderDriftChart(canvasId, sensorKey) {
    const d = DEFAULT.drift;
    const sMeta = DEFAULT.sensors.find((s) => s.sensor === sensorKey);
    const series = d.series[sensorKey];
    upsertChart(canvasId, {
      type: "line",
      data: {
        labels: d.cyclesBeforeFailure,
        datasets: [
          {
            label: "p90",
            data: series.p90,
            borderColor: "transparent",
            backgroundColor: COLORS.whiteSoft2,
            fill: "+2",
            pointRadius: 0,
            tension: 0.4
          },
          {
            label: `${sensorKey} median`,
            data: series.median,
            borderColor: COLORS.white,
            borderWidth: 2.5,
            pointRadius: 0,
            tension: 0.4
          },
          {
            label: "p10",
            data: series.p10,
            borderColor: "transparent",
            backgroundColor: COLORS.whiteSoft2,
            pointRadius: 0,
            tension: 0.4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { filter: (i) => i.text.includes("median"), font: { size: 11, weight: 500 } } },
          tooltip: {
            callbacks: {
              title: (items) => `${items[0].label} cycles before failure`,
              label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y}`
            }
          }
        },
        scales: {
          x: { title: { display: true, text: "Cycles before failure (0 = failure)", font: { size: 12, weight: 600 } } },
          y: { title: { display: true, text: sMeta ? `${sMeta.name} (${sMeta.unit})` : sensorKey, font: { size: 12, weight: 600 } } }
        }
      }
    });
  }

  /* ==================== 2. LIVE SIMULATOR ==================== */
  function initSimulatorData() {
    const picker = document.getElementById("simEnginePicker");
    picker.innerHTML = state.engines
      .map((e) => `<option value="${e.unit}">Engine #${e.unit} (True ${e.trueRul})</option>`)
      .join("");
    loadEngineIntoSimulator(1, false);
    document.getElementById("simModelRmse").textContent = DEFAULT.ridgeModel.testRmse.toFixed(2);
  }

  function loadEngineIntoSimulator(unit, shouldToast = true) {
    const eng = state.engines.find((e) => e.unit === Number(unit)) || state.engines[0];
    if (!eng) return;
    simSensors = { ...eng.sensors };
    simTrueRul = eng.trueRul;
    simSourceText = `Loaded: Engine #${eng.unit} (cycle ${eng.lastCycle})`;
    const picker = document.getElementById("simEnginePicker");
    if (picker) picker.value = eng.unit;
    if (activeView === "simulator") renderSimulator();
    if (shouldToast) toast(`Loaded Engine #${eng.unit} telemetry into Simulator`);
  }

  function loadPreset(kind) {
    const sorted = state.engines.slice().sort((a, b) => a.trueRul - b.trueRul);
    let target;
    if (kind === "critical") target = sorted[Math.floor(sorted.length * 0.05)];
    else if (kind === "warning") target = sorted.find((e) => e.trueRul >= 30 && e.trueRul <= 42) || sorted[25];
    else target = sorted[Math.floor(sorted.length * 0.9)];
    loadEngineIntoSimulator(target.unit, true);
  }

  function computeSimPrediction() {
    const m = DEFAULT.ridgeModel;
    let pred = m.intercept;
    let pc1 = 0, pc2 = 0;
    const contribs = [];
    for (let i = 0; i < m.features.length; i++) {
      const f = m.features[i];
      const val = simSensors[f] ?? m.means[i];
      const z = (val - m.means[i]) / m.stds[i];
      const c = m.weights[i] * z;
      pred += c;
      pc1 += z * m.pc1Vec[i];
      pc2 += z * m.pc2Vec[i];
      contribs.push({ sensor: f, impact: c });
    }
    const clamped = Math.max(0, Math.min(125, pred));
    // Smooth logistic failure-within-30 probability centered at 30 cycles
    const failProb = 1 / (1 + Math.exp((clamped - 30) / 8));
    contribs.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
    return { rul: clamped, failProb, pc1, pc2, contribs: contribs.slice(0, 8) };
  }

  function renderSimulator() {
    const container = document.getElementById("simSliders");
    if (!container.children.length) {
      // Build slider controls once
      container.innerHTML = DEFAULT.sensors
        .map((s) => {
          const step = s.std < 0.05 ? 0.0005 : s.std < 0.5 ? 0.01 : s.std < 5 ? 0.1 : 0.5;
          const min = Number((s.min - s.std * 0.5).toFixed(4));
          const max = Number((s.max + s.std * 0.5).toFixed(4));
          return `
            <div class="sensor-ctrl">
              <div class="sensor-ctrl-head">
                <div class="sensor-ctrl-name"><span>${s.sensor}</span>${s.name}</div>
                <input type="number" class="sensor-ctrl-input" data-sensor="${s.sensor}" step="${step}" value="${simSensors[s.sensor] ?? s.mean}" />
              </div>
              <input type="range" class="slider" data-sensor="${s.sensor}" min="${min}" max="${max}" step="${step}" value="${simSensors[s.sensor] ?? s.mean}" />
              <div class="sensor-ctrl-foot">
                <span>${min}</span>
                <span>r=${s.r.toFixed(2)}</span>
                <span>${max}</span>
              </div>
            </div>
          `;
        })
        .join("");

      container.querySelectorAll('input[type="range"]').forEach((r) => {
        r.addEventListener("input", (e) => {
          const s = e.target.dataset.sensor;
          const v = parseFloat(e.target.value);
          simSensors[s] = v;
          const num = container.querySelector(`input[type="number"][data-sensor="${s}"]`);
          if (num) num.value = v;
          simSourceText = "Custom sensor simulation (edited)";
          updateSimulatorOutputs();
        });
      });

      container.querySelectorAll('input[type="number"]').forEach((n) => {
        n.addEventListener("input", (e) => {
          const s = e.target.dataset.sensor;
          const v = parseFloat(e.target.value);
          if (Number.isNaN(v)) return;
          simSensors[s] = v;
          const rng = container.querySelector(`input[type="range"][data-sensor="${s}"]`);
          if (rng) rng.value = v;
          simSourceText = "Custom sensor simulation (edited)";
          updateSimulatorOutputs();
        });
      });
    } else {
      // Sync existing controls to simSensors
      DEFAULT.sensors.forEach((s) => {
        const val = simSensors[s.sensor] ?? s.mean;
        const rng = container.querySelector(`input[type="range"][data-sensor="${s.sensor}"]`);
        const num = container.querySelector(`input[type="number"][data-sensor="${s.sensor}"]`);
        if (rng) rng.value = val;
        if (num) num.value = val;
      });
    }
    updateSimulatorOutputs();
  }

  function updateSimulatorOutputs() {
    const res = computeSimPrediction();
    const h = healthOf(res.rul);
    const arcLen = 414.7; // 270° of r=88
    const pct = Math.max(0, Math.min(1, res.rul / 125));
    const arc = document.getElementById("simGaugeArc");
    arc.setAttribute("stroke-dasharray", `${(arcLen * pct).toFixed(1)} 552.9`);
    arc.setAttribute("stroke", h.color);
    document.getElementById("simGaugeVal").textContent = Math.round(res.rul);
    document.getElementById("simSourceLabel").textContent = simSourceText;

    const badge = document.getElementById("simStateBadge");
    badge.className = `badge ${h.badge}`;
    badge.textContent = h.label;

    document.getElementById("simFailProb").textContent = `${Math.round(res.failProb * 100)}%`;
    document.getElementById("simFailProb").style.color =
      res.failProb > 0.6 ? COLORS.grey : res.failProb > 0.3 ? COLORS.grey : COLORS.grey;
    document.getElementById("simTrueCompare").textContent = simTrueRul !== null ? `${simTrueRul} cyc` : "—";
    document.getElementById("simPcaPos").textContent = `${res.pc1.toFixed(1)}, ${res.pc2.toFixed(1)}`;

    upsertChart("simContribChart", {
      type: "bar",
      data: {
        labels: res.contribs.map((c) => c.sensor),
        datasets: [{
          label: "RUL impact (cycles)",
          data: res.contribs.map((c) => Number(c.impact.toFixed(2))),
          backgroundColor: res.contribs.map((c) => (c.impact >= 0 ? COLORS.white : COLORS.grey)),
          borderColor: "rgba(255,255,255,0.3)",
          borderWidth: 1,
          borderRadius: 6
        }]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { title: { display: true, text: "Cycles contribution vs fleet mean", font: { size: 12, weight: 600 } } },
          y: { grid: { display: false } }
        }
      }
    });
  }

  /* ==================== 3. REGRESSION ==================== */
  function renderRegression() {
    const asc = regMetric === "RMSE" || regMetric === "MAE";
    const sorted = state.regression.slice().sort((a, b) => (asc ? a[regMetric] - b[regMetric] : b[regMetric] - a[regMetric]));
    const bestRmse = state.regression.slice().sort((a, b) => a.RMSE - b.RMSE)[0] || { model: "—", RMSE: 0, MAE: 0, R2: 0, train_s: 0 };
    const fastest = state.regression.slice().sort((a, b) => a.train_s - b.train_s)[0] || { model: "—", train_s: 0 };
    const naive = DEFAULT.meta.naiveRmse;
    const gain = (((naive - bestRmse.RMSE) / naive) * 100).toFixed(1);

    document.getElementById("regKpis").innerHTML = `
      <div class="kpi-card emerald">
        <div class="kpi-label"><span>Best RMSE</span><span>↓</span></div>
        <div class="kpi-value">${bestRmse.RMSE.toFixed(2)}</div>
        <div class="kpi-sub">${bestRmse.model}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>vs. Naive Baseline</span><span>${naive} cyc</span></div>
        <div class="kpi-value delta-good">-${gain}%</div>
        <div class="kpi-sub">Mean-guess error cut sharply</div>
      </div>
      <div class="kpi-card violet">
        <div class="kpi-label"><span>Best R² Score</span><span>↑</span></div>
        <div class="kpi-value">${Math.max(...state.regression.map((m) => m.R2), 0).toFixed(3)}</div>
        <div class="kpi-sub">${state.regression.length} models benchmarked</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label"><span>Fastest Model</span><span>train time</span></div>
        <div class="kpi-value">${fastest.train_s.toFixed(1)}s</div>
        <div class="kpi-sub">${fastest.model}</div>
      </div>
    `;

    upsertChart("regBarChart", {
      type: "bar",
      data: {
        labels: sorted.map((m) => m.model),
        datasets: [{
          label: regMetric,
          data: sorted.map((m) => m[regMetric]),
          backgroundColor: sorted.map((_, i) => (i === 0 ? COLORS.white : i < 3 ? COLORS.grey : COLORS.greySoft2)),
          borderColor: "rgba(255,255,255,0.3)",
          borderWidth: 1,
          borderRadius: 6,
          barPercentage: 0.72
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 40, minRotation: 30, font: { size: 11 } } },
          y: {
            beginAtZero: regMetric !== "RMSE" && regMetric !== "MAE",
            title: { display: true, text: regMetric === "within20_pct" ? "Within ±20 cycles (%)" : regMetric, font: { size: 12, weight: 600 } }
          }
        }
      }
    });

    upsertChart("regSpeedScatter", {
      type: "scatter",
      data: {
        datasets: [{
          label: "Models",
          data: state.regression.map((m) => ({ x: Math.max(0.05, m.train_s), y: m.RMSE, name: m.model })),
          backgroundColor: COLORS.white,
          borderColor: "rgba(255,255,255,0.5)",
          borderWidth: 1,
          pointRadius: 5,
          pointHoverRadius: 8,
          pointHoverBackgroundColor: COLORS.grey
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.raw.name}: RMSE ${ctx.raw.y.toFixed(2)}, ${ctx.raw.x.toFixed(1)}s`
            }
          }
        },
        scales: {
          x: { type: "logarithmic", title: { display: true, text: "Training Time (s, log scale)", font: { size: 12, weight: 600 } } },
          y: { title: { display: true, text: "RMSE (cycles → lower is better)", font: { size: 12, weight: 600 } } }
        }
      }
    });

    const tbody = document.getElementById("regTableBody");
    tbody.innerHTML = "";
    sorted.forEach((m, idx) => {
      const realIdx = state.regression.indexOf(m);
      const isBest = m.RMSE <= bestRmse.RMSE + 0.001;
      const tr = document.createElement("tr");
      if (isBest) tr.className = "row-best";

      const tdRank = document.createElement("td");
      tdRank.className = "mono";
      tdRank.style.color = isBest ? COLORS.grey : "var(--text-muted)";
      tdRank.textContent = idx + 1;
      tr.appendChild(tdRank);

      const tdModel = document.createElement("td");
      tdModel.appendChild(makeEditableSpan({
        value: m.model,
        isText: true,
        onCommit: (v) => { state.regression[realIdx].model = v; saveState(); renderRegression(); toast(`Renamed model to ${v}`); }
      }));
      tr.appendChild(tdModel);

      const specs = [
        ["RMSE", 2, 0.01, 0, 200],
        ["MAE", 2, 0.01, 0, 200],
        ["R2", 3, 0.001, -5, 1],
        ["within20_pct", 1, 0.5, 0, 100],
        ["train_s", 1, 0.1, 0, 9999]
      ];
      specs.forEach(([key, dec, step, min, max]) => {
        const td = document.createElement("td");
        td.className = "num";
        td.appendChild(makeEditableSpan({
          value: m[key],
          display: key === "within20_pct" ? `${Number(m[key]).toFixed(0)}%` : key === "train_s" ? `${Number(m[key]).toFixed(1)}s` : Number(m[key]).toFixed(dec),
          step, min, max,
          onCommit: (v) => { state.regression[realIdx][key] = v; saveState(); renderRegression(); toast(`Updated ${m.model} ${key}`); }
        }));
        tr.appendChild(td);
      });

      const tdStatus = document.createElement("td");
      tdStatus.className = "center";
      tdStatus.innerHTML = isBest
        ? `<span class="badge badge-emerald">★ Best</span>`
        : m.RMSE <= 19
          ? `<span class="badge badge-cyan">Strong</span>`
          : `<span class="badge badge-amber">Baseline</span>`;
      tr.appendChild(tdStatus);

      const tdDel = document.createElement("td");
      tdDel.className = "center";
      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-sm btn-icon btn-ghost";
      delBtn.textContent = "✕";
      delBtn.title = "Delete model";
      delBtn.addEventListener("click", () => {
        if (state.regression.length <= 1) return toast("Keep at least 1 model");
        state.regression.splice(realIdx, 1);
        saveState();
        renderRegression();
        toast(`Removed ${m.model}`);
      });
      tdDel.appendChild(delBtn);
      tr.appendChild(tdDel);

      tbody.appendChild(tr);
    });
  }

  /* ==================== 4. CLASSIFICATION ==================== */
  function renderClassification() {
    const sorted = state.classification.slice().sort((a, b) => b[clsMetric] - a[clsMetric]);
    const bestF1 = state.classification.slice().sort((a, b) => b.F1 - a.F1)[0] || { model: "—", F1: 0, Recall: 0, ROC_AUC: 0 };
    const bestAuc = state.classification.slice().sort((a, b) => b.ROC_AUC - a.ROC_AUC)[0] || { model: "—", ROC_AUC: 0 };
    const bestMulti = state.multiclass.slice().sort((a, b) => b.Accuracy - a.Accuracy)[0] || { model: "—", Accuracy: 0, F1_macro: 0 };

    document.getElementById("clsKpis").innerHTML = `
      <div class="kpi-card emerald">
        <div class="kpi-label"><span>Best Binary F1</span><span>≤30 cyc</span></div>
        <div class="kpi-value">${bestF1.F1.toFixed(3)}</div>
        <div class="kpi-sub">${bestF1.model}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>Best ROC-AUC</span><span>↑</span></div>
        <div class="kpi-value">${bestAuc.ROC_AUC.toFixed(3)}</div>
        <div class="kpi-sub">${bestAuc.model}</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label"><span>Engines Fail ≤30</span><span>test set</span></div>
        <div class="kpi-value">${state.engines.filter((e) => e.trueRul <= 30).length}</div>
        <div class="kpi-sub">of ${state.engines.length} unseen engines</div>
      </div>
      <div class="kpi-card violet">
        <div class="kpi-label"><span>Best 3-State Acc</span><span>multiclass</span></div>
        <div class="kpi-value">${(bestMulti.Accuracy * 100).toFixed(0)}%</div>
        <div class="kpi-sub">${bestMulti.model} · F1 ${bestMulti.F1_macro.toFixed(3)}</div>
      </div>
    `;

    upsertChart("clsBarChart", {
      type: "bar",
      data: {
        labels: sorted.map((m) => m.model),
        datasets: [{
          label: clsMetric,
          data: sorted.map((m) => m[clsMetric]),
          backgroundColor: sorted.map((_, i) => (i === 0 ? COLORS.white : COLORS.greySoft2)),
          borderColor: "rgba(255,255,255,0.3)",
          borderWidth: 1,
          borderRadius: 6,
          barPercentage: 0.72
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 40, minRotation: 30, font: { size: 11 } } },
          y: { beginAtZero: true, max: 1, title: { display: true, text: clsMetric === "ROC_AUC" ? "ROC-AUC" : clsMetric, font: { size: 12, weight: 600 } } }
        }
      }
    });

    upsertChart("clsPrScatter", {
      type: "scatter",
      data: {
        datasets: [{
          label: "Classifiers",
          data: state.classification.map((m) => ({ x: m.Recall, y: m.Precision, name: m.model, f1: m.F1 })),
          backgroundColor: COLORS.white,
          borderColor: "rgba(255,255,255,0.5)",
          borderWidth: 1,
          pointRadius: 5,
          pointHoverRadius: 8,
          pointHoverBackgroundColor: COLORS.grey
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.raw.name}: Rec ${ctx.raw.x.toFixed(2)}, Prec ${ctx.raw.y.toFixed(3)}, F1 ${ctx.raw.f1.toFixed(3)}`
            }
          }
        },
        scales: {
          x: { min: 0.55, max: 1.0, title: { display: true, text: "Recall ↑ (catch failing engines)", font: { size: 12, weight: 600 } } },
          y: { min: 0.7, max: 1.0, title: { display: true, text: "Precision ↑ (avoid false alarms)", font: { size: 12, weight: 600 } } }
        }
      }
    });

    // Editable binary table
    const tbody = document.getElementById("clsTableBody");
    tbody.innerHTML = "";
    sorted.forEach((m) => {
      const realIdx = state.classification.indexOf(m);
      const tr = document.createElement("tr");
      if (m.model === bestF1.model) tr.className = "row-best";

      const tdM = document.createElement("td");
      tdM.appendChild(makeEditableSpan({
        value: m.model, isText: true,
        onCommit: (v) => { state.classification[realIdx].model = v; saveState(); renderClassification(); }
      }));
      tr.appendChild(tdM);

      ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"].forEach((k) => {
        const td = document.createElement("td");
        td.className = "num";
        td.appendChild(makeEditableSpan({
          value: m[k], display: Number(m[k]).toFixed(3), step: 0.005, min: 0, max: 1,
          onCommit: (v) => { state.classification[realIdx][k] = v; saveState(); renderClassification(); toast(`Updated ${m.model} ${k}`); }
        }));
        tr.appendChild(td);
      });

      const tdDel = document.createElement("td");
      tdDel.className = "center";
      const del = document.createElement("button");
      del.className = "btn btn-sm btn-icon btn-ghost";
      del.textContent = "✕";
      del.addEventListener("click", () => {
        if (state.classification.length <= 1) return toast("Keep at least 1 model");
        state.classification.splice(realIdx, 1);
        saveState();
        renderClassification();
      });
      tdDel.appendChild(del);
      tr.appendChild(tdDel);
      tbody.appendChild(tr);
    });

    // Multiclass chart + editable table
    const ms = state.multiclass.slice().sort((a, b) => b.Accuracy - a.Accuracy);
    upsertChart("multiBarChart", {
      type: "bar",
      data: {
        labels: ms.map((m) => m.model.replace(" (Hist)", "").replace(" (Neural Net)", "")),
        datasets: [
          { label: "Accuracy", data: ms.map((m) => m.Accuracy), backgroundColor: COLORS.white, borderColor: "rgba(255,255,255,0.3)", borderWidth: 1, borderRadius: 6 },
          { label: "Macro-F1", data: ms.map((m) => m.F1_macro), backgroundColor: COLORS.grey, borderColor: "rgba(142,142,142,0.4)", borderWidth: 1, borderRadius: 6 }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: "top", labels: { boxWidth: 10, padding: 20, font: { size: 11, weight: 500 } } } },
        scales: { y: { beginAtZero: true, min: 0.7, max: 1.0, title: { display: true, text: "Score", font: { size: 12, weight: 600 } } } }
      }
    });

    const mBody = document.getElementById("multiTableBody");
    mBody.innerHTML = "";
    ms.forEach((m) => {
      const realIdx = state.multiclass.indexOf(m);
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = m.model;
      tr.appendChild(tdName);
      ["Accuracy", "F1_macro"].forEach((k) => {
        const td = document.createElement("td");
        td.className = "num";
        td.appendChild(makeEditableSpan({
          value: m[k], display: Number(m[k]).toFixed(3), step: 0.005, min: 0, max: 1,
          onCommit: (v) => { state.multiclass[realIdx][k] = v; saveState(); renderClassification(); }
        }));
        tr.appendChild(td);
      });
      mBody.appendChild(tr);
    });
  }

  /* ==================== 5. ENGINE EXPLORER ==================== */
  function getFilteredEngines() {
    const q = document.getElementById("engSearch").value.trim().toLowerCase();
    const filter = document.getElementById("engFilter").value;
    const sort = document.getElementById("engSort").value;
    const tol = state.thresholds.toleranceCycles;

    const list = state.engines.filter((e) => {
      if (q && !String(e.unit).includes(q)) return false;
      const err = Math.abs(e.predRul - e.trueRul);
      const h = healthOf(e.trueRul).key;
      if (filter === "within") return err <= tol;
      if (filter === "missed") return err > tol;
      if (filter === "critical") return h === "critical";
      if (filter === "warning") return h === "warning";
      if (filter === "healthy") return h === "healthy";
      return true;
    });

    if (sort === "absDesc") list.sort((a, b) => Math.abs(b.predRul - b.trueRul) - Math.abs(a.predRul - a.trueRul));
    else if (sort === "trueAsc") list.sort((a, b) => a.trueRul - b.trueRul);
    else if (sort === "predAsc") list.sort((a, b) => a.predRul - b.predRul);
    else list.sort((a, b) => a.unit - b.unit);
    return list;
  }

  function renderEngines() {
    document.getElementById("thrCritical").value = state.thresholds.criticalMax;
    document.getElementById("thrWarning").value = state.thresholds.warningMax;
    document.getElementById("thrTolerance").value = state.thresholds.toleranceCycles;

    const list = getFilteredEngines();
    const s = engineStats(list);
    const tol = state.thresholds.toleranceCycles;

    document.getElementById("engKpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label"><span>Filtered Engines</span><span>of ${state.engines.length}</span></div>
        <div class="kpi-value">${s.n}</div>
        <div class="kpi-sub">${s.crit} critical · ${s.warn} warning</div>
      </div>
      <div class="kpi-card emerald">
        <div class="kpi-label"><span>RMSE (Filtered)</span><span>live</span></div>
        <div class="kpi-value">${s.rmse.toFixed(2)}</div>
        <div class="kpi-sub">MAE ${s.mae.toFixed(2)} cycles</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label"><span>Within ±${tol} Cycles</span><span>live</span></div>
        <div class="kpi-value">${s.withinPct.toFixed(1)}%</div>
        <div class="kpi-sub">${s.withinCount} hits · ${s.n - s.withinCount} misses</div>
      </div>
      <div class="kpi-card rose">
        <div class="kpi-label"><span>Worst Error</span><span>|Pred − True|</span></div>
        <div class="kpi-value">${list.length ? Math.max(...list.map((e) => Math.abs(e.predRul - e.trueRul))).toFixed(1) : "0.0"}</div>
        <div class="kpi-sub">cycles absolute error</div>
      </div>
    `;

    document.getElementById("engChartBadge").textContent = `${list.length} shown`;

    upsertChart("engCompareChart", {
      type: "line",
      data: {
        labels: list.map((e) => `#${e.unit}`),
        datasets: [
          {
            label: "True RUL",
            data: list.map((e) => e.trueRul),
            borderColor: COLORS.grey,
            backgroundColor: "rgba(142,142,142,0.22)",
            borderWidth: 2,
            pointRadius: 2.5,
            tension: 0.25
          },
          {
            label: "Predicted RUL",
            data: list.map((e) => e.predRul),
            borderColor: COLORS.white,
            backgroundColor: "rgba(255,255,255,0.22)",
            borderWidth: 2,
            pointRadius: 2.5,
            tension: 0.25
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, els) => {
          if (els.length && list[els[0].index]) openDrawer(list[els[0].index].unit);
        },
        plugins: { legend: { position: "top", labels: { boxWidth: 10 } } },
        scales: {
          x: { ticks: { maxTicksLimit: 20 } },
          y: { beginAtZero: true, title: { display: true, text: "RUL (cycles)" } }
        }
      }
    });

    const tbody = document.getElementById("engTableBody");
    tbody.innerHTML = "";
    list.forEach((e) => {
      const err = e.predRul - e.trueRul;
      const absErr = Math.abs(err);
      const ok = absErr <= tol;
      const h = healthOf(e.trueRul);
      const tr = document.createElement("tr");
      if (e.unit === selectedUnit) tr.className = "row-selected";

      tr.innerHTML = `<td class="mono"><strong>#${e.unit}</strong></td><td class="num mono" style="color:var(--text-secondary)">${e.lastCycle}</td>`;

      const tdTrue = document.createElement("td");
      tdTrue.className = "num";
      tdTrue.appendChild(makeEditableSpan({
        value: e.trueRul, display: e.trueRul.toFixed(0), step: 1, min: 0, max: 300,
        onCommit: (v) => { e.trueRul = Math.round(v); saveState(); renderEngines(); toast(`Engine #${e.unit} True RUL → ${e.trueRul}`); }
      }));
      tr.appendChild(tdTrue);

      const tdPred = document.createElement("td");
      tdPred.className = "num";
      tdPred.appendChild(makeEditableSpan({
        value: e.predRul, display: e.predRul.toFixed(1), step: 0.5, min: 0, max: 300,
        onCommit: (v) => { e.predRul = Number(v.toFixed(1)); saveState(); renderEngines(); toast(`Engine #${e.unit} Pred RUL → ${e.predRul}`); }
      }));
      tr.appendChild(tdPred);

      const tdErr = document.createElement("td");
      tdErr.className = "num mono";
      tdErr.style.color = err > tol ? COLORS.grey : err < -tol ? COLORS.grey : "var(--text-secondary)";
      tdErr.textContent = `${err >= 0 ? "+" : ""}${err.toFixed(1)}`;
      tr.appendChild(tdErr);

      const tdAbs = document.createElement("td");
      tdAbs.className = "num mono";
      tdAbs.textContent = absErr.toFixed(1);
      tr.appendChild(tdAbs);

      const tdHit = document.createElement("td");
      tdHit.className = "center";
      tdHit.innerHTML = `<span class="badge ${ok ? "badge-emerald" : "badge-rose"}">${ok ? "✓" : "✗"}</span>`;
      tr.appendChild(tdHit);

      const tdH = document.createElement("td");
      tdH.className = "center";
      tdH.innerHTML = `<span class="badge ${h.badge}">${h.label}</span>`;
      tr.appendChild(tdH);

      const tdIns = document.createElement("td");
      tdIns.className = "center";
      const btn = document.createElement("button");
      btn.className = "btn btn-sm btn-ghost";
      btn.textContent = "Inspect";
      btn.addEventListener("click", () => openDrawer(e.unit));
      tdIns.appendChild(btn);
      tr.appendChild(tdIns);

      tbody.appendChild(tr);
    });
  }

  /* ==================== 6. PCA & SENSORS ==================== */
  function renderPcaView() {
    const m = DEFAULT.meta;
    document.getElementById("pcaKpis").innerHTML = `
      <div class="kpi-card violet">
        <div class="kpi-label"><span>PC1 Variance</span><span>exact</span></div>
        <div class="kpi-value">${m.pcaVar[0]}%</div>
        <div class="kpi-sub">Primary degradation axis</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label"><span>PC2 Variance</span><span>exact</span></div>
        <div class="kpi-value">${m.pcaVar[1]}%</div>
        <div class="kpi-sub">Total: ${(m.pcaVar[0] + m.pcaVar[1]).toFixed(1)}% in 2D</div>
      </div>
      <div class="kpi-card emerald">
        <div class="kpi-label"><span>K-Means Silhouette</span><span>k = 3</span></div>
        <div class="kpi-value">${m.kmeansSilhouette}</div>
        <div class="kpi-sub">Unsupervised cluster separation</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label"><span>Cluster Mean RUL</span><span>k = 3</span></div>
        <div class="kpi-value" style="font-size:1.35rem;">${m.kmeansMeanRul.join(" / ")}</div>
        <div class="kpi-sub">Near-failure cluster isolated</div>
      </div>
    `;

    // Real PCA projection colored by live health state
    const groups = { critical: [], warning: [], healthy: [] };
    state.engines.forEach((e) => {
      const h = healthOf(e.trueRul).key;
      groups[h].push({ x: e.pc1, y: e.pc2, unit: e.unit, trueRul: e.trueRul, predRul: e.predRul });
    });

    const simRes = computeSimPrediction();
    upsertChart("pcaScatterChart", {
      type: "scatter",
      data: {
        datasets: [
          { label: `Critical (≤${state.thresholds.criticalMax})`, data: groups.critical, backgroundColor: COLORS.grey, pointRadius: 5.5 },
          { label: `Warning (≤${state.thresholds.warningMax})`, data: groups.warning, backgroundColor: COLORS.grey, pointRadius: 5.5 },
          { label: `Healthy (>${state.thresholds.warningMax})`, data: groups.healthy, backgroundColor: COLORS.grey, pointRadius: 5 },
          {
            label: "Simulator Point",
            data: [{ x: Number(simRes.pc1.toFixed(2)), y: Number(simRes.pc2.toFixed(2)), unit: "SIM", trueRul: simTrueRul }],
            backgroundColor: "#ffffff",
            borderColor: COLORS.white,
            borderWidth: 2.5,
            pointRadius: 8,
            pointStyle: "rectRot"
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        onClick: (_, els) => {
          if (els.length && els[0].datasetIndex < 3) {
            const ds = charts.pcaScatterChart.data.datasets[els[0].datasetIndex];
            openDrawer(ds.data[els[0].index].unit);
          }
        },
        plugins: {
          legend: { position: "top", labels: { boxWidth: 10 } },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const p = ctx.raw;
                return p.unit === "SIM"
                  ? `Simulator: (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`
                  : `Engine #${p.unit}: True RUL ${p.trueRul} · (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`;
              }
            }
          }
        },
        scales: {
          x: { title: { display: true, text: `PC1 (${m.pcaVar[0]}% variance)` } },
          y: { title: { display: true, text: `PC2 (${m.pcaVar[1]}% variance)` } }
        }
      }
    });

    // Sensor correlation horizontal bar
    upsertChart("sensorCorrChart", {
      type: "bar",
      data: {
        labels: DEFAULT.sensors.map((s) => `${s.sensor} · ${s.name}`),
        datasets: [{
          label: "Pearson |r| with RUL",
          data: DEFAULT.sensors.map((s) => s.absR),
          backgroundColor: DEFAULT.sensors.map((s) => (s.r < 0 ? "rgba(244, 63, 94, 0.78)" : "rgba(16, 185, 129, 0.78)")),
          borderRadius: 5
        }]
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const s = DEFAULT.sensors[ctx.dataIndex];
                return `r = ${s.r.toFixed(3)} (${s.r < 0 ? "rises before failure" : "drops before failure"})`;
              }
            }
          }
        },
        scales: {
          x: { min: 0, max: 0.85, title: { display: true, text: "|r| correlation with clipped RUL" } },
          y: { grid: { display: false } }
        }
      }
    });

    renderDriftChart("pcaDriftChart", pcaDriftSensor);

    document.getElementById("sensorStatsBody").innerHTML = DEFAULT.sensors
      .map((s) => `
        <tr>
          <td class="mono" style="color:var(--cyan); font-weight:600;">${s.sensor}</td>
          <td style="color:var(--text-secondary)">${s.desc}</td>
          <td class="num mono">${s.mean.toFixed(2)}</td>
          <td class="num mono" style="color:${s.r < 0 ? COLORS.grey : COLORS.grey}">${s.r >= 0 ? "+" : ""}${s.r.toFixed(3)}</td>
        </tr>
      `).join("");
  }

  /* ==================== ENGINE INSPECTOR DRAWER ==================== */
  function openDrawer(unit) {
    const eng = state.engines.find((e) => e.unit === Number(unit));
    if (!eng) return;
    selectedUnit = eng.unit;
    const h = healthOf(eng.trueRul);
    const err = eng.predRul - eng.trueRul;

    document.getElementById("drawerTitle").textContent = `Engine #${eng.unit}`;
    document.getElementById("drawerSub").textContent = `Last cycle: ${eng.lastCycle} · PC (${eng.pc1.toFixed(2)}, ${eng.pc2.toFixed(2)})`;

    const sensorHtml = DEFAULT.sensors
      .map((s) => `<div class="mini-sensor-item"><span class="s-key">${s.sensor}</span><span class="s-val">${eng.sensors[s.sensor] ?? "—"}</span></div>`)
      .join("");

    document.getElementById("drawerBody").innerHTML = `
      <div style="display:flex; gap:10px; align-items:center; justify-content:space-between;">
        <span class="badge ${h.badge}">${h.label}</span>
        <span class="mono" style="font-size:0.8rem; color:var(--text-secondary);">Error: ${err >= 0 ? "+" : ""}${err.toFixed(1)} cycles</span>
      </div>
      <div class="field">
        <label><span>True RUL (cycles)</span><span class="mono" id="dwTrueVal">${eng.trueRul}</span></label>
        <input type="range" class="slider" id="dwTrueRange" min="0" max="200" step="1" value="${eng.trueRul}" />
      </div>
      <div class="field">
        <label><span>Predicted RUL (cycles)</span><span class="mono" id="dwPredVal">${eng.predRul.toFixed(1)}</span></label>
        <input type="range" class="slider" id="dwPredRange" min="0" max="200" step="0.5" value="${eng.predRul}" />
      </div>
      <div>
        <div class="card-desc" style="margin-bottom:8px; text-transform:uppercase; letter-spacing:0.08em; font-weight:700;">Last Recorded Sensors</div>
        <div class="mini-sensor-grid">${sensorHtml}</div>
      </div>
    `;

    document.getElementById("dwTrueRange").addEventListener("input", (e) => {
      eng.trueRul = Number(e.target.value);
      document.getElementById("dwTrueVal").textContent = eng.trueRul;
      saveState();
      renderActiveView();
    });
    document.getElementById("dwPredRange").addEventListener("input", (e) => {
      eng.predRul = Number(e.target.value);
      document.getElementById("dwPredVal").textContent = eng.predRul.toFixed(1);
      saveState();
      renderActiveView();
    });

    document.getElementById("drawerBackdrop").classList.add("open");
    document.getElementById("engineDrawer").classList.add("open");
  }

  function closeDrawer() {
    document.getElementById("drawerBackdrop").classList.remove("open");
    document.getElementById("engineDrawer").classList.remove("open");
  }

  /* ==================== WIRE EVENTS ==================== */
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.goto));
  });
  document.getElementById("menuBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  // Drift selectors
  document.querySelectorAll("#ovDriftSelector .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#ovDriftSelector .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      ovDriftSensor = b.dataset.sensor;
      renderDriftChart("ovDriftChart", ovDriftSensor);
    });
  });
  document.querySelectorAll("#pcaDriftSelector .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#pcaDriftSelector .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      pcaDriftSensor = b.dataset.sensor;
      renderDriftChart("pcaDriftChart", pcaDriftSensor);
    });
  });

  // Metric toggles
  document.querySelectorAll("#regMetricToggle .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#regMetricToggle .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      regMetric = b.dataset.metric;
      renderRegression();
    });
  });
  document.querySelectorAll("#clsMetricToggle .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#clsMetricToggle .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      clsMetric = b.dataset.metric;
      renderClassification();
    });
  });

  // Threshold inputs
  ["thrCritical", "thrWarning", "thrTolerance"].forEach((id) => {
    document.getElementById(id).addEventListener("change", (e) => {
      const val = Math.max(1, parseInt(e.target.value, 10) || 1);
      if (id === "thrCritical") state.thresholds.criticalMax = val;
      else if (id === "thrWarning") state.thresholds.warningMax = Math.max(state.thresholds.criticalMax + 1, val);
      else state.thresholds.toleranceCycles = val;
      saveState();
      renderActiveView();
      toast("Updated health & tolerance thresholds");
    });
  });

  // Engine explorer controls
  ["engSearch", "engFilter", "engSort"].forEach((id) => {
    const evt = id === "engSearch" ? "input" : "change";
    document.getElementById(id).addEventListener(evt, renderEngines);
  });

  // Simulator controls
  document.getElementById("simEnginePicker").addEventListener("change", (e) => loadEngineIntoSimulator(e.target.value, true));
  document.getElementById("simPresetHealthy").addEventListener("click", () => loadPreset("healthy"));
  document.getElementById("simPresetWarning").addEventListener("click", () => loadPreset("warning"));
  document.getElementById("simPresetCritical").addEventListener("click", () => loadPreset("critical"));

  // Drawer buttons
  document.getElementById("drawerClose").addEventListener("click", closeDrawer);
  document.getElementById("drawerDoneBtn").addEventListener("click", closeDrawer);
  document.getElementById("drawerBackdrop").addEventListener("click", closeDrawer);
  document.getElementById("drawerSimBtn").addEventListener("click", () => {
    if (selectedUnit !== null) {
      closeDrawer();
      loadEngineIntoSimulator(selectedUnit, true);
      switchView("simulator");
    }
  });
  document.getElementById("drawerDeleteBtn").addEventListener("click", () => {
    if (selectedUnit === null || state.engines.length <= 1) return toast("Keep at least 1 engine");
    state.engines = state.engines.filter((e) => e.unit !== selectedUnit);
    closeDrawer();
    saveState();
    initSimulatorData();
    renderActiveView();
    toast(`Deleted Engine #${selectedUnit}`);
  });

  // Add buttons
  document.getElementById("btnAddReg").addEventListener("click", () => {
    state.regression.push({ model: `Custom Model ${state.regression.length + 1}`, RMSE: 17.5, MAE: 12.5, R2: 0.82, within20_pct: 77, train_s: 4.0 });
    saveState();
    renderRegression();
    toast("Added custom regression model — click cells to edit");
  });
  document.getElementById("btnAddCls").addEventListener("click", () => {
    state.classification.push({ model: `Custom Clf ${state.classification.length + 1}`, Accuracy: 0.93, Precision: 0.88, Recall: 0.86, F1: 0.87, ROC_AUC: 0.985 });
    saveState();
    renderClassification();
    toast("Added custom classifier — click cells to edit");
  });
  document.getElementById("btnAddEngine").addEventListener("click", () => {
    const nextUnit = Math.max(...state.engines.map((e) => e.unit), 0) + 1;
    const base = state.engines[0];
    state.engines.push({
      unit: nextUnit,
      lastCycle: 150,
      trueRul: 45,
      predRul: 42.0,
      pc1: 0.2,
      pc2: -0.1,
      sensors: { ...(base ? base.sensors : {}) }
    });
    saveState();
    initSimulatorData();
    renderEngines();
    openDrawer(nextUnit);
    toast(`Added Engine #${nextUnit}`);
  });

  // CSV Exports
  document.getElementById("btnExportRegCsv").addEventListener("click", () => {
    const rows = [["model", "RMSE", "MAE", "R2", "within20_pct", "train_s"]];
    state.regression.forEach((m) => rows.push([escapeCsv(m.model), m.RMSE, m.MAE, m.R2, m.within20_pct, m.train_s]));
    downloadFile("regression_edited.csv", rows.map((r) => r.join(",")).join("\n"), "text/csv");
    toast("Exported regression_edited.csv");
  });
  document.getElementById("btnExportClsCsv").addEventListener("click", () => {
    const rows = [["model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]];
    state.classification.forEach((m) => rows.push([escapeCsv(m.model), m.Accuracy, m.Precision, m.Recall, m.F1, m.ROC_AUC]));
    downloadFile("classification_edited.csv", rows.map((r) => r.join(",")).join("\n"), "text/csv");
    toast("Exported classification_edited.csv");
  });
  document.getElementById("btnExportEngCsv").addEventListener("click", () => {
    const rows = [["unit", "lastCycle", "true_RUL", "pred_RUL", "error", "abs_error"]];
    state.engines.forEach((e) => {
      const err = (e.predRul - e.trueRul).toFixed(1);
      rows.push([e.unit, e.lastCycle, e.trueRul, e.predRul, err, Math.abs(Number(err)).toFixed(1)]);
    });
    downloadFile("predictions_edited.csv", rows.map((r) => r.join(",")).join("\n"), "text/csv");
    toast("Exported predictions_edited.csv");
  });

  // JSON Export / Import / Reset
  document.getElementById("btnExportJson").addEventListener("click", () => {
    downloadFile("turboguard_state.json", JSON.stringify(state, null, 2), "application/json");
    toast("Exported full workspace JSON");
  });
  document.getElementById("inputImportJson").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(reader.result);
        if (!parsed.regression || !parsed.engines) throw new Error("Invalid format");
        state = { ...parsed, isEdited: true };
        saveState();
        initSimulatorData();
        renderActiveView();
        toast("Imported workspace JSON successfully");
      } catch (_) {
        toast("Invalid JSON file — please export from TurboGuard first");
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  });
  document.getElementById("btnResetAll").addEventListener("click", () => {
    localStorage.removeItem(STORAGE_KEY);
    state = {
      thresholds: clone(DEFAULT.thresholds),
      regression: clone(DEFAULT.regression),
      classification: clone(DEFAULT.classification),
      multiclass: clone(DEFAULT.multiclass),
      engines: clone(DEFAULT.engines),
      isEdited: false
    };
    initSimulatorData();
    renderActiveView();
    toast("Restored default NASA C-MAPSS FD001 dataset");
  });

  // Keep charts correctly sized when the window is resized
  window.addEventListener("resize", () => {
    Object.values(charts).forEach((c) => c.resize());
  });

  // Boot
  initSimulatorData();
  renderOverview();
  updateStatusBadge();
})();
