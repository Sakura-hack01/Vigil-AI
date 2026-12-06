import {
    ALL_ACTIVE_COUNTRY_CODES,
    COUNTRY_COORDS,
    DriftObservatoryEngine,
    EnsembleModelEngine,
    FEATURE_LABELS,
    FlinkFeatureSimulator,
    findCountryAtPoint,
    haversineKm,
    parseAuditFile,
    setWorldCountries,
} from "./engine.js";

const REGION_BOUNDS = {
    ALL: { minLon: -178, maxLon: 180, minLat: -58, maxLat: 82 },
    Europe: { minLon: -25, maxLon: 50, minLat: 34, maxLat: 72 },
    Asia: { minLon: 25, maxLon: 155, minLat: -12, maxLat: 78 },
    "North America": { minLon: -170, maxLon: -50, minLat: 7, maxLat: 78 },
    "South America": { minLon: -85, maxLon: -32, minLat: -57, maxLat: 14 },
    Africa: { minLon: -20, maxLon: 54, minLat: -36, maxLat: 38 },
    Oceania: { minLon: 108, maxLon: 180, minLat: -50, maxLat: 12 },
};

const state = {
    bundle: null,
    countries: [],
    countryStats: {},
    selectedCountryCode: "US",
    hoveredCountryCode: null,
    mapRegion: "ALL",
    countrySearch: "",
    countrySort: "fraud",
    engine: null,
    simulator: null,
    drift: null,
    streaming: true,
    tps: 4,
    streamTimer: null,
    recentEvents: [],
    selectedEvent: null,
    stats: {
        total: 0,
        fraud: 0,
        protectedDollars: 0,
        lastLatencyMs: 0.4,
    },
    selectedDriftFeature: "amount",
    batchResults: [],
    remoteBackendUrl: null,
    mapArcs: [],
    lastCounterfactualTxn: null,
};

const $ = (id) => document.getElementById(id);

function formatCurrency(val) {
    return "$" + Number(val).toLocaleString("en-US", { maximumFractionDigits: 0 });
}

function downloadBlob(filename, content, mime) {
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

// ─── Initialization ───────────────────────────────────────────────────────────
function initCountryStats() {
    state.countryStats = {};
    for (const c of state.countries) {
        state.countryStats[c.code] = {
            code: c.code,
            name: c.name,
            region: c.region,
            txns: 0,
            fraud: 0,
            exposure: 0,
            scoreSum: 0,
            lastScore: 0,
            lastPattern: "standby",
            lastHitAt: 0,
            lastFraudAt: 0,
        };
    }
    $("totalCountriesCount").textContent = String(state.countries.length);
}

function populateCountrySelect() {
    const sel = $("simCountry");
    if (!sel || !state.countries.length) return;
    sel.innerHTML = state.countries
        .filter((c) => c.code !== "AQ")
        .map((c) => `<option value="${c.code}" ${c.code === "RU" ? "selected" : ""}>${c.code} — ${c.name}</option>`)
        .join("");
}

function updateCountryStat(features, prediction) {
    const rec = state.countryStats[features.country];
    if (!rec) return;
    rec.txns += 1;
    rec.scoreSum += prediction.fraud_score;
    rec.lastScore = prediction.fraud_score;
    rec.lastPattern = features.pattern_tag;
    rec.lastHitAt = Date.now();
    if (prediction.is_fraud) {
        rec.fraud += 1;
        rec.exposure += features.amount;
        rec.lastFraudAt = Date.now();
    }
}

async function bootstrap() {
    try {
        const [bundleResp, worldResp] = await Promise.all([
            fetch("./model_bundle.json"),
            fetch("./world_countries.json"),
        ]);
        if (!bundleResp.ok) throw new Error(`Failed to fetch model_bundle.json (${bundleResp.status})`);
        if (!worldResp.ok) throw new Error(`Failed to fetch world_countries.json (${worldResp.status})`);

        state.bundle = await bundleResp.json();
        state.countries = await worldResp.json();
        setWorldCountries(state.countries);
        initCountryStats();
        populateCountrySelect();

        state.engine = new EnsembleModelEngine(state.bundle);
        state.simulator = new FlinkFeatureSimulator();
        state.drift = new DriftObservatoryEngine(state.bundle);

        const defaultThr = state.bundle.metadata.calibrated_threshold;
        $("econThresholdSlider").value = defaultThr.toFixed(2);
        $("econThresholdVal").textContent = defaultThr.toFixed(2);
        $("ribbonThreshold").textContent = defaultThr.toFixed(2);
        $("forensicThreshold").textContent = defaultThr.toFixed(3);
        $("heroAucVal").textContent = state.bundle.metadata.roc_auc.toFixed(4);

        buildDriftFeaturePills();
        wireEvents();

        // Warm up across EVERY active country on Earth so every country starts live
        const activeCodes = ALL_ACTIVE_COUNTRY_CODES;
        for (let i = 0; i < activeCodes.length; i++) {
            const code = activeCodes[i];
            const forcedPat = i % 24 === 7 ? "card_takeover" : i % 37 === 11 ? "velocity_attack" : null;
            ingestSimulatedEvent(forcedPat, true, code);
        }

        // Select the latest fraud event for initial forensic showcase
        const showcase = state.recentEvents.find((e) => e.prediction.is_fraud) || state.recentEvents[0];
        if (showcase) selectTransaction(showcase);

        renderStreamTable();
        renderGlobalCountrySection();
        renderEconomicsSection();
        renderDriftSection();
        startHeroCanvasLoop();
        startGlobalMapLoop();
        restartStreamLoop();
    } catch (err) {
        console.error("Bootstrap error:", err);
        $("counterfactualText").textContent = "Unable to load model_bundle.json or world_countries.json. Serve via HTTP or GitHub Pages.";
    }
}

// ─── Stream Ingestion ─────────────────────────────────────────────────────────
function ingestSimulatedEvent(forcedPattern = null, silent = false, forcedCountryCode = null) {
    const features = state.simulator.nextTransaction(forcedPattern, forcedCountryCode);
    const prediction = state.engine.predict(features);
    const event = { features, prediction };

    state.stats.total++;
    state.stats.lastLatencyMs = prediction.latency_ms;
    if (prediction.is_fraud) {
        state.stats.fraud++;
        state.stats.protectedDollars += features.amount;
    }

    updateCountryStat(features, prediction);

    state.recentEvents.unshift(event);
    if (state.recentEvents.length > 80) state.recentEvents.pop();

    state.drift.pushObservation(features, prediction.fraud_score);
    pushHeroMapArc(features, prediction);

    if (!silent) {
        updateHeroHud();
        renderStreamTable();
        if (state.stats.total % 2 === 0 || forcedPattern || forcedCountryCode) {
            renderGlobalCountrySection();
        }
        if (state.stats.total % 3 === 0 || forcedPattern) {
            renderDriftSection();
        }
        if (forcedPattern || forcedCountryCode) {
            selectTransaction(event);
        }
    }
    return event;
}

function restartStreamLoop() {
    if (state.streamTimer) {
        clearInterval(state.streamTimer);
        state.streamTimer = null;
    }
    if (!state.streaming) return;

    const intervalMs = Math.max(40, Math.round(1000 / state.tps));
    state.streamTimer = setInterval(() => {
        ingestSimulatedEvent(null, false);
    }, intervalMs);
}

function toggleStream(forceState = null) {
    state.streaming = forceState !== null ? forceState : !state.streaming;
    const playLabel = state.streaming ? "Pause Stream" : "Resume Stream";
    $("playPauseBtn").textContent = playLabel;
    $("ribbonToggleStreamBtn").textContent = playLabel;

    const tag = $("streamStateLabel");
    const dot = $("headerStatusDot");
    if (state.streaming) {
        tag.textContent = "STREAMING LIVE";
        tag.classList.remove("paused");
        dot.classList.remove("paused");
        restartStreamLoop();
    } else {
        tag.textContent = "STREAM PAUSED";
        tag.classList.add("paused");
        dot.classList.add("paused");
        if (state.streamTimer) clearInterval(state.streamTimer);
    }
}

// ─── Render Hero HUD & Stream Table ───────────────────────────────────────────
function updateHeroHud() {
    $("heroProtectedVal").textContent = formatCurrency(state.stats.protectedDollars);
    $("heroEventsVal").textContent = state.stats.total.toLocaleString("en-US");
    const rate = state.stats.total > 0 ? (state.stats.fraud / state.stats.total) * 100 : 0;
    $("heroFraudRateVal").textContent = `${rate.toFixed(1)}%`;
    $("ribbonLatency").textContent = `${state.stats.lastLatencyMs.toFixed(2)} ms`;
    $("ribbonTps").textContent = String(state.tps);
}

function renderStreamTable() {
    updateHeroHud();
    const tbody = $("streamTableBody");
    const rows = state.recentEvents.slice(0, 14);
    const selectedId = state.selectedEvent?.features?.transaction_id;

    tbody.innerHTML = rows
        .map((ev) => {
            const { features: f, prediction: p } = ev;
            const isSel = f.transaction_id === selectedId ? "selected-row" : "";
            const isFraudCls = p.is_fraud ? "fraud-row" : "";
            const riskCls = `risk-${p.risk_level.toLowerCase()}`;
            const compTxt = `${Math.round(p.components.iforest * 100)}/${Math.round(p.components.autoencoder * 100)}/${Math.round(p.components.gbdt * 100)}`;
            return `
            <tr data-txn-id="${f.transaction_id}" class="${isSel} ${isFraudCls}">
                <td class="mono">${f.transaction_id}</td>
                <td><span class="mono">${f.user_id}</span> &middot; ${f.home_country}&rarr;${f.country}</td>
                <td>${f.pattern_tag.replace(/_/g, " ")}</td>
                <td class="num">$${f.amount.toFixed(2)}</td>
                <td class="num">${f.velocity_1h}</td>
                <td class="num">${compTxt}</td>
                <td class="num"><strong>${(p.fraud_score * 100).toFixed(1)}%</strong></td>
                <td><span class="risk-tag ${riskCls}">${p.is_fraud ? "FRAUD" : p.risk_level}</span></td>
            </tr>`;
        })
        .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
            const id = tr.getAttribute("data-txn-id");
            const found = state.recentEvents.find((e) => e.features.transaction_id === id);
            if (found) selectTransaction(found);
        });
    });
}

// ─── Forensic Explainability & Counterfactuals ────────────────────────────────
function selectTransaction(event, modeLabel = null) {
    state.selectedEvent = event;
    const explanation = state.engine.explainTransaction(event.features);
    const pred = event.prediction.fromRemote ? event.prediction : explanation.prediction;

    renderForensicPanel(event.features, pred, explanation.attributions, explanation.counterfactual, modeLabel);

    // Highlight selected row if in stream table
    document.querySelectorAll("#streamTableBody tr").forEach((tr) => {
        tr.classList.toggle("selected-row", tr.getAttribute("data-txn-id") === event.features.transaction_id);
    });
}

function renderForensicPanel(features, pred, attributions, counterfactual, modeLabel = null) {
    const pct = Math.round(pred.fraud_score * 100);
    $("forensicScoreVal").textContent = `${pct}%`;
    $("forensicRiskLevel").textContent = pred.risk_level;
    $("forensicTxnId").textContent = pred.transaction_id;
    $("forensicMode").textContent = modeLabel || (pred.fromRemote ? "FastAPI Live Server" : "Browser Ensemble");
    $("forensicLatency").textContent = `${pred.latency_ms} ms`;
    $("forensicThreshold").textContent = state.engine.threshold.toFixed(3);

    const badge = $("forensicVerdictBadge");
    let strokeColor = "#00685e";
    if (pred.is_fraud) {
        badge.textContent = `${pred.risk_level} · FRAUD DETECTED`;
        badge.className = "verdict-badge verdict-critical";
        strokeColor = "#c8103e";
    } else if (pred.risk_level === "MEDIUM" || pred.risk_level === "HIGH") {
        badge.textContent = `${pred.risk_level} · ELEVATED`;
        badge.className = "verdict-badge verdict-warn";
        strokeColor = "#dc582a";
    } else {
        badge.textContent = `${pred.risk_level} · SAFE`;
        badge.className = "verdict-badge verdict-safe";
        strokeColor = "#00685e";
    }

    const r = 48;
    const circumference = 2 * Math.PI * r;
    const offset = circumference - pred.fraud_score * circumference;
    const ring = $("scoreRing");
    ring.style.strokeDashoffset = String(offset);
    ring.style.stroke = strokeColor;

    const ifPct = Math.round((pred.components?.iforest ?? pred.fraud_score) * 100);
    const aePct = Math.round((pred.components?.autoencoder ?? pred.fraud_score) * 100);
    const gbPct = Math.round((pred.components?.gbdt ?? pred.fraud_score) * 100);

    $("compIfVal").textContent = `${ifPct}%`;
    $("compIfBar").style.width = `${ifPct}%`;
    $("compAeVal").textContent = `${aePct}%`;
    $("compAeBar").style.width = `${aePct}%`;
    $("compGbdtVal").textContent = `${gbPct}%`;
    $("compGbdtBar").style.width = `${gbPct}%`;

    const maxAbs = Math.max(0.05, ...attributions.map((a) => Math.abs(a.impact)));
    $("attributionList").innerHTML = attributions
        .slice(0, 6)
        .map((a) => {
            const widthPct = Math.min(100, Math.round((Math.abs(a.impact) / maxAbs) * 100));
            const isUp = a.impact >= 0;
            const sign = isUp ? "+" : "";
            const valFmt = Number.isInteger(a.value) ? a.value : a.value.toFixed(2);
            return `
            <div class="attr-row">
                <span class="attr-name" title="${a.label}: ${valFmt} (Legit Avg: ${a.baseline.toFixed(2)})">
                    ${a.label} <small>(${valFmt})</small>
                </span>
                <div class="attr-track">
                    <div class="${isUp ? "attr-fill-up" : "attr-fill-down"}" style="width:${widthPct}%"></div>
                </div>
                <span class="attr-delta ${isUp ? "up" : "down"}">${sign}${(a.impact * 100).toFixed(1)}%</span>
            </div>`;
        })
        .join("");

    state.lastCounterfactualTxn = counterfactual?.patchedTxn || null;
    const cfBtn = $("applyCounterfactualBtn");
    if (counterfactual && counterfactual.changes.length > 0) {
        const stepsTxt = counterfactual.changes
            .map((c) => {
                const fromV = Number.isInteger(c.from) ? c.from : Number(c.from).toFixed(2);
                const toV = Number.isInteger(c.to) ? c.to : Number(c.to).toFixed(2);
                return `<strong>${c.label}</strong> (${fromV} &rarr; ${toV})`;
            })
            .join(", ");
        const verb = counterfactual.found ? "Flips decision" : "Shifts risk";
        $("counterfactualText").innerHTML = `${verb} to <strong>${counterfactual.targetVerdict}</strong> (${(
            counterfactual.resultingScore * 100
        ).toFixed(1)}%): adjust ${stepsTxt}.`;
        cfBtn.disabled = false;
    } else {
        $("counterfactualText").textContent =
            "Transaction sits deep inside the current decision region; multiple concurrent signals must shift to flip.";
        cfBtn.disabled = true;
    }
}

// ─── Simulator Form ───────────────────────────────────────────────────────────
function applySimulatorPreset(preset) {
    const map = {
        safe: { amount: 62.4, ratio: 0.92, vel: 1, country: "US", dev: "0", card: "1", geo: 0.02, merch: 0.01, hour: 14, rule: 0.02 },
        vip: { amount: 980.0, ratio: 3.1, vel: 2, country: "GB", dev: "0", card: "1", geo: 0.42, merch: 0.02, hour: 17, rule: 0.22 },
        takeover: { amount: 4500.0, ratio: 12.5, vel: 15, country: "RU", dev: "1", card: "0", geo: 0.85, merch: 0.08, hour: 2, rule: 0.75 },
        velocity: { amount: 9.5, ratio: 0.14, vel: 28, country: "US", dev: "1", card: "0", geo: 0.04, merch: 0.09, hour: 3, rule: 0.55 },
        atm: { amount: 1000.0, ratio: 6.4, vel: 2, country: "NG", dev: "0", card: "1", geo: 0.91, merch: 0.06, hour: 1, rule: 0.52 },
    };
    const p = map[preset];
    if (!p) return;
    $("simAmount").value = p.amount;
    $("simAmountRatio").value = p.ratio;
    $("simVelocity1h").value = p.vel;
    $("simCountry").value = p.country;
    $("simNewDevice").value = p.dev;
    $("simCardPresent").value = p.card;
    $("simGeoScore").value = p.geo;
    $("simMerchantRisk").value = p.merch;
    $("simHour").value = p.hour;
    $("simRuleScore").value = p.rule;
}

function readSimulatorPayload() {
    const amt = parseFloat($("simAmount").value) || 100;
    const ratio = parseFloat($("simAmountRatio").value) || 1.0;
    const vel1h = parseInt($("simVelocity1h").value, 10) || 0;
    const country = $("simCountry").value;
    const newDev = parseInt($("simNewDevice").value, 10) || 0;
    const cardPres = parseInt($("simCardPresent").value, 10) || 0;
    const geo = parseFloat($("simGeoScore").value) || 0;
    const merch = parseFloat($("simMerchantRisk").value) || 0.02;
    const hour = parseInt($("simHour").value, 10) || 12;
    const rule = parseFloat($("simRuleScore").value) || 0;

    return {
        transaction_id: `SIM-${Math.random().toString(36).slice(2, 8).toUpperCase()}`,
        user_id: "user_simulator",
        home_country: "US",
        country,
        pattern_tag: "manual_payload",
        amount: amt,
        amount_ratio_10txn: ratio,
        amount_zscore_10txn: Number(((ratio - 1.0) * 1.4).toFixed(3)),
        amount_vs_30txn_mean: ratio,
        amount_max_10txn_ratio: Number(Math.min(4.0, ratio * 0.72).toFixed(3)),
        velocity_1h: vel1h,
        velocity_24h: Math.max(vel1h, vel1h + 6),
        velocity_ratio_1h_24h: Number((vel1h > 0 ? vel1h / ((vel1h + 6) / 24) : 1.0).toFixed(3)),
        new_device_flag: newDev,
        card_present: cardPres,
        cross_border_flag: country !== "US" ? 1 : 0,
        geo_anomaly_score: geo,
        hour_probability: hour >= 7 && hour <= 22 ? 0.2 : 0.02,
        is_weekend: 0,
        is_night: hour < 6 || hour > 22 ? 1 : 0,
        merchant_risk_score: merch,
        rule_based_score: rule,
        hour_of_day: hour,
        day_of_week: 2,
        user_txn_count_1h: vel1h,
    };
}

async function handleSimulatorSubmit(e) {
    e.preventDefault();
    const features = readSimulatorPayload();

    // Try Remote FastAPI Server if configured
    if (state.remoteBackendUrl) {
        try {
            const res = await fetch(`${state.remoteBackendUrl}/predict`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(features),
            });
            if (res.ok) {
                const remoteData = await res.json();
                const localExplain = state.engine.explainTransaction(features);
                const mergedPred = {
                    ...localExplain.prediction,
                    ...remoteData,
                    fromRemote: true,
                };
                updateCountryStat(features, mergedPred);
                state.selectedCountryCode = features.country;
                renderGlobalCountrySection();
                pushHeroMapArc(features, mergedPred);
                renderForensicPanel(
                    features,
                    mergedPred,
                    localExplain.attributions,
                    localExplain.counterfactual,
                    `FastAPI (${remoteData.model_version})`
                );
                return;
            }
        } catch (err) {
            console.warn("Remote FastAPI unreachable, falling back to browser ensemble:", err);
        }
    }

    const prediction = state.engine.predict(features);
    updateCountryStat(features, prediction);
    state.selectedCountryCode = features.country;
    renderGlobalCountrySection();
    selectTransaction({ features, prediction }, "Simulator · Browser Ensemble");
    pushHeroMapArc(features, prediction);
}

// ─── Capital Impact & Threshold Economics ─────────────────────────────────────
function computeEconomicsAtPoint(pt, fraudLoss, frictionCost, reviewCost, monthlyVol) {
    // Expected positives/negatives in monthly volume using validation rates
    const tpCount = pt.tp_rate * monthlyVol;
    const fpCount = pt.fp_rate_all * monthlyVol;
    const fnCount = pt.fn_rate_all * monthlyVol;
    const avoidedLoss = tpCount * fraudLoss;
    const missedLoss = fnCount * fraudLoss;
    const friction = fpCount * frictionCost;
    const review = (tpCount + fpCount) * reviewCost;
    const netSavings = avoidedLoss - friction - review - missedLoss;
    return { netSavings, friction, avoidedLoss, missedLoss };
}

function renderEconomicsSection() {
    if (!state.bundle) return;
    const curve = state.bundle.pr_curve;
    const activeThr = parseFloat($("econThresholdSlider").value);
    const fraudLoss = parseFloat($("econFraudCost").value) || 620;
    const frictionCost = parseFloat($("econFrictionCost").value) || 48;
    const reviewCost = parseFloat($("econReviewCost").value) || 4.5;
    const monthlyVol = parseFloat($("econMonthlyVol").value) || 100000;

    $("econThresholdVal").textContent = activeThr.toFixed(2);

    let bestPt = curve[0];
    let bestNet = -Infinity;
    let closestPt = curve[0];
    let minDist = Infinity;

    const evaluated = curve.map((pt) => {
        const econ = computeEconomicsAtPoint(pt, fraudLoss, frictionCost, reviewCost, monthlyVol);
        if (econ.netSavings > bestNet) {
            bestNet = econ.netSavings;
            bestPt = pt;
        }
        const d = Math.abs(pt.threshold - activeThr);
        if (d < minDist) {
            minDist = d;
            closestPt = pt;
        }
        return { ...pt, ...econ };
    });

    const currentEcon = computeEconomicsAtPoint(closestPt, fraudLoss, frictionCost, reviewCost, monthlyVol);
    $("econNetSavings").textContent = (currentEcon.netSavings >= 0 ? "" : "-") + formatCurrency(Math.abs(currentEcon.netSavings));
    $("econPrecRec").textContent = `${(closestPt.recall * 100).toFixed(1)}% / ${(closestPt.precision * 100).toFixed(1)}%`;
    $("econFrictionTotal").textContent = formatCurrency(currentEcon.friction);
    $("econOptimalThr").textContent = bestPt.threshold.toFixed(2);
    $("snapOptimalBtn").dataset.optimal = bestPt.threshold.toFixed(2);

    drawPrEconomicsCanvas(evaluated, activeThr, bestPt.threshold);
}

function drawPrEconomicsCanvas(points, activeThr, optimalThr) {
    const canvas = $("prEconomicsCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 58, r: 24, t: 22, b: 36 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    // Grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.1)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad.t + (ph * i) / 4;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();

        ctx.fillStyle = "#9b9baf";
        ctx.font = "11px JetBrains Mono";
        ctx.textAlign = "right";
        ctx.fillText(`${100 - i * 25}%`, pad.l - 8, y + 4);
    }

    const xOf = (thr) => pad.l + ((thr - 0.05) / 0.9) * pw;
    const yPct = (v) => pad.t + (1 - Math.max(0, Math.min(1, v))) * ph;

    const nets = points.map((p) => p.netSavings);
    const minNet = Math.min(...nets);
    const maxNet = Math.max(...nets);
    const netSpan = Math.max(1, maxNet - minNet);
    const yNet = (v) => pad.t + (1 - (v - minNet) / netSpan) * ph;

    // Recall line
    ctx.strokeStyle = "#c5dbf0";
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
        const x = xOf(p.threshold);
        const y = yPct(p.recall);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Precision line
    ctx.strokeStyle = "#0072ce";
    ctx.lineWidth = 2;
    ctx.beginPath();
    points.forEach((p, idx) => {
        const x = xOf(p.threshold);
        const y = yPct(p.precision);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Net Economic Savings line (normalized to canvas height)
    ctx.strokeStyle = "#dc582a";
    ctx.lineWidth = 3;
    ctx.beginPath();
    points.forEach((p, idx) => {
        const x = xOf(p.threshold);
        const y = yNet(p.netSavings);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Optimal threshold marker
    const ox = xOf(optimalThr);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.7)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(ox, pad.t);
    ctx.lineTo(ox, H - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#34d399";
    ctx.font = "11px Montserrat";
    ctx.textAlign = "center";
    ctx.fillText(`Opt ${optimalThr.toFixed(2)}`, ox, pad.t + 12);

    // Active threshold marker
    const ax = xOf(activeThr);
    ctx.strokeStyle = "#c8103e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ax, pad.t);
    ctx.lineTo(ax, H - pad.b);
    ctx.stroke();

    // X-axis ticks
    ctx.fillStyle = "#c5dbf0";
    ctx.font = "11px JetBrains Mono";
    ctx.textAlign = "center";
    [0.1, 0.3, 0.5, 0.7, 0.9].forEach((t) => {
        ctx.fillText(t.toFixed(1), xOf(t), H - 12);
    });
}

// ─── Batch CSV / JSON Auditor ─────────────────────────────────────────────────
function runBatchAudit(rows) {
    const scored = rows.map((f) => {
        const pred = state.engine.predict(f);
        const exp = pred.is_fraud ? state.engine.explainTransaction(f) : null;
        const primaryDriver = exp?.attributions?.[0]
            ? `${exp.attributions[0].label} (+${(exp.attributions[0].impact * 100).toFixed(0)}%)`
            : f.amount > 400
            ? "Elevated Amount"
            : "Nominal Profile";
        return { features: f, prediction: pred, primaryDriver };
    });

    scored.sort((a, b) => b.prediction.fraud_score - a.prediction.fraud_score);
    state.batchResults = scored;

    const flagged = scored.filter((r) => r.prediction.is_fraud);
    const exposure = flagged.reduce((sum, r) => sum + r.features.amount, 0);
    const driftReport = state.drift.evaluateReport(scored.map((r) => r.features));

    $("batchCountVal").textContent = scored.length.toLocaleString("en-US");
    $("batchFlaggedVal").textContent = flagged.length.toLocaleString("en-US");
    $("batchExposureVal").textContent = formatCurrency(exposure);
    $("batchDriftVal").textContent = driftReport.ready ? `${driftReport.driftedCount} / ${driftReport.totalChecked}` : "N/A";
    $("batchResultsArea").classList.remove("hidden");

    const tbody = $("batchTableBody");
    tbody.innerHTML = scored
        .slice(0, 60)
        .map((r, idx) => {
            const { features: f, prediction: p } = r;
            const compTxt = `${Math.round(p.components.iforest * 100)}/${Math.round(p.components.autoencoder * 100)}/${Math.round(p.components.gbdt * 100)}`;
            return `
            <tr data-batch-idx="${idx}" class="${p.is_fraud ? "fraud-row" : ""}">
                <td class="mono">${f.transaction_id}</td>
                <td>${f.country || "US"}</td>
                <td class="num">$${f.amount.toFixed(2)}</td>
                <td class="num">${f.velocity_1h}</td>
                <td class="num">${compTxt}</td>
                <td class="num"><strong>${(p.fraud_score * 100).toFixed(1)}%</strong></td>
                <td><span class="risk-tag risk-${p.risk_level.toLowerCase()}">${p.is_fraud ? "FRAUD" : p.risk_level}</span></td>
                <td>${r.primaryDriver}</td>
            </tr>`;
        })
        .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
            const item = state.batchResults[Number(tr.getAttribute("data-batch-idx"))];
            if (item) {
                selectTransaction(item, "Batch Audit Row");
                $("command-desk").scrollIntoView({ behavior: "smooth" });
            }
        });
    });
}

function loadBenchmarkBatch() {
    const rows = [];
    for (let i = 0; i < 250; i++) {
        let pat = null;
        if (i % 29 === 0) pat = "card_takeover";
        else if (i % 41 === 0) pat = "velocity_attack";
        else if (i % 67 === 0) pat = "atm_cashout";
        else if (i % 83 === 0) pat = "synthetic_identity";
        rows.push(state.simulator.nextTransaction(pat));
    }
    runBatchAudit(rows);
}

// ─── Drift Observatory Rendering ──────────────────────────────────────────────
function buildDriftFeaturePills() {
    const container = $("driftFeaturePills");
    container.innerHTML = state.bundle.monitor_features
        .map(
            (col) =>
                `<button type="button" class="tag-pill ${col === state.selectedDriftFeature ? "active-pill" : ""}" data-drift-col="${col}">${
                    FEATURE_LABELS[col] || col
                }</button>`
        )
        .join("");

    container.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.selectedDriftFeature = btn.getAttribute("data-drift-col");
            buildDriftFeaturePills();
            renderDriftSection();
        });
    });
}

function renderDriftSection() {
    if (!state.drift) return;
    const report = state.drift.evaluateReport();
    $("driftWindowCount").textContent = `${report.sampleCount} live samples`;
    $("driftAlertsCount").textContent = `${report.driftEvents.length} CUSUM Triggers`;

    drawCusumCanvas(report.cusumHistory);

    if (!report.ready) {
        $("driftKsMax").textContent = "WAIT";
        $("driftPsiMax").textContent = "WAIT";
        return;
    }

    const entries = Object.entries(report.features);
    const maxKs = Math.max(...entries.map(([, v]) => v.ks_statistic));
    const maxPsi = Math.max(...entries.map(([, v]) => v.psi));

    $("driftKsMax").textContent = maxKs.toFixed(3);
    $("driftKsMax").style.color = maxKs > 0.1 ? "#c8103e" : "#001e62";
    $("driftPsiMax").textContent = maxPsi.toFixed(3);
    $("driftPsiMax").style.color = maxPsi > 0.2 ? "#c8103e" : "#001e62";
    $("driftDriftedCount").textContent = String(report.driftedCount);

    const latestCusum = report.cusumHistory[report.cusumHistory.length - 1];
    const cusumEl = $("driftCusumState");
    if (report.driftEvents.length > 0 && latestCusum?.cPos > 2.5) {
        cusumEl.textContent = "SHIFTING";
        cusumEl.style.color = "#c8103e";
    } else if (report.driftedCount > 0) {
        cusumEl.textContent = "DRIFTING";
        cusumEl.style.color = "#dc582a";
    } else {
        cusumEl.textContent = "STABLE";
        cusumEl.style.color = "#00685e";
    }

    // Update feature pill status markers
    document.querySelectorAll("#driftFeaturePills button").forEach((btn) => {
        const col = btn.getAttribute("data-drift-col");
        const drifted = report.features[col]?.drifted;
        btn.classList.toggle("drifted-pill", Boolean(drifted && col !== state.selectedDriftFeature));
    });

    const activeFeat = report.features[state.selectedDriftFeature];
    if (activeFeat) {
        $("histChartTitle").textContent = `Reference vs. Live Distribution: ${activeFeat.label}`;
        drawDriftHistogram(activeFeat.histogram);
    }

    $("driftTableBody").innerHTML = entries
        .map(([col, v]) => {
            const statusCls = v.drifted ? "risk-critical" : "risk-low";
            const statusTxt = v.drifted ? "DRIFT ALERT" : "NOMINAL";
            return `
            <tr data-col="${col}" class="${col === state.selectedDriftFeature ? "selected-row" : ""}">
                <td><strong>${v.label}</strong></td>
                <td class="num">${v.ref_mean}</td>
                <td class="num">${v.live_mean}</td>
                <td class="num">${v.ks_statistic.toFixed(4)}</td>
                <td class="num">${v.ks_pvalue.toFixed(4)}</td>
                <td class="num">${v.psi.toFixed(4)}</td>
                <td class="num">${v.wasserstein.toFixed(3)}</td>
                <td><span class="risk-tag ${statusCls}">${statusTxt}</span></td>
            </tr>`;
        })
        .join("");

    $("driftTableBody")
        .querySelectorAll("tr")
        .forEach((tr) => {
            tr.addEventListener("click", () => {
                state.selectedDriftFeature = tr.getAttribute("data-col");
                buildDriftFeaturePills();
                renderDriftSection();
            });
        });
}

function drawDriftHistogram(hist) {
    const canvas = $("driftHistCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 42, r: 16, t: 20, b: 34 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const maxVal = Math.max(0.05, ...hist.expected, ...hist.actual);
    const nBins = hist.expected.length;
    const groupW = pw / nBins;
    const barW = Math.max(4, groupW * 0.36);

    ctx.strokeStyle = "#ebe8e5";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad.t + (ph * i) / 4;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
    }

    for (let i = 0; i < nBins; i++) {
        const gx = pad.l + i * groupW;
        const hExp = (hist.expected[i] / maxVal) * ph;
        const hAct = (hist.actual[i] / maxVal) * ph;

        ctx.fillStyle = "#001e62";
        ctx.fillRect(gx + 3, pad.t + ph - hExp, barW, hExp);

        ctx.fillStyle = "rgba(200, 16, 62, 0.85)";
        ctx.fillRect(gx + 3 + barW + 2, pad.t + ph - hAct, barW, hAct);
    }

    ctx.fillStyle = "#6e6259";
    ctx.font = "10px JetBrains Mono";
    ctx.textAlign = "center";
    ctx.fillText(Number(hist.edges[0]).toFixed(1), pad.l + 10, H - 12);
    ctx.fillText(Number(hist.edges[Math.floor(nBins / 2)]).toFixed(1), pad.l + pw / 2, H - 12);
    ctx.fillText(Number(hist.edges[nBins]).toFixed(1), W - pad.r - 12, H - 12);
}

function drawCusumCanvas(history) {
    const canvas = $("cusumCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 42, r: 16, t: 26, b: 30 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    if (!history.length) return;

    // Subtle horizontal grid & Y ticks
    ctx.strokeStyle = "#ebe8e5";
    ctx.lineWidth = 1;
    [0, 0.5, 1.0].forEach((v) => {
        const y = pad.t + (1 - v) * ph;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(W - pad.r, y);
        ctx.stroke();
        ctx.fillStyle = "#6e6259";
        ctx.font = "10px JetBrains Mono";
        ctx.textAlign = "right";
        ctx.fillText(v.toFixed(1), pad.l - 6, y + 3);
    });

    // Threshold line h = 5.0 mapped to [0..6]
    const yCusum = (v) => pad.t + (1 - Math.min(1, v / 6.0)) * ph;
    const yScore = (s) => pad.t + (1 - Math.min(1, s)) * ph;
    const xOf = (i) => pad.l + (i / Math.max(1, history.length - 1)) * pw;

    // Score trajectory
    ctx.strokeStyle = "#0072ce";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    history.forEach((pt, idx) => {
        const x = xOf(idx);
        const y = yScore(pt.score);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // CUSUM S+
    ctx.strokeStyle = "#c8103e";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    history.forEach((pt, idx) => {
        const x = xOf(idx);
        const y = yCusum(pt.cPos);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    });
    ctx.stroke();

    const hLine = yCusum(5.0);
    ctx.strokeStyle = "#dc582a";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, hLine);
    ctx.lineTo(W - pad.r, hLine);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(pad.l + 4, hLine - 15, 52, 13);
    ctx.fillStyle = "#dc582a";
    ctx.font = "10px JetBrains Mono";
    ctx.textAlign = "left";
    ctx.fillText("h = 5.0", pad.l + 7, hLine - 5);
}

// ─── World Map Projection & Polygon Rendering (All 207 Countries) ──────────────
function getBoundsForRegion(region) {
    return REGION_BOUNDS[region] || REGION_BOUNDS.ALL;
}

function projectBounds(lat, lon, W, H, bounds) {
    const x = ((lon - bounds.minLon) / (bounds.maxLon - bounds.minLon)) * W;
    const y = ((bounds.maxLat - lat) / (bounds.maxLat - bounds.minLat)) * H;
    return { x, y };
}

function unprojectBounds(x, y, W, H, bounds) {
    const lon = bounds.minLon + (x / W) * (bounds.maxLon - bounds.minLon);
    const lat = bounds.maxLat - (y / H) * (bounds.maxLat - bounds.minLat);
    return { lon, lat };
}

function projectGeo(lat, lon, W, H) {
    return projectBounds(lat, lon, W, H, REGION_BOUNDS.ALL);
}

function getCountryStyle(code) {
    const stat = state.countryStats[code];
    const isSelected = code === state.selectedCountryCode;
    const isHovered = code === state.hoveredCountryCode;
    const now = Date.now();

    if (code === "AQ") {
        return { fill: "rgba(10, 32, 86, 0.35)", stroke: "rgba(56, 97, 179, 0.25)", lw: 0.6 };
    }

    let fill = "#0a2c75";
    let stroke = "rgba(86, 134, 219, 0.42)";
    let lw = 0.7;

    if (stat && stat.txns > 0) {
        const rate = stat.fraud / stat.txns;
        const recentFraud = now - stat.lastFraudAt < 4500;
        const recentHit = now - stat.lastHitAt < 1800;

        if (recentFraud || (stat.fraud > 0 && rate >= 0.12)) {
            fill = recentFraud ? "rgba(200, 16, 62, 0.85)" : "rgba(200, 16, 62, 0.62)";
            stroke = "rgba(253, 164, 175, 0.85)";
            lw = 0.9;
        } else if (stat.fraud > 0 || rate >= 0.05) {
            fill = "rgba(220, 88, 42, 0.65)";
            stroke = "rgba(253, 186, 116, 0.75)";
            lw = 0.85;
        } else {
            fill = recentHit ? "rgba(0, 114, 206, 0.72)" : "rgba(12, 68, 148, 0.82)";
            stroke = recentHit ? "rgba(197, 219, 240, 0.85)" : "rgba(96, 152, 232, 0.55)";
        }
    }

    if (isSelected) {
        stroke = "#ffffff";
        lw = 1.8;
    } else if (isHovered) {
        stroke = "#c5dbf0";
        lw = 1.4;
    }
    return { fill, stroke, lw };
}

function drawWorldStage(ctx, W, H, bounds, showLabels = false) {
    // Architectural lat/lon grid
    ctx.strokeStyle = "rgba(197, 219, 240, 0.07)";
    ctx.lineWidth = 1;
    for (let gx = 0; gx <= 12; gx++) {
        const x = (gx / 12) * W;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
    }
    for (let gy = 0; gy <= 6; gy++) {
        const y = (gy / 6) * H;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(W, y);
        ctx.stroke();
    }

    // Draw all 207 countries polygons
    for (const c of state.countries) {
        const style = getCountryStyle(c.code);
        ctx.fillStyle = style.fill;
        ctx.strokeStyle = style.stroke;
        ctx.lineWidth = style.lw;

        for (const ring of c.polys) {
            if (ring.length < 3) continue;
            ctx.beginPath();
            let started = false;
            for (let i = 0; i < ring.length; i++) {
                const pt = ring[i];
                const prev = i > 0 ? ring[i - 1] : null;
                if (prev && Math.abs(pt[0] - prev[0]) > 180) {
                    started = false;
                }
                const { x, y } = projectBounds(Math.max(-58, pt[1]), pt[0], W, H, bounds);
                if (!started) {
                    ctx.moveTo(x, y);
                    started = true;
                } else {
                    ctx.lineTo(x, y);
                }
            }
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
        }
    }

    // Overlay labels for active / alerted / hovered / selected countries
    if (showLabels) {
        ctx.font = "10px JetBrains Mono";
        for (const c of state.countries) {
            if (c.code === "AQ") continue;
            const st = state.countryStats[c.code];
            const isFocus = c.code === state.selectedCountryCode || c.code === state.hoveredCountryCode;
            const hasAlert = st && st.fraud > 0;
            const showRegionLabel = state.mapRegion !== "ALL" && c.region === state.mapRegion;
            if (!isFocus && !hasAlert && !showRegionLabel) continue;

            const p = projectBounds(c.lat, c.lon, W, H, bounds);
            if (p.x < 4 || p.x > W - 20 || p.y < 10 || p.y > H - 10) continue;

            if (isFocus) {
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = 1.4;
                ctx.beginPath();
                ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
                ctx.stroke();
            }
            ctx.fillStyle = isFocus ? "#ffffff" : hasAlert ? "#fda4af" : "rgba(197, 219, 240, 0.8)";
            ctx.fillText(c.code, p.x + 5, p.y + 3);
        }
    }

    // Animated geodesic arcs
    for (let i = state.mapArcs.length - 1; i >= 0; i--) {
        const arc = state.mapArcs[i];
        const p1 = projectBounds(arc.from.lat, arc.from.lon, W, H, bounds);
        const p2 = projectBounds(arc.to.lat, arc.to.lon, W, H, bounds);
        const cx = (p1.x + p2.x) / 2;
        const cy = Math.min(p1.y, p2.y) - Math.max(24, Math.hypot(p2.x - p1.x, p2.y - p1.y) * 0.28);

        ctx.strokeStyle = arc.isFraud
            ? `rgba(200, 16, 62, ${arc.alpha})`
            : `rgba(197, 219, 240, ${arc.alpha * 0.55})`;
        ctx.lineWidth = arc.isFraud ? 2.1 : 1.1;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.quadraticCurveTo(cx, cy, p2.x, p2.y);
        ctx.stroke();

        const t = arc.progress;
        const px = (1 - t) * (1 - t) * p1.x + 2 * (1 - t) * t * cx + t * t * p2.x;
        const py = (1 - t) * (1 - t) * p1.y + 2 * (1 - t) * t * cy + t * t * p2.y;
        ctx.fillStyle = arc.isFraud ? "#fb7185" : "#c5dbf0";
        ctx.beginPath();
        ctx.arc(px, py, arc.isFraud ? 3.8 : 2.3, 0, Math.PI * 2);
        ctx.fill();
    }
}

function pushHeroMapArc(features, prediction) {
    const fromCoord = COUNTRY_COORDS[features.home_country] || COUNTRY_COORDS.US;
    const toCoord = COUNTRY_COORDS[features.country] || fromCoord;
    state.mapArcs.push({
        from: fromCoord,
        to: toCoord,
        isFraud: prediction.is_fraud,
        score: prediction.fraud_score,
        amount: features.amount,
        progress: 0,
        alpha: 1,
    });
    if (state.mapArcs.length > 34) state.mapArcs.shift();
}

function startHeroCanvasLoop() {
    const canvas = $("heroMapCanvas");
    const ctx = canvas.getContext("2d");

    function resize() {
        const rect = canvas.parentElement.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.max(400, rect.width * dpr);
        canvas.height = Math.max(360, rect.height * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener("resize", resize);

    canvas.addEventListener("click", (e) => {
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const { lon, lat } = unprojectBounds(x, y, rect.width, rect.height, REGION_BOUNDS.ALL);
        const hit = findCountryAtPoint(state.countries, lon, lat);
        if (hit && hit.code !== "AQ") {
            detectCountryLive(hit.code, null);
        }
    });

    function frame() {
        const W = canvas.parentElement.clientWidth || 640;
        const H = canvas.parentElement.clientHeight || 460;
        ctx.clearRect(0, 0, W, H);

        // Advance arc animation once per frame
        for (let i = state.mapArcs.length - 1; i >= 0; i--) {
            state.mapArcs[i].progress = Math.min(1, state.mapArcs[i].progress + 0.032);
            state.mapArcs[i].alpha -= 0.0055;
            if (state.mapArcs[i].alpha <= 0) state.mapArcs.splice(i, 1);
        }

        drawWorldStage(ctx, W, H, REGION_BOUNDS.ALL, false);
        requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
}

// ─── Global Every-Country Interactive Map & Matrix ────────────────────────────
function startGlobalMapLoop() {
    const canvas = $("globalMapCanvas");
    const ctx = canvas.getContext("2d");
    const tooltip = $("globalMapTooltip");

    function resize() {
        const rect = canvas.parentElement.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.max(420, rect.width * dpr);
        canvas.height = Math.max(360, rect.height * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener("resize", resize);

    canvas.addEventListener("mousemove", (e) => {
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const bounds = getBoundsForRegion(state.mapRegion);
        const { lon, lat } = unprojectBounds(x, y, rect.width, rect.height, bounds);
        const hit = findCountryAtPoint(state.countries, lon, lat);

        if (hit) {
            state.hoveredCountryCode = hit.code;
            const st = state.countryStats[hit.code] || { txns: 0, fraud: 0, exposure: 0, scoreSum: 0 };
            const rate = st.txns ? ((st.fraud / st.txns) * 100).toFixed(1) : "0.0";
            const avgS = st.txns ? ((st.scoreSum / st.txns) * 100).toFixed(1) : "0.0";
            $("mapHoverHint").textContent = `${hit.name} (${hit.code}) · ${st.txns} txns · ${st.fraud} alerts`;

            tooltip.classList.remove("hidden");
            tooltip.style.left = `${Math.min(rect.width - 210, Math.max(8, x + 14))}px`;
            tooltip.style.top = `${Math.min(rect.height - 110, Math.max(8, y - 16))}px`;
            tooltip.innerHTML = `
                <strong>${hit.name} (${hit.code})</strong><br>
                <span>Region: ${hit.region}</span><br>
                <span>Txns: <strong class="mono">${st.txns}</strong> &middot; Alerts: <strong class="mono">${st.fraud}</strong> (${rate}%)</span><br>
                <span>Avg Score: <strong class="mono">${avgS}%</strong> &middot; Risk: <strong class="mono">${formatCurrency(st.exposure)}</strong></span>
            `;
        } else {
            state.hoveredCountryCode = null;
            tooltip.classList.add("hidden");
            $("mapHoverHint").textContent = "Click any country polygon";
        }
    });

    canvas.addEventListener("mouseleave", () => {
        state.hoveredCountryCode = null;
        tooltip.classList.add("hidden");
    });

    canvas.addEventListener("click", (e) => {
        const rect = canvas.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const bounds = getBoundsForRegion(state.mapRegion);
        const { lon, lat } = unprojectBounds(x, y, rect.width, rect.height, bounds);
        const hit = findCountryAtPoint(state.countries, lon, lat);
        if (hit && hit.code !== "AQ") {
            detectCountryLive(hit.code, null);
        }
    });

    function frame() {
        const W = canvas.parentElement.clientWidth || 720;
        const H = canvas.parentElement.clientHeight || 420;
        ctx.clearRect(0, 0, W, H);
        drawWorldStage(ctx, W, H, getBoundsForRegion(state.mapRegion), true);
        requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
}

function detectCountryLive(countryCode, forcedPattern = null) {
    state.selectedCountryCode = countryCode;
    const ev = ingestSimulatedEvent(forcedPattern, false, countryCode);
    selectTransaction(ev, `Live Country Probe · ${countryCode}`);
    renderGlobalCountrySection();
}

function runAllCountriesSweep() {
    const activeCodes = ALL_ACTIVE_COUNTRY_CODES;
    for (let i = 0; i < activeCodes.length; i++) {
        const code = activeCodes[i];
        const tier = COUNTRY_COORDS[code]?.risk || "moderate";
        let pat = null;
        if (tier === "elevated" && Math.random() < 0.24) {
            pat = Math.random() < 0.5 ? "card_takeover" : "atm_cashout";
        } else if (Math.random() < 0.05) {
            pat = "velocity_attack";
        } else {
            pat = "legitimate";
        }
        ingestSimulatedEvent(pat, true, code);
    }
    updateHeroHud();
    renderStreamTable();
    renderGlobalCountrySection();
    renderDriftSection();
}

function renderGlobalCountrySection() {
    const allStats = Object.values(state.countryStats).filter((c) => c.code !== "AQ");
    const activeCountries = allStats.filter((c) => c.txns > 0);
    const alertCountries = allStats.filter((c) => c.fraud > 0);

    $("countriesActiveVal").textContent = `${activeCountries.length} / ${allStats.length}`;
    $("countriesAlertVal").textContent = String(alertCountries.length);

    const topLeader = [...alertCountries].sort((a, b) => b.exposure - a.exposure)[0];
    $("countriesTopRiskVal").textContent = topLeader ? `${topLeader.code} (${formatCurrency(topLeader.exposure)})` : "None";

    // Selected country inspector
    const sel = state.countryStats[state.selectedCountryCode] || allStats[0];
    if (sel) {
        const rate = sel.txns ? (sel.fraud / sel.txns) * 100 : 0;
        $("selCountryRegion").textContent = `${sel.region.toUpperCase()} · ISO ${sel.code}`;
        $("selCountryName").textContent = `${sel.name} (${sel.code})`;
        $("selCountryTxns").textContent = String(sel.txns);
        $("selCountryFraud").textContent = String(sel.fraud);
        $("selCountryRate").textContent = `${rate.toFixed(1)}%`;
        $("selCountryExposure").textContent = formatCurrency(sel.exposure);

        const stEl = $("selCountryStatus");
        if (sel.fraud > 0 && rate >= 12) {
            stEl.textContent = "CRITICAL";
            stEl.className = "risk-tag risk-critical";
        } else if (sel.fraud > 0) {
            stEl.textContent = "ELEVATED";
            stEl.className = "risk-tag risk-medium";
        } else if (sel.txns > 0) {
            stEl.textContent = "NOMINAL";
            stEl.className = "risk-tag risk-low";
        } else {
            stEl.textContent = "STANDBY";
            stEl.className = "risk-tag";
        }
    }

    // Filter & sort table across ALL countries
    const q = state.countrySearch.trim().toLowerCase();
    let list = Object.values(state.countryStats).filter((c) => {
        if (state.mapRegion !== "ALL" && c.region !== state.mapRegion) return false;
        if (!q) return true;
        return c.name.toLowerCase().includes(q) || c.code.toLowerCase().includes(q);
    });

    list.sort((a, b) => {
        if (state.countrySort === "name") return a.name.localeCompare(b.name);
        if (state.countrySort === "txns") return b.txns - a.txns || a.name.localeCompare(b.name);
        if (state.countrySort === "exposure") return b.exposure - a.exposure || b.fraud - a.fraud;
        if (state.countrySort === "rate") {
            const ra = a.txns ? a.fraud / a.txns : 0;
            const rb = b.txns ? b.fraud / b.txns : 0;
            return rb - ra || b.fraud - a.fraud;
        }
        return b.fraud - a.fraud || b.exposure - a.exposure || a.name.localeCompare(b.name);
    });

    const tbody = $("countryMatrixBody");
    tbody.innerHTML = list
        .map((c) => {
            const rate = c.txns ? (c.fraud / c.txns) * 100 : 0;
            const isSel = c.code === state.selectedCountryCode ? "selected-row" : "";
            let badgeCls = "risk-low";
            let badgeTxt = "NOMINAL";
            if (c.fraud > 0 && rate >= 12) {
                badgeCls = "risk-critical";
                badgeTxt = "ALERT";
            } else if (c.fraud > 0) {
                badgeCls = "risk-medium";
                badgeTxt = "WATCH";
            } else if (c.txns === 0) {
                badgeCls = "";
                badgeTxt = "STANDBY";
            }
            return `
            <tr data-country-code="${c.code}" class="${isSel} ${c.fraud > 0 ? "fraud-row" : ""}">
                <td><strong>${c.name}</strong> <small class="mono">(${c.code})</small></td>
                <td class="num">${c.txns}</td>
                <td class="num">${c.fraud}</td>
                <td class="num">${rate.toFixed(1)}%</td>
                <td><span class="risk-tag ${badgeCls}">${badgeTxt}</span></td>
                <td><button type="button" class="row-detect-btn" data-detect-code="${c.code}">Detect</button></td>
            </tr>`;
        })
        .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", (e) => {
            const code = tr.getAttribute("data-country-code");
            if (e.target.closest("[data-detect-code]")) {
                detectCountryLive(code, null);
                return;
            }
            state.selectedCountryCode = code;
            renderGlobalCountrySection();
        });
    });
}

// ─── Modals (Backend Bridge & Think Cards) ────────────────────────────────────
function openModal(eyebrow, title, htmlContent) {
    $("modalEyebrow").textContent = eyebrow;
    $("modalTitle").textContent = title;
    $("modalBody").innerHTML = htmlContent;
    $("modalBackdrop").classList.remove("hidden");
}

function closeModal() {
    $("modalBackdrop").classList.add("hidden");
}

function openBackendBridgeModal() {
    const current = state.remoteBackendUrl || "http://localhost:8000";
    openModal(
        "HYBRID ENGINE CONFIGURATION",
        "Connect Live FastAPI Backend",
        `
        <p>By default, Vigil AI runs exact exported scikit-learn ensemble weights (<code>Isolation Forest + PCA Autoencoder + GBDT</code>) locally in your browser so it operates reliably on <strong>GitHub Pages</strong> with zero backend infrastructure.</p>
        <h4>Bridge to Local Docker / FastAPI Server</h4>
        <p>If you launch the full Kafka + Flink + FastAPI pipeline (<code>docker-compose up -d</code> or <code>python server.py</code>), enter its CORS-enabled base URL below to route manual simulator requests to live port <code>8000</code>.</p>
        <div class="modal-form-row">
            <input type="url" id="backendUrlInput" value="${current}" placeholder="http://localhost:8000">
            <button type="button" class="cta cta-navy cta-sm" id="testConnectBackendBtn">Test &amp; Connect</button>
            <button type="button" class="cta cta-outline cta-sm" id="resetBrowserModeBtn">Use Browser Engine</button>
        </div>
        <div class="modal-status" id="backendConnectStatus">
            Current mode: <strong>${state.remoteBackendUrl ? `Remote FastAPI (${state.remoteBackendUrl})` : "In-Browser Ensemble (v2.1.0-web)"}</strong>
        </div>
        <pre>curl -X POST http://localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{"transaction_id":"txn-01","user_id":"user_00001","amount":4500}'</pre>
        `
    );

    $("testConnectBackendBtn").addEventListener("click", async () => {
        const url = $("backendUrlInput").value.trim().replace(/\/$/, "");
        const statusEl = $("backendConnectStatus");
        statusEl.textContent = "Probing /health endpoint...";
        try {
            const resp = await fetch(`${url}/health`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            state.remoteBackendUrl = url;
            $("headerEngineLabel").textContent = `FastAPI Connected · v${data.model_version}`;
            $("headerStatusDot").classList.add("remote");
            statusEl.innerHTML = `Connected cleanly to <strong>${url}</strong> (model v${data.model_version}). Manual simulator submissions now score against live FastAPI.`;
        } catch (err) {
            statusEl.innerHTML = `Could not reach <code>${url}/health</code> (${err.message}). Browser Ensemble remains active. Note: HTTPS GitHub Pages blocks plain HTTP remote origins unless localhost or HTTPS.`;
        }
    });

    $("resetBrowserModeBtn").addEventListener("click", () => {
        state.remoteBackendUrl = null;
        $("headerEngineLabel").textContent = "Browser Ensemble Active · v2.1.0-web";
        $("headerStatusDot").classList.remove("remote");
        $("backendConnectStatus").innerHTML = "Switched back to <strong>In-Browser Ensemble (v2.1.0-web)</strong>.";
    });
}

function openThinkModal(kind) {
    if (kind === "hybrid") {
        openBackendBridgeModal();
        return;
    }
    if (kind === "pipeline") {
        openModal(
            "LAYER 1–2 · STREAM ARCHITECTURE",
            "Kafka & Flink Stateful Feature Engineering",
            `
            <p>In production, <code>producer.py</code> streams 200+ TPS to Apache Kafka (<code>raw-transactions</code>, LZ4 compressed). <code>feature_job.py</code> maintains Redis-backed sliding windows per user and merchant to compute 20 real-time signals before scoring:</p>
            <h4>Engineered Feature Groups</h4>
            <ul>
                <li><strong>Amount Dynamics:</strong> <code>amount_ratio_10txn</code>, <code>amount_zscore_10txn</code>, <code>amount_vs_30txn_mean</code>, <code>amount_max_10txn_ratio</code></li>
                <li><strong>Velocity &amp; Burst:</strong> <code>velocity_1h</code>, <code>velocity_24h</code>, <code>velocity_ratio_1h_24h</code>, <code>user_txn_count_1h</code></li>
                <li><strong>Identity &amp; Geo:</strong> <code>new_device_flag</code>, <code>card_present</code>, <code>cross_border_flag</code>, Haversine <code>geo_anomaly_score</code></li>
                <li><strong>Temporal &amp; Merchant:</strong> <code>hour_probability</code>, <code>is_weekend</code>, <code>is_night</code>, <code>merchant_risk_score</code>, <code>rule_based_score</code></li>
            </ul>
            `
        );
        return;
    }
    if (kind === "ensemble") {
        const meta = state.bundle.metadata;
        openModal(
            "LAYER 3 · ENSEMBLE METHODOLOGY",
            "Isolation Forest + PCA Autoencoder + GBDT",
            `
            <p>Vigil AI combines unsupervised outlier isolation, linear manifold reconstruction error, and supervised gradient-boosted trees so neither novel attack patterns nor subtle high-frequency probes slip past:</p>
            <ul>
                <li><strong>Isolation Forest (40%):</strong> 40 randomized feature-subsampled trees isolating rare profiles at shallow BST path lengths.</li>
                <li><strong>PCA Autoencoder (20%):</strong> 8-component latent projection trained solely on legitimate commerce; high MSE signals structural deviation.</li>
                <li><strong>GBDT / XGBoost (40%):</strong> 60 depth-3 decision trees trained on imbalanced fraud vs. legitimate cohorts.</li>
            </ul>
            <p><strong>Validation ROC-AUC:</strong> <code>${meta.roc_auc}</code> &middot; <strong>Average Precision:</strong> <code>${meta.avg_precision}</code> &middot; <strong>Calibrated Threshold (&ge;90% Recall):</strong> <code>${meta.calibrated_threshold}</code></p>
            `
        );
    }
}

// ─── Wire UI Events ───────────────────────────────────────────────────────────
function wireEvents() {
    // Mobile menu
    $("mobileMenuBtn").addEventListener("click", () => {
        $("mobileDrawer").classList.toggle("hidden");
    });

    // Backend modal buttons
    $("openBackendModalBtn").addEventListener("click", openBackendBridgeModal);
    $("mobileBackendBtn").addEventListener("click", openBackendBridgeModal);
    $("footerBackendBtn").addEventListener("click", openBackendBridgeModal);

    // Modal close
    $("modalCloseBtn").addEventListener("click", closeModal);
    $("modalBackdrop").addEventListener("click", (e) => {
        if (e.target === $("modalBackdrop")) closeModal();
    });

    // Think cards
    document.querySelectorAll(".think-card").forEach((card) => {
        card.addEventListener("click", () => openThinkModal(card.getAttribute("data-modal")));
    });

    // Offerings 3x2 scenario grid
    document.querySelectorAll(".offering-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const action = btn.getAttribute("data-action");
            if (action === "pattern") {
                const pat = btn.getAttribute("data-pattern");
                const ev = ingestSimulatedEvent(pat, false);
                selectTransaction(ev);
                $("command-desk").scrollIntoView({ behavior: "smooth" });
            } else if (action === "drift") {
                $("driftToggle").checked = true;
                state.simulator.conceptDriftEnabled = true;
                state.simulator.forcedDriftMultiplier = 1.9;
                for (let i = 0; i < 35; i++) ingestSimulatedEvent(null, true);
                renderStreamTable();
                renderDriftSection();
                $("drift-observatory").scrollIntoView({ behavior: "smooth" });
            } else if (action === "audit") {
                $("batch-auditor").scrollIntoView({ behavior: "smooth" });
            }
        });
    });

    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const tab = btn.getAttribute("data-tab");
            document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
            $("tab-stream").classList.toggle("active", tab === "stream");
            $("tab-simulator").classList.toggle("active", tab === "simulator");
        });
    });

    // Stream controls
    $("playPauseBtn").addEventListener("click", () => toggleStream());
    $("ribbonToggleStreamBtn").addEventListener("click", () => toggleStream());

    $("tpsSlider").addEventListener("input", (e) => {
        state.tps = parseInt(e.target.value, 10);
        $("tpsReadout").textContent = `${state.tps} TPS`;
        $("ribbonTps").textContent = String(state.tps);
        restartStreamLoop();
    });

    $("driftToggle").addEventListener("change", (e) => {
        state.simulator.conceptDriftEnabled = e.target.checked;
        state.simulator.forcedDriftMultiplier = e.target.checked ? 1.65 : 1.0;
    });

    document.querySelectorAll("[data-inject]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const pat = btn.getAttribute("data-inject");
            ingestSimulatedEvent(pat, false);
        });
    });

    // Simulator
    document.querySelectorAll("[data-preset]").forEach((btn) => {
        btn.addEventListener("click", () => applySimulatorPreset(btn.getAttribute("data-preset")));
    });

    $("autoFlinkBtn").addEventListener("click", () => {
        const amt = parseFloat($("simAmount").value) || 85;
        const country = $("simCountry").value;
        const vel = parseInt($("simVelocity1h").value, 10) || 1;
        const newDev = parseInt($("simNewDevice").value, 10) || 0;
        const homeCoord = COUNTRY_COORDS.US;
        const destCoord = COUNTRY_COORDS[country] || homeCoord;
        const dist = haversineKm(homeCoord.lat, homeCoord.lon, destCoord.lat, destCoord.lon);
        const geo = Math.min(1, dist / 10000);
        const ratio = amt / 80.0;
        let rule = 0;
        if (ratio > 3) rule += 0.3;
        if (ratio > 5) rule += 0.2;
        if (vel > 5) rule += 0.15;
        if (vel > 10) rule += 0.2;
        if (newDev) rule += 0.1;
        if (country !== "US") rule += 0.1;
        if (geo > 0.5) rule += 0.2;

        $("simAmountRatio").value = ratio.toFixed(2);
        $("simGeoScore").value = geo.toFixed(3);
        $("simRuleScore").value = Math.min(1, rule).toFixed(2);
    });

    $("transactionForm").addEventListener("submit", handleSimulatorSubmit);

    // Apply Counterfactual test button
    $("applyCounterfactualBtn").addEventListener("click", () => {
        if (!state.lastCounterfactualTxn) return;
        const f = {
            ...state.lastCounterfactualTxn,
            transaction_id: `CF-${Math.random().toString(36).slice(2, 7).toUpperCase()}`,
        };
        const p = state.engine.predict(f);
        selectTransaction({ features: f, prediction: p }, "Counterfactual Recourse Test");
    });

    // Economics optimizer
    ["econThresholdSlider", "econFraudCost", "econFrictionCost", "econReviewCost", "econMonthlyVol"].forEach((id) => {
        $(id).addEventListener("input", renderEconomicsSection);
    });

    $("snapOptimalBtn").addEventListener("click", () => {
        const opt = $("snapOptimalBtn").dataset.optimal;
        if (opt) {
            $("econThresholdSlider").value = opt;
            renderEconomicsSection();
        }
    });

    $("applyThresholdBtn").addEventListener("click", () => {
        const thr = parseFloat($("econThresholdSlider").value);
        state.engine.setThreshold(thr);
        $("ribbonThreshold").textContent = thr.toFixed(2);
        $("forensicThreshold").textContent = thr.toFixed(3);
        // Re-score buffered events at new threshold
        state.recentEvents = state.recentEvents.map((ev) => ({
            features: ev.features,
            prediction: state.engine.predict(ev.features),
        }));
        renderStreamTable();
        if (state.selectedEvent) {
            const match = state.recentEvents.find((e) => e.features.transaction_id === state.selectedEvent.features.transaction_id);
            selectTransaction(match || state.selectedEvent);
        }
    });

    // Batch auditor
    $("loadSampleBatchBtn").addEventListener("click", loadBenchmarkBatch);

    $("downloadTemplateBtn").addEventListener("click", () => {
        const csv = [
            "transaction_id,user_id,amount,velocity_1h,country,new_device_flag,card_present,merchant_risk_score,hour_of_day",
            "TXN-1001,user_00012,58.20,1,US,0,1,0.01,14",
            "TXN-1002,user_00019,3890.00,6,RU,1,0,0.14,2",
            "TXN-1003,user_00044,11.40,29,US,1,0,0.09,3",
            "TXN-1004,user_00077,640.00,1,GB,0,1,0.02,16",
        ].join("\n");
        downloadBlob("vigil_ai_template.csv", csv, "text/csv;charset=utf-8");
    });

    $("browseBatchBtn").addEventListener("click", () => $("batchFileInput").click());
    $("batchFileInput").addEventListener("change", (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        file.text().then((txt) => {
            try {
                const parsed = parseAuditFile(txt, file.name, state.simulator);
                runBatchAudit(parsed);
            } catch (err) {
                alert(`Audit parse error: ${err.message}`);
            }
        });
    });

    const dz = $("batchDropzone");
    dz.addEventListener("dragover", (e) => {
        e.preventDefault();
        dz.classList.add("drag-over");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", (e) => {
        e.preventDefault();
        dz.classList.remove("drag-over");
        const file = e.dataTransfer.files?.[0];
        if (!file) return;
        file.text().then((txt) => {
            try {
                const parsed = parseAuditFile(txt, file.name, state.simulator);
                runBatchAudit(parsed);
            } catch (err) {
                alert(`Audit parse error: ${err.message}`);
            }
        });
    });

    $("exportAuditCsvBtn").addEventListener("click", () => {
        if (!state.batchResults.length) return;
        const header = "transaction_id,country,amount,velocity_1h,if_score,ae_score,gbdt_score,fraud_score,is_fraud,risk_level,primary_driver";
        const lines = state.batchResults.map((r) => {
            const { features: f, prediction: p } = r;
            return [
                f.transaction_id,
                f.country,
                f.amount,
                f.velocity_1h,
                p.components.iforest,
                p.components.autoencoder,
                p.components.gbdt,
                p.fraud_score,
                p.is_fraud,
                p.risk_level,
                `"${r.primaryDriver}"`,
            ].join(",");
        });
        downloadBlob("vigil_ai_audit_report.csv", [header, ...lines].join("\n"), "text/csv;charset=utf-8");
    });

    $("exportAuditJsonBtn").addEventListener("click", () => {
        if (!state.batchResults.length) return;
        downloadBlob(
            "vigil_ai_audit_report.json",
            JSON.stringify(state.batchResults, null, 2),
            "application/json"
        );
    });

    // Drift actions
    $("triggerDriftSurgeBtn").addEventListener("click", () => {
        $("driftToggle").checked = true;
        state.simulator.conceptDriftEnabled = true;
        state.simulator.forcedDriftMultiplier = 2.15;
        for (let i = 0; i < 60; i++) {
            const pat = i % 6 === 0 ? "card_takeover" : null;
            ingestSimulatedEvent(pat, true);
        }
        renderStreamTable();
        renderDriftSection();
    });

    $("recalibrateDriftBtn").addEventListener("click", () => {
        $("driftToggle").checked = false;
        state.simulator.conceptDriftEnabled = false;
        state.simulator.forcedDriftMultiplier = 1.0;
        state.drift.reset();
        for (let i = 0; i < 25; i++) ingestSimulatedEvent("legitimate", true);
        renderStreamTable();
        renderDriftSection();
    });

    // Global Country Map events
    $("globalSweepBtn").addEventListener("click", runAllCountriesSweep);
    $("resetCountriesBtn").addEventListener("click", () => {
        initCountryStats();
        renderGlobalCountrySection();
    });

    $("detectSelectedCountryBtn").addEventListener("click", () => {
        detectCountryLive(state.selectedCountryCode, null);
    });

    $("attackSelectedCountryBtn").addEventListener("click", () => {
        detectCountryLive(state.selectedCountryCode, "card_takeover");
    });

    $("countrySearchInput").addEventListener("input", (e) => {
        state.countrySearch = e.target.value;
        renderGlobalCountrySection();
    });

    $("countrySortSelect").addEventListener("change", (e) => {
        state.countrySort = e.target.value;
        renderGlobalCountrySection();
    });

    document.querySelectorAll("#regionFilterPills button").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.mapRegion = btn.getAttribute("data-region");
            document.querySelectorAll("#regionFilterPills button").forEach((b) => b.classList.toggle("active", b === btn));
            renderGlobalCountrySection();
        });
    });

    // Session JSON Export
    const exportSession = () => {
        const payload = {
            exported_at: new Date().toISOString(),
            threshold: state.engine.threshold,
            stats: state.stats,
            drift_summary: state.drift.evaluateReport(),
            recent_transactions: state.recentEvents.slice(0, 30),
        };
        downloadBlob("vigil_ai_session_telemetry.json", JSON.stringify(payload, null, 2), "application/json");
    };
    $("exportSessionBtn").addEventListener("click", exportSession);
    $("footerExportBtn").addEventListener("click", exportSession);
}

bootstrap();
