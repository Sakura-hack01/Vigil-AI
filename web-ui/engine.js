/**
 * Vigil AI — Client-Side Ensemble ML, Stateful Flink Feature Engineering & Statistical Drift Engine
 * Mirrors trainer.py, feature_job.py, producer.py, drift_detector.py, and server.py in pure JS.
 */

export const COUNTRY_COORDS = {
    US: { lat: 37.09, lon: -95.71, name: "United States", risk: "baseline" },
    GB: { lat: 55.37, lon: -3.43, name: "United Kingdom", risk: "baseline" },
    CA: { lat: 56.13, lon: -106.34, name: "Canada", risk: "baseline" },
    FR: { lat: 46.22, lon: 2.21, name: "France", risk: "baseline" },
    DE: { lat: 51.16, lon: 10.45, name: "Germany", risk: "baseline" },
    RU: { lat: 61.52, lon: 105.31, name: "Russia", risk: "elevated" },
    NG: { lat: 9.08, lon: 8.67, name: "Nigeria", risk: "elevated" },
    CN: { lat: 35.86, lon: 104.19, name: "China", risk: "elevated" },
    BR: { lat: -14.23, lon: -51.92, name: "Brazil", risk: "elevated" },
    UA: { lat: 48.37, lon: 31.16, name: "Ukraine", risk: "elevated" },
    VN: { lat: 14.05, lon: 108.27, name: "Vietnam", risk: "elevated" },
    SG: { lat: 1.35, lon: 103.82, name: "Singapore", risk: "baseline" },
    AE: { lat: 23.42, lon: 53.85, name: "UAE", risk: "elevated" },
};

export let FRAUD_COUNTRIES = ["RU", "NG", "CN", "BR", "UA", "VN"];
export let HOME_COUNTRIES = ["US", "US", "GB", "CA", "FR", "DE", "IN", "JP", "AU", "SG", "KR", "NL", "CH", "BR", "ZA", "MX"];
export let ALL_ACTIVE_COUNTRY_CODES = Object.keys(COUNTRY_COORDS);

export function setWorldCountries(countries) {
    const elevated = [];
    const active = [];
    for (const c of countries) {
        COUNTRY_COORDS[c.code] = {
            lat: c.lat,
            lon: c.lon,
            name: c.name,
            region: c.region,
            risk: c.tier || "moderate",
        };
        if (c.code !== "AQ") {
            active.push(c.code);
            if (c.tier === "elevated") elevated.push(c.code);
        }
    }
    if (active.length) ALL_ACTIVE_COUNTRY_CODES = active;
    if (elevated.length) FRAUD_COUNTRIES = elevated;
    HOME_COUNTRIES = active.filter((code) => COUNTRY_COORDS[code]?.risk === "baseline");
    if (!HOME_COUNTRIES.length) HOME_COUNTRIES = ["US", "GB", "CA", "FR", "DE"];
}

function pointInRing(lon, lat, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const xi = ring[i][0], yi = ring[i][1];
        const xj = ring[j][0], yj = ring[j][1];
        if (Math.abs(xi - xj) > 180) continue;
        const intersect = yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi;
        if (intersect) inside = !inside;
    }
    return inside;
}

export function findCountryAtPoint(countries, lon, lat) {
    if (!countries || !countries.length) return null;
    // Check microstate diamond hubs first so tiny city-states remain clickable inside large neighbors
    for (const c of countries) {
        if (!c.isMicro) continue;
        if (Math.hypot(lon - c.lon, lat - c.lat) <= 1.25) return c;
    }
    for (const c of countries) {
        const [minLon, minLat, maxLon, maxLat] = c.bbox || [-180, -90, 180, 90];
        if (lon < minLon || lon > maxLon || lat < minLat || lat > maxLat) continue;
        for (const ring of c.polys) {
            if (pointInRing(lon, lat, ring)) return c;
        }
    }
    // Nearest centroid fallback within 2.2 degrees for narrow coastlines
    let nearest = null;
    let bestD = 2.2;
    for (const c of countries) {
        const d = Math.hypot(lon - c.lon, lat - c.lat);
        if (d < bestD) {
            bestD = d;
            nearest = c;
        }
    }
    return nearest;
}

export const FEATURE_LABELS = {
    amount: "Transaction Amount ($)",
    amount_ratio_10txn: "Amount / 10-Txn Mean",
    amount_zscore_10txn: "Amount Z-Score (10-Txn)",
    amount_vs_30txn_mean: "Amount / 30-Txn Mean",
    amount_max_10txn_ratio: "Amount / 10-Txn Max",
    velocity_1h: "Velocity (1h Count)",
    velocity_24h: "Velocity (24h Count)",
    velocity_ratio_1h_24h: "1h / 24h Burst Ratio",
    new_device_flag: "New Device Fingerprint",
    card_present: "Card Present Flag",
    cross_border_flag: "Cross-Border Indicator",
    geo_anomaly_score: "Geo Haversine Anomaly",
    hour_probability: "User Hour Probability",
    is_weekend: "Weekend Transaction",
    is_night: "Night Window (23-06h)",
    merchant_risk_score: "Merchant 7d Risk Rate",
    rule_based_score: "Composite Rule Score",
    hour_of_day: "Hour of Day",
    day_of_week: "Day of Week",
    user_txn_count_1h: "User 1h Txn Count",
};

const CATEGORIES = {
    grocery: { weight: 0.25, avg: 65, std: 28 },
    restaurant: { weight: 0.20, avg: 48, std: 22 },
    online_retail: { weight: 0.18, avg: 105, std: 55 },
    gas_station: { weight: 0.12, avg: 54, std: 18 },
    pharmacy: { weight: 0.08, avg: 36, std: 18 },
    entertainment: { weight: 0.07, avg: 80, std: 38 },
    travel: { weight: 0.05, avg: 220, std: 110 },
    atm: { weight: 0.05, avg: 140, std: 60 },
};

function sampleBeta1(b) {
    return 1.0 - Math.pow(Math.max(1e-9, Math.random()), 1.0 / b);
}

function samplePoisson(lambda) {
    const L = Math.exp(-lambda);
    let k = 0;
    let p = 1.0;
    do {
        k++;
        p *= Math.random();
    } while (p > L);
    return k - 1;
}

function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}

function cFactor(n) {
    if (n <= 1) return 0.0;
    if (n === 2) return 1.0;
    return 2.0 * (Math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1)) / n;
}

export function haversineKm(lat1, lon1, lat2, lon2) {
    const R = 6371;
    const toRad = (deg) => (deg * Math.PI) / 180;
    const dPhi = toRad(lat2 - lat1);
    const dLam = toRad(lon2 - lon1);
    const a =
        Math.sin(dPhi / 2) ** 2 +
        Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLam / 2) ** 2;
    return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

export function scoreToRisk(score) {
    if (score < 0.3) return "LOW";
    if (score < 0.6) return "MEDIUM";
    if (score < 0.8) return "HIGH";
    return "CRITICAL";
}

function randn() {
    let u = 0;
    let v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function pickWeightedCategory() {
    let r = Math.random();
    for (const [name, cfg] of Object.entries(CATEGORIES)) {
        r -= cfg.weight;
        if (r <= 0) return name;
    }
    return "grocery";
}

function randRange(min, max) {
    return min + Math.random() * (max - min);
}

/**
 * Pure-JS Ensemble ML Engine executing RobustScaler, IsolationForest, PCA Autoencoder, and GBDT.
 */
export class EnsembleModelEngine {
    constructor(bundle) {
        this.bundle = bundle;
        this.featureCols = bundle.feature_cols;
        this.threshold = bundle.metadata.calibrated_threshold;
    }

    setThreshold(newThreshold) {
        this.threshold = clamp(Number(newThreshold), 0.05, 0.95);
    }

    buildFeatureVector(txn) {
        return this.featureCols.map((col) => {
            const val = Number(txn[col]);
            return Number.isFinite(val) ? val : 0;
        });
    }

    scaleVector(vec) {
        const { center, scale } = this.bundle.scaler;
        const scaled = new Float64Array(vec.length);
        for (let i = 0; i < vec.length; i++) {
            scaled[i] = (vec[i] - center[i]) / (scale[i] || 1.0);
        }
        return scaled;
    }

    scoreIsolationForest(xScaled) {
        const { trees, feature_subsets, c_norm, bounds } = this.bundle.iforest;
        let depthSum = 0;
        for (let t = 0; t < trees.length; t++) {
            const tree = trees[t];
            const fMap = feature_subsets[t];
            let node = 0;
            let depth = 0;
            while (tree.cl[node] !== -1) {
                const featIdx = fMap[tree.f[node]];
                node = xScaled[featIdx] <= tree.t[node] ? tree.cl[node] : tree.cr[node];
                depth++;
            }
            depthSum += depth + cFactor(tree.n[node]);
        }
        const avgDepth = depthSum / trees.length;
        const raw = Math.pow(2, -avgDepth / c_norm);
        const norm = clamp((raw - bounds.min) / (bounds.max - bounds.min + 1e-9), 0, 1);
        return { raw, norm };
    }

    scorePCA(xScaled) {
        const { mean, components, bounds } = this.bundle.pca;
        const nFeat = xScaled.length;
        const nComp = components.length;
        const centered = new Float64Array(nFeat);
        for (let i = 0; i < nFeat; i++) centered[i] = xScaled[i] - mean[i];

        const z = new Float64Array(nComp);
        for (let k = 0; k < nComp; k++) {
            let dot = 0;
            const comp = components[k];
            for (let i = 0; i < nFeat; i++) dot += centered[i] * comp[i];
            z[k] = dot;
        }

        let sqErr = 0;
        const perFeatureErr = new Float64Array(nFeat);
        for (let i = 0; i < nFeat; i++) {
            let rec = mean[i];
            for (let k = 0; k < nComp; k++) rec += z[k] * components[k][i];
            const diff = xScaled[i] - rec;
            const e2 = diff * diff;
            perFeatureErr[i] = e2;
            sqErr += e2;
        }
        const raw = sqErr / nFeat;
        const norm = clamp((raw - bounds.min) / (bounds.max - bounds.min + 1e-9), 0, 1);
        return { raw, norm, perFeatureErr };
    }

    scoreGBDT(xScaled) {
        const { init_prior, learning_rate, trees } = this.bundle.gbdt;
        let raw = init_prior;
        for (let t = 0; t < trees.length; t++) {
            const tree = trees[t];
            let node = 0;
            while (tree.cl[node] !== -1) {
                node = xScaled[tree.f[node]] <= tree.t[node] ? tree.cl[node] : tree.cr[node];
            }
            raw += learning_rate * tree.v[node];
        }
        const clipped = clamp(raw, -30, 30);
        const prob = 1.0 / (1.0 + Math.exp(-clipped));
        return { raw, prob };
    }

    predict(txn, customThreshold = null) {
        const t0 = performance.now();
        const thr = customThreshold ?? this.threshold;
        const vec = this.buildFeatureVector(txn);
        const xScaled = this.scaleVector(vec);

        const ifRes = this.scoreIsolationForest(xScaled);
        const aeRes = this.scorePCA(xScaled);
        const gbRes = this.scoreGBDT(xScaled);

        const w = this.bundle.metadata.weights;
        const score = clamp(
            w.iforest * ifRes.norm + w.autoencoder * aeRes.norm + w.gbdt * gbRes.prob,
            0,
            1
        );
        const latencyMs = Math.max(0.08, performance.now() - t0);

        return {
            transaction_id: txn.transaction_id || `txn-${Math.random().toString(36).slice(2, 9)}`,
            is_fraud: score >= thr,
            fraud_score: Number(score.toFixed(6)),
            risk_level: scoreToRisk(score),
            threshold_used: Number(thr.toFixed(4)),
            model_version: this.bundle.metadata.version,
            latency_ms: Number(latencyMs.toFixed(3)),
            timestamp: new Date().toISOString(),
            components: {
                iforest: Number(ifRes.norm.toFixed(4)),
                autoencoder: Number(aeRes.norm.toFixed(4)),
                gbdt: Number(gbRes.prob.toFixed(4)),
            },
            per_feature_ae_error: aeRes.perFeatureErr,
        };
    }

    /**
     * Computes causal feature attribution via baseline cohort perturbation
     * and discovers a minimal actionable counterfactual that flips the verdict.
     */
    explainTransaction(txn, customThreshold = null) {
        const thr = customThreshold ?? this.threshold;
        const basePred = this.predict(txn, thr);
        const stats = this.bundle.feature_stats;

        const attributions = [];
        for (let i = 0; i < this.featureCols.length; i++) {
            const col = this.featureCols[i];
            const baselineVal = stats[col].legit_mean;
            const currentVal = Number(txn[col] ?? baselineVal);
            const perturbed = { ...txn, [col]: baselineVal };
            const pertPred = this.predict(perturbed, thr);
            const impact = basePred.fraud_score - pertPred.fraud_score;

            attributions.push({
                feature: col,
                label: FEATURE_LABELS[col] || col,
                value: currentVal,
                baseline: baselineVal,
                impact,
                aeError: basePred.per_feature_ae_error[i] || 0,
            });
        }

        attributions.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));
        const counterfactual = this.findCounterfactual(txn, basePred, thr);

        return {
            prediction: basePred,
            attributions: attributions.slice(0, 8),
            counterfactual,
        };
    }

    findCounterfactual(txn, basePred, thr) {
        const targetFraud = !basePred.is_fraud;
        const stats = this.bundle.feature_stats;
        const working = { ...txn };
        const changes = [];

        // Actionable candidates ordered by domain interpretability
        const candidates = targetFraud
            ? [
                  { col: "new_device_flag", target: 1, label: "New Device" },
                  { col: "cross_border_flag", target: 1, label: "Cross Border" },
                  { col: "geo_anomaly_score", target: 0.86, label: "Geo Anomaly" },
                  { col: "velocity_1h", target: 16, label: "Velocity (1h)" },
                  { col: "amount", target: Math.max(txn.amount * 8, 2800), label: "Amount ($)" },
                  { col: "amount_ratio_10txn", target: 14.0, label: "Amount Ratio" },
                  { col: "amount_zscore_10txn", target: 5.5, label: "Amount Z-Score" },
                  { col: "rule_based_score", target: 0.78, label: "Rule Score" },
              ]
            : [
                  { col: "geo_anomaly_score", target: Number(stats.geo_anomaly_score.legit_mean.toFixed(3)), label: "Geo Anomaly" },
                  { col: "new_device_flag", target: 0, label: "New Device" },
                  { col: "cross_border_flag", target: 0, label: "Cross Border" },
                  { col: "velocity_1h", target: 1, label: "Velocity (1h)" },
                  { col: "user_txn_count_1h", target: 1, label: "User 1h Count" },
                  { col: "amount", target: Number(stats.amount.legit_mean.toFixed(2)), label: "Amount ($)" },
                  { col: "amount_ratio_10txn", target: 1.0, label: "Amount Ratio" },
                  { col: "amount_zscore_10txn", target: 0.0, label: "Amount Z-Score" },
                  { col: "rule_based_score", target: Number(stats.rule_based_score.legit_mean.toFixed(3)), label: "Rule Score" },
                  { col: "merchant_risk_score", target: Number(stats.merchant_risk_score.legit_mean.toFixed(3)), label: "Merchant Risk" },
              ];

        // Greedy search: check single-feature flips first
        for (const cand of candidates) {
            if (Math.abs((working[cand.col] ?? 0) - cand.target) < 1e-4) continue;
            const trial = { ...working, [cand.col]: cand.target };
            const res = this.predict(trial, thr);
            if (res.is_fraud === targetFraud) {
                return {
                    found: true,
                    targetVerdict: targetFraud ? "FLAG AS FRAUD" : "CLEAR AS SAFE",
                    resultingScore: res.fraud_score,
                    changes: [
                        {
                            feature: cand.col,
                            label: cand.label,
                            from: Number(working[cand.col] ?? 0),
                            to: cand.target,
                        },
                    ],
                    patchedTxn: trial,
                };
            }
        }

        // Greedy cumulative path sorted by maximal movement toward target
        let currentScore = basePred.fraud_score;
        for (let step = 0; step < 5; step++) {
            let bestCand = null;
            let bestScore = currentScore;

            for (const cand of candidates) {
                if (Math.abs((working[cand.col] ?? 0) - cand.target) < 1e-4) continue;
                const trial = { ...working, [cand.col]: cand.target };
                const res = this.predict(trial, thr);
                const improved = targetFraud ? res.fraud_score > bestScore : res.fraud_score < bestScore;
                if (improved) {
                    bestScore = res.fraud_score;
                    bestCand = { ...cand, res };
                }
            }

            if (!bestCand) break;
            changes.push({
                feature: bestCand.col,
                label: bestCand.label,
                from: Number(working[bestCand.col] ?? 0),
                to: bestCand.target,
            });
            working[bestCand.col] = bestCand.target;
            currentScore = bestScore;

            if (bestCand.res.is_fraud === targetFraud) {
                return {
                    found: true,
                    targetVerdict: targetFraud ? "FLAG AS FRAUD" : "CLEAR AS SAFE",
                    resultingScore: currentScore,
                    changes,
                    patchedTxn: { ...working },
                };
            }
        }

        return {
            found: false,
            targetVerdict: targetFraud ? "FLAG AS FRAUD" : "CLEAR AS SAFE",
            resultingScore: currentScore,
            changes,
            patchedTxn: { ...working },
        };
    }
}

/**
 * Stateful Flink-style Feature Engineering & Transaction Stream Simulator.
 * Tracks sliding per-user history, velocity, device sets, and concept drift.
 */
export class FlinkFeatureSimulator {
    constructor() {
        this.users = {};
        this.merchants = {};
        this.startTime = Date.now();
        this.conceptDriftEnabled = false;
        this.forcedDriftMultiplier = 1.0;
        this.txnCounter = 0;
        this.countryCursor = 0;

        const pool = ALL_ACTIVE_COUNTRY_CODES.length ? ALL_ACTIVE_COUNTRY_CODES : HOME_COUNTRIES;
        for (let i = 1; i <= 240; i++) {
            const uid = `user_${String(i).padStart(5, "0")}`;
            const home = pool[(i - 1) % pool.length];
            const avg = 80;
            const baseAmounts = Array.from({ length: 12 }, () => Math.max(8, Math.abs(80 + randn() * 48)));
            const nowMs = Date.now();
            const v24 = Math.max(2, samplePoisson(8));
            const v1 = Math.min(v24, samplePoisson(1.2));
            const timestamps = [];
            for (let k = 0; k < v24; k++) {
                timestamps.push(k < v1 ? nowMs - (k + 1) * 600 * 1000 : nowMs - (k + 2) * 3200 * 1000);
            }
            this.users[uid] = {
                userId: uid,
                homeCountry: home,
                avgTxn: avg,
                devices: new Set([`dev_${i.toString(16).padStart(6, "0")}`]),
                amounts: baseAmounts,
                timestamps,
                hours: { 9: 3, 12: 4, 15: 3, 18: 2 },
            };
        }

        for (let i = 1; i <= 80; i++) {
            const mid = `merch_${String(i).padStart(4, "0")}`;
            this.merchants[mid] = sampleBeta1(30);
        }
    }

    getDriftMultiplier() {
        if (!this.conceptDriftEnabled) return 1.0;
        const elapsedMin = (Date.now() - this.startTime) / 60000;
        const sinWave = 0.45 * Math.sin((elapsedMin * Math.PI) / 1.5);
        const linearRamp = Math.min(1.1, elapsedMin * 0.15);
        return clamp((1.35 + sinWave + linearRamp) * this.forcedDriftMultiplier, 0.7, 3.2);
    }

    /**
     * Computes all 20 Flink-engineered features for a raw transaction event.
     */
    enrichRawTransaction(raw) {
        const user = this.users[raw.user_id] || this.users["user_00001"];
        const nowMs = raw.ts_ms || Date.now();
        const amt = Math.max(0.5, Number(raw.amount));
        const hour = raw.hour_of_day ?? new Date(nowMs).getHours();
        const dayOfWeek = raw.day_of_week ?? new Date(nowMs).getDay();
        const country = raw.country || user.homeCountry;
        const device = raw.device_fingerprint || Array.from(user.devices)[0];

        const win10 = user.amounts.slice(-10);
        const win30 = user.amounts.slice(-30);
        const mean10 = win10.length ? win10.reduce((a, b) => a + b, 0) / win10.length : user.avgTxn;
        const variance10 =
            win10.length > 1
                ? win10.reduce((s, v) => s + (v - mean10) ** 2, 0) / win10.length
                : (mean10 * 0.3) ** 2;
        const std10 = Math.max(mean10 * 0.42, Math.sqrt(variance10));
        const max10 = win10.length ? Math.max(...win10) : mean10;
        const mean30 = win30.length ? win30.reduce((a, b) => a + b, 0) / win30.length : mean10;

        const amountRatio = amt / Math.max(mean10, 1);
        const amountZscore = (amt - mean10) / std10;
        const amountVs30 = amt / Math.max(mean30, 1);
        const amountMaxRatio = amt / Math.max(max10, 1);

        // Count velocities from sliding timestamp buffer (+ any simulated burst override)
        const baseVel1h = user.timestamps.filter((t) => nowMs - t <= 3600 * 1000).length;
        const baseVel24h = user.timestamps.filter((t) => nowMs - t <= 86400 * 1000).length;
        const vel1h = raw.velocity_1h_override ?? baseVel1h;
        const vel24h = Math.max(vel1h, raw.velocity_24h_override ?? baseVel24h);
        const velRatio = vel24h > 0 ? vel1h / (vel24h / 24) : 0;

        const isNewDevice = raw.new_device_override ?? (user.devices.has(device) ? 0 : 1);
        const totalHours = Object.values(user.hours).reduce((a, b) => a + b, 0) || 24;
        const hourProb = (user.hours[hour] || 0.5) / totalHours;
        const merchantRisk = raw.merchant_risk_override ?? (this.merchants[raw.merchant_id] || 0.02);

        const effectiveHome = raw.home_country_override || user.homeCountry;
        const homeCoord = COUNTRY_COORDS[effectiveHome] || COUNTRY_COORDS.US;
        const destCoord = COUNTRY_COORDS[country] || homeCoord;
        const geoDistKm = haversineKm(homeCoord.lat, homeCoord.lon, destCoord.lat, destCoord.lon);
        const crossBorder = raw.cross_border_override ?? (country !== effectiveHome ? 1 : 0);
        const geoAnomaly =
            raw.geo_anomaly_override ??
            clamp(crossBorder && raw.pattern_tag !== "legitimate" ? geoDistKm / 10000 : sampleBeta1(20), 0, 1);

        let ruleScore = sampleBeta1(15);
        if (amountRatio > 3.0) ruleScore += 0.3;
        if (amountRatio > 5.0) ruleScore += 0.2;
        if (vel1h > 5) ruleScore += 0.15;
        if (vel1h > 10) ruleScore += 0.2;
        if (isNewDevice && raw.pattern_tag !== "legitimate") ruleScore += 0.1;
        if (crossBorder && raw.pattern_tag !== "legitimate") ruleScore += 0.1;
        if (geoAnomaly > 0.5) ruleScore += 0.2;
        if (hourProb < 0.02) ruleScore += 0.05;
        ruleScore = Math.min(ruleScore, 1.0);

        // Update sliding window state (keep normal baseline unpolluted for extreme simulated attacks)
        if (!raw.skipStateUpdate) {
            user.amounts.push(amt);
            user.timestamps.push(nowMs);
            if (user.amounts.length > 60) {
                user.amounts.shift();
                user.timestamps.shift();
            }
            user.hours[hour] = (user.hours[hour] || 0) + 1;
            if (!isNewDevice) user.devices.add(device);
        }

        return {
            transaction_id: raw.transaction_id,
            user_id: user.userId,
            merchant_id: raw.merchant_id,
            merchant_category: raw.merchant_category,
            home_country: effectiveHome,
            country,
            geo_distance_km: Math.round(geoDistKm),
            pattern_tag: raw.pattern_tag || "legitimate",
            ground_truth_fraud: Boolean(raw.ground_truth_fraud),

            // 20 Model Features matching FEATURE_COLS
            amount: Number(amt.toFixed(2)),
            amount_ratio_10txn: Number(amountRatio.toFixed(4)),
            amount_zscore_10txn: Number(amountZscore.toFixed(4)),
            amount_vs_30txn_mean: Number(amountVs30.toFixed(4)),
            amount_max_10txn_ratio: Number(amountMaxRatio.toFixed(4)),
            velocity_1h: vel1h,
            velocity_24h: vel24h,
            velocity_ratio_1h_24h: Number(velRatio.toFixed(4)),
            new_device_flag: Number(isNewDevice),
            card_present: raw.card_present ? 1 : 0,
            cross_border_flag: crossBorder,
            geo_anomaly_score: Number(geoAnomaly.toFixed(4)),
            hour_probability: Number(clamp(hourProb, 0.005, 0.6).toFixed(5)),
            is_weekend: dayOfWeek >= 5 ? 1 : 0,
            is_night: hour < 6 || hour > 22 ? 1 : 0,
            merchant_risk_score: Number(merchantRisk.toFixed(5)),
            rule_based_score: Number(ruleScore.toFixed(4)),
            hour_of_day: hour,
            day_of_week: dayOfWeek,
            user_txn_count_1h: vel1h,
        };
    }

    nextTransaction(forcedPattern = null, forcedCountryCode = null) {
        this.txnCounter++;
        const userKeys = Object.keys(this.users);
        const uid = userKeys[Math.floor(Math.random() * userKeys.length)];
        const user = this.users[uid];
        const merchKeys = Object.keys(this.merchants);
        const mid = merchKeys[Math.floor(Math.random() * merchKeys.length)];

        const driftMult = this.getDriftMultiplier();
        const category = pickWeightedCategory();

        let pattern = forcedPattern;
        if (!pattern) {
            const roll = Math.random();
            if (roll < 0.055) {
                const patterns = ["card_takeover", "velocity_attack", "atm_cashout", "synthetic_identity"];
                pattern = patterns[Math.floor(Math.random() * patterns.length)];
            } else if (roll < 0.085) {
                pattern = "vip_travel";
            } else {
                pattern = "legitimate";
            }
        }

        // Cycle evenly across all ~206 sovereign countries so every nation updates live
        const pool = ALL_ACTIVE_COUNTRY_CODES;
        const cycleCountry = pool[this.countryCursor % pool.length];
        this.countryCursor++;

        const targetCountry = forcedCountryCode || cycleCountry;
        const isDomesticLegit = pattern === "legitimate" && Math.random() >= 0.05;
        const txnId = `VGL-${String(this.txnCounter).padStart(6, "0")}`;
        const raw = {
            transaction_id: txnId,
            user_id: uid,
            merchant_id: mid,
            merchant_category: category,
            amount: Math.max(2.0, Math.abs(80 + randn() * 50) * driftMult),
            country: targetCountry,
            home_country_override: isDomesticLegit ? targetCountry : undefined,
            cross_border_override: isDomesticLegit ? 0 : 1,
            card_present: Math.random() < 0.6,
            device_fingerprint: Array.from(user.devices)[0],
            new_device_override: Math.random() < 0.05 ? 1 : 0,
            velocity_1h_override: samplePoisson(1.2),
            velocity_24h_override: Math.max(1, samplePoisson(8)),
            merchant_risk_override: sampleBeta1(30),
            hour_of_day: Math.floor(randRange(7, 22)),
            day_of_week: Math.floor(randRange(0, 7)),
            pattern_tag: pattern,
            ground_truth_fraud: false,
            skipStateUpdate: pattern !== "legitimate",
        };

        if (pattern === "card_takeover") {
            raw.amount = randRange(1200, 4800) * (this.conceptDriftEnabled ? 1.2 : 1.0);
            raw.country = forcedCountryCode || FRAUD_COUNTRIES[Math.floor(Math.random() * FRAUD_COUNTRIES.length)];
            raw.card_present = false;
            raw.device_fingerprint = `new_${Math.random().toString(16).slice(2, 8)}`;
            raw.merchant_category = "online_retail";
            raw.new_device_override = 1;
            raw.cross_border_override = 1;
            raw.velocity_1h_override = Math.floor(randRange(3, 8));
            raw.merchant_risk_override = randRange(0.06, 0.18);
            raw.ground_truth_fraud = true;
        } else if (pattern === "velocity_attack") {
            raw.amount = randRange(2.5, 19.5);
            raw.country = forcedCountryCode || cycleCountry;
            raw.card_present = false;
            raw.device_fingerprint = `bot_${Math.random().toString(16).slice(2, 8)}`;
            raw.merchant_category = "online_retail";
            raw.new_device_override = 1;
            raw.velocity_1h_override = Math.floor(randRange(16, 44));
            raw.velocity_24h_override = raw.velocity_1h_override + Math.floor(randRange(4, 15));
            raw.merchant_risk_override = randRange(0.05, 0.14);
            raw.ground_truth_fraud = true;
        } else if (pattern === "atm_cashout") {
            raw.amount = [400, 500, 800, 1000][Math.floor(Math.random() * 4)];
            raw.country = forcedCountryCode || FRAUD_COUNTRIES[Math.floor(Math.random() * FRAUD_COUNTRIES.length)];
            raw.card_present = true;
            raw.merchant_category = "atm";
            raw.cross_border_override = 1;
            raw.hour_of_day = [1, 2, 3, 23][Math.floor(Math.random() * 4)];
            raw.merchant_risk_override = randRange(0.04, 0.12);
            raw.ground_truth_fraud = true;
        } else if (pattern === "synthetic_identity") {
            raw.amount = randRange(2800, 7400);
            raw.country = forcedCountryCode || cycleCountry;
            raw.card_present = false;
            raw.merchant_category = "travel";
            raw.velocity_1h_override = Math.floor(randRange(2, 5));
            raw.merchant_risk_override = randRange(0.11, 0.32);
            raw.ground_truth_fraud = true;
        } else if (pattern === "vip_travel") {
            raw.amount = randRange(480, 1350);
            raw.country = forcedCountryCode || HOME_COUNTRIES[Math.floor(Math.random() * HOME_COUNTRIES.length)];
            raw.card_present = true;
            raw.merchant_category = "travel";
            raw.velocity_1h_override = 2;
            raw.ground_truth_fraud = false;
        }

        const enriched = this.enrichRawTransaction(raw);
        // Ensure cross-border attack arcs always visibly link two distinct nations when forcedCountryCode matches homeCountry
        if (forcedCountryCode && (pattern === "card_takeover" || pattern === "atm_cashout") && enriched.home_country === forcedCountryCode) {
            enriched.home_country = forcedCountryCode === "US" ? "GB" : "US";
            enriched.cross_border_flag = 1;
            const c1 = COUNTRY_COORDS[enriched.home_country] || COUNTRY_COORDS.US;
            const c2 = COUNTRY_COORDS[forcedCountryCode] || c1;
            enriched.geo_distance_km = Math.round(haversineKm(c1.lat, c1.lon, c2.lat, c2.lon));
            enriched.geo_anomaly_score = Number(clamp(enriched.geo_distance_km / 10000, 0.4, 1).toFixed(4));
        }
        return enriched;
    }
}

/**
 * Statistical Drift Observatory matching drift_detector.py (KS Test, PSI, Wasserstein, CUSUM).
 */
export class DriftObservatoryEngine {
    constructor(bundle) {
        this.bundle = bundle;
        this.monitorFeatures = bundle.monitor_features;
        this.liveBuffer = [];
        this.scoreBuffer = [];
        this.maxBuffer = 350;

        // CUSUM state (k=0.5, h=5.0 standardized against baseline score distribution)
        this.cusumK = 0.5;
        this.cusumH = 5.0;
        this.cusumPos = 0.0;
        this.cusumNeg = 0.0;
        this.muHat = 0.12;
        this.sigmaHat = 0.14;
        this.cusumHistory = [];
        this.driftEvents = [];
    }

    reset() {
        this.liveBuffer = [];
        this.scoreBuffer = [];
        this.cusumPos = 0.0;
        this.cusumNeg = 0.0;
        this.cusumHistory = [];
        this.driftEvents = [];
    }

    pushObservation(features, fraudScore) {
        const row = {};
        for (const col of this.monitorFeatures) {
            row[col] = Number(features[col] ?? 0);
        }
        this.liveBuffer.push(row);
        if (this.liveBuffer.length > this.maxBuffer) this.liveBuffer.shift();

        this.scoreBuffer.push(fraudScore);
        if (this.scoreBuffer.length > this.maxBuffer) this.scoreBuffer.shift();

        const z = (fraudScore - this.muHat) / this.sigmaHat;
        this.cusumPos = Math.max(0, this.cusumPos + z - this.cusumK);
        this.cusumNeg = Math.max(0, this.cusumNeg - z - this.cusumK);
        let triggered = false;
        if (this.cusumPos > this.cusumH || this.cusumNeg > this.cusumH) {
            triggered = true;
            this.driftEvents.unshift({
                timestamp: new Date().toISOString(),
                type: "CUSUM",
                severity: "WARNING",
                message: `CUSUM change-point triggered (S+=${this.cusumPos.toFixed(2)}, S-=${this.cusumNeg.toFixed(2)})`,
            });
            if (this.driftEvents.length > 20) this.driftEvents.pop();
            this.cusumPos = 0.0;
            this.cusumNeg = 0.0;
        }

        this.cusumHistory.push({
            score: fraudScore,
            cPos: Number(this.cusumPos.toFixed(3)),
            cNeg: Number(this.cusumNeg.toFixed(3)),
            triggered,
        });
        if (this.cusumHistory.length > 100) this.cusumHistory.shift();
    }

    ksTwoSample(refSorted, liveUnsorted) {
        const ref = refSorted;
        const live = [...liveUnsorted].sort((a, b) => a - b);
        const n1 = ref.length;
        const n2 = live.length;
        if (!n1 || !n2) return { stat: 0, pValue: 1 };

        let i = 0;
        let j = 0;
        let dMax = 0;
        while (i < n1 && j < n2) {
            const val = Math.min(ref[i], live[j]);
            while (i < n1 && ref[i] <= val) i++;
            while (j < n2 && live[j] <= val) j++;
            const d = Math.abs(i / n1 - j / n2);
            if (d > dMax) dMax = d;
        }

        // Asymptotic Kolmogorov distribution p-value
        const en = Math.sqrt((n1 * n2) / (n1 + n2));
        const lambda = (en + 0.12 + 0.11 / en) * dMax;
        let pVal = 1.0;
        if (lambda > 0.27) {
            let sum = 0;
            for (let k = 1; k <= 12; k++) {
                sum += (k % 2 === 1 ? 1 : -1) * Math.exp(-2 * k * k * lambda * lambda);
            }
            pVal = clamp(2 * sum, 0, 1);
        }
        return { stat: dMax, pValue: pVal };
    }

    computePSI(edges, expectedPct, liveVals) {
        if (!liveVals.length) return 0;
        const counts = new Array(expectedPct.length).fill(0);
        for (const v of liveVals) {
            let placed = false;
            for (let b = 0; b < expectedPct.length; b++) {
                const isLast = b === expectedPct.length - 1;
                if (v >= edges[b] && (isLast ? v <= edges[b + 1] : v < edges[b + 1])) {
                    counts[b]++;
                    placed = true;
                    break;
                }
            }
            if (!placed) {
                if (v < edges[0]) counts[0]++;
                else counts[counts.length - 1]++;
            }
        }

        let psiSum = 0;
        for (let b = 0; b < expectedPct.length; b++) {
            const act = Math.max(counts[b] / liveVals.length, 1e-3);
            const exp = Math.max(expectedPct[b], 1e-3);
            psiSum += (act - exp) * Math.log(act / exp);
        }
        return psiSum;
    }

    computeWasserstein(refQuantiles, liveVals) {
        if (!liveVals.length) return 0;
        const sorted = [...liveVals].sort((a, b) => a - b);
        const n = refQuantiles.length;
        let sumDiff = 0;
        for (let i = 0; i < n; i++) {
            const idx = Math.min(sorted.length - 1, Math.floor((i / (n - 1)) * (sorted.length - 1)));
            sumDiff += Math.abs(refQuantiles[i] - sorted[idx]);
        }
        return sumDiff / n;
    }

    computeHistogramComparison(col, liveVals) {
        const stats = this.bundle.feature_stats[col];
        const edges = stats.psi_edges;
        const expected = stats.psi_expected;
        const actual = new Array(expected.length).fill(0);

        if (liveVals.length > 0) {
            for (const v of liveVals) {
                let placed = false;
                for (let b = 0; b < expected.length; b++) {
                    const isLast = b === expected.length - 1;
                    if (v >= edges[b] && (isLast ? v <= edges[b + 1] : v < edges[b + 1])) {
                        actual[b]++;
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    if (v < edges[0]) actual[0]++;
                    else actual[actual.length - 1]++;
                }
            }
            for (let b = 0; b < actual.length; b++) actual[b] /= liveVals.length;
        }
        return { edges, expected, actual };
    }

    evaluateReport(customRows = null) {
        const rows = customRows || this.liveBuffer;
        if (rows.length < 15) {
            return {
                ready: false,
                sampleCount: rows.length,
                minRequired: 15,
                features: {},
                driftedCount: 0,
                cusumHistory: this.cusumHistory,
                driftEvents: this.driftEvents,
            };
        }

        const features = {};
        let driftedCount = 0;

        for (const col of this.monitorFeatures) {
            const meta = this.bundle.feature_stats[col];
            const liveVals = rows.map((r) => Number(r[col] ?? 0));
            const ks = this.ksTwoSample(meta.quantiles, liveVals);
            const psiVal = this.computePSI(meta.psi_edges, meta.psi_expected, liveVals);
            const wass = this.computeWasserstein(meta.quantiles, liveVals);
            const drifted = ks.stat > 0.1 || psiVal > 0.2;
            if (drifted) driftedCount++;

            features[col] = {
                label: FEATURE_LABELS[col] || col,
                ks_statistic: Number(ks.stat.toFixed(4)),
                ks_pvalue: Number(ks.pValue.toFixed(4)),
                psi: Number(psiVal.toFixed(4)),
                wasserstein: Number(wass.toFixed(4)),
                live_mean: Number((liveVals.reduce((a, b) => a + b, 0) / liveVals.length).toFixed(3)),
                ref_mean: Number(meta.mean.toFixed(3)),
                drifted,
                histogram: this.computeHistogramComparison(col, liveVals),
            };
        }

        return {
            ready: true,
            sampleCount: rows.length,
            features,
            driftedCount,
            totalChecked: this.monitorFeatures.length,
            driftRate: driftedCount / this.monitorFeatures.length,
            actionRequired: driftedCount > 0,
            cusumHistory: this.cusumHistory,
            driftEvents: this.driftEvents,
        };
    }
}

/**
 * Parses CSV or JSON files flexibly and normalizes missing Flink features.
 */
export function parseAuditFile(text, fileName, simulator) {
    const trimmed = text.trim();
    if (!trimmed) throw new Error("Uploaded file is empty.");

    let rawRecords = [];
    if (fileName.toLowerCase().endsWith(".json") || trimmed.startsWith("[") || trimmed.startsWith("{")) {
        const parsed = JSON.parse(trimmed);
        rawRecords = Array.isArray(parsed) ? parsed : parsed.transactions || parsed.records || [parsed];
    } else {
        const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
        if (lines.length < 2) throw new Error("CSV must include a header row and at least one transaction.");
        const headers = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
        for (let i = 1; i < lines.length; i++) {
            const cols = lines[i].split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
            const obj = {};
            headers.forEach((h, idx) => {
                const rawVal = cols[idx];
                const num = Number(rawVal);
                obj[h] = rawVal !== "" && Number.isFinite(num) ? num : rawVal;
            });
            rawRecords.push(obj);
        }
    }

    return rawRecords.slice(0, 2000).map((rec, idx) => {
        // Support both pre-engineered 20-feature CSVs (like reference_data.csv) and raw payment CSVs
        const hasEngineered = rec.amount_ratio_10txn !== undefined && rec.rule_based_score !== undefined;
        if (hasEngineered) {
            return {
                transaction_id: rec.transaction_id || `AUD-${String(idx + 1).padStart(5, "0")}`,
                user_id: rec.user_id || `user_${String((idx % 120) + 1).padStart(5, "0")}`,
                merchant_id: rec.merchant_id || "merch_audit",
                merchant_category: rec.merchant_category || "online_retail",
                country: rec.country || (rec.cross_border_flag ? "RU" : "US"),
                home_country: "US",
                pattern_tag: rec.pattern_tag || (rec.is_fraud ? "labeled_fraud" : "uploaded_row"),
                amount: Number(rec.amount || 50),
                amount_ratio_10txn: Number(rec.amount_ratio_10txn ?? 1.0),
                amount_zscore_10txn: Number(rec.amount_zscore_10txn ?? 0.0),
                amount_vs_30txn_mean: Number(rec.amount_vs_30txn_mean ?? 1.0),
                amount_max_10txn_ratio: Number(rec.amount_max_10txn_ratio ?? 0.7),
                velocity_1h: Number(rec.velocity_1h ?? 1),
                velocity_24h: Number(rec.velocity_24h ?? 6),
                velocity_ratio_1h_24h: Number(rec.velocity_ratio_1h_24h ?? 3.5),
                new_device_flag: Number(rec.new_device_flag ?? 0),
                card_present: Number(rec.card_present ?? 1),
                cross_border_flag: Number(rec.cross_border_flag ?? 0),
                geo_anomaly_score: Number(rec.geo_anomaly_score ?? 0.04),
                hour_probability: Number(rec.hour_probability ?? 0.18),
                is_weekend: Number(rec.is_weekend ?? 0),
                is_night: Number(rec.is_night ?? 0),
                merchant_risk_score: Number(rec.merchant_risk_score ?? 0.02),
                rule_based_score: Number(rec.rule_based_score ?? 0.05),
                hour_of_day: Number(rec.hour_of_day ?? 14),
                day_of_week: Number(rec.day_of_week ?? 2),
                user_txn_count_1h: Number(rec.user_txn_count_1h ?? rec.velocity_1h ?? 1),
                ground_truth_fraud: Boolean(Number(rec.is_fraud || 0)),
            };
        }

        // Raw payment schema -> enrich via FlinkFeatureSimulator
        return simulator.enrichRawTransaction({
            transaction_id: rec.transaction_id || rec.id || `AUD-${String(idx + 1).padStart(5, "0")}`,
            user_id: rec.user_id || `user_${String((idx % 120) + 1).padStart(5, "0")}`,
            merchant_id: rec.merchant_id || "merch_0001",
            merchant_category: rec.merchant_category || rec.category || "online_retail",
            amount: Number(rec.amount ?? rec.value ?? 85),
            country: rec.country || (rec.cross_border_flag ? "RU" : "US"),
            card_present: rec.card_present !== undefined ? Boolean(Number(rec.card_present)) : true,
            new_device_override: rec.new_device_flag !== undefined ? Number(rec.new_device_flag) : undefined,
            velocity_1h_override: rec.velocity_1h !== undefined ? Number(rec.velocity_1h) : undefined,
            geo_anomaly_override: rec.geo_anomaly_score !== undefined ? Number(rec.geo_anomaly_score) : undefined,
            merchant_risk_override: rec.merchant_risk_score !== undefined ? Number(rec.merchant_risk_score) : undefined,
            hour_of_day: rec.hour_of_day !== undefined ? Number(rec.hour_of_day) : 14,
            day_of_week: rec.day_of_week !== undefined ? Number(rec.day_of_week) : 2,
            pattern_tag: "uploaded_csv",
            skipStateUpdate: true,
        });
    });
}
