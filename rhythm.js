/* rhythm.js : BPM, temps et mesures par traitement du signal (aucun modèle nécessaire).
 *
 * Méthode : enveloppe d'attaques (flux spectral) -> tempo par autocorrélation
 * -> suivi des temps par programmation dynamique (Ellis 2007)
 * -> nombre de temps par mesure via la périodicité des accents (3 ou 4).
 */
(function (root) {
  "use strict";

  function makeFFT(n) {
    const cos = new Float32Array(n / 2), sin = new Float32Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = Math.sin((2 * Math.PI * i) / n); }
    const bits = Math.log2(n), rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev[i] = r;
    }
    return function (re, im) {
      for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
      }
      for (let size = 2; size <= n; size *= 2) {
        const half = size / 2, step = n / size;
        for (let i = 0; i < n; i += size) {
          for (let j = i, k = 0; j < i + half; j++, k += step) {
            const l = j + half;
            const tre = re[l] * cos[k] + im[l] * sin[k];
            const tim = -re[l] * sin[k] + im[l] * cos[k];
            re[l] = re[j] - tre; im[l] = im[j] - tim;
            re[j] += tre; im[j] += tim;
          }
        }
      }
    };
  }

  /* Retire la moyenne locale, garde le positif, normalise. */
  function detrend(x, win) {
    const n = x.length, out = new Float32Array(n), cs = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) cs[i + 1] = cs[i] + x[i];
    const h = Math.floor(win / 2);
    let sum2 = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - h), b = Math.min(n, i + h + 1);
      const v = Math.max(0, x[i] - (cs[b] - cs[a]) / (b - a));
      out[i] = v; sum2 += v * v;
    }
    const std = Math.sqrt(sum2 / n) + 1e-9;
    for (let i = 0; i < n; i++) out[i] /= std;
    return out;
  }

  /* Enveloppes d'attaques (toutes fréquences + basses fréquences), 100 images/s. */
  function computeEnvelopes(y, sr) {
    const N = 1024, H = Math.round(sr / 100), F = N / 2 + 1;
    const nFrames = Math.floor((y.length - N) / H) + 1;
    if (nFrames < 200) return null; // moins de ~2 s
    const fft = makeFFT(N), re = new Float32Array(N), im = new Float32Array(N);
    const win = new Float32Array(N);
    for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
    const prev = new Float32Array(F), prevLin = new Float32Array(F), prevSq = new Float32Array(F);
    const flux = new Float32Array(nFrames), low = new Float32Array(nFrames), acc = new Float32Array(nFrames);
    const kLow = Math.max(2, Math.round(200 / (sr / N)));
    for (let t = 0; t < nFrames; t++) {
      const off = t * H;
      for (let i = 0; i < N; i++) { re[i] = y[off + i] * win[i]; im[i] = 0; }
      fft(re, im);
      let f = 0, l = 0, a = 0;
      for (let k = 1; k < F; k++) {
        const m = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
        const c = Math.log1p(10 * m), q = Math.sqrt(m);      // log : suivi du tempo ; racine : accents (garde les écarts d'intensité)
        if (t > 0) {
          if (c > prev[k]) f += c - prev[k];
          if (q > prevSq[k]) a += q - prevSq[k];
          if (k <= kLow && m > prevLin[k]) l += m - prevLin[k];
        }
        prev[k] = c; prevSq[k] = q; prevLin[k] = m;
      }
      flux[t] = f; low[t] = l; acc[t] = a;
    }
    return { env: detrend(flux, 50), low: detrend(low, 50), acc: detrend(acc, 50), fr: sr / H };
  }

  /* Tempo : autocorrélation de l'enveloppe + préférence douce autour de 120 BPM. */
  function estimateTempo(env, fr) {
    const N = env.length;
    const lagMin = Math.floor((fr * 60) / 200), lagMax = Math.ceil((fr * 60) / 50);
    const maxLag = lagMax * 2 + 2;
    if (N < maxLag * 3) return null;
    const ac = new Float64Array(maxLag + 1);
    for (let l = 0; l <= maxLag; l++) {
      let s = 0;
      for (let i = 0; i + l < N; i++) s += env[i] * env[i + l];
      ac[l] = s / (N - l);
    }
    const raw = new Float64Array(lagMax + 2);
    let best = -1, bestScore = -Infinity;
    for (let L = lagMin; L <= lagMax; L++) {
      raw[L] = ac[L] + 0.5 * ac[2 * L];
      const bpm = (60 * fr) / L;
      const prior = Math.exp(-0.5 * Math.pow(Math.log2(bpm / 120), 2));
      const s = raw[L] * prior;
      if (s > bestScore) { bestScore = s; best = L; }
    }
    let lag = best;
    if (best > lagMin && best < lagMax) {
      const a = raw[best - 1], b = raw[best], c = raw[best + 1];
      const den = a - 2 * b + c;
      if (den < 0) lag = best + (0.5 * (a - c)) / den;
    }
    return { bpm: (60 * fr) / lag, clarity: ac[best] / (ac[0] + 1e-9) };
  }

  /* Suivi des temps (programmation dynamique). */
  function trackBeats(env, fr, bpm) {
    const period = (60 * fr) / bpm, N = env.length, TIGHT = 100;
    const score = new Float64Array(N), prev = new Int32Array(N).fill(-1);
    for (let t = 0; t < N; t++) {
      let best = -Infinity, bp = -1;
      const lo = Math.max(0, Math.round(t - 2 * period)), hi = Math.min(t - 1, Math.round(t - period / 2));
      for (let p = lo; p <= hi; p++) {
        const v = score[p] - TIGHT * Math.pow(Math.log((t - p) / period), 2);
        if (v > best) { best = v; bp = p; }
      }
      if (bp >= 0 && best > 0) { score[t] = env[t] + best; prev[t] = bp; } else { score[t] = env[t]; }
    }
    let end = N - 1, bestEnd = -Infinity;
    for (let t = Math.max(0, N - Math.ceil(period)); t < N; t++) if (score[t] > bestEnd) { bestEnd = score[t]; end = t; }
    const beats = [];
    for (let t = end; t >= 0; t = prev[t]) { beats.push(t); if (prev[t] < 0) break; }
    return beats.reverse();
  }

  /* Nombre de temps par mesure (3 ou 4) + position du premier temps fort. */
  function detectMeter(beats, accEnv, low) {
    const n = beats.length;
    if (n < 16) return { perBar: 4, confidence: 0, phase: 0 };
    const acc = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let m = 0, ml = 0;
      for (let d = -3; d <= 3; d++) {
        const j = beats[i] + d;
        if (j >= 0 && j < accEnv.length) { m = Math.max(m, accEnv[j]); ml = Math.max(ml, low[j]); }
      }
      acc[i] = m + ml;
    }
    let mean = 0; for (const v of acc) mean += v; mean /= n;
    let sd = 0; for (const v of acc) sd += (v - mean) * (v - mean); sd = Math.sqrt(sd / n) + 1e-9;
    for (let i = 0; i < n; i++) acc[i] = (acc[i] - mean) / sd;

    const r = new Float64Array(9);
    for (let l = 1; l <= 8; l++) {
      let s = 0, c = 0;
      for (let i = 0; i + l < n; i++) { s += acc[i] * acc[i + l]; c++; }
      r[l] = c ? s / c : 0;
    }
    const s3 = (r[3] + r[6]) / 2, s4 = (r[4] + r[8]) / 2;
    const perBar = s3 > s4 + 0.05 ? 3 : 4;
    const confidence = Math.min(1, Math.abs(s3 - s4) / 0.3);

    let phase = 0, bestM = -Infinity;
    for (let p = 0; p < perBar; p++) {
      let s = 0, c = 0;
      for (let i = p; i < n; i += perBar) { s += acc[i]; c++; }
      if (c && s / c > bestM) { bestM = s / c; phase = p; }
    }
    return { perBar, confidence, phase };
  }

  // petit décalage entre l'image du flux spectral et l'instant réel de l'attaque
  const FRAME_OFFSET_S = 0.05;

  function analyzeFromEnv(e, duration, forcedBpm) {
    const t = estimateTempo(e.env, e.fr);
    if (!t) return { ok: false, reason: "Son trop court pour estimer le tempo (il faut au moins une dizaine de secondes)." };
    const bpm = forcedBpm || t.bpm;
    if (!(bpm >= 30 && bpm <= 300)) return { ok: false, reason: "Tempo hors limites." };
    const beatFrames = trackBeats(e.env, e.fr, bpm);
    if (beatFrames.length < 4) return { ok: false, reason: "Pas de pulsation claire détectée." };
    const m = detectMeter(beatFrames, e.acc, e.low);
    const beats = beatFrames.map((f) => f / e.fr + FRAME_OFFSET_S);
    const downbeats = beats.filter((_, i) => i >= m.phase && (i - m.phase) % m.perBar === 0);
    return {
      ok: true, bpm, bpmAuto: t.bpm, clarity: t.clarity,
      perBar: m.perBar, meterConfidence: m.confidence,
      beats, beatsCount: beats.length, downbeats,
      bars: Math.floor((beats.length - m.phase) / m.perBar),
      duration, cache: e,
    };
  }

  function analyze(y, sr) {
    const e = computeEnvelopes(y, sr);
    if (!e) return { ok: false, reason: "Son trop court (il faut au moins 2 secondes)." };
    return analyzeFromEnv(e, y.length / sr, null);
  }

  const api = { analyze, analyzeFromEnv, makeFFT, FRAME_OFFSET_S };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Rhythm = api;
})(typeof self !== "undefined" ? self : this);
