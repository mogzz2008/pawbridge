// PawBridge client-side inference: LightGBM tree evaluator, TF-IDF text score, SimHash.
// Pure ES module, no dependencies; runs in the browser and in Node (tests).
export const DAYS_DEFAULT = [0.5, 4, 19, 60, 150];
export const MONTHLY_RM = { 1: 90, 2: 50 };     // SPCA Selangor sponsorship: dog RM90/mo, cat RM50/mo
export const VAX_RM = 150;                        // 3-dose core vaccine course, govt clinic (theSun 2024 via PGH)
export const NEUTER_RM = { 1: 70, 2: 30 };        // govt clinic neutering: dog RM70, cat RM30
export const CAP_MONTHS = 6;

export function tokens(s) {
  const m = String(s ?? "").toLowerCase().match(/[a-z]+/g) || [];
  return m.filter((t) => t.length >= 2);
}

export class LongStayModel {
  constructor(model, text) {
    this.m = model; this.t = text;
    this.fidx = Object.fromEntries(model.features.map((f, i) => [f, i]));
    this.vocab = new Map(text.vocab.map((w, i) => [w, i]));
    this.catSets = new WeakMap();
  }
  textScore(desc) {
    const counts = new Map();
    for (const tk of tokens(desc)) { const j = this.vocab.get(tk); if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1); }
    let norm = 0; const w = [];
    for (const [j, c] of counts) { const v = (1 + Math.log(c)) * this.t.idf[j]; w.push([j, v]); norm += v * v; }
    norm = Math.sqrt(norm) || 1;
    let s = this.t.intercept;
    for (const [j, v] of w) s += (v / norm) * this.t.coef[j];
    return s;
  }
  _set(node) { let s = this.catSets.get(node); if (!s) { s = new Set(node[2]); this.catSets.set(node, s); } return s; }
  _leaf(node, x) {
    while (Array.isArray(node)) {
      const v = x[node[0]];
      let left;
      if (node[1] === "<=") {
        if (Number.isNaN(v)) left = node[3] === 1; else left = v <= node[2];
      } else {
        left = Number.isFinite(v) && v >= 0 && this._set(node).has(Math.trunc(v));
      }
      node = left ? node[5] : node[6];
    }
    return node;
  }
  rawPredict(x) {
    const K = this.m.num_class, raw = new Array(K).fill(0);
    const trees = this.m.trees;
    for (let i = 0; i < trees.length; i++) raw[i % K] += this._leaf(trees[i], x);
    const mx = Math.max(...raw); const e = raw.map((r) => Math.exp(r - mx)); const z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  }
  vectorize(f) { return this.m.features.map((name) => { const v = f[name]; return v === undefined || v === null || v === "" ? NaN : Number(v); }); }
  predictFeatures(f) { return this.rawPredict(this.vectorize(f)); }
}

// Build model features from a listing form (same definitions as the notebook's base_features)
export function buildFeatures(p, model) {
  const desc = String(p.Description ?? "");
  const name = String(p.Name ?? "");
  const b1 = num(p.Breed1, 307), b2 = num(p.Breed2, 0);
  const c1 = num(p.Color1, 1), c2 = num(p.Color2, 0), c3 = num(p.Color3, 0);
  const f = {
    Type: num(p.Type, 1), Age: clamp(num(p.Age, 3), 0, 255), Gender: num(p.Gender, 1), MaturitySize: num(p.MaturitySize, 2), FurLength: num(p.FurLength, 1),
    Vaccinated: num(p.Vaccinated, 2), Dewormed: num(p.Dewormed, 2), Sterilized: num(p.Sterilized, 2), Health: num(p.Health, 1),
    Quantity: clamp(num(p.Quantity, 1), 1, 20), Fee: clamp(num(p.Fee, 0), 0, 3000), VideoAmt: clamp(num(p.VideoAmt, 0), 0, 8), PhotoAmt: clamp(num(p.PhotoAmt, 0), 0, 30),
    Color1: c1, Color2: c2, Breed1: b1, Breed2: b2, State: num(p.State, 41326),
    desc_len: [...desc].length, desc_words: tokens(desc).length,
    has_name: name.trim().length > 0 ? 1 : 0, name_len: [...name].length,
    is_mixed: (b1 === 307 || (b2 > 0 && b2 !== b1)) ? 1 : 0,
    n_colors: (c1 > 0) + (c2 > 0) + (c3 > 0),
    fee_free: num(p.Fee, 0) === 0 ? 1 : 0,
    rescuer_count: clamp(num(p.rescuer_count, 1), 1, 500),
  };
  if (model) f.text_score = model.textScore(desc);
  return f;
}

export function expectedDays(probs, days = DAYS_DEFAULT) { return probs.reduce((s, p, k) => s + p * days[k], 0); }

export function fundingGoal({ Type, Vaccinated, Sterilized }, expDays) {
  const t = Number(Type) === 2 ? 2 : 1;
  const care = Math.min(CAP_MONTHS, expDays / 30) * MONTHLY_RM[t];
  const vax = Number(Vaccinated) === 2 ? VAX_RM : 0;
  const neuter = Number(Sterilized) === 2 ? NEUTER_RM[t] : 0;
  const total = Math.round((care + vax + neuter) / 5) * 5;
  return { total, care: Math.round(care), vax, neuter, perDay: MONTHLY_RM[t] / 30 };
}

export function riskBand(p) {
  if (p >= 0.5) return { key: "high", label: "Likely long wait" };
  if (p >= 0.28) return { key: "mid", label: "Above-average wait" };
  return { key: "low", label: "Likely quick adoption" };
}

// ---- SimHash (64-bit, word 3-shingles, FNV-1a) — identical to the notebook ----
const FNV_OFF = 0xcbf29ce484222325n, FNV_PRIME = 0x100000001b3n, M64 = (1n << 64n) - 1n;
const enc = typeof TextEncoder !== "undefined" ? new TextEncoder() : null;
function fnv1a64(s) {
  let h = FNV_OFF;
  for (const b of enc.encode(s)) { h ^= BigInt(b); h = (h * FNV_PRIME) & M64; }
  return h;
}
export function simhash(text) {
  const tk = tokens(text);
  if (tk.length < 3) return null;
  const counts = new Map();
  for (let i = 0; i < tk.length - 2; i++) { const g = tk[i] + " " + tk[i + 1] + " " + tk[i + 2]; counts.set(g, (counts.get(g) || 0) + 1); }
  const v = new Array(64).fill(0);
  for (const [g, c] of counts) {
    const h = fnv1a64(g);
    for (let i = 0; i < 64; i++) v[i] += ((h >> BigInt(i)) & 1n) ? c : -c;
  }
  let out = 0n;
  for (let i = 0; i < 64; i++) if (v[i] > 0) out |= (1n << BigInt(i));
  return out.toString(16).padStart(16, "0");
}
export function hamming(a, b) {
  let x = BigInt("0x" + a) ^ BigInt("0x" + b), c = 0;
  while (x) { x &= x - 1n; c++; }
  return c;
}
export function nearDuplicates(hash, index, maxH = 6, limit = 5) {
  if (!hash) return [];
  const out = [];
  for (const [id, h] of index) { const d = hamming(hash, h); if (d <= maxH) out.push({ id, d }); }
  return out.sort((a, b) => a.d - b.d).slice(0, limit);
}

function num(v, d) { const n = Number(v); return v === "" || v === null || v === undefined || !Number.isFinite(n) ? d : n; }
function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
