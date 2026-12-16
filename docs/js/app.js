import { LongStayModel, buildFeatures, expectedDays, fundingGoal, riskBand, simhash, nearDuplicates, tokens } from "./model.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rm = (n) => "RM" + Math.round(n).toLocaleString("en-MY");
const pct = (p) => Math.round(p * 100) + "%";
const CLASS_LABELS = ["Same day", "1–7 days", "8–30 days", "31–90 days", "100+ days"];
const AGE_TXT = (m) => (m < 12 ? m + " mo" : Math.floor(m / 12) + " yr" + (m % 12 ? " " + (m % 12) + " mo" : ""));
const getJSON = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });

const S = { model: null, pets: [], labels: null, metrics: null, typical: null, curve: null, index: null, prefs: { species: "any", age: "any", traits: new Set(), lambda: 0.7 }, current: null, amount: 30, freq: "monthly", method: "FPX", recent: [] };

// ---------- demo ledger (simulated payments, stored locally) ----------
const LEDGER_KEY = "pawbridge-ledger-v1";
const ledger = JSON.parse(localStorage.getItem(LEDGER_KEY) || "{\"pledges\":[]}");
function saveLedger() { localStorage.setItem(LEDGER_KEY, JSON.stringify(ledger)); }
function seedFrac(id) { let h = 2166136261; for (const c of id) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return 0.04 + ((h >>> 0) % 1000) / 1000 * 0.5; }
function funded(p) { const extra = ledger.pledges.filter((x) => x.pet === p.id).reduce((s, x) => s + x.toPet, 0); return Math.min(p.goal, p.goal * seedFrac(p.id) + extra); }
function careDaysTotal() {
  let d = 0;
  for (const p of S.pets) d += funded(p) / (p.type === 2 ? 50 / 30 : 3);
  return Math.round(d);
}

// ---------- boot ----------
async function boot() {
  const [m, t, pets, labels, metrics, typical, curve] = await Promise.all([
    getJSON("model/longstay_lgbm.json"), getJSON("model/text_lr.json"), getJSON("data/pets.json"), getJSON("data/labels.json"),
    getJSON("data/metrics.json"), getJSON("model/typical.json"), getJSON("data/alloc_curve.json")]);
  S.model = new LongStayModel(m, t); S.labels = labels; S.metrics = metrics; S.typical = typical; S.curve = curve;
  const mine = JSON.parse(localStorage.getItem("pawbridge-mine") || "[]");
  S.pets = [...mine, ...pets];
  heroArt(); animateCount($("#stat-days"), careDaysTotal());
  const a = metrics.allocation.find((x) => x.policy === "M1 model P(long)"), r0 = metrics.allocation.find((x) => x.policy === "random");
  $("#stat-precision").textContent = (a.precision_long / r0.precision_long).toFixed(1) + "×";
  initQuiz(); renderGrid(); initStudio(); initImpact(); renderMetrics(); initModal(); initPool(); renderRobust(); renderLedger();
  document.body.dataset.ready = "1";
}

function animateCount(el, to, ms = 1400) {
  const from = Number(el.dataset.count || 0), t0 = performance.now();
  const step = (t) => { const k = Math.min(1, (t - t0) / ms), e = 1 - Math.pow(1 - k, 3); el.textContent = Math.round(from + (to - from) * e).toLocaleString("en-MY"); if (k < 1) requestAnimationFrame(step); else el.dataset.count = to; };
  requestAnimationFrame(step);
}

function heroArt() {
  const picks = S.pets.filter((p) => p.p_long > 0.6 && !p.mine).slice(0, 5);
  const pos = [[8, 4, -7], [52, 0, 6], [26, 34, -3], [62, 42, 8], [4, 58, 4]];
  $("#hero-art").innerHTML = picks.map((p, i) => '<div class="polaroid" style="left:' + pos[i][0] + '%;top:' + pos[i][1] + '%;--rot:' + pos[i][2] + 'deg;--d:' + (i * -1.1) + 's"><img src="img/pets/' + esc(p.id) + '.jpg" alt=""><span>' + esc(p.name) + '<em>' + pct(p.p_long) + ' long wait</em></span></div>').join("");
}

// ---------- donor matching ----------
const TRAITS = { playful: ["playful", "active", "energetic", "fun", "loves to play", "playing"], calm: ["calm", "gentle", "quiet", "relaxed", "laid back", "mellow"], kids: ["kids", "children", "family", "child"], shy: ["shy", "timid", "scared", "warm up"], smart: ["smart", "clever", "intelligent", "trained", "obedient", "learns"] };
function traitHits(p) { const d = p.desc.toLowerCase(); return Object.fromEntries(Object.entries(TRAITS).map(([k, ws]) => [k, ws.some((w) => d.includes(w))])); }
function score(p) {
  const pr = S.prefs; let fit = 1; const why = [];
  if (pr.species !== "any") { if (String(p.type) !== pr.species) return null; why.push(p.type === 1 ? "Dog" : "Cat"); }
  const band = p.age <= 3 ? "baby" : p.age <= 18 ? "young" : "adult";
  if (pr.age !== "any") { fit *= band === pr.age ? 1 : 0.35; if (band === pr.age) why.push(pr.age === "baby" ? (p.type === 1 ? "Puppy" : "Kitten") : pr.age === "young" ? "Young" : "Adult"); }
  if (pr.traits.size) { const th = traitHits(p); let hit = 0; for (const t of pr.traits) if (th[t]) { hit++; why.push(t === "kids" ? "Good with kids" : t[0].toUpperCase() + t.slice(1)); } fit *= 0.45 + 0.55 * (hit / pr.traits.size); }
  const need = Math.min(1, p.p_long / 0.8), gap = 1 - funded(p) / p.goal;
  const s = Math.pow(fit, 1 - pr.lambda) * Math.pow(0.15 + need, pr.lambda * 1.6) * (0.9 + 0.1 * gap);
  if (p.p_long >= 0.5) why.push("Long wait likely"); if (typeof matchEligible === "function" && matchEligible(p)) why.push("Gift matched 1:1"); if (gap > 0.7) why.push("Barely funded");
  return { s, why: why.slice(0, 4) };
}
function initQuiz() {
  $$("#quiz .chips").forEach((g) => g.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return; const key = g.dataset.key;
    if (g.classList.contains("multi")) { b.classList.toggle("on"); S.prefs.traits.has(b.dataset.v) ? S.prefs.traits.delete(b.dataset.v) : S.prefs.traits.add(b.dataset.v); }
    else { $$("button", g).forEach((x) => x.classList.remove("on")); b.classList.add("on"); S.prefs[key] = b.dataset.v; }
    renderGrid();
  }));
  $("#lambda").addEventListener("input", (e) => { S.prefs.lambda = e.target.value / 100; renderGrid(); });
}
function renderGrid() {
  const ranked = S.pets.map((p) => ({ p, r: score(p) })).filter((x) => x.r).sort((a, b) => (b.p.mine ? 1 : 0) - (a.p.mine ? 1 : 0) || b.r.s - a.r.s).slice(0, 12);
  $("#results-sub").textContent = ranked.length + " of " + S.pets.length + " pets · ranked on-device";
  $("#grid").innerHTML = ranked.map(({ p, r }, i) => {
    const b = riskBand(p.p_long), f = funded(p);
    return '<article class="pet" tabindex="0" data-id="' + esc(p.id) + '" style="--d:' + (i * 0.04) + 's"><div class="ph"><img loading="lazy" src="' + (p.mine ? "img/paw.svg" : "img/pets/" + esc(p.id) + ".jpg") + '" alt="' + esc(p.name) + '"><span class="tag ' + b.key + '">' + pct(p.p_long) + " · " + b.label + '</span><span class="rank">#' + (i + 1) + "</span></div>" +
      '<div class="bd"><h4>' + esc(p.name) + (p.mine ? " <small class=newtag>your new card</small>" : "") + '</h4><div class="meta">' + esc(p.breed) + " · " + AGE_TXT(p.age) + " · " + esc(p.stateName) + '</div><div class="why">' + r.why.map((w) => "<span>" + esc(w) + "</span>").join("") + "</div>" +
      '<div class="goalbar"><div class="fill" data-w="' + (100 * f / p.goal).toFixed(1) + '"></div></div><div class="gl"><span>' + rm(f) + " of " + rm(p.goal) + "</span><span>~" + Math.round(p.exp_days) + " days expected wait</span></div></div></article>";
  }).join("");
  requestAnimationFrame(() => $$("#grid .fill").forEach((el) => (el.style.width = el.dataset.w + "%")));
  $$("#grid .pet").forEach((el) => { el.addEventListener("click", () => openPet(el.dataset.id)); el.addEventListener("keydown", (e) => { if (e.key === "Enter") openPet(el.dataset.id); }); });
}

// ---------- pet modal + sandbox checkout ----------
function distHTML(probs) { const mx = Math.max(...probs); return probs.map((p, k) => '<div class="bar"><span>' + pct(p) + '</span><i style="height:' + (6 + 56 * p / mx).toFixed(0) + 'px"></i><span>' + CLASS_LABELS[k] + "</span></div>").join(""); }
function openPet(id) {
  const p = S.pets.find((x) => x.id === id); if (!p) return; S.current = p;
  const b = riskBand(p.p_long), f = funded(p);
  $("#m-img").src = p.mine ? "img/paw.svg" : "img/pets/" + p.id + ".jpg"; $("#m-img").alt = p.name;
  $("#m-name").textContent = p.name;
  $("#m-meta").textContent = (p.type === 1 ? "Dog" : "Cat") + " · " + p.breed + " · " + AGE_TXT(p.age) + " · " + p.stateName;
  $("#m-band").className = "r-band " + b.key; $("#m-band").textContent = pct(p.p_long) + " chance of a 100+ day wait · " + b.label;
  const probs = p.probs || probsFromPet(p);
  $("#m-dist").innerHTML = distHTML(probs);
  $("#m-desc").textContent = p.desc;
  const g = fundingGoal({ Type: p.type, Vaccinated: p.vacc, Sterilized: p.ster }, p.exp_days);
  $("#m-break").textContent = "Goal = " + rm(g.care) + " care (" + Math.round(Math.min(180, p.exp_days)) + " expected days × " + rm(g.perDay * 30) + "/mo)" + (g.vax ? " + " + rm(g.vax) + " vaccines" : "") + (g.neuter ? " + " + rm(g.neuter) + " neutering" : "") + ". Set by the model, capped at 6 months.";
  updateGoal(p);
  showStep("amount"); setAmount(S.amount);
  $("#modal").classList.remove("hidden"); document.body.style.overflow = "hidden";
}
function probsFromPet(p) {
  const f = buildFeatures({ Type: p.type, Age: p.age, Breed1: p.breed1, Breed2: p.breed2, Gender: p.gender, Color1: p.color1, Color2: p.color2, Color3: p.color3, MaturitySize: p.size, FurLength: p.fur, Vaccinated: p.vacc, Dewormed: p.dew, Sterilized: p.ster, Health: p.health, Quantity: 1, Fee: p.fee, State: p.state, VideoAmt: p.videos, PhotoAmt: p.photos, Description: p.desc, Name: p.name, rescuer_count: p.rescuer_count || 6 }, S.model);
  return S.model.predictFeatures(f);
}
function updateGoal(p) { const f = funded(p); $("#m-fill").style.width = "0"; requestAnimationFrame(() => setTimeout(() => ($("#m-fill").style.width = (100 * f / p.goal).toFixed(1) + "%"), 30)); $("#m-goal").innerHTML = "<b>" + rm(f) + "</b> of " + rm(p.goal) + " funded · " + rm(Math.max(0, p.goal - f)) + " to go <span class=muted>(demo ledger)</span>"; }
function setAmount(v) { S.amount = v; $$("#m-amounts button").forEach((b) => b.classList.toggle("on", Number(b.dataset.v) === v)); const p = S.current; const perDay = p.type === 2 ? 50 / 30 : 3; $("#m-days").innerHTML = "<b>" + rm(v) + "</b> covers <b>" + Math.round(v / perDay) + " care-days</b> for " + esc(p.name) + (S.freq === "monthly" ? " every month" : "") + "."; $("#m-pay").textContent = "Pay " + rm(v) + " (simulated)"; matchNote(p); }
function showStep(s) { ["amount", "pay", "done"].forEach((k) => $("#step-" + k).classList.toggle("hidden", k !== s)); }
function initModal() {
  $("#m-close").onclick = closeModal; $("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeModal(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });
  $("#m-amounts").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setAmount(Number(b.dataset.v)); });
  $("#m-freq").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; S.freq = b.dataset.v; $$("#m-freq button").forEach((x) => x.classList.toggle("on", x === b)); setAmount(S.amount); });
  $("#m-method").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; S.method = b.dataset.v; $$("#m-method button").forEach((x) => x.classList.toggle("on", x === b)); });
  $("#m-sponsor").onclick = () => {
    const now = Date.now(); S.recent = S.recent.filter((t) => now - t < 60000);
    $("#m-hold").classList.toggle("hidden", S.recent.length < 4); $("#m-pay").disabled = S.recent.length >= 4; showStep("pay");
  };
  let holdT = null;
  const hb = $("#m-holdbtn");
  const start = () => { hb.textContent = "Keep holding…"; holdT = setTimeout(() => { $("#m-pay").disabled = false; hb.textContent = "Thanks, human ✓"; S.recent = []; }, 1200); };
  const stop = () => { clearTimeout(holdT); if (!$("#m-pay").disabled) return; hb.textContent = "Hold to confirm"; };
  hb.addEventListener("pointerdown", start); hb.addEventListener("pointerup", stop); hb.addEventListener("pointerleave", stop);
  $("#m-pay").onclick = pay;
  $("#m-another").onclick = () => { closeModal(); document.getElementById("match").scrollIntoView({ behavior: "smooth" }); };
}
function closeModal() { $("#modal").classList.add("hidden"); document.body.style.overflow = ""; }
function pay() {
  const p = S.current, amt = S.amount; S.recent.push(Date.now());
  const btn = $("#m-pay"); btn.disabled = true; btn.textContent = "Processing (sandbox)…";
  setTimeout(() => {
    const remaining = Math.max(0, p.goal - funded(p)); const toPet = Math.min(amt, remaining); const overflow = Math.round((amt - toPet) * 100) / 100;
    let next = null;
    if (overflow > 0) next = S.pets.filter((x) => x.id !== p.id && x.goal - funded(x) > 0).sort((a, b) => b.p_long - a.p_long)[0];
    const fee = S.method === "FPX" || S.method === "Card" ? 0.03 * amt + 1 : 0.03 * amt;
    const txn = "SBX-" + Math.random().toString(36).slice(2, 10).toUpperCase();
    ledger.pledges.push({ pet: p.id, amount: amt, toPet, freq: S.freq, ts: Date.now(), txn });
    if (next) ledger.pledges.push({ pet: next.id, amount: overflow, toPet: overflow, freq: "overflow", ts: Date.now(), txn });
    const match = matchFor(p, toPet);
    if (match > 0) ledger.pledges.push({ pet: p.id, amount: match, toPet: match, freq: "match", ts: Date.now(), txn });
    saveLedger();
    const perDay = p.type === 2 ? 50 / 30 : 3;
    $("#m-thanks").innerHTML = esc(p.name) + " just got <b>" + Math.round(toPet / perDay) + " care-days</b>" + (match ? " plus <b>" + Math.round(match / perDay) + " more</b> from the brand match" : "") + (next ? ", and " + rm(overflow) + " overflowed to <b>" + esc(next.name) + "</b> (next-longest expected wait)" : "") + ".";
    $("#m-receipt").textContent = ["SANDBOX RECEIPT (no real charge)", "Txn        " + txn, "Method     " + S.method + " · " + (S.freq === "monthly" ? "monthly" : "one-off"), "Gift       " + rm(amt) + ".00", "Gateway fee ~RM" + fee.toFixed(2) + " (paid from gift)", "To shelter RM" + (amt - fee).toFixed(2) + " → rescuer's own gateway account", "Goal       " + rm(funded(p)) + " / " + rm(p.goal) + " for " + p.name, "Brand match" + (match ? " +" + rm(match) + " (demo pool, 1:1)" : " none (not eligible)"), "Overflow   " + (next ? rm(overflow) + " → " + next.name : "none")].join("\n");
    showStep("done"); updateGoal(p); confetti(); renderPool(); renderLedger(); animateCount($("#stat-days"), careDaysTotal()); renderGrid();
    btn.textContent = "Pay " + rm(amt) + " (simulated)"; btn.disabled = false;
  }, 900);
}

// ---------- rescuer studio ----------
const FORM_DEFAULT = { Type: 1, Name: "", Age: 3, Breed1: 307, Gender: 1, MaturitySize: 2, Color1: 1, Color2: 0, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0, State: 41326, PhotoAmt: 2, rescuer_count: 1, Description: "", VideoAmt: 0, Breed2: 0 };
const EXAMPLES = {
  senior: { Type: 1, Name: "Bobby", Age: 84, Breed1: 307, Gender: 1, MaturitySize: 3, Color1: 2, Color2: 7, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 1, Health: 1, Quantity: 1, Fee: 0, State: 41401, PhotoAmt: 1, rescuer_count: 1, Description: "Bobby is a 7 year old gentle boy. His owner passed away and the family cannot keep him. He is calm, house trained and walks well on a leash. Looking for a loving home." },
  kitten: { Type: 2, Name: "Mochi", Age: 2, Breed1: 266, Gender: 2, MaturitySize: 1, Color1: 1, Color2: 7, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0, State: 41326, PhotoAmt: 6, rescuer_count: 12, Description: "Mochi is a playful 2 month old kitten, litter trained and dewormed with first vaccination done. She loves chasing toys, purrs non stop and sleeps on your lap. Very friendly with kids and other cats. Adopter must agree to spay her when she is old enough. Serious adopters only, please whatsapp me." },
  scam: { Type: 1, Name: "Jessie", Age: 6, Breed1: 307, Gender: 2, MaturitySize: 2, Color1: 1, Color2: 0, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0, State: 41326, PhotoAmt: 2, rescuer_count: 1, Description: "" },
  empty: {},
};
function fillSelect(sel, items, val) { sel.innerHTML = items.map(([v, t]) => '<option value="' + v + '">' + esc(t) + "</option>").join(""); if (val !== undefined) sel.value = String(val); }
function breedsFor(type) { const b = S.labels.breeds.filter((x) => x[1] === Number(type)).map((x) => [x[0], x[2]]); return [[307, "Mixed Breed"], ...b.filter((x) => x[0] !== 307).sort((a, c) => a[1].localeCompare(c[1]))]; }
function initStudio() {
  const f = $("#form");
  fillSelect($("#breed1"), breedsFor(1), 307);
  fillSelect($("#color1"), S.labels.colors.map((c) => [c[0], c[1]]), 1);
  fillSelect($("#color2"), [[0, "None"], ...S.labels.colors.map((c) => [c[0], c[1]])], 0);
  fillSelect($("#state"), S.labels.states.map((s) => [s[0], s[1]]).sort((a, b) => a[1].localeCompare(b[1])), 41326);
  f.Type.addEventListener("change", () => { fillSelect($("#breed1"), breedsFor(f.Type.value), 307); });
  let t = null; f.addEventListener("input", () => { clearTimeout(t); t = setTimeout(predictStudio, 90); });
  f.addEventListener("change", predictStudio);
  $$(".examples [data-ex]").forEach((b) => b.addEventListener("click", async () => {
    const ex = { ...FORM_DEFAULT, ...EXAMPLES[b.dataset.ex] };
    if (b.dataset.ex === "scam") { S.examples = S.examples || await getJSON("data/examples.json"); ex.Description = S.examples.scam; }
    setForm(ex); await predictStudio(); $("#result").classList.add("pulse"); setTimeout(() => $("#result").classList.remove("pulse"), 1000);
  }));
  $("#publish").addEventListener("click", publish);
  setForm(FORM_DEFAULT); predictStudio();
}
function setForm(o) { const f = $("#form"); f.Type.value = o.Type; fillSelect($("#breed1"), breedsFor(o.Type), o.Breed1); for (const [k, v] of Object.entries(o)) if (f[k] && k !== "Type") f[k].value = v; }
function readForm() { const f = $("#form"); const o = {}; for (const k of Object.keys(FORM_DEFAULT)) o[k] = f[k] ? f[k].value : FORM_DEFAULT[k]; return o; }
const GROUPS = [["Age", ["Age"]], ["Photos", ["PhotoAmt", "VideoAmt"]], ["Description", ["desc_len", "desc_words", "text_score"]], ["Vet care", ["Vaccinated", "Dewormed", "Sterilized", "Health"]], ["Breed & looks", ["Breed1", "Breed2", "is_mixed", "Color1", "Color2", "n_colors", "FurLength", "MaturitySize"]], ["Rescuer history", ["rescuer_count"]], ["Fee & group size", ["Fee", "fee_free", "Quantity"]], ["Location", ["State"]], ["Name", ["has_name", "name_len"]]];
async function predictStudio() {
  const raw = readForm(); const feats = buildFeatures(raw, S.model); const probs = S.model.predictFeatures(feats);
  const p = probs[4], ed = expectedDays(probs), g = fundingGoal(feats, ed), b = riskBand(p);
  $("#r-p").textContent = pct(p); $("#g-fg").style.strokeDashoffset = String(252 * (1 - p)); $("#g-fg").style.stroke = p >= 0.5 ? "var(--high)" : p >= 0.28 ? "var(--mid)" : "var(--low)";
  $("#r-band").className = "r-band " + b.key; $("#r-band").textContent = b.label;
  $("#r-dist").innerHTML = distHTML(probs);
  $("#r-days").textContent = "~" + Math.round(ed) + " days"; $("#r-goal").textContent = rm(g.total);
  $("#r-break").textContent = rm(g.care) + " care" + (g.vax ? " + " + rm(g.vax) + " vaccines" : "") + (g.neuter ? " + " + rm(g.neuter) + " neutering" : "") + " · capped at 6 months of care";
  // drivers: occlusion against a typical listing
  const drivers = GROUPS.map(([name, cols]) => { const alt = { ...feats }; for (const c of cols) alt[c] = S.typical[c]; return [name, p - S.model.predictFeatures(alt)[4]]; }).sort((a, c) => Math.abs(c[1]) - Math.abs(a[1])).slice(0, 6);
  const mx = Math.max(0.05, ...drivers.map((d) => Math.abs(d[1])));
  $("#r-drivers").innerHTML = drivers.map(([n, d]) => { const w = 50 * Math.abs(d) / mx; return '<div class="d"><span>' + n + '</span><div class="track"><i style="' + (d > 0 ? "left:50%;width:" + w + "%;background:var(--high)" : "left:" + (50 - w) + "%;width:" + w + "%;background:var(--teal)") + '"></i></div><span class="' + (d > 0 ? "up" : "down") + '">' + (d > 0 ? "+" : "−") + Math.abs(d * 100).toFixed(0) + " pt</span></div>"; }).join("") + '<p class="fine">Red raises the chance of a long wait vs. a typical listing; teal lowers it.</p>';
  // quick wins: counterfactuals
  const wins = [];
  const tryW = (label, patch) => { const alt = buildFeatures({ ...raw, ...patch }, S.model); const pp = S.model.predictFeatures(alt); const d = p - pp[4]; const g2 = fundingGoal(alt, expectedDays(pp)).total; if (d > 0.005) wins.push({ label, d, patch, save: g.total - g2 }); };
  if (Number(raw.PhotoAmt) < 5) tryW("Add photos (" + raw.PhotoAmt + " → 5)", { PhotoAmt: 5 });
  if (Number(raw.Vaccinated) !== 1) tryW("Get vaccinated", { Vaccinated: 1 });
  if (Number(raw.Dewormed) !== 1) tryW("Deworm", { Dewormed: 1 });
  if (Number(raw.Sterilized) !== 1) tryW("Spay / neuter", { Sterilized: 1 });
  if (Number(raw.Fee) > 0) tryW("Waive the adoption fee", { Fee: 0 });
  if (!String(raw.Name).trim()) tryW("Give a name", { Name: "Buddy" });
  wins.sort((a, c) => c.d - a.d);
  $("#r-wins").innerHTML = wins.length ? wins.slice(0, 4).map((w, i) => '<div class="w" data-i="' + i + '"><span>' + esc(w.label) + "</span><b>−" + (w.d * 100).toFixed(0) + " pt" + (w.save > 0 ? " · goal −" + rm(w.save) : "") + "</b></div>").join("") : '<p class="muted small">This listing already has the usual quick wins covered.</p>';
  $$("#r-wins .w").forEach((el) => el.addEventListener("click", () => { const w = wins[Number(el.dataset.i)]; setForm({ ...raw, ...w.patch }); predictStudio(); }));
  S.studio = { raw, feats, probs, p, ed, g };
  await integrity(raw.Description);
}
async function integrity(desc) {
  const box = $("#r-integrity");
  if (tokens(desc).length < 25) { box.className = "integrity muted"; box.textContent = "Write a description (25+ words) to run the copy-paste check."; S.studio.dupes = []; return; }
  if (!S.index) { box.textContent = "Loading 9,000+ listing fingerprints…"; S.index = await getJSON("model/simhash_index.json"); }
  const h = simhash(desc); const d = nearDuplicates(h, S.index, 6, 5); S.studio.dupes = d;
  if (d.length) { box.className = "integrity bad"; box.innerHTML = "⚠ Near-duplicate of <b>" + d.length + "</b> existing listing" + (d.length > 1 ? "s" : "") + " (closest: " + d.map((x) => esc(x.id) + " · " + x.d + " bits").slice(0, 2).join(", ") + "). The card is held for manual review before it can take money."; }
  else { box.className = "integrity ok"; box.textContent = "✓ Original description: no near-duplicates among " + S.index.length.toLocaleString() + " listings (SimHash, ≤6 bits)."; }
}
function publish() {
  const st = S.studio; if (!st) return;
  if (st.dupes && st.dupes.length) { toast("Held for review: this description matches existing listings."); return; }
  const r = st.raw; const name = String(r.Name || "").trim() || "New friend";
  const breed = (S.labels.breeds.find((b) => b[0] === Number(r.Breed1)) || [0, 0, "Mixed Breed"])[2];
  const stateName = (S.labels.states.find((s) => s[0] === Number(r.State)) || [0, ""])[1];
  const pet = { id: "new-" + Date.now().toString(36), mine: true, name, type: Number(r.Type), age: Number(r.Age) || 0, gender: Number(r.Gender), breed, breed1: Number(r.Breed1), breed2: 0, color1: Number(r.Color1), color2: Number(r.Color2), color3: 0, size: Number(r.MaturitySize), fur: Number(r.FurLength), vacc: Number(r.Vaccinated), dew: Number(r.Dewormed), ster: Number(r.Sterilized), health: Number(r.Health), fee: Number(r.Fee), state: Number(r.State), stateName, photos: Number(r.PhotoAmt), videos: 0, desc: String(r.Description || "").slice(0, 600), p_long: st.p, exp_days: st.ed, goal: st.g.total, probs: st.probs, rescuer_count: Number(r.rescuer_count) };
  const mine = JSON.parse(localStorage.getItem("pawbridge-mine") || "[]"); mine.unshift(pet); localStorage.setItem("pawbridge-mine", JSON.stringify(mine.slice(0, 10)));
  S.pets.unshift(pet); renderGrid();
  const embed = { Type: pet.type, Age: pet.age, Breed1: pet.breed1, PhotoAmt: pet.photos, Vaccinated: pet.vacc, Sterilized: pet.ster, Fee: pet.fee, State: pet.state, Name: name };
  $("#embed-box").classList.remove("hidden");
  $("#embed-box").innerHTML = "<b>Published to the demo catalog.</b> Embed it on any page:<pre><code>" + esc('<div data-pawbridge=\'' + JSON.stringify(embed) + '\'></div>\n<script type="module" src="https://mogzz2008.github.io/pawbridge/js/embed.js"><\/script>') + "</code></pre>";
  confetti(); toast(name + " is live with a " + rm(pet.goal) + " goal");
}

// ---------- impact ----------
function initImpact() {
  const draw = () => {
    const f = Number($("#pool-frac").value); $("#pool-frac-l").textContent = f + "%";
    const row = S.curve.find((c) => c.frac === f) || S.curve[3];
    const items = [["Random pick", row.random, "#c9bfb5"], ["Oldest pets first", row.oldest, "#ffb37a"], ["Shelter rule of thumb", row.heuristic, "#ff9f43"], ["PawBridge model", row.model, "linear-gradient(90deg,#ff6b4a,#7c5cff)"]];
    $("#alloc-bars").innerHTML = items.map(([n, v, c]) => '<div class="a"><div class="lab"><span>' + n + "</span><span>" + pct(v) + ' reach a 100+ day waiter</span></div><div class="tr"><i style="width:0;background:' + c + '" data-w="' + (v * 100).toFixed(1) + '"></i></div></div>').join("");
    requestAnimationFrame(() => $$("#alloc-bars i").forEach((el) => (el.style.width = el.dataset.w + "%")));
  };
  $("#pool-frac").addEventListener("input", draw); draw();
  const econ = (k) => {
    const e = S.metrics.econ.find((x) => x.scenario === k);
    $("#econ").innerHTML = [["Active users", "1,000"], ["Open checkout", pct(e.reach_checkout)], ["Complete a gift (page conversion)", pct(e.page_conversion)], ["Donors", e.donors], ["Average gift", rm(e.avg_gift_rm)], ["Gross raised", rm(e.gross_rm)], ["Hosting (static, free tier)", "RM0"], ["Model inference (on-device)", "RM0"], ["Payment fees (3% + RM1)", "RM" + e.payment_fees_rm.toFixed(0)], ["Bandwidth used", e.bandwidth_gb + " GB of 100 GB free"]].map(([a, b]) => "<tr><td>" + a + "</td><td>" + b + "</td></tr>").join("") + '<tr class="total"><td>Net to shelters</td><td>' + rm(e.net_to_shelters_rm) + "</td></tr>";
  };
  $("#scen").addEventListener("click", (ev) => { const b = ev.target.closest("button"); if (!b) return; $$("#scen button").forEach((x) => x.classList.toggle("on", x === b)); econ(b.dataset.v); });
  econ("base");
}
function renderMetrics() {
  const m = S.metrics;
  const rows = m.results.map((r) => '<tr class="' + (r.model.startsWith("M1") ? "hi" : "") + '"><td>' + esc(r.model) + '</td><td class="num">' + (r.auc_long == null || Number.isNaN(r.auc_long) ? "–" : r.auc_long.toFixed(3)) + '</td><td class="num">' + (r.brier_long == null || Number.isNaN(r.brier_long) ? "–" : r.brier_long.toFixed(3)) + '</td><td class="num">' + (r.qwk_rank == null || Number.isNaN(r.qwk_rank) ? "–" : r.qwk_rank.toFixed(3)) + "</td></tr>").join("");
  $("#metrics").innerHTML = "<tr><th>Model</th><th>AUC (100+ days)</th><th>Brier</th><th>QWK</th></tr>" + rows;
  const lk = m.leakage.find((x) => x.split.startsWith("random"));
  $("#metrics-note").textContent = "n = " + m.n.toLocaleString() + " listings from " + m.n_rescuers.toLocaleString() + " rescuers. Deployed model AUC 95% CI " + m.auc_ci.map((x) => x.toFixed(3)).join("–") + " (rescuer bootstrap); calibration error " + m.ece_long.toFixed(3) + ". A random split would report AUC " + lk.auc_long.toFixed(3) + ", inflated by rescuer leakage, so we don't use it.";
}

// ---------- fx ----------
function toast(msg) { const t = document.createElement("div"); t.className = "toast"; t.textContent = msg; document.body.appendChild(t); setTimeout(() => t.remove(), 2600); }
function confetti() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const c = $("#confetti"), ctx = c.getContext("2d"); c.width = innerWidth; c.height = innerHeight;
  const cols = ["#ff6b4a", "#ff9f43", "#14b8a6", "#7c5cff", "#ffd166"];
  const parts = Array.from({ length: 140 }, () => ({ x: innerWidth / 2 + (Math.random() - 0.5) * 200, y: innerHeight * 0.45, vx: (Math.random() - 0.5) * 16, vy: -Math.random() * 15 - 5, r: Math.random() * 6 + 4, c: cols[(Math.random() * cols.length) | 0], a: Math.random() * 6, paw: Math.random() < 0.15 }));
  const t0 = performance.now();
  const step = (t) => {
    ctx.clearRect(0, 0, c.width, c.height);
    for (const p of parts) { p.vy += 0.45; p.x += p.vx; p.y += p.vy; p.a += 0.1; ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.a); if (p.paw) { ctx.font = "20px serif"; ctx.fillText("🐾", 0, 0); } else { ctx.fillStyle = p.c; ctx.fillRect(-p.r / 2, -p.r / 2, p.r, p.r * 0.6); } ctx.restore(); }
    if (t - t0 < 2200) requestAnimationFrame(step); else ctx.clearRect(0, 0, c.width, c.height);
  };
  requestAnimationFrame(step);
}



// ---------- brand match pool (sandbox) ----------
const POOL = { sponsor: "Demo brand pool (fictional sponsor)", budget: 2000, perPetCap: 150 };
function poolThr() { return ledger.poolThr || 0.5; }
function poolUsed() { return ledger.pledges.filter((x) => x.freq === "match").reduce((s, x) => s + x.toPet, 0); }
function poolLeft() { return Math.max(0, POOL.budget - poolUsed()); }
function poolForPet(p) { return ledger.pledges.filter((x) => x.freq === "match" && x.pet === p.id).reduce((s, x) => s + x.toPet, 0); }
function matchEligible(p) { return p.p_long >= poolThr() && poolLeft() > 0 && poolForPet(p) < POOL.perPetCap && funded(p) < p.goal; }
function matchFor(p, donorToPet) {
  if (!matchEligible(p)) return 0;
  return Math.max(0, Math.floor(Math.min(donorToPet, poolLeft(), POOL.perPetCap - poolForPet(p), p.goal - funded(p))));
}
function matchNote(p) {
  const el = $("#m-match"); if (!el) return;
  if (matchEligible(p)) { el.className = "match on"; el.innerHTML = "🤝 <b>Matched 1:1</b> by the demo brand pool: your " + rm(S.amount) + " can become " + rm(S.amount + Math.min(S.amount, poolLeft(), POOL.perPetCap - poolForPet(p))) + " for " + esc(p.name) + "."; }
  else if (p.p_long < poolThr()) { el.className = "match"; el.textContent = "Not in the match pool: it tops up pets the model rates at " + pct(poolThr()) + "+ long-wait risk."; }
  else { el.className = "match"; el.textContent = "Match pool cap reached for this pet; your gift still counts in full."; }
}
function renderPool() {
  const box = $("#pool-body"); if (!box) return;
  const used = poolUsed(), m = ledger.pledges.filter((x) => x.freq === "match");
  const pets = [...new Set(m.map((x) => x.pet))].map((id) => S.pets.find((p) => p.id === id)).filter(Boolean);
  const avg = pets.length ? pets.reduce((s, p) => s + p.p_long, 0) / pets.length : 0;
  const elig = S.pets.filter((p) => p.p_long >= poolThr()).length;
  const ps = (S.metrics.pilot_sim || []), pm = ps.find((x) => x.policy === "model"), pr = ps.find((x) => x.policy === "random");
  box.innerHTML = '<div class="poolbar"><i style="width:' + (100 * used / POOL.budget).toFixed(1) + '%"></i></div>' +
    '<div class="gl"><span><b>' + rm(used) + "</b> of " + rm(POOL.budget) + " matched</span><span>" + rm(POOL.budget - used) + " left</span></div>" +
    '<div class="ledger-stats three"><div><b>' + pets.length + "</b><span>pets topped up</span></div><div><b>" + (pets.length ? pct(avg) : "–") + "</b><span>avg long-wait risk of matched pets</span></div><div><b>" + elig + "</b><span>of " + S.pets.length + " demo pets eligible</span></div></div>" +
    (pm && pr ? '<p class="small">Backtest (simulated, 500 random 200-pet catalogues, RM5,000 pool): model order put <b>' + pct(pm.rm_share_to_long_stayers) + "</b> of pool ringgit on pets that really waited 100+ days, vs " + pct(pr.rm_share_to_long_stayers) + " in random order.</p>" : "");
  $$("#pool-thr button").forEach((b) => b.classList.toggle("on", Number(b.dataset.v) === poolThr()));
  const pp = $("#pilot-proj"); if (pp && pm && pr) pp.textContent = pct(pm.rm_share_to_long_stayers) + " in model order vs " + pct(pr.rm_share_to_long_stayers) + " random";
}
function initPool() {
  const g = $("#pool-thr"); if (!g) return;
  g.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; ledger.poolThr = Number(b.dataset.v); saveLedger(); renderPool(); renderGrid(); });
  renderPool();
}

// ---------- robustness + pilot (model card) ----------
function renderRobust() {
  const m = S.metrics, el = $("#robust"); if (!el || !m.pool_sensitivity) return;
  const f = (x, d = 2) => (x == null ? "–" : Number(x).toFixed(d));
  el.innerHTML = "<tr><th>Pool size</th><th>Model</th><th>Lift (95% CI)</th><th>No rescuer_count</th><th>Oldest first</th></tr>" +
    m.pool_sensitivity.map((r) => "<tr><td>" + pct(r.pool) + '</td><td class="num">' + pct(r.model) + '</td><td class="num">' + f(r.lift) + "× (" + f(r.lift_lo) + "–" + f(r.lift_hi) + ')</td><td class="num">' + pct(r.no_rescuer_count) + '</td><td class="num">' + pct(r.oldest_first) + "</td></tr>").join("");
  const g = $("#geo");
  if (g && m.geo_transfer) g.innerHTML = "<tr><th>Held-out region</th><th>n</th><th>AUC trained elsewhere</th><th>AUC grouped CV</th><th>Mean pred / actual</th></tr>" +
    m.geo_transfer.map((r) => "<tr><td>" + esc(r.held_out) + '</td><td class="num">' + r.n_test.toLocaleString() + '</td><td class="num">' + f(r.auc_transfer, 3) + '</td><td class="num">' + f(r.auc_groupcv, 3) + '</td><td class="num">' + pct(r.mean_pred) + " / " + pct(r.long_rate) + "</td></tr>").join("");
}

// ---------- demo ledger (transparency) ----------
function renderLedger() {
  const box = document.getElementById("ledger-body"); if (!box) return;
  const rows = ledger.pledges.filter((x) => x.freq !== "overflow" || true);
  if (!rows.length) { box.innerHTML = '<p class="muted small">No sandbox sponsorships in this browser yet. Sponsor a pet above and every ringgit will be listed here.</p>'; return; }
  const name = (id) => { const p = S.pets.find((x) => x.id === id); return p ? p.name : id; };
  const gifts = ledger.pledges.filter((x) => x.freq !== "overflow" && x.freq !== "match"); const matched = ledger.pledges.filter((x) => x.freq === "match").reduce((a, x) => a + x.toPet, 0);
  const total = gifts.reduce((a, x) => a + x.amount, 0);
  const fees = gifts.reduce((a, x) => a + 0.03 * x.amount + 1, 0);
  const toLong = ledger.pledges.filter((x) => { const p = S.pets.find((q) => q.id === x.pet); return p && p.p_long >= 0.5; }).reduce((a, x) => a + x.toPet, 0);
  const all = ledger.pledges.reduce((a, x) => a + x.toPet, 0);
  box.innerHTML = '<div class="ledger-stats"><div><b>' + gifts.length + '</b><span>sandbox gifts</span></div><div><b>' + rm(total) + '</b><span>given</span></div><div><b>RM' + (total - fees + matched).toFixed(2) + '</b><span>net to shelters after fees' + (matched ? ', incl. ' + rm(matched) + ' brand match' : '') + '</span></div><div><b>' + (all ? Math.round(100 * toLong / all) : 0) + '%</b><span>went to pets with ≥50% long-wait risk</span></div></div>' +
    '<table class="ledger"><tr><th>Time</th><th>Txn</th><th>Pet</th><th>Type</th><th>To pet</th></tr>' +
    ledger.pledges.slice().reverse().slice(0, 12).map((x) => '<tr><td>' + new Date(x.ts).toLocaleTimeString("en-MY", { hour: "2-digit", minute: "2-digit" }) + '</td><td>' + esc(x.txn || "–") + '</td><td>' + esc(name(x.pet)) + '</td><td>' + esc(x.freq) + '</td><td class="num">' + rm(x.toPet) + '</td></tr>').join("") + '</table>' +
    '<button class="btn tiny" id="ledger-reset">Reset demo ledger</button>';
  const rb = document.getElementById("ledger-reset");
  if (rb) rb.onclick = () => { ledger.pledges = []; saveLedger(); renderPool(); renderLedger(); renderGrid(); animateCount($("#stat-days"), careDaysTotal()); };
}

boot().catch((e) => { console.error(e); document.body.insertAdjacentHTML("afterbegin", '<div class="toast">Could not load the model: ' + esc(e.message) + "</div>"); });
