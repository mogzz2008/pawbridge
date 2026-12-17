// PawBridge drop-in widget: <div data-pawbridge='{"Type":1,"Age":24,...}'></div><script type="module" src=".../embed.js"><\/script>
import { LongStayModel, buildFeatures, expectedDays, fundingGoal, riskBand } from "./model.js";
const BASE = new URL("..", import.meta.url).href;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let modelP = null;
function load() {
  if (!modelP) modelP = Promise.all([fetch(BASE + "model/longstay_lgbm.json").then((r) => r.json()), fetch(BASE + "model/text_lr.json").then((r) => r.json())]).then(([m, t]) => new LongStayModel(m, t));
  return modelP;
}
const CSS = ":host{all:initial;display:block;font-family:Nunito,system-ui,sans-serif}.c{border-radius:18px;padding:16px 18px;background:linear-gradient(135deg,#fff4ef,#f3efff);border:1px solid #f0e4d8;box-shadow:0 8px 24px rgba(73,38,20,.08);color:#1f1b2e;max-width:420px}.k{font-size:11px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;color:#ff6b4a}.h{font-size:20px;font-weight:800;margin:4px 0}.m{display:flex;gap:10px;margin:10px 0}.m div{flex:1;background:#fff;border-radius:12px;padding:8px 10px}.m b{display:block;font-size:22px}.m span{font-size:11px;color:#6b6478;font-weight:700}.bar{height:8px;border-radius:99px;background:#f3ebe3;overflow:hidden}.bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#ff6b4a,#7c5cff);transition:width 1s}.b{display:block;text-align:center;margin-top:12px;padding:10px;border-radius:12px;background:linear-gradient(135deg,#ff6b4a,#ff9f43);color:#fff;font-weight:800;text-decoration:none}.f{font-size:11px;color:#6b6478;margin-top:8px}";
async function mount(el) {
  let cfg = {};
  try { cfg = JSON.parse(el.getAttribute("data-pawbridge") || "{}"); } catch { cfg = {}; }
  const root = el.attachShadow ? el.attachShadow({ mode: "open" }) : el;
  root.innerHTML = "<style>" + CSS + '</style><div class="c"><div class="k">PawBridge · sponsor the wait</div><div class="h">Estimating…</div></div>';
  const model = await load();
  const f = buildFeatures(cfg, model), probs = model.predictFeatures(f), p = probs[4], ed = expectedDays(probs), g = fundingGoal(f, ed), band = riskBand(p);
  const name = esc(cfg.Name || "this pet");
  root.innerHTML = "<style>" + CSS + '</style><div class="c"><div class="k">PawBridge · sponsor the wait</div><div class="h">' + (band.key === "high" ? name + " may wait a while" : "Help " + name + " until adoption day") + '</div><div class="m"><div><b>' + Math.round(p * 100) + '%</b><span>chance of a 100+ day wait</span></div><div><b>~' + Math.round(ed) + 'd</b><span>expected wait</span></div><div><b>RM' + g.total + '</b><span>care goal</span></div></div><div class="bar"><i></i></div><a class="b" href="' + BASE + '#match" target="_blank" rel="noopener">Sponsor ' + name + "'s care</a><div class=f>Estimated on your device by an open model · payments simulated in this demo</div></div>";
  requestAnimationFrame(() => setTimeout(() => { const i = root.querySelector(".bar i"); if (i) i.style.width = Math.round(p * 100) + "%"; }, 50));
}
function scan() { document.querySelectorAll("[data-pawbridge]:not([data-pb-mounted])").forEach((el) => { el.setAttribute("data-pb-mounted", "1"); mount(el).catch((e) => console.warn("PawBridge", e)); }); }
// One-tag form: <script type="module" src=".../embed.js" data-listing='{...}'></script> mounts the card right after the script.
function scanScripts() {
  document.querySelectorAll("script[data-listing]:not([data-pb-mounted])").forEach((sc) => {
    sc.setAttribute("data-pb-mounted", "1");
    const el = document.createElement("div");
    el.setAttribute("data-pawbridge", sc.getAttribute("data-listing") || "{}");
    el.setAttribute("data-pb-mounted", "1");
    sc.insertAdjacentElement("afterend", el);
    mount(el).catch((e) => console.warn("PawBridge", e));
  });
}
function scanAll() { scan(); scanScripts(); }
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", scanAll); else scanAll();
