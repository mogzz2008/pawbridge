"""End-to-end browser QA for PawBridge (Playwright). Usage: python tests/e2e.py http://127.0.0.1:8765/ [shots_dir]"""
import sys, json, os, time
from playwright.sync_api import sync_playwright
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/"
OUT = sys.argv[2] if len(sys.argv) > 2 else "qa-shots"
os.makedirs(OUT, exist_ok=True)
results = []
def check(name, cond, info=""):
    results.append((name, bool(cond), info)); print(("PASS " if cond else "FAIL ") + name + ("  " + str(info) if info else ""))
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", args=["--no-sandbox", "--disable-gpu", "--disable-extensions", "--renderer-process-limit=1", "--disable-background-networking", "--js-flags=--max-old-space-size=256", "--disable-features=Translate,MediaRouter"]) if os.path.exists("/usr/bin/google-chrome") else p.chromium.launch()
    ctx = b.new_context(viewport={"width": 1440, "height": 900})
    pg = ctx.new_page(); errors = []
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errors.append(str(e)))
    t0 = time.time(); pg.goto(URL); pg.wait_for_selector("body[data-ready='1']", timeout=20000)
    check("boots and loads model", True, f"{time.time()-t0:.2f}s")
    pg.wait_for_timeout(1600); pg.screenshot(path=f"{OUT}/01-hero.png")
    n = pg.locator("#grid .pet").count(); check("grid shows 12 matches", n == 12, n)
    pg.click("#quiz [data-key=species] [data-v='2']"); pg.wait_for_timeout(300)
    cats = pg.eval_on_selector_all("#grid .pet .meta", "els => els.length"); check("cat filter renders", cats > 0, cats)
    pg.click("#quiz [data-key=traits] [data-v='playful']"); pg.fill("#lambda", "100"); pg.dispatch_event("#lambda", "input"); pg.wait_for_timeout(400)
    tags = pg.eval_on_selector_all("#grid .tag", "els => els.slice(0,6).map(e => parseInt(e.textContent))")
    check("lambda=100 ranks high-wait pets first", tags[0] >= 50, tags)
    check("lambda=100 order follows model risk (non-increasing)", all(a >= b for a, b in zip(tags, tags[1:])), tags)
    pg.locator("#match").scroll_into_view_if_needed(); pg.wait_for_timeout(500); pg.screenshot(path=f"{OUT}/02-match.png")
    pg.click("#grid .pet >> nth=0"); pg.wait_for_selector("#modal:not(.hidden)")
    pg.wait_for_timeout(900); pg.screenshot(path=f"{OUT}/03-modal.png")
    before = pg.text_content("#m-goal")
    pg.click("#m-amounts [data-v='50']"); pg.click("#m-sponsor"); pg.click("#m-pay"); pg.wait_for_selector("#step-done:not(.hidden)", timeout=5000)
    rec = pg.text_content("#m-receipt"); check("sandbox receipt issued", "SANDBOX" in rec and "RM50" in rec)
    check("goal bar updated", pg.text_content("#m-goal") != before)
    check("brand pool matches a high-risk gift", "Brand match +RM" in rec, [l for l in rec.splitlines() if "Brand" in l])
    pg.wait_for_timeout(600); pg.screenshot(path=f"{OUT}/04-receipt.png")
    # velocity safeguard: 4 more quick sponsorships
    for i in range(4):
        pg.click("#m-another"); pg.click("#grid .pet >> nth=1"); pg.click("#m-sponsor")
        if pg.is_visible("#m-hold"): break
        pg.click("#m-pay"); pg.wait_for_selector("#step-done:not(.hidden)")
    check("velocity check asks for human confirmation", pg.is_visible("#m-hold") and pg.is_disabled("#m-pay"))
    pg.keyboard.press("Escape"); check("escape closes modal", pg.locator("#modal.hidden").count() == 1)
    # studio
    pg.locator("#studio").scroll_into_view_if_needed()
    pg.click("[data-ex=senior]"); pg.wait_for_timeout(500)
    ps = int(pg.text_content("#r-p").strip("%")); check("senior dog example: high long-wait risk", ps >= 45, ps)
    wins = pg.locator("#r-wins .w").count(); check("quick wins offered", wins >= 1, wins)
    pg.evaluate("document.querySelector('#studio .studio').scrollIntoView({block:'center'})"); pg.wait_for_timeout(500); pg.screenshot(path=f"{OUT}/05-studio-senior.png")
    pg.click("[data-ex=kitten]"); pg.wait_for_timeout(1200)
    pk = int(pg.text_content("#r-p").strip("%")); check("kitten example: lower risk than senior", pk < ps, pk)
    check("kitten integrity ok", "Original" in pg.text_content("#r-integrity"), pg.text_content("#r-integrity")[:80])
    pg.evaluate("document.querySelector('#studio .studio').scrollIntoView({block:'center'})"); pg.wait_for_timeout(500); pg.screenshot(path=f"{OUT}/06-studio-kitten.png")
    pg.click("[data-ex=scam]"); pg.wait_for_timeout(1200)
    check("copy-paste listing flagged", "Near-duplicate" in pg.text_content("#r-integrity"))
    pg.click("#publish"); pg.wait_for_timeout(300); check("flagged listing cannot publish", pg.locator("#embed-box.hidden").count() == 1)
    pg.evaluate("document.querySelector('#studio .studio').scrollIntoView({block:'center'})"); pg.wait_for_timeout(500); pg.screenshot(path=f"{OUT}/07-studio-scam.png")
    pg.click("[data-ex=empty]"); pg.wait_for_timeout(400)
    check("blank form still predicts", pg.text_content("#r-p").endswith("%"))
    # hostile inputs
    pg.fill("[name=Age]", "-40"); pg.fill("[name=Fee]", "99999999"); pg.fill("[name=Quantity]", "0"); pg.fill("[name=PhotoAmt]", "-3"); pg.evaluate("() => { const e = document.querySelector(\"[name=rescuer_count]\"); e.value = \"\"; e.dispatchEvent(new Event(\"input\", {bubbles: true})); }"); pg.fill("[name=Name]", "<img src=x onerror=alert(1)>")
    pg.fill("[name=Description]", "<script>alert(1)</" + "script> " * 20 + "猫 " * 50); pg.wait_for_timeout(600)
    v = pg.text_content("#r-p"); check("hostile inputs handled", v.endswith("%") and "NaN" not in v, v)
    pg.fill("[name=Name]", "Kopi"); pg.fill("[name=Description]", "Kopi is a sweet and calm dog who loves belly rubs, walks in the park and naps in the sun. He is house trained, good with children and other dogs, fully vaccinated and ready for a forever home with a patient family."); pg.fill("[name=Age]", "30"); pg.fill("[name=Fee]", "50"); pg.fill("[name=Quantity]", "1"); pg.fill("[name=PhotoAmt]", "3"); pg.wait_for_timeout(900)
    pg.click("#publish"); pg.wait_for_timeout(500)
    check("publish shows embed snippet", pg.locator("#embed-box:not(.hidden)").count() == 1)
    pg.click("#quiz [data-key=species] [data-v='any']"); pg.wait_for_timeout(400)
    check("published pet appears in grid", "Kopi" in pg.text_content("#grid"))
    # impact
    pg.locator("#impact .section-head").scroll_into_view_if_needed(); pg.fill("#pool-frac", "40"); pg.dispatch_event("#pool-frac", "input"); pg.wait_for_timeout(900)
    check("allocator updates", "40%" in pg.text_content("#pool-frac-l"))
    pg.click("#scen [data-v=high]"); check("economics table switches", "RM1,662" in pg.text_content("#econ") or "1,662" in pg.text_content("#econ"), pg.text_content("#econ")[-40:])
    pb = pg.inner_text("#pool-body")
    check("match pool shows spend and backtest", "matched" in pb and "pets topped up" in pb and "Backtest" in pb, pb[:70].replace("\n", " "))
    pg.click("#pool-thr [data-v='0.6']"); pg.wait_for_timeout(200)
    check("pool threshold toggles", "60" in pg.inner_text("#pool-thr .on"))
    pg.click("#pool-thr [data-v='0.5']")
    check("pilot projection filled", "%" in pg.text_content("#pilot-proj"), pg.text_content("#pilot-proj"))
    check("robustness tables render", pg.locator("#robust tr").count() >= 7 and pg.locator("#geo tr").count() >= 4, [pg.locator("#robust tr").count(), pg.locator("#geo tr").count()])
    lg = pg.text_content("#ledger-body") or ""
    check("demo ledger lists sandbox gifts", "SBX-" in lg and "sandbox gifts" in pg.inner_text("#ledger-card"), lg[:80].replace("\n", " "))
    pg.screenshot(path=f"{OUT}/08-impact.png")
    pg.evaluate("document.querySelector('#ledger-card').scrollIntoView({block:'center'})"); pg.wait_for_timeout(600); pg.screenshot(path=f"{OUT}/12-ledger.png")
    pg.evaluate("document.querySelector('#pilot-card').scrollIntoView({block:'center'})"); pg.wait_for_timeout(500); pg.screenshot(path=f"{OUT}/13-pilot.png")
    pg.evaluate("document.querySelector('#robust').closest('.two').scrollIntoView({block:'start'})"); pg.wait_for_timeout(700); pg.screenshot(path=f"{OUT}/14-robustness.png")
    pg.locator("#how").scroll_into_view_if_needed(); pg.wait_for_timeout(500); pg.screenshot(path=f"{OUT}/09-how.png")
    check("no console errors", not [e for e in errors if "favicon" not in e], errors[:3])
    # widget
    w = ctx.new_page(); w.goto(URL + "widget.html"); w.wait_for_timeout(2500)
    txt = w.evaluate("() => document.querySelector('[data-pawbridge]').shadowRoot.textContent")
    check("embed widget renders prediction", "chance of a 100+ day wait" in txt, txt[:90]); w.screenshot(path=f"{OUT}/10-widget.png")
    # mobile
    m = b.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True).new_page()
    m.goto(URL); m.wait_for_selector("body[data-ready='1']"); m.wait_for_timeout(1200); m.screenshot(path=f"{OUT}/11-mobile.png")
    ow = m.evaluate("() => document.documentElement.scrollWidth > window.innerWidth + 2"); check("no horizontal overflow on mobile", not ow)
    b.close()
fails = [r for r in results if not r[1]]
print(f"\n{len(results)-len(fails)}/{len(results)} checks passed")
sys.exit(1 if fails else 0)
