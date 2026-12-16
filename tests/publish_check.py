import sys
from playwright.sync_api import sync_playwright
URL = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", args=["--no-sandbox", "--disable-gpu", "--disable-extensions", "--renderer-process-limit=2"])
    pg = b.new_page(viewport={"width": 1440, "height": 900}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(URL); pg.wait_for_selector("body[data-ready='1']")
    pg.click("[data-ex=kitten]"); pg.wait_for_timeout(1500)
    print("integrity:", pg.text_content("#r-integrity"))
    pg.fill("[name=Name]", "Kopi"); pg.fill("[name=Description]", "Kopi is a sweet and calm dog who loves belly rubs, walks in the park and naps in the sun. He is house trained, good with children and other dogs, fully vaccinated and ready for a forever home with a patient family.")
    pg.wait_for_timeout(1500); print("integrity2:", pg.text_content("#r-integrity"))
    pg.click("#publish"); pg.wait_for_timeout(800)
    print("embed visible:", pg.locator("#embed-box:not(.hidden)").count())
    print("species on:", pg.eval_on_selector_all("#quiz [data-key=species] button.on", "e=>e.map(x=>x.dataset.v)"))
    pg.click("#quiz [data-key=species] [data-v='any']"); pg.wait_for_timeout(600)
    names = pg.eval_on_selector_all("#grid .pet h4", "e=>e.map(x=>x.textContent)")
    print("grid:", names, "| mine:", pg.evaluate("localStorage.getItem('pawbridge-mine')||''")[:120])
    print("errors:", errs)
    b.close()
