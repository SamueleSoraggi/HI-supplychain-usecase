"""Headless check of the interactive page: no JS errors, every what-if answer renders,
and moving the controls changes the answers.

Run after `quarto render report.qmd`:  python test_page.py [libs_dir]
Set CHROME=/path/to/chrome to use an installed browser.
libs_dir (optional): a node_modules folder with d3, @observablehq/plot, @observablehq/inputs
and htl, served in place of the jsdelivr CDN (for offline machines).
"""
import functools
import http.server
import json
import os
import re
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
LIBS = Path(sys.argv[1]) if len(sys.argv) > 1 else None
N = 5  # answer boxes: lateness demo + four what-if questions


def serve():
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    h.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_address[1]


def cdn(route):
    if "/mathjax@" in route.request.url:  # equation typesetting only; not needed for the check
        return route.fulfill(status=200, body="", headers={"content-type": "application/javascript"})
    m = re.match(r"https://cdn\.jsdelivr\.net/npm/((?:@[^/]+/)?[^@/]+)(?:@[^/]*)?(/.*)?$", route.request.url)
    pkg, path = m.group(1), (m.group(2) or "").lstrip("/")
    base = LIBS / pkg
    meta = json.loads((base / "package.json").read_text()) if (base / "package.json").exists() else {}
    main_file = meta.get("jsdelivr") or meta.get("unpkg") or meta.get("main") or "index.js"
    f = base / (path if path and path != "+esm" else main_file)
    if not f.exists() and path.endswith(".js"):
        f = base / main_file
    if not f.exists():
        print("missing from local libs:", route.request.url)
        return route.abort()
    ctype = "application/json" if f.suffix == ".json" else "application/javascript"
    route.fulfill(status=200, body=f.read_bytes(), headers={"content-type": ctype, "access-control-allow-origin": "*"})


def answers(page):
    return [t.strip() for t in page.locator(".qa").all_inner_texts()]


def slide(page, label, value):
    r = page.locator("form", has_text=label).locator("input[type=range]")
    r.fill(str(value))
    r.dispatch_event("input")


def main():
    port = serve()
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        page = b.new_page(viewport={"width": 1200, "height": 900})
        if LIBS:
            page.route("https://cdn.jsdelivr.net/npm/**", cdn)
            page.route("https://cdnjs.cloudflare.com/polyfill/**", lambda r: r.fulfill(status=200, body="", headers={"content-type": "application/javascript"}))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto(f"http://127.0.0.1:{port}/report.html")
        try:
            page.wait_for_function(f"document.querySelectorAll('.qa').length >= {N}", timeout=90000)
        except Exception:
            print("page did not finish:", page.locator(".observablehq--error").all_inner_texts()[:5], errors[:8])
            raise
        page.wait_for_timeout(3000)
        a0 = answers(page)
        assert len(a0) == N and all(len(a) > 80 for a in a0), a0
        assert not page.locator(".observablehq--error").count(), page.locator(".observablehq--error").all_inner_texts()
        assert page.locator("table.limits").count() == 3  # learned: lead/cost, lateness; backtest
        page.screenshot(path="/tmp/page_default.png", full_page=True)

        # yellow bar: weight changes the freight answer (Q2)
        slide(page, "Shipment weight", 15000)
        page.wait_for_timeout(2000)
        a1 = answers(page)
        assert a1[2] != a0[2] and "15,000 kg" in a1[2], a1[2]

        # each question's own controls
        slide(page, "Shipments seen", 300)
        slide(page, "Goods needed in", 200)
        slide(page, "Cost of missing the deadline", 100000)
        slide(page, "Late by more than", 30)
        slide(page, "Shipments hit by a disruption", 20)
        page.wait_for_timeout(5000)
        a2 = answers(page)
        assert "After 300 shipments" in a2[0], a2[0]
        assert "needed 200 days" in a2[1], a2[1]
        assert "USD 100,000" in a2[2], a2[2]
        assert "more than 30 days late" in a2[3], a2[3]
        assert "If 20% of shipments" in a2[4], a2[4]

        # the destination selector re-targets every answer
        page.locator("form", has_text="Destination").locator("select").select_option("Rwanda")
        page.wait_for_timeout(5000)
        a3 = answers(page)
        assert "For Rwanda" in a3[1] and a3[1] != a2[1], a3[1]
        page.screenshot(path="/tmp/page_changed.png", full_page=True)
        b.close()
    assert not errors, errors
    print("page ok:", N, "answers, controls update them, no errors")
    print("defaults:")
    for a in a0:
        print("-", a.replace("\n", " "))
    print("after moving the controls:")
    for a in a2:
        print("-", a[:300].replace("\n", " "))


if __name__ == "__main__":
    main()
