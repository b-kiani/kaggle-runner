"""Render an HTML/SVG figure source to PNG at a given physical width and dpi (MDPI: >= 600 dpi)."""
import sys
from playwright.sync_api import sync_playwright

src, out = sys.argv[1], sys.argv[2]
width_mm = float(sys.argv[3]) if len(sys.argv) > 3 else 170.0
dpi = int(sys.argv[4]) if len(sys.argv) > 4 else 600
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto("file://" + src)
    box = pg.eval_on_selector("#fig", "e => { const r = e.getBoundingClientRect(); return [r.width, r.height]; }")
    scale = (width_mm / 25.4 * dpi) / box[0]
    pg2 = b.new_page(viewport={"width": int(box[0]), "height": int(box[1])}, device_scale_factor=scale)
    pg2.goto("file://" + src)
    pg2.locator("#fig").screenshot(path=out)
    b.close()
print(out, box, round(scale, 3))
