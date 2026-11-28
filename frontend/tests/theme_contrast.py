"""Check readable foregrounds on common screens in both themes."""
import os
import unittest
from playwright.sync_api import sync_playwright

class ThemeContrast(unittest.TestCase):
    def test_common_text(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None)
            for theme in ("light", "dark"):
                page = browser.new_page(viewport={"width": 390, "height": 900})
                page.add_init_script("localStorage.setItem('theme', '%s')" % theme)
                page.goto(os.getenv("APP_URL", "http://127.0.0.1:5173/"))
                for destination, selector in (
                    ("Nhiều vật", ".detect-tab-container .dropzone-text"),
                    ("Lịch sử", ".history-table-wrapper"),
                    ("Thống kê", ".metric-number"),
                    ("Đánh giá AI", ".metrics-container th"),
                    ("Điểm thu gom", ".btn-call"),
                ):
                    page.get_by_role("button", name=destination, exact=True).first.click()
                    element = page.locator(selector).first
                    element.wait_for()
                    ratio = element.evaluate("""e => {
                        const parse = v => v.match(/[\\d.]+/g).slice(0, 3).map(Number);
                        const luminance = c => c.map(v => {
                            v /= 255;
                            return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
                        }).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
                        let parent = e;
                        while (parent && getComputedStyle(parent).backgroundColor === "rgba(0, 0, 0, 0)") parent = parent.parentElement;
                        const fg = luminance(parse(getComputedStyle(e).color));
                        const bg = luminance(parse(getComputedStyle(parent).backgroundColor));
                        return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05);
                    }""")
                    self.assertGreaterEqual(ratio, 4.5, f"{theme}, {destination}, {ratio}")
                page.close()
            browser.close()

if __name__ == "__main__":
    unittest.main()
