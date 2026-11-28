"""Run against Vite and a local backend with a disposable database.

Requires Playwright and Chromium. Set APP_URL and CHROMIUM_PATH if needed.
AI outcome tests intercept only prediction/health/feedback requests.
"""

import base64
import os
import re
import unittest
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

APP_URL = os.getenv("APP_URL", "http://127.0.0.1:5173")
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jfkQAAAAASUVORK5CYII="
)
IMAGE = {"name": "bottle.png", "mimeType": "image/png", "buffer": PNG}
PREDICTION = {
    "success": True,
    "predicted_class": "plastic",
    "label_vi": "Nhựa",
    "confidence": 0.95,
    "calibrated_confidence": 0.88,
    "is_waste_detected": True,
    "is_uncertain": False,
    "record_id": 123,
    "recommendation": {
        "bin": "Rác tái chế",
        "guidance": "Đổ hết chất lỏng trước khi bỏ.",
        "processing_steps": ["Làm sạch chai."],
    },
    "top_predictions": [{"class_name": "plastic", "label_vi": "Nhựa", "probability": 0.95}],
}


class ResponsiveSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or None,
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
        )

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def new_page(self, width, **context_options):
        context = self.browser.new_context(
            viewport={"width": width, "height": 880},
            service_workers="block",
            **context_options,
        )
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(4000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        self.addCleanup(lambda: self.assertEqual(errors, []))
        return page

    def test_navigation_at_phone_tablet_and_desktop_widths(self):
        destinations = {
            "Nhiều vật": None,
            "Lịch sử": "/api/history",
            "Thống kê": "/api/analytics/dashboard",
            "Đánh giá AI": "/api/model/metrics",
            "Điểm thu gom": "/api/recycling-centers",
            "Bản đồ rác": "/api/litter-reports",
        }
        for width in (320, 390, 768, 1440):
            with self.subTest(width=width):
                page = self.new_page(width)
                page.goto(APP_URL, wait_until="domcontentloaded")
                nav = page.get_by_role("navigation", name="Điều hướng chính")
                for label, api_path in destinations.items():
                    item = nav.get_by_role("button", name=label, exact=True)
                    if api_path is None:
                        item.click()
                    else:
                        with page.expect_response(lambda res: res.url.split("?")[0].endswith(api_path)) as response:
                            item.click()
                        self.assertTrue(response.value.ok)
                        page.wait_for_load_state("networkidle")
                    expect(item).to_have_attribute("aria-current", "page")
                    self.assertLessEqual(
                        page.evaluate("document.documentElement.scrollWidth"), width,
                        f"{label} overflows at {width}px",
                    )
                nav.get_by_role("button", name="Nhận diện", exact=True).click()
                self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), width)

    def test_keyboard_upload_result_details_and_feedback(self):
        page = self.new_page(390, is_mobile=True, has_touch=True)
        page.route("**/api/health", lambda route: route.fulfill(json={"ai_model_loaded": True}))
        page.route("**/api/predict?*", lambda route: route.fulfill(json=PREDICTION))
        feedback = []
        page.route("**/api/history/123/feedback", lambda route: (
            feedback.append(route.request.post_data_json), route.fulfill(json={"success": True})
        ))
        page.goto(APP_URL, wait_until="domcontentloaded")
        picker = page.get_by_role("button", name=re.compile("Chọn hoặc kéo thả ảnh"))
        picker.focus()
        with page.expect_file_chooser() as chooser:
            page.keyboard.press("Enter")
        chooser.value.set_files(IMAGE)
        page.get_by_role("button", name="Nhận diện ảnh", exact=True).click()
        expect(page.get_by_text(PREDICTION["recommendation"]["guidance"], exact=True)).to_be_visible()
        expect(page.get_by_text("Top 3 Khả Năng Cao Nhất")).to_be_hidden()
        page.get_by_text("Xem phân tích AI", exact=True).click()
        expect(page.get_by_text("Top 3 Khả Năng Cao Nhất")).to_be_visible()
        page.get_by_role("button", name=re.compile("Chuẩn xác")).click()
        expect(page.get_by_text(re.compile("Đã ghi nhận phản hồi"))).to_be_visible()
        self.assertEqual(feedback[0]["feedback_status"], "correct")

    def test_uncertain_and_rejected_photos_have_recovery(self):
        page = self.new_page(390)
        page.route("**/api/health", lambda route: route.fulfill(json={"ai_model_loaded": True}))
        responses = iter([
            {**PREDICTION, "is_uncertain": True, "uncertainty_note": "Điểm hai nhóm gần nhau."},
            {**PREDICTION, "is_waste_detected": False, "rejection_reason": "Không thấy rác.",
             "suggested_action": "Chụp gần vật cần phân loại hơn."},
        ])
        page.route("**/api/predict?*", lambda route: route.fulfill(json=next(responses)))
        page.goto(APP_URL, wait_until="domcontentloaded")
        page.locator('input[type=file]').first.set_input_files(IMAGE)
        scan = page.get_by_role("button", name="Nhận diện ảnh", exact=True)
        scan.click()
        expect(page.get_by_text("Chưa đủ chắc chắn", exact=True)).to_be_visible()
        expect(page.get_by_text(PREDICTION["recommendation"]["guidance"], exact=True)).to_be_hidden()
        scan.click()
        expect(page.get_by_text("Chưa nhận diện được rác", exact=True)).to_be_visible()
        expect(page.get_by_text("Chụp gần vật cần phân loại hơn.", exact=True)).to_be_visible()

    def test_unavailable_checkpoint_has_clear_status(self):
        page = self.new_page(320)
        page.route("**/api/health", lambda route: route.fulfill(json={"ai_model_loaded": False}))
        page.goto(APP_URL, wait_until="domcontentloaded")
        expect(page.get_by_text("Mô hình chưa sẵn sàng", exact=True)).to_be_visible()

    def test_uncertain_special_destination_has_conditional_safety_guidance(self):
        page = self.new_page(390)
        page.route("**/api/predict?*", lambda route: route.fulfill(json={
            **PREDICTION, "is_uncertain": True, "predicted_class": "other",
            "recommendation": {
                **PREDICTION["recommendation"],
                "special_destination": "Điểm tiếp nhận pin đã qua sử dụng",
                "preparation_requirements": ["Để riêng pin đã qua sử dụng."],
            },
        }))
        page.goto(APP_URL, wait_until="domcontentloaded")
        page.locator('input[type=file]').first.set_input_files(IMAGE)
        page.get_by_role("button", name="Nhận diện ảnh", exact=True).click()
        expect(page.get_by_text("Chưa đủ chắc chắn", exact=True)).to_be_visible()
        expect(page.get_by_text("Điểm tiếp nhận pin đã qua sử dụng", exact=True)).to_be_visible()
        expect(page.get_by_text("Rác tái chế", exact=True)).to_be_hidden()
        expect(page.get_by_text(re.compile("Để riêng pin đã qua sử dụng"))).to_be_visible()

    def test_retry_from_url_result_focuses_input(self):
        page = self.new_page(320)
        page.route("https://example.com/photo.png", lambda route: route.fulfill(
            content_type="image/png", body=PNG,
        ))
        page.route("**/api/predict/url?*", lambda route: route.fulfill(json={
            **PREDICTION, "is_waste_detected": False,
        }))
        page.goto(APP_URL, wait_until="domcontentloaded")
        page.get_by_role("button", name="Link ảnh").click()
        input_field = page.get_by_label("Đường dẫn ảnh công khai")
        input_field.fill("https://example.com/photo.png")
        page.get_by_role("button", name="Nhận diện từ link").click()
        page.get_by_role("button", name="Thử ảnh khác").click()
        expect(input_field).to_have_value("")
        expect(input_field).to_be_focused()

    def test_camera_releases_when_navigating_away(self):
        page = self.new_page(390, permissions=["camera"])
        page.goto(APP_URL, wait_until="domcontentloaded")
        page.get_by_role("button", name="Camera", exact=True).click()
        page.wait_for_function("document.querySelector('video')?.srcObject?.active")
        page.evaluate("window.testTracks = document.querySelector('video').srcObject.getTracks()")
        page.get_by_role("button", name="Lịch sử", exact=True).click()
        page.wait_for_function("window.testTracks.every(track => track.readyState === 'ended')")
        page.get_by_role("button", name="Nhận diện", exact=True).click()
        expect(page.get_by_role("button", name="Mở camera", exact=True)).to_be_visible()

    def test_link_batch_and_detection_flow(self):
        page = self.new_page(390, is_mobile=True, has_touch=True)
        remote_image = "https://example.com/bottle.png"
        page.route(remote_image, lambda route: route.fulfill(content_type="image/png", body=PNG))
        page.route("**/api/predict/url?*", lambda route: route.fulfill(json=PREDICTION))
        page.route("**/api/predict/batch", lambda route: route.fulfill(json={
            "successful": 2, "total": 3, "items": [
                {"filename": "valid.png", "success": True, "result": PREDICTION},
                {"filename": "outside.png", "success": True,
                 "result": {**PREDICTION, "is_waste_detected": False, "recommendation": None}},
                {"filename": "bad.png", "success": False, "error": "Ảnh lỗi"},
            ],
        }))
        page.route("**/api/detect", lambda route: route.fulfill(json={
            "success": True, "total_objects": 0, "objects": [], "category_counts": {},
            "has_non_waste": False, "non_waste_objects": [],
        }))
        page.goto(APP_URL, wait_until="domcontentloaded")
        page.get_by_role("button", name="Link ảnh", exact=True).click()
        page.get_by_label("Đường dẫn ảnh công khai").fill(remote_image)
        with page.expect_request(lambda request: "/api/predict/url?" in request.url) as url_request:
            page.get_by_role("button", name="Nhận diện từ link").click()
        self.assertEqual(url_request.value.post_data_json["image_url"], remote_image)
        expect(page.get_by_text(PREDICTION["recommendation"]["guidance"], exact=True)).to_be_visible()
        page.get_by_role("button", name="Nhiều ảnh", exact=True).click()
        page.locator("input[multiple]").set_input_files([
            {**IMAGE, "name": filename} for filename in ("valid.png", "outside.png", "bad.png")
        ])
        page.get_by_role("button", name=re.compile("Phân Loại Cả")).click()
        expect(page.get_by_text("Chưa nhận diện được rác", exact=True)).to_be_visible()
        expect(page.get_by_text("Lỗi: Ảnh lỗi", exact=True)).to_be_visible()
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
        page.get_by_role("button", name="Nhiều vật", exact=True).click()
        with page.expect_file_chooser() as chooser:
            page.get_by_role("button", name="Chọn ảnh nhiều vật").click()
        chooser.value.set_files(IMAGE)
        page.get_by_role("button", name=re.compile("Quét & Phân Loại Ngay")).click()
        expect(page.get_by_text("Không phát hiện vật thể rác nào trong ảnh", exact=True)).to_be_visible()

    def test_theme_preference_and_eco_profile(self):
        page = self.new_page(320, color_scheme="dark")
        page.goto(APP_URL, wait_until="domcontentloaded")
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        page.get_by_role("button", name="Chuyển giao diện sáng").click()
        page.reload(wait_until="domcontentloaded")
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
        page.get_by_role("button", name=re.compile("Hồ sơ xanh")).click()
        expect(page.get_by_text("CO₂ mô phỏng", exact=True)).to_be_visible()
        page.get_by_role("button", name="Đóng", exact=True).click()
        expect(page.get_by_text("CO₂ mô phỏng", exact=True)).to_be_hidden()

    def test_production_pwa_explains_offline_reload(self):
        preview_url = os.getenv("PRODUCTION_APP_URL")
        if not preview_url:
            self.skipTest("Set PRODUCTION_APP_URL to a running production preview")
        context = self.browser.new_context(viewport={"width": 390, "height": 844})
        self.addCleanup(context.close)
        page = context.new_page()
        page.goto(preview_url, wait_until="load")
        page.wait_for_function("navigator.serviceWorker.controller", timeout=10000)
        expect(page.get_by_role("heading", name="Rác này bỏ ở đâu?")).to_be_visible()
        context.set_offline(True)
        page.reload(wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="Bạn đang ngoại tuyến")).to_be_visible()
        context.set_offline(False)
        page.get_by_role("link", name="Thử kết nối lại").click()
        expect(page.get_by_role("heading", name="Rác này bỏ ở đâu?")).to_be_visible()

    def test_capture_reference_screenshots(self):
        output = os.getenv("SCREENSHOT_DIR")
        if not output:
            self.skipTest("Set SCREENSHOT_DIR to save screenshots")
        target = Path(output)
        target.mkdir(parents=True, exist_ok=True)
        for width in (390, 1440):
            page = self.new_page(width, is_mobile=width == 390, has_touch=width == 390)
            page.goto(APP_URL, wait_until="domcontentloaded")
            expect(page.locator(".backend-status-pill")).to_be_visible()
            page.evaluate("document.fonts.ready")
            page.screenshot(path=target / f"scan-{width}.png", full_page=True)


if __name__ == "__main__":
    unittest.main()
