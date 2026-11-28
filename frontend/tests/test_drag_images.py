"""Regression tests for dragging browser images and local files into scan areas."""
import os
import unittest
from playwright.sync_api import sync_playwright, expect

class DragImages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pw = sync_playwright().start()
        cls.browser = cls.pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()

    def setUp(self):
        self.context = self.browser.new_context(service_workers="block")
        self.page = self.context.new_page()
        self.page.goto("http://127.0.0.1:5173/", wait_until="domcontentloaded")

    def tearDown(self):
        self.context.close()

    def drop(self, selector, items, file=False):
        self.page.eval_on_selector(selector, """(el, data) => {
          const transfer = new DataTransfer();
          for (const [type, value] of Object.entries(data.items)) transfer.setData(type, value);
          if (data.file) transfer.items.add(new File(['image'], 'sample.png', {type: 'image/png'}));
          el.dispatchEvent(new DragEvent('dragover', {dataTransfer: transfer, bubbles: true, cancelable: true}));
          el.dispatchEvent(new DragEvent('drop', {dataTransfer: transfer, bubbles: true, cancelable: true}));
        }""", {"items": items, "file": file})

    def test_browser_image_url_in_single_scan(self):
        self.drop(".scan-grid .dropzone", {"text/uri-list":"https://example.org/photo.jpg\r\n"})
        expect(self.page.get_by_label("Đường dẫn ảnh công khai")).to_have_value("https://example.org/photo.jpg")
        expect(self.page.get_by_role("button", name="Nhận diện từ link")).to_be_enabled()
        self.page.route("**/api/predict/url?*", lambda route: route.fulfill(
            status=400, json={"detail": "Không thể tải ảnh từ URL cung cấp."}
        ))
        with self.page.expect_request(lambda request: "/api/predict/url?" in request.url) as request:
            self.page.get_by_role("button", name="Nhận diện từ link").click()
        self.assertEqual(request.value.post_data_json["image_url"], "https://example.org/photo.jpg")
        expect(self.page.get_by_text("Không thể tải ảnh từ URL cung cấp.", exact=True)).to_be_visible()

    def test_html_image_url_in_detection(self):
        self.page.get_by_role("button", name="Nhiều vật", exact=True).click()
        self.drop(".detect-tab-container .dropzone", {"text/html":'<img src="https://example.org/trash.png">', "text/uri-list":"https://example.org/page"})
        expect(self.page.get_by_label("Đường dẫn ảnh nhiều vật")).to_have_value("https://example.org/trash.png")
        self.page.route("**/api/detect/url", lambda route: route.fulfill(json={
            "success": True, "total_objects": 0, "objects": [], "category_counts": {},
            "has_non_waste": False, "non_waste_objects": [],
        }))
        with self.page.expect_request(lambda request: request.url.endswith("/api/detect/url")) as request:
            self.page.get_by_role("button", name="Phát hiện", exact=True).click()
        self.assertEqual(request.value.post_data_json["image_url"], "https://example.org/trash.png")
        expect(self.page.get_by_text("Không phát hiện vật thể rác nào trong ảnh", exact=True)).to_be_visible()

    def test_local_file_is_still_accepted(self):
        self.drop(".scan-grid .dropzone", {}, file=True)
        expect(self.page.get_by_text("sample.png", exact=True)).to_be_visible()

    def test_invalid_url_shows_error(self):
        self.drop(".scan-grid .dropzone", {"text/plain":"javascript:alert(1)"})
        expect(self.page.get_by_text("Không tìm thấy ảnh hoặc liên kết ảnh hợp lệ.", exact=True)).to_be_visible()

    def test_batch_drop_keeps_files_and_browser_links(self):
        self.page.get_by_role("button", name="Nhiều ảnh", exact=True).click()
        self.drop(".scan-grid .dropzone", {}, file=True)
        self.drop(".scan-grid .dropzone", {"text/uri-list": "https://example.org/web.png"})
        expect(self.page.get_by_text("sample.png", exact=True)).to_be_visible()
        expect(self.page.get_by_text("web.png", exact=True)).to_be_visible()
        self.page.route("**/api/predict/batch", lambda route: route.fulfill(json={
            "successful": 0, "total": 1, "items": [
                {"filename": "sample.png", "success": False, "error": "Ảnh không hợp lệ"}
            ],
        }))
        self.page.route("**/api/predict/url?*", lambda route: route.fulfill(json={
            "predicted_class": "unsupported_non_waste", "is_waste_detected": False,
        }))
        with self.page.expect_request(lambda request: "/api/predict/url?" in request.url) as request:
            self.page.get_by_role("button", name="Phân Loại Cả 2 Ảnh").click()
        self.assertEqual(request.value.post_data_json["image_url"], "https://example.org/web.png")
        expect(self.page.get_by_text("Đã xử lý 1/2 ảnh.", exact=True)).to_be_visible()
        expect(self.page.get_by_text("Chưa nhận diện được rác", exact=True)).to_be_visible()

    def test_batch_drop_over_limit_preserves_prior_selection(self):
        self.page.get_by_role("button", name="Nhiều ảnh", exact=True).click()
        self.drop(".scan-grid .dropzone", {}, file=True)
        urls = "\n".join(f"https://example.org/{i}.png" for i in range(10))
        self.drop(".scan-grid .dropzone", {"text/uri-list": urls})
        expect(self.page.get_by_role("alert")).to_have_text("Chọn tối đa 10 ảnh mỗi lượt.")
        expect(self.page.get_by_role("button", name="Phân Loại Cả 1 Ảnh")).to_be_enabled()

    def test_batch_drop_accepts_several_uris_with_link_markup(self):
        self.page.get_by_role("button", name="Nhiều ảnh", exact=True).click()
        self.drop(".scan-grid .dropzone", {
            "text/html": '<a href="https://example.org/one.jpg">Ảnh</a>',
            "text/uri-list": "https://example.org/one.jpg\nhttps://example.org/two.jpg",
        })
        expect(self.page.get_by_role("button", name="Phân Loại Cả 2 Ảnh")).to_be_enabled()

if __name__ == "__main__":
    unittest.main()
