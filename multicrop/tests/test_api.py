import unittest
from fastapi.testclient import TestClient
from multicrop.api import app
class TestAPI(unittest.TestCase):
    def setUp(self): self.client=TestClient(app)
    def test_preview(self): self.assertEqual(self.client.get("/").status_code,200)
    def test_success(self):
        for crop in ["apple","pear","grape","onion"]:
            r=self.client.post("/api/v1/owner/ml/crop-estimates",json={"crop":crop,"area_m2":1000});self.assertEqual(r.status_code,200);self.assertEqual(r.json()["data"]["crop"],crop)
    def test_bad_crop(self): self.assertEqual(self.client.post("/api/v1/owner/ml/crop-estimates",json={"crop":"banana","area_m2":1000}).status_code,422)
    def test_bad_area(self):
        for area in [0,-2,True,"10"]:
            self.assertEqual(self.client.post("/api/v1/owner/ml/crop-estimates",json={"crop":"pear","area_m2":area}).status_code,422)
    def test_extra(self): self.assertEqual(self.client.post("/api/v1/owner/ml/crop-estimates",json={"crop":"pear","area_m2":10,"fake":1}).status_code,422)
