import unittest, io, base64, tempfile, csv
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from multicrop.api import app
from multicrop.farm import farm_estimate,CROPS
from multicrop.quality import classify,decode
from multicrop.train_quality import train

def history():
    return [dict(year=y,area_m2=1000,harvest_kg=1000+i*25,temperature_c=12+i*.2,rain_mm=800+i*20,sunshine_hours=1500+i*10) for i,y in enumerate(range(2014,2026))]
def photo(seed=1,defect=False):
    rng=np.random.default_rng(seed)
    a=rng.integers(0,70,(96,96,3),dtype=np.uint8)
    a[:,:,0]+=100 if defect else 20; a[:,:,1]+=20 if defect else 100
    b=io.BytesIO(); Image.fromarray(a).save(b,format="PNG"); return b.getvalue()
class AdvancedTests(unittest.TestCase):
    def test_all_crops_estimates(self):
        for crop in CROPS:
            with self.subTest(crop=crop):
                out=farm_estimate(crop,history(),2027,1000,{"temperature_c":15,"rain_mm":1100,"sunshine_hours":1700})
                self.assertGreater(out["estimated_kg"],0); self.assertEqual(out["walk_forward_cases"],9)
    def test_insufficient(self):
        for crop in CROPS: self.assertIsNone(farm_estimate(crop,history()[:4],2027,1000)["estimated_kg"])
    def test_duplicate_and_future(self):
        for h in (history()+history()[:1],history()+[dict(year=2027,area_m2=1000,harvest_kg=1)]):
            with self.assertRaises(ValueError): farm_estimate("apple",h,2027,1000)
    def test_area_scaling(self):
        a=farm_estimate("pear",history(),2027,1000); b=farm_estimate("pear",history(),2027,2000)
        self.assertAlmostEqual(a["estimated_kg"]*2,b["estimated_kg"])
    def test_invalid_number(self):
        for area in (0,-1,float("nan"),True):
            with self.assertRaises(ValueError): farm_estimate("apple",history(),2027,area)
    def test_partial_weather(self):
        with self.assertRaises(ValueError): farm_estimate("grape",history(),2027,1000,{"rain_mm":500})
    def test_missing_qualified_model(self):
        for crop in CROPS: self.assertEqual(classify(crop,photo())["label"],"review")
    def test_bad_image(self):
        with self.assertRaises(ValueError): decode(b"bad")
    def test_tiny_image(self):
        b=io.BytesIO(); Image.new("RGB",(8,8)).save(b,format="PNG")
        with self.assertRaises(ValueError): decode(b.getvalue())
    def test_dark_image(self):
        b=io.BytesIO(); Image.new("RGB",(100,100)).save(b,format="PNG")
        with self.assertRaises(ValueError): classify("apple",b.getvalue())
    def test_api_all_four(self):
        c=TestClient(app)
        for crop in CROPS:
            r=c.post("/api/v1/owner/ml/farm-estimates",json={"crop":crop,"history":history(),"target_year":2027,"area_m2":1000}); self.assertEqual(r.status_code,200)
            r=c.post("/api/v1/owner/ml/image-quality",json={"crop":crop,"image_base64":base64.b64encode(photo()).decode()});self.assertEqual(r.json()["data"]["label"],"review")
        self.assertEqual(c.get("/advanced").status_code,200)
    def test_bad_base64(self):
        self.assertEqual(TestClient(app).post("/api/v1/owner/ml/image-quality",json={"crop":"apple","image_base64":"!!!"}).status_code,422)
    def test_train_all_four_synthetic_never_qualified(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp); entries=[]
            for ci,crop in enumerate(CROPS):
                for label in range(2):
                    for i in range(20):
                        name=f"{crop}-{label}-{i}.png"; (p/name).write_bytes(photo(ci*1000+label*100+i,bool(label)))
                        entries.append([crop,("normal_appearance","defect_suspected")[label],str(i+label*100),name])
            with (p/"manifest.csv").open("w") as f:
                w=csv.writer(f);w.writerow(["crop","label","group_id","path"]);w.writerows(entries)
            report=train(p/"manifest.csv",p/"models","synthetic_fixture")
            for crop in CROPS:
                self.assertEqual(report[crop]["status"],"not_qualified")
                self.assertEqual(classify(crop,photo(),p/"models")["label"],"review")
