"""Integration tests using your locally trained model artifacts (no mock scores)."""
import unittest
import math
from fastapi.testclient import TestClient
from app.main import app

YIELD={"crop":"Rice","state":"Karnataka","season":"Kharif","year":2019,"area":1000,"annual_rainfall":1200}
REC={"N":90,"P":42,"K":43,"temperature":25,"humidity":82,"ph":6.5,"rainfall":200}

class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=TestClient(app)
        cls.client=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None,None,None)

    def test_health(self):
        r=self.client.get("/health"); self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()["inference_ready"])
        self.assertEqual(len(r.json()["models"]),3)

    def test_yield(self):
        r=self.client.post("/api/predict-yield",json=YIELD); self.assertEqual(r.status_code,200,r.text)
        data=r.json();self.assertGreaterEqual(data["predicted_yield"],0)
        self.assertTrue(math.isfinite(data["predicted_yield"]))
        self.assertEqual(data["model_task"],"yield_general")
        self.assertIsNotNone(data["historical"])
        self.assertLess(data["historical"]["last_year"],YIELD["year"])

    def test_yield_matches_saved_estimator(self):
        r=self.client.post("/api/predict-yield",json=YIELD);self.assertEqual(r.status_code,200,r.text)
        bundle=app.state.smartagri.bundles["yield_general"]
        pred=bundle.predict_yield({"Crop":"Rice","State":"Karnataka","Season":"Kharif",
            "Crop_Year":2019,"Area":1000,"Annual_Rainfall":1200},"Rice")
        self.assertAlmostEqual(r.json()["predicted_yield"],pred,places=5)

    def test_coconut_uses_separate_model(self):
        r=self.client.post("/api/predict-yield",json={**YIELD,"crop":"Coconut","season":"Whole Year"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["model_task"],"yield_coconut")

    def test_future_year_warning(self):
        r=self.client.post("/api/predict-yield",json={**YIELD,"year":2026})
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(any("beyond dataset" in x for x in r.json()["warnings"]))

    def test_invalid_area(self):
        self.assertEqual(self.client.post("/api/predict-yield",json={**YIELD,"area":0}).status_code,422)

    def test_unknown_crop(self):
        self.assertEqual(self.client.post("/api/predict-yield",json={**YIELD,"crop":"Not a crop"}).status_code,422)

    def test_recommendation(self):
        r=self.client.post("/api/recommend-crop",json=REC);self.assertEqual(r.status_code,200,r.text)
        items=r.json()["recommendations"];self.assertEqual(len(items),3)
        self.assertEqual(len({x["crop"] for x in items}),3)
        self.assertEqual([x["score"] for x in items],sorted([x["score"] for x in items],reverse=True))
        self.assertTrue(all(0<=x["score"]<=1 for x in items))
        self.assertTrue(items[0]["training_conditions"])

    def test_invalid_ph(self):
        self.assertEqual(self.client.post("/api/recommend-crop",json={**REC,"ph":15}).status_code,422)

    def test_crops(self):
        r=self.client.get("/api/crops");self.assertEqual(r.status_code,200)
        self.assertIn("Rice",r.json()["yield_crops"]);self.assertEqual(len(r.json()["recommendation_crops"]),22)
        self.assertNotIn("Other Summer Pulses",r.json()["yield_crops"])

    def test_locations(self):
        r=self.client.get("/api/locations",params={"crop":"Rice","state":"Karnataka"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertIn("Kharif",r.json()["seasons"])

    def test_analytics(self):
        r=self.client.get("/api/analytics",params={"crop":"Rice","state":"Karnataka"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["total_yield_records"],19689)
        self.assertGreater(r.json()["filtered_records"],0)

    def test_performance(self):
        r=self.client.get("/api/model-performance");self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(len(r.json()["models"]),3)
        actual=app.state.smartagri.bundles["recommendation"].metadata["test_metrics"]["accuracy"]
        model=[m for m in r.json()["models"] if m["task"]=="recommendation"][0]
        self.assertEqual(model["test_metrics"]["accuracy"],actual)

    def test_openapi(self):
        r=self.client.get("/openapi.json");self.assertEqual(r.status_code,200)
        self.assertIn("/api/predict-yield",r.json()["paths"])

if __name__=="__main__":unittest.main()
