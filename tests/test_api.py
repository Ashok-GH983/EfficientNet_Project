"""Direct unit tests for API routes and controllers."""

import unittest
from pathlib import Path
from io import BytesIO
from unittest.mock import MagicMock
from fastapi import UploadFile

from backend.app.main import api_info, get_predictor
from backend.app.routes.health import check_system_health
from backend.app.routes.history import get_prediction_history
from backend.app.routes.predict import predict_brain_ct
from backend.app.database import SessionLocal


class TestAPIRoutes(unittest.TestCase):
    def setUp(self):
        self.db = SessionLocal()

    def tearDown(self):
        self.db.close()

    def test_root_endpoint(self):
        data = api_info()
        self.assertEqual(data["status"], "online")
        self.assertIn("version", data)

    def test_health_endpoint(self):
        data = check_system_health()
        self.assertEqual(data.status, "healthy")
        self.assertTrue(data.model_loaded)
        self.assertEqual(data.num_classes, 6)
        self.assertIn("epidural", data.classes)

    def test_prediction_endpoint(self):
        test_img = Path("TBI-6000 data/normal/ID_100_normal_UNIQUE.png")
        if not test_img.exists():
            self.skipTest("Sample test image not found.")

        with open(test_img, "rb") as f:
            content = f.read()

        upload_file = UploadFile(filename="ID_100_normal_UNIQUE.png", file=BytesIO(content))
        mock_request = MagicMock()

        # Run handler synchronously without Grad-CAM rendering overhead during unit test
        response = predict_brain_ct(
            request=mock_request,
            file=upload_file,
            generate_gradcam=False,
            db=self.db,
        )

        self.assertIsNotNone(response)
        self.assertIn(response.predicted_class, ["epidural", "intraparenchymal", "intraventricular", "normal", "subarachnoid", "subdural"])
        self.assertGreaterEqual(response.confidence, 0.0)
        self.assertLessEqual(response.confidence, 1.0)
        self.assertEqual(len(response.class_probabilities), 6)

    def test_history_endpoint(self):
        history = get_prediction_history(limit=10, offset=0, class_filter=None, db=self.db)
        self.assertIsInstance(history, list)


if __name__ == "__main__":
    unittest.main()
