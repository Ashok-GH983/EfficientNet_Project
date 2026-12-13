"""Unit tests for Model A (Baseline) and Model B (Proposed CBAM)."""

import unittest
import torch
from src.models import build_model, BaselineEfficientNetB3, EfficientNetB3CBAM


class TestModels(unittest.TestCase):
    def setUp(self):
        self.dummy_input = torch.randn(2, 3, 300, 300)

    def test_baseline_forward(self):
        model = build_model("baseline", num_classes=6, pretrained=False)
        self.assertIsInstance(model, BaselineEfficientNetB3)
        out = model(self.dummy_input)
        self.assertEqual(out.shape, torch.Size([2, 6]))

    def test_proposed_forward(self):
        model = build_model("proposed", num_classes=6, pretrained=False)
        self.assertIsInstance(model, EfficientNetB3CBAM)
        out = model(self.dummy_input)
        self.assertEqual(out.shape, torch.Size([2, 6]))

    def test_freeze_and_unfreeze(self):
        model = build_model("proposed", num_classes=6, pretrained=False)
        model.freeze_backbone()

        # Backbone should be frozen
        for p in model.features.parameters():
            self.assertFalse(p.requires_grad)

        # CBAM and classifier head should remain trainable
        for p in model.cbam.parameters():
            self.assertTrue(p.requires_grad)
        for p in model.classifier.parameters():
            self.assertTrue(p.requires_grad)

        # Unfreeze
        model.unfreeze_backbone()
        for p in model.parameters():
            self.assertTrue(p.requires_grad)

    def test_gradcam_target_layers(self):
        model_a = build_model("baseline", num_classes=6, pretrained=False)
        model_b = build_model("proposed", num_classes=6, pretrained=False)

        self.assertIsNotNone(model_a.get_last_conv_layer())
        self.assertIsNotNone(model_b.get_last_conv_layer())
        self.assertIsNotNone(model_b.get_cbam_module())


if __name__ == "__main__":
    unittest.main()
