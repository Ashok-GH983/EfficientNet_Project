"""Unit tests for CBAM Attention Module."""

import unittest
import torch
from src.models.cbam import ChannelAttention, SpatialAttention, CBAM


class TestCBAM(unittest.TestCase):
    def setUp(self):
        self.batch_size = 2
        self.channels = 1536
        self.height = 10
        self.width = 10
        self.input_tensor = torch.randn(self.batch_size, self.channels, self.height, self.width)

    def test_channel_attention_shape(self):
        cam = ChannelAttention(in_channels=self.channels, reduction_ratio=16)
        out = cam(self.input_tensor)
        self.assertEqual(out.shape, self.input_tensor.shape)

    def test_spatial_attention_shape(self):
        sam = SpatialAttention(kernel_size=7)
        out = sam(self.input_tensor)
        self.assertEqual(out.shape, self.input_tensor.shape)

    def test_full_cbam_shape(self):
        cbam = CBAM(in_channels=self.channels, reduction_ratio=16, spatial_kernel_size=7)
        out = cbam(self.input_tensor)
        self.assertEqual(out.shape, self.input_tensor.shape)

    def test_cbam_gradient_flow(self):
        cbam = CBAM(in_channels=64, reduction_ratio=16, spatial_kernel_size=7)
        x = torch.randn(2, 64, 8, 8, requires_grad=True)
        out = cbam(x)
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertEqual(x.grad.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
