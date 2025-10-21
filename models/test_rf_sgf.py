import torch
import unittest
from .rf_sgf import SubBandGatedFusionRF

class TestSubBandGatedFusionRF(unittest.TestCase):

    def test_split_subbands_shape(self):
        model = SubBandGatedFusionRF()
        # Create a fake tensor with shape [batch_size, channels, height, width]
        fake_tensor = torch.randn(2, 3, 224, 224)
        sub_bands = model._split_subbands(fake_tensor)

        # Check that the number of sub-bands is correct
        self.assertEqual(len(sub_bands), model.num_bands)

        # Check that each sub-band has the correct shape
        band_height = 224 // model.num_bands
        for band in sub_bands:
            self.assertEqual(band.shape[0], 2)
            self.assertEqual(band.shape[1], 3)
            self.assertEqual(band.shape[2], band_height)
            self.assertEqual(band.shape[3], 224)

if __name__ == '__main__':
    unittest.main()