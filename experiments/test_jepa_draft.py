import unittest

import numpy as np

from experiments.jepa_draft import fit, score


class LatentDrafterTest(unittest.TestCase):
    def test_future_state_alignment(self):
        h = np.arange(12, dtype=np.float32).reshape(-1, 1)
        w, b = fit([(h, None)], 3, 0.001)
        np.testing.assert_allclose(h[:-2] @ w + b, h[2:], atol=0.001)

    def test_rejection_discards_rest_of_block(self):
        result = score(np.array([[1, 2, 3], [1, 2, 3]]), np.array([[1, 9, 3], [1, 2, 3]]))
        self.assertEqual(result['mean_accepted_prefix'], 2.0)
        self.assertEqual(result['mean_extra_accepted'], 1.0)
