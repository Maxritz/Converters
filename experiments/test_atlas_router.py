import unittest

from experiments.atlas_router import benchmark, examples, synthetic


class AtlasTest(unittest.TestCase):
    def test_current_label_not_in_features(self):
        run = synthetic(1, True)
        altered = [{**row} for row in run]
        altered[3]['experts'] = [99]
        a, b = list(examples(run)), list(examples(altered))
        self.assertEqual(a[3][0], b[3][0])
        self.assertNotEqual(a[3][1], b[3][1])

    def test_phase_has_positive_and_negative_controls(self):
        train, test = [synthetic(1, True)], [synthetic(2, True)]
        aligned = benchmark(train, test)
        shifted = benchmark(train, test, phase_offset=1)
        self.assertEqual(aligned['C_TALA']['exact_set_accuracy'], 1)
        self.assertEqual(aligned['flat_phase']['exact_set_accuracy'], 1)
        self.assertLess(shifted['C_TALA']['exact_set_accuracy'], 1)
        self.assertEqual(aligned['generic'], shifted['generic'])
