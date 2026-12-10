import unittest

import numpy as np

from experiments.jepa_tree import blend_votes, budget_tree, latent_paths, matched, raaga_paths


class TreeTest(unittest.TestCase):
    def test_shared_prefix_counts_once(self):
        nodes = budget_tree([(1, 2), (1, 3), (4, 5)], 3)
        self.assertEqual(nodes, {(1,), (1, 2), (1, 3)})
        self.assertEqual(matched(nodes, [1, 3]), 2)
        self.assertEqual(matched(nodes, [1, 4]), 1)
        self.assertEqual(matched(nodes, [4, 1]), 0)

    def test_distinct_span_modes_propose_distinct_branches(self):
        spans = np.array([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]]])
        self.assertEqual(set(latent_paths(spans, np.ones(2), 2, np.eye(2))), {(0, 1), (1, 0)})

    def test_raaga_returns_observed_paths_only(self):
        keys = np.array([[1., 0.], [1., 0.]])
        spans = np.array([[[1., 0.], [0., 1.]], [[0., 1.], [-1., 0.]]])
        paths = np.array([[4, 5], [7, 8]])
        for mode in ('semantic', 'motion', 'blend'):
            self.assertEqual(set(raaga_paths(keys, spans, paths, np.ones(2), 2, mode)), {(4, 5), (7, 8)})

    def test_motion_bonus_breaks_close_votes_only(self):
        votes = {(1,): 5., (2,): 4.8, (3,): 2.}
        self.assertEqual(blend_votes(votes, [(2,), (3,)], .25), [(2,), (1,), (3,)])
        self.assertEqual(blend_votes(votes, [(2,), (3,)], 0), [(1,), (2,), (3,)])
