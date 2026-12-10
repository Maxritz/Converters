import unittest

from experiments.kv_shell_policy import choose, replay, tier, update_mass


class KVShellTest(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([tier(i,640) for i in (2,10,11,15,16,20,21)], [0,0,1,1,2,2,3])
        self.assertEqual(tier(100,0,True),0)
        self.assertEqual(update_mass(65535,65535),65535)
        self.assertEqual(update_mass(0,800),100)

    def test_budget_and_causality(self):
        keep = choose(40,[0]*50,5,[0,16,32,48])
        self.assertEqual(keep,{16,32,38,39,40})
        with self.assertRaises(ValueError):
            choose(40,[0]*50,2)

    def test_planted_control(self):
        self.assertGreater(replay(True)['shell_sam'],replay(True)['recent'])
        self.assertLess(replay(False)['shell_sam'],replay(True)['shell_sam'])
