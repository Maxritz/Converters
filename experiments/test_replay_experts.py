import unittest

from tools.replay_experts import replay


class ReplayTest(unittest.TestCase):
    def test_oracle_hides_transfer_without_changing_requests(self):
        events = [dict(token=i, layer=0, experts=[i % 2]) for i in range(4)]
        result = {p: replay(events, p, 1, 1, 1, 1, 0) for p in ('none', 'previous', 'oracle')}
        self.assertEqual(result['none']['transfer_stall_us'], 4e6)
        self.assertEqual(result['previous'], result['none'])
        self.assertEqual(result['oracle']['transfer_stall_us'], 1e6)
        self.assertEqual(result['oracle']['requests'], 4)
        self.assertEqual(result['oracle']['ready_hits'], 3)

    def test_bad_guess_consumes_bandwidth(self):
        events = [dict(token=t, layer=l, experts=[t]) for t in range(2) for l in range(2)]
        result = replay(events, 'previous', 1, 1, 1, 0, 0)
        self.assertGreater(result['unused_prefetch_bytes_scheduled'], 0)
        self.assertGreater(result['transfer_stall_us'], 4e6)

    def test_variable_payload_sizes(self):
        events = [dict(token=i, layer=0, experts=[expert]) for i, expert in enumerate([0, 1, 0])]
        result = replay(events, 'none', 3, {(0, 0): 1, (0, 1): 3}, 1, 0, 0)
        self.assertEqual(result['bytes_scheduled'], 5)
        self.assertEqual(result['transfer_stall_us'], 5e6)


if __name__ == '__main__':
    unittest.main()
