import unittest

from tablet_turbo import alignment, check_window, decode, replay, split_weights


class TurboTests(unittest.TestCase):
    def test_cpu_mapping(self):
        self.assertEqual(split_weights(list(range(8)), 'auto'), [10]*6+[21, 21])
        self.assertEqual(split_weights([1, 2], 'auto'), [1, 1])
        self.assertEqual(split_weights([1, 2], '1,3'), [1, 3])
        for spec in ('', '1,0', '1001,2', '1', '1,2,3'):
            with self.assertRaises(ValueError):
                split_weights([1, 2], spec)

    def test_bytes(self):
        self.assertEqual(decode(['A', 'Ġ', 'ä½', 'ł'], [0, 1, 2, 3]), 'A 你')
        with self.assertRaises(ValueError):
            decode(['x'], [-1])

    def test_replay(self):
        forced = replay(dict(input=[1, 2, 3], generated=[11, 12, 13, 14], chunking='split-last'))
        self.assertEqual(forced['tokens'], [1, 2, 3, 11, 12, 13])
        self.assertEqual([b['start'] for b in forced['blocks']], [0, 2, 3, 4, 5])
        self.assertEqual([b['phase'] for b in forced['blocks']], ['prefill']*2+['decode']*3)
        self.assertEqual(alignment([11, 12, 13, 14], [99, 11, 12, 7, 14]), (2, 3))
        for bad in ([99, 11], [99, 10, 12]):
            with self.assertRaises(ValueError):
                alignment([11, 12], bad)

    def test_exact_window_and_activity(self):
        info = dict(demand=17600, hits=17600, loads=0, bytes=0)
        row = dict(type='run', input_ids=[1]*627, input_count=627, warmup=10, decode_forwards=100,
                   generated_ids=list(range(111)), stop_reason='length', end_token_count=0, mtp_verified=0,
                   decode_seconds=8., prefill_seconds=30., memory_snapshot={'ledger': {'peak_bytes': 10}},
                   weight_activity={'decode': info})
        self.assertEqual(check_window(row, 10, 4)[1], 12.5)
        with self.assertRaises(ValueError):
            check_window(row, 10, 3)
        for invalid in (dict(generated_ids=list(range(31))+[2, 3]*40), dict(end_token_count=1),
                        dict(prefill_seconds=0), dict(weight_activity={'decode': dict(info, hits=17599)})):
            with self.assertRaises(ValueError):
                check_window(dict(row, **invalid), 10, 4)
