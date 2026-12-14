import unittest
from pathlib import Path

from tablet import cpu_list, environment, measurements


class TabletTests(unittest.TestCase):
    def test_cpus(self):
        self.assertEqual(cpu_list('2-5,7'), [2, 3, 4, 5, 7])
        for bad in ('3-2', '0-1,1', '0-1-4', '-1', '1024'):
            with self.assertRaises(ValueError):
                cpu_list(bad)

    def test_isolation(self):
        base = environment('base', Path('.'), False, True, True)
        self.assertEqual(base['EDGE0_GSQ_MATVEC'], '0')
        self.assertEqual(base['EDGE0_GSQ_PROFILE'], '3')
        fast = environment('fast', Path('.'), False, True, False)
        self.assertEqual(fast['EDGE0_GSQ_PROFILE'], '0')
        self.assertEqual(fast['EDGE0_GSQ_MATVEC'], '1')
        self.assertEqual(fast['EDGE0_GSQ_NEON'], '1')
        self.assertEqual(base['EDGE0_GSQ_NEON'], '0')
        self.assertEqual(fast['EDGE0_GSQ_WAIT'], '0')
        dual = environment('park', Path('.'), True, True, True)
        self.assertEqual(dual['EDGE0_GSQ_WAIT'], '4096')
        self.assertEqual(dual['EDGE0_GSQ_PIN'], '0')
        self.assertEqual(dual['EDGE0_MAP_COLD'], '0')
        self.assertEqual(dual['EDGE0_GSQ_NEON'], '0')
        legacy = environment('legacy', Path('.'), True, True, True)
        self.assertNotIn('EDGE0_GGML_POLL', legacy)
        self.assertEqual(legacy['EDGE0_QWEN4_FUSION'], 'off')

    def test_cpu_not_wall(self):
        p = ('GSQ_PROFILE phase=decode steps=7 segments=567 wall_s=1.4 graph_execute_s=0.7 '
             'expert_load_s=0.5 inputs_ple_s=0.1 other_forward_s=0.1 storage_read_bytes=3000000')
        s = ('gsq-sync phase=decode worker_cpu_ms=2200 barrier_cpu_ms=550 barrier_wall_ms=2000 '
             'fast_id=840 matvec=2800 saved=7217 waits=3000 parks=15')
        row = measurements([p, s], True)
        self.assertEqual(row['barrier_pct'], 25)
        self.assertEqual(row['graph_execute_ms'], 100)
        for lines in ([p], [p, s, s], [p, s.replace('550', '2300')], [p, s.replace('840', '0')],
                      [p.replace('567', '1'), s], [p, s.replace('2200', 'nan')]):
            with self.assertRaises(ValueError):
                measurements(lines, True)
