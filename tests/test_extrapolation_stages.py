import unittest

from profiling_analyze.extrapolation_stages import preparation_partition


class PreparationPartitionTests(unittest.TestCase):
    def test_parallel_records_have_separate_exclusive_intervals(self):
        records = [
            ('input_norm', 0, 10),
            ('q_low_rank', 10, 40),
            ('attention_compress', 20, 60),
            ('indexer_select', 50, 80),
            ('unassigned', 15, 35),
        ]
        totals = preparation_partition(records, 0, 100)
        self.assertEqual(totals[('qkv',)], 10)
        self.assertEqual(totals[('compress',)], 10)
        self.assertEqual(totals[('indexer',)], 20)
        self.assertEqual(totals[('qkv', 'compress')], 20)
        self.assertEqual(totals[('compress', 'indexer')], 10)
        self.assertEqual(totals[('other',)], 10)
        self.assertEqual(totals[()], 20)
        self.assertEqual(sum(totals.values()), 100)

    def test_clips_hcpre_and_attention_boundaries_and_unions_calls(self):
        records = [
            ('hc_pre', 0, 20),
            ('q_low_rank', 10, 40),
            ('q_expand', 20, 50),
            ('q_expand', 20, 50),
            ('attention_compress', 40, 100),
        ]
        totals = preparation_partition(records, 20, 60)
        self.assertEqual(totals[('qkv',)], 20)
        self.assertEqual(totals[('qkv', 'compress')], 10)
        self.assertEqual(totals[('compress',)], 10)
        self.assertEqual(sum(totals.values()), 40)

    def test_no_observed_records_retains_uncovered_interval(self):
        totals = preparation_partition([], 10, 30)
        self.assertEqual(totals[()], 20)
        self.assertEqual(sum(totals.values()), 20)
