import unittest

from highlight_context import expand_media_highlight_context


class ExpandMediaHighlightContextTests(unittest.TestCase):
    def test_expands_15_second_anchor_to_60_second_context(self):
        clips = expand_media_highlight_context(
            [{"start": 600.0, "end": 615.0, "duration": 15.0, "score": 90.0}],
            section_start=0.0,
            section_end=1500.0,
            max_clip_duration=120.0,
        )
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["duration"], 60.0)
        self.assertEqual((clips[0]["start"], clips[0]["end"]), (577.5, 637.5))
        self.assertLessEqual(clips[0]["start"], clips[0]["event_start"])
        self.assertGreaterEqual(clips[0]["end"], clips[0]["event_end"])
        self.assertTrue(clips[0]["context_expanded"])

    def test_clamps_context_at_start_and_end_of_source(self):
        start_clip = expand_media_highlight_context(
            [{"start": 0.0, "end": 15.0, "score": 80.0}],
            section_start=0.0,
            section_end=300.0,
            max_clip_duration=120.0,
        )[0]
        end_clip = expand_media_highlight_context(
            [{"start": 285.0, "end": 300.0, "score": 80.0}],
            section_start=0.0,
            section_end=300.0,
            max_clip_duration=120.0,
        )[0]
        self.assertEqual((start_clip["start"], start_clip["end"]), (0.0, 60.0))
        self.assertEqual((end_clip["start"], end_clip["end"]), (240.0, 300.0))

    def test_short_source_uses_available_section_without_padding(self):
        clips = expand_media_highlight_context(
            [{"start": 10.0, "end": 25.0, "score": 75.0}],
            section_start=0.0,
            section_end=40.0,
            max_clip_duration=120.0,
        )
        self.assertEqual(clips[0]["duration"], 40.0)
        self.assertEqual((clips[0]["start"], clips[0]["end"]), (0.0, 40.0))

    def test_respects_a_user_maximum_below_context_target(self):
        clips = expand_media_highlight_context(
            [{"start": 100.0, "end": 115.0, "score": 75.0}],
            section_start=0.0,
            section_end=300.0,
            max_clip_duration=30.0,
        )
        self.assertEqual(clips[0]["duration"], 30.0)
        self.assertLessEqual(clips[0]["duration"], 30.0)

    def test_de_duplicates_overlapping_context_and_keeps_best_score(self):
        clips = expand_media_highlight_context(
            [
                {"start": 100.0, "end": 115.0, "score": 70.0},
                {"start": 110.0, "end": 125.0, "score": 95.0},
                {"start": 400.0, "end": 415.0, "score": 80.0},
            ],
            section_start=0.0,
            section_end=1000.0,
            max_clip_duration=120.0,
            limit=8,
        )
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0]["score"], 95.0)
        self.assertEqual(clips[1]["score"], 80.0)
        self.assertLess(clips[0]["end"], clips[1]["start"])

    def test_applies_output_limit_and_returns_chronological_order(self):
        clips = expand_media_highlight_context(
            [
                {"start": 700.0, "end": 715.0, "score": 99.0},
                {"start": 100.0, "end": 115.0, "score": 80.0},
                {"start": 400.0, "end": 415.0, "score": 90.0},
            ],
            section_start=0.0,
            section_end=1200.0,
            max_clip_duration=120.0,
            target_context_seconds=45.0,
            limit=2,
        )
        self.assertEqual(len(clips), 2)
        self.assertEqual([clip["start"] for clip in clips], sorted(clip["start"] for clip in clips))
        self.assertEqual({clip["score"] for clip in clips}, {99.0, 90.0})

    def test_invalid_scores_do_not_break_candidate_ranking(self):
        clips = expand_media_highlight_context(
            [
                {"start": 10.0, "end": 25.0, "score": None},
                {"start": 200.0, "end": 215.0, "score": 80.0},
            ],
            section_start=0.0,
            section_end=400.0,
            max_clip_duration=60.0,
        )
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0]["score"], 0.0)
        self.assertEqual(clips[1]["score"], 80.0)

    def test_ignores_invalid_candidates(self):
        clips = expand_media_highlight_context(
            [
                {"start": 10.0, "end": 10.0, "score": 100.0},
                {"start": "bad", "end": 20.0, "score": 90.0},
                {"start": 30.0, "end": 45.0, "score": 80.0},
            ],
            section_start=0.0,
            section_end=100.0,
            max_clip_duration=60.0,
        )
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["score"], 80.0)


if __name__ == "__main__":
    unittest.main()
