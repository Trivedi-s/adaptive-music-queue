"""Unit tests for the session metrics (amq/metrics.py) and their use in evaluate().

Run from the repo root:  python -m unittest discover tests
"""
import math
import unittest

import numpy as np

from amq import Catalog, Feedback
from amq.evaluate import EVAL_SEED_BASE, OracleAgent, StayAgent, evaluate, make_envs, play_session
from amq.metrics import METRIC_NAMES, pooled_metrics, session_metrics

CAT = Catalog.load()
S, L, C, R, K = (Feedback.EARLY_SKIP, Feedback.LATE_SKIP, Feedback.COMPLETE,
                 Feedback.REPLAY, Feedback.LIKE)


def track_in(z, i=0):
    return int(CAT.members[z][i])


def session(steps):
    """Build (history, infos) from [(cluster played, feedback, true z, disliked), ...].

    Each step plays a fresh track from the given cluster; `shifted` is derived from z."""
    used = {}
    history, infos = [], []
    for t, (cluster, fb, z, disliked) in enumerate(steps):
        i = used.get(cluster, 0)
        used[cluster] = i + 1
        history.append((track_in(cluster, i), fb))
        infos.append({"z": z, "shifted": t > 0 and z != steps[t - 1][2],
                      "disliked": disliked, "artist_repeat": False, "p_positive": 0.5})
    return history, infos


class TestBasicRates(unittest.TestCase):
    def test_skip_rates_style_share_and_diversity(self):
        h, i = session([(0, S, 0, False), (0, C, 0, False), (1, L, 0, False), (0, K, 0, False)])
        m = session_metrics(h, i, CAT)
        self.assertAlmostEqual(m["skip_rate"], 0.5)
        self.assertAlmostEqual(m["early_skip_rate"], 0.25)
        self.assertAlmostEqual(m["in_style_share"], 0.75)
        self.assertEqual(m["distinct_clusters"], 2)
        self.assertEqual(m["distinct_artists"], len({CAT.artist[t] for t, _ in h}))
        self.assertEqual(m["artist_repeat_rate"], 0.0)

    def test_no_events_gives_nan(self):
        h, i = session([(0, C, 0, False), (0, C, 0, False)])
        m = session_metrics(h, i, CAT)
        self.assertEqual(m["n_shifts"], 0)
        self.assertTrue(math.isnan(m["recovery_time"]))
        self.assertTrue(math.isnan(m["recovered_share"]))
        self.assertTrue(math.isnan(m["false_switch_rate"]))

    def test_mismatched_lengths_raise(self):
        h, i = session([(0, C, 0, False), (0, C, 0, False)])
        with self.assertRaises(ValueError):
            session_metrics(h, i[:1], CAT)


class TestRecoveryTime(unittest.TestCase):
    def test_immediate_recovery_is_one(self):
        h, i = session([(0, C, 0, False), (2, C, 2, False), (2, C, 2, False)])
        m = session_metrics(h, i, CAT)
        self.assertEqual((m["n_shifts"], m["recovery_time"], m["recovered_share"]), (1, 1.0, 1.0))

    def test_counts_tracks_up_to_first_positive_in_new_style(self):
        # switch 0 -> 2 at t=1: wrong style (t=1), new style but skipped (t=2), hit (t=3)
        h, i = session([(0, C, 0, False), (0, S, 2, False), (2, S, 2, False),
                        (2, C, 2, False), (2, C, 2, False)])
        self.assertEqual(session_metrics(h, i, CAT)["recovery_time"], 3.0)

    def test_positive_on_old_style_does_not_count(self):
        h, i = session([(0, C, 0, False), (0, K, 2, False), (2, C, 2, False)])
        self.assertEqual(session_metrics(h, i, CAT)["recovery_time"], 2.0)

    def test_unrecovered_switches(self):
        # first switch (t=1) is overtaken by a second (t=3) before recovery;
        # the second is never recovered before the session ends
        h, i = session([(0, C, 0, False), (0, S, 2, False), (0, S, 2, False),
                        (0, S, 5, False), (2, S, 5, False)])
        m = session_metrics(h, i, CAT)
        self.assertEqual(m["n_shifts"], 2)
        self.assertEqual(m["recovered_share"], 0.0)
        self.assertTrue(math.isnan(m["recovery_time"]))

    def test_late_hit_after_second_switch_belongs_to_second(self):
        h, i = session([(0, C, 0, False), (0, S, 2, False), (5, C, 5, False)])
        m = session_metrics(h, i, CAT)
        self.assertEqual((m["n_shifts"], m["recovered_share"], m["recovery_time"]), (2, 0.5, 1.0))


class TestFalseSwitch(unittest.TestCase):
    def test_leaving_true_style_after_dislike_is_a_false_switch(self):
        h, i = session([(0, S, 0, True), (3, C, 0, False)])
        m = session_metrics(h, i, CAT)
        self.assertEqual((m["n_dislike_opportunities"], m["false_switch_rate"]), (1, 1.0))

    def test_staying_after_dislike_is_not(self):
        h, i = session([(0, S, 0, True), (0, C, 0, False)])
        self.assertEqual(session_metrics(h, i, CAT)["false_switch_rate"], 0.0)

    def test_not_an_opportunity_when_style_really_changes_or_track_is_off_style(self):
        h, i = session([
            (0, S, 0, True), (3, C, 3, False),     # hidden switch next step: leaving is right
            (1, S, 3, True), (5, C, 3, False),     # disliked track was off-style anyway
            (3, S, 3, True),                       # last track: no next step to judge
        ])
        self.assertEqual(session_metrics(h, i, CAT)["n_dislike_opportunities"], 0)


class TestPooling(unittest.TestCase):
    def test_rates_are_pooled_over_events_not_sessions(self):
        one = session([(0, S, 0, False), (0, S, 0, False), (0, S, 0, False), (0, S, 0, False)])
        two = session([(0, C, 0, False), (0, C, 0, False)])
        a = session([(0, C, 0, False), (0, S, 2, False), (2, C, 2, False)])    # recovery 2
        b = session([(0, C, 0, False), (2, C, 2, False), (2, S, 2, False)])    # recovery 1
        m = pooled_metrics([one, two, a, b], CAT)
        self.assertAlmostEqual(m["skip_rate"], 6 / 12)          # not mean(1, 0, 1/3, 1/3)
        self.assertAlmostEqual(m["recovery_time"], 1.5)
        self.assertEqual(m["n_shifts"], 2)
        self.assertAlmostEqual(m["distinct_clusters"], (1 + 1 + 2 + 2) / 4)

    def test_pooling_does_not_mutate_and_requires_sessions(self):
        a = session([(0, C, 0, False), (0, S, 2, False), (2, C, 2, False)])
        pooled_metrics([a, a], CAT)
        self.assertEqual(session_metrics(*a, CAT)["recovery_time"], 2.0)
        with self.assertRaises(ValueError):
            pooled_metrics([], CAT)


class TestEvaluateWithMetrics(unittest.TestCase):
    def test_play_session_logs_ground_truth(self):
        env = make_envs(CAT, ["abrupt"])["abrupt"]
        total, history, infos = play_session(env, StayAgent(CAT), seed=EVAL_SEED_BASE)
        self.assertEqual(len(history), env.session_length)
        self.assertEqual([info["z"] for info in infos], env.listener.z_path.tolist())
        self.assertTrue(infos[10]["shifted"])                   # abrupt switch at track 10

    def test_metrics_flag_keeps_return_and_adds_metrics(self):
        envs = make_envs(CAT, ["stable", "abrupt"])
        plain = evaluate(StayAgent(CAT), envs, n_seeds=5)
        full = evaluate(StayAgent(CAT), envs, n_seeds=5, metrics=True)
        for name in envs:
            self.assertEqual(full[name]["return"], plain[name])
            for key in METRIC_NAMES:
                self.assertIn(key, full[name])
            self.assertTrue(0 <= full[name]["skip_rate"] <= 1)

    def test_oracle_always_plays_the_true_style(self):
        envs = make_envs(CAT, ["abrupt", "picky"])
        m = evaluate(OracleAgent(CAT), envs, n_seeds=10, metrics=True)
        for name in envs:
            self.assertEqual(m[name]["in_style_share"], 1.0)
        self.assertEqual(m["abrupt"]["recovered_share"], 1.0)
        self.assertEqual(m["picky"]["false_switch_rate"], 0.0)
        self.assertGreater(m["picky"]["n_dislike_opportunities"], 0)

    def test_oracle_recovers_faster_than_stay_on_abrupt(self):
        envs = make_envs(CAT, ["abrupt"])
        oracle = evaluate(OracleAgent(CAT), envs, n_seeds=20, metrics=True)["abrupt"]
        stay = evaluate(StayAgent(CAT), envs, n_seeds=20, metrics=True)["abrupt"]
        self.assertGreater(oracle["recovered_share"], stay["recovered_share"])
        self.assertGreater(oracle["in_style_share"], stay["in_style_share"])


if __name__ == "__main__":
    unittest.main()
