"""Tests for the terminal demo (scripts/demo.py).

Run from the repo root:  python -m unittest discover tests
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo", ROOT / "scripts" / "demo.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

from amq import Catalog, Feedback, ListenerEnv  # noqa: E402
from amq.agents import TDAgent  # noqa: E402
from amq.evaluate import REFERENCE_AGENTS, run_episode  # noqa: E402

CAT = Catalog.load()
demo.Style.enabled = False


def quiet(*args, **kwargs):
    pass


def small_agent():
    """A quickly trained agent, so the tests do not depend on results/sarsa_q.npz."""
    with tempfile.TemporaryDirectory() as tmp:
        return demo.load_agent(CAT, path=Path(tmp) / "q.npz", episodes=200, log=quiet)


AGENT = small_agent()


class TestHelpers(unittest.TestCase):
    def test_fit_pads_and_truncates_by_display_width(self):
        self.assertEqual(demo.fit("abc", 5), "abc  ")
        self.assertEqual(demo.display_width(demo.fit("abcdefgh", 5)), 5)
        self.assertTrue(demo.fit("abcdefgh", 5).endswith("…"))
        self.assertEqual(demo.display_width(demo.fit("サザン・ウインド - 30th", 10)), 10)

    def test_belief_bar_has_one_char_per_cluster(self):
        bar = demo.belief_bar(np.eye(8)[3])
        self.assertEqual(len(bar), 8)
        self.assertEqual(bar[3], demo.BARS[-1])
        self.assertEqual(bar[0], demo.BARS[0])

    def test_path_text(self):
        self.assertEqual(demo.path_text([4] * 10 + [7] * 15), "4 ×10 → 7 ×15")


class TestLoadAgent(unittest.TestCase):
    def test_trains_once_then_loads_the_saved_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.npz"
            trained = demo.load_agent(CAT, path=path, episodes=50, log=quiet)
            self.assertTrue(path.exists())
            loaded = demo.load_agent(CAT, path=path, log=lambda *a: self.fail("retrained"))
            np.testing.assert_array_equal(trained.Q, loaded.Q)
            self.assertEqual(loaded.epsilon, 0.0)

    def test_rejects_a_table_of_the_wrong_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.npz"
            np.savez(path, Q=np.zeros((10, 4)), visits=np.zeros((10, 4), dtype=int))
            with self.assertRaises(ValueError):
                demo.load_agent(CAT, path=path, log=quiet)


class TestModes(unittest.TestCase):
    def test_watch_matches_the_evaluation_code(self):
        summary = demo.watch(CAT, AGENT, "abrupt", seed=demo.DEMO_SEED, out=quiet)
        env = ListenerEnv(CAT, "abrupt", session_length=demo.SESSION_LENGTH)
        total, skips = run_episode(env, AGENT, demo.DEMO_SEED)
        self.assertAlmostEqual(summary["total"], total)
        self.assertEqual(summary["skips"], skips)
        self.assertEqual(len(summary["z_path"]), demo.SESSION_LENGTH)

    def test_watch_marks_the_hidden_switch_only_when_truth_is_shown(self):
        lines = []
        demo.watch(CAT, AGENT, "abrupt", seed=demo.DEMO_SEED, out=lines.append)
        self.assertEqual(sum("hidden style just changed" in l for l in lines), 1)
        lines = []
        demo.watch(CAT, AGENT, "abrupt", seed=demo.DEMO_SEED, show_truth=False, out=lines.append)
        self.assertFalse(any("hidden style just changed" in l for l in lines))

    def test_compare_gives_every_agent_the_same_listener(self):
        results = demo.compare(CAT, AGENT, "drifter", seed=demo.DEMO_SEED, out=quiet)
        self.assertEqual(set(results), set(REFERENCE_AGENTS) | {demo.TRAINED})
        paths = {tuple(s["z_path"]) for s in results.values()}
        self.assertEqual(len(paths), 1)
        self.assertEqual(results["oracle"]["in_style"], 1.0)

    def test_compare_over_several_listeners(self):
        results = demo.compare(CAT, AGENT, "stable", seed=demo.DEMO_SEED, n_listeners=3, out=quiet)
        for s in results.values():
            self.assertTrue(0 <= s["skip_rate"] <= 1)
            self.assertTrue(0 <= s["in_style"] <= 1)

    def test_compare_rejects_zero_listeners(self):
        with self.assertRaises(ValueError):
            demo.compare(CAT, AGENT, "stable", n_listeners=0, out=quiet)

    def test_interactive_follows_typed_feedback(self):
        agent = TDAgent(CAT, method="sarsa", seed=0, session_length=demo.SESSION_LENGTH)
        agent.Q = AGENT.Q.copy()
        agent.epsilon = 0.0
        keys = iter(["x", "l", "c", "e", "q"])          # "x" is invalid and asked again
        lines = []
        total, history = demo.interactive(CAT, agent, input_fn=lambda prompt: next(keys),
                                          out=lines.append)
        self.assertEqual([fb for _, fb in history], [Feedback.LIKE, Feedback.COMPLETE, Feedback.EARLY_SKIP])
        self.assertTrue(any("please type one of" in l for l in lines))
        self.assertAlmostEqual(total, 2.0 + 1.0 - 1.0)   # no artist repeats in three tracks
        self.assertGreater(agent.filter.n_updates, 0)


if __name__ == "__main__":
    unittest.main()
