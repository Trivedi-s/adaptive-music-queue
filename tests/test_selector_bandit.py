"""Check shared track-selection behavior and session isolation."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from amq import Catalog, Feedback, PROFILES
from amq.bandit_baselines import SelectorBanditAgent
from amq.evaluate import make_envs, play_session


class SelectorBanditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat = Catalog.load()

    def test_uses_shared_ranking_in_chosen_cluster(self):
        agent = SelectorBanditAgent(self.cat)
        with patch.object(agent.inner, "choose_cluster", return_value=2):
            expected = int(agent.selector.rank(2, [])[0])
            self.assertEqual(agent.act(), expected)
            self.assertEqual(agent.last_choice.target, 2)

    def test_observes_actual_reward_without_learning_flag(self):
        agent = SelectorBanditAgent(self.cat)
        t = agent.act()
        agent.observe(t, SimpleNamespace(reward=-1.5, feedback=Feedback.EARLY_SKIP), learn=False)
        self.assertEqual(list(agent.inner.history), [(int(self.cat.cluster[t]), -1.5)])
        agent.reset(seed=3)
        self.assertEqual(agent.history, [])
        self.assertEqual(len(agent.inner.history), 0)

    def test_profiles_reproducible_and_no_repeats(self):
        for name, env in make_envs(self.cat, PROFILES).items():
            with self.subTest(profile=name):
                agent = SelectorBanditAgent(self.cat)
                a = play_session(env, agent, 1000001)
                b = play_session(env, agent, 1000001)
                self.assertEqual(a[0], b[0])
                self.assertEqual(a[1], b[1])
                self.assertEqual(len({t for t, _ in a[1]}), 25)


if __name__ == "__main__":
    unittest.main()
