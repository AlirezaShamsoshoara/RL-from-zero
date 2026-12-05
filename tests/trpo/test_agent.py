"""TRPO agent tests (continuous and discrete action spaces).

Examples:
    >>> # python -m pytest tests/trpo/test_agent.py
    >>> # python -m unittest tests.trpo.test_agent
"""

import unittest

import numpy as np
import torch
from gymnasium import spaces

from TRPO.trpo.agent import Batch, TRPOAgent


def _make_agent(act_space, hidden_sizes=(16,), max_kl=0.01):
    obs_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
    return TRPOAgent(
        obs_space=obs_space,
        act_space=act_space,
        hidden_sizes=hidden_sizes,
        activation="tanh",
        max_kl=max_kl,
        cg_iters=5,
        cg_damping=0.1,
        line_search_coef=0.8,
        line_search_steps=10,
        vf_lr=1e-3,
        vf_iters=2,
        entropy_coef=0.0,
        normalize_advantages=True,
        device="cpu",
    )


def _batch(agent, batch_size=24):
    obs = torch.randn(batch_size, 5)
    if agent.discrete:
        actions = torch.randint(0, agent.num_actions, (batch_size,))
    else:
        actions = torch.tanh(torch.randn(batch_size, agent.act_dim))
    logprobs = agent.policy.log_prob(obs, actions).detach()
    advantages = torch.randn(batch_size)
    returns = torch.randn(batch_size)
    return Batch(obs=obs, actions=actions, logprobs=logprobs,
                 returns=returns, advantages=advantages)


class TestTRPOAgentContinuous(unittest.TestCase):
    def setUp(self) -> None:
        self.act_space = spaces.Box(low=-2.0, high=2.0, shape=(2,), dtype=np.float32)

    def test_act_shapes_dtype_and_bounds(self) -> None:
        agent = _make_agent(self.act_space)
        obs = np.zeros(5, dtype=np.float32)
        a, lp, v = agent.act(obs)
        ad, _, _ = agent.act(obs, deterministic=True)
        self.assertEqual(a.shape, (1, 2))
        self.assertEqual(a.dtype, np.float32)
        self.assertTrue(np.all(a <= 2.0 + 1e-4) and np.all(a >= -2.0 - 1e-4))
        self.assertTrue(np.all(ad <= 2.0 + 1e-4) and np.all(ad >= -2.0 - 1e-4))

    def test_update_changes_policy_and_respects_kl(self) -> None:
        torch.manual_seed(0)
        np.random.seed(0)
        agent = _make_agent(self.act_space, hidden_sizes=(16,), max_kl=0.01)
        before = [p.detach().clone() for p in agent.policy.parameters()]
        stats = agent.update(_batch(agent))
        self.assertTrue(np.isfinite(stats["loss/policy"]))
        self.assertTrue(np.isfinite(stats["loss/value"]))
        self.assertTrue(np.isfinite(stats["stats/kl"]))
        if stats["stats/line_search_success"] == 1.0:
            self.assertLessEqual(stats["stats/kl"], 0.01 + 1e-6)
            self.assertTrue(any(
                not torch.allclose(b, a)
                for b, a in zip(before, agent.policy.parameters())
            ))

    def test_state_dict_round_trip(self) -> None:
        torch.manual_seed(1)
        agent = _make_agent(self.act_space)
        agent.update(_batch(agent))
        restored = _make_agent(self.act_space)
        restored.load_state_dict(agent.state_dict())
        for p, q in zip(agent.policy.parameters(), restored.policy.parameters()):
            self.assertTrue(torch.allclose(p, q))
        for p, q in zip(agent.value_fn.parameters(), restored.value_fn.parameters()):
            self.assertTrue(torch.allclose(p, q))


class TestTRPOAgentDiscrete(unittest.TestCase):
    def setUp(self) -> None:
        self.act_space = spaces.Discrete(3)

    def test_act_shapes_dtype_and_range(self) -> None:
        agent = _make_agent(self.act_space)
        self.assertTrue(agent.discrete)
        obs = np.zeros(5, dtype=np.float32)
        a, lp, v = agent.act(obs)
        ad, _, _ = agent.act(obs, deterministic=True)
        self.assertEqual(a.shape, (1,))
        self.assertEqual(a.dtype, np.int64)
        self.assertTrue(np.all(a >= 0) and np.all(a < 3))
        self.assertTrue(np.all(ad >= 0) and np.all(ad < 3))

    def test_update_changes_policy_and_respects_kl(self) -> None:
        torch.manual_seed(0)
        np.random.seed(0)
        agent = _make_agent(self.act_space, hidden_sizes=(16,), max_kl=0.01)
        before = [p.detach().clone() for p in agent.policy.parameters()]
        stats = agent.update(_batch(agent))
        self.assertTrue(np.isfinite(stats["loss/policy"]))
        self.assertTrue(np.isfinite(stats["stats/kl"]))
        if stats["stats/line_search_success"] == 1.0:
            self.assertLessEqual(stats["stats/kl"], 0.01 + 1e-6)
            self.assertTrue(any(
                not torch.allclose(b, a)
                for b, a in zip(before, agent.policy.parameters())
            ))

    def test_state_dict_round_trip(self) -> None:
        torch.manual_seed(1)
        agent = _make_agent(self.act_space)
        agent.update(_batch(agent))
        restored = _make_agent(self.act_space)
        restored.load_state_dict(agent.state_dict())
        for p, q in zip(agent.policy.parameters(), restored.policy.parameters()):
            self.assertTrue(torch.allclose(p, q))


class TestComputeGAE(unittest.TestCase):
    def test_gae_shapes_and_zero_reward(self) -> None:
        T, N = 4, 3
        rewards = np.zeros((T, N), dtype=np.float32)
        dones = np.zeros((T, N), dtype=np.float32)
        values = np.zeros((T, N), dtype=np.float32)
        next_value = np.zeros(N, dtype=np.float32)
        adv, ret = TRPOAgent.compute_gae(rewards, dones, values, next_value, 0.99, 0.95)
        self.assertEqual(adv.shape, (T, N))
        self.assertEqual(ret.shape, (T, N))
        # With zero rewards and zero values, advantages and returns are zero.
        self.assertTrue(np.allclose(adv, 0.0))
        self.assertTrue(np.allclose(ret, 0.0))

    def test_gae_single_step_reward(self) -> None:
        # One step, terminal, reward 1, zero values: advantage == reward.
        rewards = np.array([[1.0]], dtype=np.float32)
        dones = np.array([[1.0]], dtype=np.float32)
        values = np.array([[0.0]], dtype=np.float32)
        next_value = np.array([5.0], dtype=np.float32)  # ignored because done
        adv, ret = TRPOAgent.compute_gae(rewards, dones, values, next_value, 0.99, 0.95)
        self.assertAlmostEqual(float(adv[0, 0]), 1.0, places=5)

    def test_gae_terminal_returns_reward(self) -> None:
        rewards = np.array([[1.0, 0.5], [0.0, 2.0], [-1.0, 0.0]], dtype=np.float32)
        dones = np.ones_like(rewards)
        values = np.array([[0.2, 0.4], [0.1, 1.0], [-0.5, 0.1]], dtype=np.float32)
        advantages, returns = TRPOAgent.compute_gae(
            rewards, dones, values, np.array([9.0, 8.0]), 0.99, 0.95
        )
        np.testing.assert_allclose(advantages, rewards - values, atol=1e-6)
        np.testing.assert_allclose(returns, rewards, atol=1e-6)

    def test_gae_uses_current_transition_done_not_next_done(self) -> None:
        rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        dones = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
        values = np.array([[0.5], [1.0], [2.0]], dtype=np.float32)
        originals = [item.copy() for item in (rewards, dones, values)]
        advantages, returns = TRPOAgent.compute_gae(
            rewards, dones, values, np.array([4.0]), 0.5, 1.0
        )
        # The terminal transition at t=1 cannot include the next episode's t=2.
        np.testing.assert_allclose(advantages, [[1.5], [1.0], [3.0]], atol=1e-6)
        np.testing.assert_allclose(returns, [[2.0], [2.0], [5.0]], atol=1e-6)
        for original, actual in zip(originals, (rewards, dones, values)):
            np.testing.assert_array_equal(original, actual)

    def test_gae_timeout_bootstraps_but_stops_recurrence(self) -> None:
        rewards = np.array([[1.0], [100.0]], dtype=np.float32)
        dones = np.array([[1.0], [0.0]], dtype=np.float32)
        values = np.array([[2.0], [3.0]], dtype=np.float32)
        advantages, returns = TRPOAgent.compute_gae(
            rewards,
            dones,
            values,
            np.array([999.0]),
            0.5,
            1.0,
            next_values=np.array([[10.0], [5.0]], dtype=np.float32),
            terminations=np.zeros_like(dones),
        )
        # The timeout uses the final observation's value 10, not the reset state's 3.
        np.testing.assert_allclose(advantages, [[4.0], [99.5]], atol=1e-6)
        np.testing.assert_allclose(returns, [[6.0], [102.5]], atol=1e-6)

    def test_gae_final_step_handles_terminal_and_timeout_envs(self) -> None:
        rewards = np.array([[1.0, 2.0]], dtype=np.float32)
        values = np.array([[0.25, 0.5]], dtype=np.float32)
        advantages, returns = TRPOAgent.compute_gae(
            rewards,
            np.ones_like(rewards),
            values,
            np.array([999.0, 999.0]),
            0.5,
            0.8,
            next_values=np.array([[100.0, 8.0]], dtype=np.float32),
            terminations=np.array([[1.0, 0.0]], dtype=np.float32),
        )
        np.testing.assert_allclose(advantages, [[0.75, 5.5]], atol=1e-6)
        np.testing.assert_allclose(returns, [[1.0, 6.0]], atol=1e-6)

    def test_gae_nonterminal_rollout_bootstraps_multiple_envs(self) -> None:
        rewards = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        values = np.array([[0.5, 1.0], [1.5, 2.0]], dtype=np.float32)
        advantages, returns = TRPOAgent.compute_gae(
            rewards, np.zeros_like(rewards), values, np.array([2.5, 3.0]), 0.5, 0.8
        )
        np.testing.assert_allclose(advantages, [[2.35, 3.4], [2.75, 3.5]], atol=1e-6)
        np.testing.assert_allclose(returns, [[2.85, 4.4], [4.25, 5.5]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
