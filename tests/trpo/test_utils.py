"""TRPO environment factory tests: same-step autoreset.

Examples:
    >>> # python -m pytest tests/trpo/test_utils.py
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import TRPO.trpo.utils as trpo_utils


class TestMakeVecEnv(unittest.TestCase):
    def test_requests_same_step_autoreset(self) -> None:
        mode = getattr(trpo_utils.gym.vector, "AutoresetMode", None)
        if mode is None:
            self.skipTest("this Gymnasium has no AutoresetMode")
        for num_envs, constructor_name in ((1, "SyncVectorEnv"), (3, "AsyncVectorEnv")):
            with self.subTest(num_envs=num_envs):
                with patch.object(trpo_utils.gym.vector, constructor_name) as constructor:
                    trpo_utils.make_vec_env("Stub-v0", num_envs, 17)
                self.assertEqual(len(constructor.call_args.args[0]), num_envs)
                self.assertEqual(constructor.call_args.kwargs["autoreset_mode"], mode.SAME_STEP)

    def test_gymnasium_10_without_autoreset_enum_is_rejected(self) -> None:
        vector = SimpleNamespace(SyncVectorEnv=MagicMock(), AsyncVectorEnv=MagicMock())
        gym = SimpleNamespace(__version__="1.0.0", vector=vector, make=MagicMock())
        with patch.object(trpo_utils, "gym", gym):
            with self.assertRaisesRegex(RuntimeError, "Gymnasium 1.0 is not supported"):
                trpo_utils.make_vec_env("Stub-v0", 1, 17)
        vector.SyncVectorEnv.assert_not_called()
        vector.AsyncVectorEnv.assert_not_called()


if __name__ == "__main__":
    unittest.main()
