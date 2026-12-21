from __future__ import annotations

import numpy as np
import pytest
import torch

from env_ssl_wrapper import (
    MultiprocessingVecEnv,
    compose_env,
    reset_env,
    reset_env_at,
    seed_env,
)

gymnasium = pytest.importorskip('gymnasium')

# a reset seed directly determines the initial observation

class SeededObsEnv:
    obs_dim = 3
    action_dim = 2
    metadata = {}
    render_mode = None
    spec = None

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.t = 0

    @property
    def observation_space(self):
        return gymnasium.spaces.Box(-np.inf, np.inf, shape = (self.obs_dim,), dtype = np.float32)

    @property
    def action_space(self):
        return gymnasium.spaces.Box(-1., 1., shape = (self.action_dim,), dtype = np.float32)

    def reset(self, seed = None, options = None):
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))

        self.t = 0
        return self.rng.normal(size = self.obs_dim).astype(np.float32), {}

    def step(self, action):
        self.t += 1
        obs = self.rng.normal(size = self.obs_dim).astype(np.float32)
        return obs, 1.0, self.t >= 5, False, {}

    def close(self):
        pass

def seeded_reset(seed):
    return SeededObsEnv().reset(seed = seed)[0]

# vector envs

def test_reset_env_gives_every_slot_the_same_seed():
    with MultiprocessingVecEnv(SeededObsEnv, num_envs = 2, seed = 0) as env:
        obs, _ = reset_env(env, seed = 123)

        assert np.allclose(obs[0], obs[1])
        assert np.allclose(obs[0], seeded_reset(123))

def test_reset_env_at_resets_only_the_requested_slot():
    with MultiprocessingVecEnv(SeededObsEnv, num_envs = 2, seed = 0) as env:
        reset_env(env, seed = 1)

        out = reset_env_at(env, 1, seed = 99)
        assert out is not None

        obs, _ = out
        assert np.allclose(obs, seeded_reset(99))

        # the untouched slot keeps its seeded rng stream
        ref = SeededObsEnv()
        ref.reset(seed = 1)
        ref_obs, *_ = ref.step(np.zeros(2))

        ref99 = SeededObsEnv()
        ref99.reset(seed = 99)
        ref99_obs, *_ = ref99.step(np.zeros(2))

        stepped, *_ = env.step(np.zeros((2, 2)))
        assert np.allclose(stepped[0], ref_obs)
        assert np.allclose(stepped[1], ref99_obs)

def test_gymnasium_vector_reset_mask_slot_reset():
    env = gymnasium.vector.SyncVectorEnv([SeededObsEnv, SeededObsEnv])

    try:
        obs, _ = reset_env(env, seed = 7)
        assert np.allclose(obs[0], obs[1])

        out = reset_env_at(env, 1, seed = 42)
        assert out is not None

        slot_obs, _ = out
        assert np.allclose(slot_obs, seeded_reset(42))
        assert np.allclose(env._observations[0], seeded_reset(7))
        assert np.allclose(env._observations[1], seeded_reset(42))
    finally:
        env.close()

def test_reset_env_falls_back_for_scalar_only_vector_envs():
    env = gymnasium.make_vec('CartPole-v1', num_envs = 2)

    try:
        obs, _ = reset_env(env, seed = 3)
        assert obs.shape == (2, 4)
    finally:
        env.close()

def test_wrapped_slot_reset_applies_observation_wrappers():
    with compose_env(MultiprocessingVecEnv(SeededObsEnv, num_envs = 2), 'auto_batch', 'flatten_obs', ('tensor', dict(device = 'cpu'))) as env:
        reset_env(env, seed = 3)

        out = reset_env_at(env, 0, seed = 4)
        assert out is not None

        obs, _ = out
        assert torch.is_tensor(obs)
        assert obs.shape == (3,)
        assert torch.allclose(obs, torch.from_numpy(seeded_reset(4)))

def test_seed_env_prefers_an_explicit_seed_method():
    class LegacyEnv(SeededObsEnv):
        def __init__(self):
            super().__init__()
            self.seeded = None

        def seed(self, seed):
            self.seeded = seed
            self.rng = np.random.default_rng(seed)

    env = LegacyEnv()
    assert seed_env(env, 11)
    assert env.seeded == 11
    assert not seed_env(env, None)

def test_wrapped_slot_reset_flattens_dict_obs():
    from env_ssl_wrapper.sgs import write_slot_obs

    class SeededDictObsEnv:
        metadata = {}
        render_mode = None
        spec = None

        @property
        def observation_space(self):
            return gymnasium.spaces.Dict({
                'a': gymnasium.spaces.Box(-np.inf, np.inf, shape = (3,), dtype = np.float32),
                'b': gymnasium.spaces.Box(-np.inf, np.inf, shape = (2,), dtype = np.float32),
            })

        @property
        def action_space(self):
            return gymnasium.spaces.Box(-1., 1., shape = (2,), dtype = np.float32)

        def reset(self, seed = None, options = None):
            val = float(seed or 0)
            return {'a': np.full(3, val, dtype = np.float32), 'b': np.full(2, val + 1., dtype = np.float32)}, {}

        def step(self, action):
            return self.reset()[0], 1.0, False, False, {}

        def close(self):
            pass

    vec = gymnasium.vector.SyncVectorEnv([SeededDictObsEnv, SeededDictObsEnv])
    env = compose_env(vec, 'flatten_obs', ('tensor', dict(device = 'cpu')))

    try:
        obs, _ = reset_env(env, seed = 1)
        assert obs.shape == (2, 5)

        out = reset_env_at(env, 1, seed = 10)
        assert out is not None
        slot_obs, _ = out
        assert slot_obs.shape == (5,)
        assert torch.allclose(slot_obs, torch.tensor([10., 10., 10., 11., 11.]))

        merged = write_slot_obs(obs, slot_obs, 1)
        assert torch.allclose(merged[0], torch.tensor([1., 1., 1., 2., 2.]))
        assert torch.allclose(merged[1], torch.tensor([10., 10., 10., 11., 11.]))
    finally:
        env.close()

def test_legacy_seeding_module_and_dunder_all():
    import env_ssl_wrapper
    import env_ssl_wrapper.seeding as legacy_seeding

    assert legacy_seeding.reset_env is reset_env
    assert legacy_seeding.reset_env_at is reset_env_at
    assert legacy_seeding.seed_env is seed_env
    assert 'ActionChunks' in env_ssl_wrapper.__all__
    assert 'make_action_chunks' in env_ssl_wrapper.__all__
    assert 'SGSWrapper' in env_ssl_wrapper.__all__

def test_version_matches_pyproject():
    from pathlib import Path
    import re
    import env_ssl_wrapper

    pyproject = (Path(__file__).resolve().parents[2] / 'pyproject.toml').read_text()
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert env_ssl_wrapper.__version__ == match.group(1)

def test_take_slot_preserves_strings_and_non_batched_arrays():
    from env_ssl_wrapper.standardize.seeding import _take_slot

    info = dict(
        task = 'reach',
        raw_bytes = b'abc',
        shared_goal = np.array([1., 2., 3.]),
        per_env = np.array([10., 20.]),
    )
    slot0 = _take_slot(info, 0, num_envs = 2)
    assert slot0['task'] == 'reach'
    assert slot0['raw_bytes'] == b'abc'
    assert np.array_equal(slot0['shared_goal'], np.array([1., 2., 3.]))
    assert slot0['per_env'] == 10.

def test_reset_env_at_negative_index():
    class ListVecEnv:
        num_envs = 2
        is_vector = True

        def __init__(self):
            self.envs = [SeededObsEnv(), SeededObsEnv()]

    vec = ListVecEnv()
    out = reset_env_at(vec, -1, seed = 17)
    assert out is not None
    assert np.allclose(out[0], seeded_reset(17))
