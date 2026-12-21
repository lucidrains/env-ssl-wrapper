from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Normal

from env_ssl_wrapper import (
    StandardizeEnvWrapper,
    ActionChunkWrapper,
    evaluate_actor,
)
from env_ssl_wrapper.mocks import (
    GymnasiumMockEnv,
    GymnasiumDiscreteMockEnv,
    LegacyGymMockEnv,
    AutoresetVectorMockEnv,
)
from env_ssl_wrapper.evaluate import capture_frame

# actors

def zero_actor(obs):
    batch = 1

    if isinstance(obs, dict):
        batch = next(iter(obs.values())).shape[0]
    elif isinstance(obs, torch.Tensor):
        batch = obs.shape[0]

    return torch.zeros(batch, 2)

def chunked_zero_actor(obs):
    return torch.zeros(4, 2)

# tests

def test_evaluate_actor_gymnasium_mock():
    env = GymnasiumMockEnv()  # max_steps 40, reward 1.0 per step
    stats = evaluate_actor(zero_actor, env, episodes = 3)

    assert stats.num_episodes == 3
    assert torch.allclose(stats.returns, torch.full((3,), 40.))
    assert torch.allclose(stats.lengths, torch.full((3,), 40.))
    assert stats.mean == 40.
    assert stats.success_rate(20.) == 1.
    assert stats.success_rate(50.) == 0.
    assert stats.summary() == dict(episodes = 3, mean = 40., std = 0., min = 40., max = 40.)

def test_evaluate_actor_standardized_env():
    env = StandardizeEnvWrapper(GymnasiumMockEnv())
    stats = evaluate_actor(zero_actor, env, episodes = 2)

    assert stats.num_episodes == 2
    assert torch.allclose(stats.returns, torch.full((2,), 40.))

def test_evaluate_actor_action_chunk():
    env = ActionChunkWrapper(GymnasiumMockEnv(), chunk_len = 4, reward_mode = 'chunk')
    stats = evaluate_actor(chunked_zero_actor, env, episodes = 2)

    # lengths are counted in underlying env steps, not macro steps

    assert torch.allclose(stats.returns, torch.full((2,), 40.))
    assert torch.allclose(stats.lengths, torch.full((2,), 40.))

def test_evaluate_actor_max_steps():
    env = GymnasiumMockEnv()
    stats = evaluate_actor(zero_actor, env, episodes = 1, max_steps = 10)

    assert torch.allclose(stats.returns, torch.tensor([10.]))
    assert torch.allclose(stats.lengths, torch.tensor([10.]))

def test_evaluate_actor_goal():
    received = []

    def goal_actor(obs, goal):
        received.append(goal)
        return zero_actor(obs)

    env = GymnasiumMockEnv()
    goal = torch.ones(4)

    evaluate_actor(goal_actor, env, episodes = 1, goal = goal)

    assert torch.allclose(received[0], torch.ones(1, 4))

def test_evaluate_actor_seeds_each_episode():
    class SeedRecordEnv(GymnasiumMockEnv):
        def reset(self, seed = None, **kwargs):
            self.last_seed = seed
            return super().reset(seed = seed, **kwargs)

    env = SeedRecordEnv()
    evaluate_actor(zero_actor, env, episodes = 3, seed = 100)

    # the third episode reset with seed + 2

    assert env.last_seed == 102

def test_evaluate_actor_vectorized_autoreset():
    env = AutoresetVectorMockEnv()
    stats = evaluate_actor(zero_actor, env, episodes = 4)

    assert stats.num_episodes == 4
    assert torch.allclose(stats.returns, torch.full((4,), 40.))

class ZeroNormal(nn.Module):
    def forward(self, obs):
        return Normal(torch.zeros_like(obs[..., :2]), 1.)

def test_evaluate_actor_distribution_module():
    env = GymnasiumMockEnv()
    stats = evaluate_actor(ZeroNormal(), env, episodes = 1)

    assert torch.allclose(stats.returns, torch.tensor([40.]))

def test_evaluate_actor_sequential_ending_in_distribution():
    env = GymnasiumMockEnv()
    actor = nn.Sequential(nn.Identity(), ZeroNormal())

    stats = evaluate_actor(actor, env, episodes = 1)

    assert torch.allclose(stats.returns, torch.tensor([40.]))

def test_evaluate_actor_raw_logits_discrete():
    env = GymnasiumDiscreteMockEnv()

    def logits_actor(obs):
        return torch.zeros(obs.shape[0], 3)

    stats = evaluate_actor(logits_actor, env, episodes = 1)

    assert torch.allclose(stats.returns, torch.tensor([40.]))

def test_evaluate_actor_categorical_distribution():
    class CategoricalActor(nn.Module):
        def forward(self, obs):
            return Categorical(logits = torch.zeros(obs.shape[0], 3))

    env = GymnasiumDiscreteMockEnv()
    stats = evaluate_actor(CategoricalActor(), env, episodes = 1)

    assert torch.allclose(stats.returns, torch.tensor([40.]))

def test_evaluate_actor_dist_method_takes_precedence():
    class DistMethodActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 2, bias = False)

            with torch.no_grad():
                self.linear.weight.zero_()

        def dist(self, obs):
            return Normal(self.linear(obs), 1.)

        def forward(self, obs):
            raise RuntimeError('forward should not be called')

    env = GymnasiumMockEnv()
    stats = evaluate_actor(DistMethodActor(), env, episodes = 1)

    assert torch.allclose(stats.returns, torch.tensor([40.]))

def test_evaluate_actor_video(tmp_path):
    env = GymnasiumMockEnv()
    video_path = tmp_path / 'eval.mp4'

    stats = evaluate_actor(zero_actor, env, episodes = 1, video_path = str(video_path))

    assert video_path.exists() and video_path.stat().st_size > 0
    assert stats.video_path == str(video_path)

def test_capture_frame_normalizes_to_uint8_hwc():
    env = GymnasiumMockEnv()
    frame = capture_frame(env)

    assert frame.shape == (64, 64, 3)
    assert frame.dtype.name == 'uint8'

# a non-autoreset vector env latches done flags — each episode is recorded
# exactly once, never replayed while the slot stays done

class StaggeredVecEnv:
    num_envs = 2
    is_vector = True

    def __init__(self):
        self.t = np.zeros(2, dtype = int)

    def reset(self, seed = None, **kwargs):
        self.t = np.zeros(2, dtype = int)
        return np.zeros((2, 2)), {}

    def step(self, action):
        self.t += 1
        return np.zeros((2, 2)), np.ones(2), self.t >= np.array([3, 6]), np.zeros(2, dtype = bool), {}

def test_evaluate_actor_non_autoreset_no_duplicate_episodes():
    stats = evaluate_actor(zero_actor, StaggeredVecEnv(), episodes = 2)

    assert stats.num_episodes == 2
    assert torch.allclose(stats.returns, torch.tensor([3., 6.]))
    assert torch.allclose(stats.lengths, torch.tensor([3., 6.]))

# deterministic Bernoulli collapses to a binary threshold, not a constant 0

def test_evaluate_actor_bernoulli_deterministic():
    class BernoulliActor(nn.Module):
        def forward(self, obs):
            return Bernoulli(probs = torch.full((obs.shape[0], 1), 0.9))

    env = GymnasiumDiscreteMockEnv()
    stats = evaluate_actor(BernoulliActor(), env, episodes = 1)

    assert torch.allclose(stats.returns, torch.tensor([40.]))
    assert int(env.last_action) == 1

# Box(1) actions on a raw single env keep their singleton dim through the numpy boundary

class Box1Env:
    def reset(self, **kwargs):
        return np.zeros(1), {}

    def step(self, action):
        assert np.asarray(action).shape == (1,), f'expected shape (1,), got {np.asarray(action).shape}'
        return np.zeros(1), 1.0, False, False, {}

def test_evaluate_actor_raw_box1_action():
    class Box1Normal(nn.Module):
        def forward(self, obs):
            return Normal(torch.zeros(obs[..., :1].shape), 1.)

    stats = evaluate_actor(Box1Normal(), Box1Env(), episodes = 1, max_steps = 3)

    assert stats.num_episodes == 1
    assert torch.allclose(stats.returns, torch.tensor([3.]))

# legacy sims reset without a seed kwarg — seeding falls back gracefully

def test_evaluate_actor_seedless_reset():
    env = LegacyGymMockEnv()
    stats = evaluate_actor(zero_actor, env, episodes = 1, seed = 0)

    assert stats.num_episodes == 1

def test_evaluate_actor_foreign_array_obs():
    from env_ssl_wrapper.mocks import BraxMockEnv

    def actor(obs):
        assert isinstance(obs, torch.Tensor)
        return torch.zeros(4, 2)

    stats = evaluate_actor(actor, BraxMockEnv(), episodes = 2)

    assert stats.num_episodes == 2
    assert torch.allclose(stats.returns, torch.full((2,), 40.))

# rendering that yields nothing returns no frame instead of crashing

class NoRenderEnv:
    def reset(self, **kwargs):
        return np.zeros(2), {}

    def step(self, action):
        return np.zeros(2), 0.0, False, False, {}

    def render(self):
        return None

def test_capture_frame_no_render_returns_none():
    assert capture_frame(NoRenderEnv()) is None

# non-autoreset vector reset zeroes episode accumulators, so rewards emitted
# by latched-done slots never leak into the next episode

class CyclingStaggeredVecEnv:
    num_envs = 2
    is_vector = True

    def __init__(self):
        self.t = np.zeros(2, dtype = int)

    def reset(self, seed = None, **kwargs):
        self.t = np.zeros(2, dtype = int)
        return np.zeros((2, 2)), {}

    def step(self, action):
        self.t += 1
        return np.zeros((2, 2)), np.ones(2), self.t >= np.array([2, 5]), np.zeros(2, dtype = bool), {}

def test_evaluate_actor_resets_returns_after_vector_reset():
    stats = evaluate_actor(zero_actor, CyclingStaggeredVecEnv(), episodes = 4)

    assert torch.allclose(stats.returns, torch.tensor([2., 5., 2., 5.]))
    assert torch.allclose(stats.lengths, torch.tensor([2., 5., 2., 5.]))

# unbatched categorical distributions collapse to their argmax, not a 0.5 threshold

def test_evaluate_actor_unbatched_categorical():
    from torch.distributions import Categorical

    class DiscreteActionEnv:
        def reset(self, **kwargs):
            return np.zeros(2), {}

        def step(self, action):
            self.last_action = action
            return np.zeros(2), 1.0, False, False, {}

    env = DiscreteActionEnv()
    actor = lambda obs: Categorical(logits = torch.tensor([-1.0, -1.0, 5.0]))

    evaluate_actor(actor, env, episodes = 1, max_steps = 1)

    assert np.asarray(env.last_action).ndim == 0
    assert int(env.last_action) == 2

# torch-native single envs receive a batched observation and unbatched torch actions

class TorchNativeSingleEnv:
    # matches the mujoco warp adapter, so actions stay torch without a numpy roundtrip
    wp_env = True

    def reset(self, **kwargs):
        return torch.zeros(4), {}

    def step(self, action):
        self.last_action = action
        return torch.zeros(4), torch.tensor(1.0), torch.tensor(False), torch.tensor(False), {}

def test_evaluate_actor_torch_native_single_env():
    env = TorchNativeSingleEnv()
    stats = evaluate_actor(zero_actor, env, episodes = 1, max_steps = 2)

    assert env.last_action.shape == (2,)
    assert torch.allclose(stats.returns, torch.tensor([2.]))

def test_evaluate_actor_unbatched_tensor_wrapper():
    from env_ssl_wrapper import TensorWrapper

    env = TensorWrapper(GymnasiumMockEnv())
    stats = evaluate_actor(zero_actor, env, episodes = 1, max_steps = 3)

    assert torch.allclose(stats.returns, torch.tensor([3.]))

def test_evaluate_actor_multidim_bernoulli():
    env = GymnasiumMockEnv()
    actor = lambda obs: Bernoulli(probs = torch.tensor([[0.9, 0.1]]))

    stats = evaluate_actor(actor, env, episodes = 1, max_steps = 1)

    assert torch.allclose(stats.returns, torch.tensor([1.]))
    assert np.allclose(env.last_action, np.array([1, 0]))

def test_evaluate_actor_multidim_goal_on_vector_env():
    received = []

    def image_goal_actor(obs, goal = None):
        received.append(goal)
        return torch.zeros(obs.shape[0], 2)

    goal = torch.ones(1, 3, 4, 4)
    evaluate_actor(image_goal_actor, CyclingStaggeredVecEnv(), episodes = 2, goal = goal)

    assert received[0].shape == (2, 3, 4, 4)
    assert torch.allclose(received[0], torch.ones(2, 3, 4, 4))

def test_evaluate_actor_on_episode_vector_env_per_slot_traces():
    traces = []
    evaluate_actor(zero_actor, CyclingStaggeredVecEnv(), episodes = 2, on_episode = traces.append)

    assert len(traces) == 2
    # slot 0 finishes at step 2; slot 1 continues undisturbed and finishes at step 5 with all 5 steps recorded
    assert len(traces[0]['states']) == 2 and len(traces[0]['rewards']) == 2
    assert len(traces[1]['states']) == 5 and len(traces[1]['rewards']) == 5
    assert sum(traces[1]['rewards']) == 5.

def test_evaluate_actor_seeds_legacy_seed_method_env():
    class LegacySeedMethodEnv:
        def __init__(self):
            self.seeded = []

        def seed(self, s):
            self.seeded.append(s)

        def reset(self):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 1.0, True, False, {}

    env = LegacySeedMethodEnv()
    evaluate_actor(zero_actor, env, episodes = 2, seed = 42)

    assert env.seeded == [42, 43]

def test_evaluate_actor_dict_obs_trace_and_vector_duration():
    from env_ssl_wrapper import ActionBankInterceptor, LatentActionWrapper, TimeWrapper

    traces = []
    env = TimeWrapper(StandardizeEnvWrapper(GymnasiumMockEnv()))
    evaluate_actor(zero_actor, env, episodes = 1, max_steps = 3, on_episode = traces.append)

    assert len(traces) == 1
    assert len(traces[0]['states']) == 3
    assert isinstance(traces[0]['states'][0], dict) and 'obs' in traces[0]['states'][0] and 'time' in traces[0]['states'][0]

    # vectorized LatentActionWrapper tracks per-slot primitive duration as episode length
    class ShortDiscEnv:
        def __init__(self, term_at):
            self.term_at = term_at
            self.t = 0
            self.action_space = GymnasiumDiscreteMockEnv().action_space
            self.observation_space = GymnasiumDiscreteMockEnv().observation_space

        def reset(self, **kwargs):
            self.t = 0
            return np.zeros(4, dtype = np.float32), {}

        def step(self, action):
            self.t += 1
            return np.zeros(4, dtype = np.float32), 1.0, self.t >= self.term_at, False, {}

    bank = ActionBankInterceptor(np.array([[0, 0], [1, 1]], dtype = np.int64))
    vec = LatentActionWrapper([ShortDiscEnv(4), ShortDiscEnv(6)], bank, gamma = 1.0)
    stats = evaluate_actor(lambda obs: torch.zeros(obs.shape[0], dtype = torch.long), vec, episodes = 2)

    assert sorted(stats.lengths.tolist()) == [4.0, 6.0]
    assert sorted(stats.returns.tolist()) == [4.0, 6.0]

def test_evaluate_actor_rejects_np_bool_false_video_select(tmp_path):
    video_path = tmp_path / 'none.mp4'
    stats = evaluate_actor(
        zero_actor,
        GymnasiumMockEnv(),
        episodes = 2,
        max_steps = 2,
        video_path = str(video_path),
        video_select = lambda ep: np.bool_(False),
    )

    assert stats.videos == ()
    assert not video_path.exists()

def test_evaluate_actor_stop_on_success_best_prefers_succeeding_episode(tmp_path):
    class ShapingVsSuccessEnv(GymnasiumMockEnv):
        def __init__(self):
            super().__init__()
            self.ep = -1

        def reset(self, seed = None, **kwargs):
            self.ep += 1
            self.t = 0
            return super().reset(seed = seed, **kwargs)

        def step(self, action):
            self.t += 1
            if self.ep == 0:
                # high dense reward (20.0) but fails
                return self.obs(), 20.0, True, False, {'success': False}
            # lower reward (5.0) but succeeds!
            return self.obs(), 5.0, True, False, {'success': True}

        def render(self):
            # distinct color per episode so we can verify which video was saved
            val = 10 if self.ep == 0 else 240
            return np.full((16, 16, 3), val, dtype = np.uint8)

    import imageio.v2 as imageio

    video_path = tmp_path / 'best_succ.gif'
    stats = evaluate_actor(
        zero_actor,
        ShapingVsSuccessEnv(),
        episodes = 5,
        video_path = str(video_path),
        video_select = 'best',
        success_threshold = 'success',
        stop_on_success = True,
    )

    assert stats.num_episodes == 2
    assert video_path.exists()
    frames = imageio.mimread(video_path)
    # episode 1 (value ~240) must be saved, NOT episode 0 (value ~10)
    assert float(np.mean(frames[0])) > 200.

def test_evaluate_actor_dm_control_and_scalar_truncated_vec():
    from env_ssl_wrapper.mocks import DMControlMockEnv

    stats_dm = evaluate_actor(zero_actor, DMControlMockEnv(), episodes = 1, max_steps = 3)
    assert stats_dm.num_episodes == 1 and stats_dm.lengths.item() == 3.

    class ScalarTruncVecEnv:
        num_envs = 2
        is_vector = True

        def __init__(self):
            self.t = np.zeros(2, dtype = int)

        def reset(self, **kwargs):
            self.t = np.zeros(2, dtype = int)
            return np.zeros((2, 2)), {}

        def step(self, action):
            self.t += 1
            return np.zeros((2, 2)), np.ones(2), self.t >= np.array([2, 3]), False, {}

    stats_vec = evaluate_actor(zero_actor, ScalarTruncVecEnv(), episodes = 2)
    assert torch.allclose(stats_vec.lengths, torch.tensor([2., 3.]))
