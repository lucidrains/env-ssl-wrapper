from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import is_tensor

from env_ssl_wrapper import (
    ActionTransformWrapper,
    FlattenObsWrapper,
    ImageObservationWrapper,
    StandardizeWrapper,
    TensorWrapper,
    TimeLimitWrapper
)
from env_ssl_wrapper import compose_env

# standardize — 3-tuple step (old dm_env-style, no info)

class ThreeTupleEnv:
    def reset(self):
        return np.zeros(4), {}

    def step(self, action):
        return np.zeros(4), 1.0, False

def test_three_tuple_step():
    env = StandardizeWrapper(ThreeTupleEnv())
    obs, info = env.reset()
    assert isinstance(info, dict)

    obs, reward, terminated, truncated, info = env.step(np.zeros(4))
    assert not terminated
    assert not truncated
    assert isinstance(info, dict)

def test_seed_unsupported_env_raises():
    class NoSeedEnv:
        def reset(self):
            return np.zeros(4), {}

        def step(self, action):
            return np.zeros(4), 0.0, False, False, {}

    with pytest.raises(ValueError, match = 'cannot seed'):
        StandardizeWrapper(NoSeedEnv()).seed(0)

# tensor — integer observations become float32 (frozen lake-style discrete obs)

class IntObsEnv:
    def reset(self):
        return np.array([3], dtype = np.int64), {}

    def step(self, action):
        return np.array([2], dtype = np.int64), 1.0, False, False, {}

def test_int_obs_cast_to_float32():
    env = TensorWrapper(IntObsEnv(), device = 'cpu')
    obs, info = env.reset()
    assert obs.dtype == torch.float32
    assert obs.item() == 3.0

# flatten — edge cases: single-leaf dict, empty dict, non-array leaves

class DictEnv:
    is_vector = True

    def __init__(self, obs):
        self.obs = obs

    def reset(self):
        return self.obs, {}

    def step(self, action):
        return self.obs, 0.0, False, False, {}

def test_flatten_single_leaf_dict():
    env = FlattenObsWrapper(DictEnv(dict(state = np.zeros((2, 4)))))
    obs, info = env.reset()
    assert obs.shape == (2, 4)

def test_flatten_empty_dict_passthrough():
    obs = dict()
    env = FlattenObsWrapper(DictEnv(obs))
    out, info = env.reset()
    assert out == obs

def test_flatten_non_array_leaves_passthrough():
    # non-array leaves are dropped, array leaves still flatten
    obs = dict(name = 'cartpole', meta = np.zeros((2, 3)))
    env = FlattenObsWrapper(DictEnv(obs))
    out, info = env.reset()
    assert out.shape == (2, 3)

def test_flatten_scalar_leaves_batch_first():
    # blackjack-style tuple obs of scalars, after auto-batching
    obs = (np.array([15]), np.array([3]), np.array([0]))
    env = FlattenObsWrapper(DictEnv(obs))
    out, info = env.reset()
    assert out.shape == (1, 3)

# image — camera argument dispatched to the sim's convention

def test_image_camera_forwarded():
    from env_ssl_wrapper.mocks import FakePhysics

    physics = FakePhysics()
    recorded = {}

    def render(height, width, camera_id = None):
        recorded['camera_id'] = camera_id
        return np.zeros((height, width, 3), dtype = np.uint8)

    physics.render = render

    class Env:
        def reset(self):
            return np.zeros(4), {}

        def step(self, action):
            return np.zeros(4), 0.0, False, False, {}

    Env.physics = physics

    env = ImageObservationWrapper(Env(), image_size = (16, 16), camera = 2)
    env.reset()
    assert recorded['camera_id'] == 2

# action transform — vectorized batch rescale (batch-first dims)

def test_auto_rescale_vectorized_batch():
    from env_ssl_wrapper.mocks import GymnasiumMockEnv, Space

    class VecEnv(GymnasiumMockEnv):
        num_envs = 4
        is_vector = True

        @property
        def action_space(self):
            return Space((2,), -2., 2.)

    env = ActionTransformWrapper(VecEnv(), auto = True)
    env.step(torch.tensor([[0., 1.], [0.5, 0.5], [1., 0.], [0.25, 0.75]]))

    expected = torch.tensor([[-2., 2.], [0., 0.], [2., -2.], [-1., 1.]])
    assert torch.allclose(torch.from_numpy(env.unwrapped.last_action), expected)

# time limit — vectorized and single envs truncate at max_timesteps with the right flag

def test_time_limit_vectorized():
    from env_ssl_wrapper.mocks import AutoresetVectorMockEnv

    env = compose_env_for_time_limit(AutoresetVectorMockEnv(), 5)

    obs, info = env.reset()

    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(torch.randn(4, 2))
        if env.all_done:
            break

    assert (env.episode_lengths == 5).all()

def test_time_limit_single():
    from env_ssl_wrapper.mocks import GymnasiumMockEnv

    env = compose_env_for_time_limit(GymnasiumMockEnv(), 10)

    obs, info = env.reset()
    saw_truncated = False

    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(np.zeros((1, 2)))
        if truncated:
            saw_truncated = True
            assert 'final_observation' in info
        if env.all_done:
            break

    assert saw_truncated
    assert env.episode_lengths[0] == 10

def compose_env_for_time_limit(env, max_timesteps):
    from env_ssl_wrapper import compose_env
    return compose_env(
        TimeLimitWrapper(env, max_timesteps = max_timesteps),
        ('tensor', dict(device = 'cpu')),
        'done_tracker'
    )

# episode lengths emitted per step for variable-length sequence learning

def test_episode_lengths_in_info():
    from env_ssl_wrapper.mocks import AutoresetVectorMockEnv
    from env_ssl_wrapper import compose_env

    env = compose_env(
        AutoresetVectorMockEnv(),
        ('tensor', dict(device = 'cpu')),
        'done_tracker'
    )

    obs, info = env.reset()
    assert np.array_equal(info['episode_lengths'], np.zeros(4))

    done_at = None

    for step in range(100):
        obs, reward, terminated, truncated, info = env.step(torch.randn(4, 2))
        assert info['episode_lengths'].shape == (4,)

        if terminated.any():
            done_at = step + 1
            assert (info['episode_lengths'][terminated.numpy()] == done_at).all()
            break

    assert done_at is not None

# backwards compatibility — deprecated cast_float64_to_float32 kwarg still works

def test_tensor_deprecated_cast_kwarg():
    env = TensorWrapper(IntObsEnv(), device = 'cpu', cast_float64_to_float32 = False)
    obs, info = env.reset()
    assert obs.dtype == torch.int64  # casting disabled via the old kwarg name

# scalar (0-dim) actions pass through the auto-batch squeeze untouched,
# so discrete-style scalar actions keep flowing to the sim

def test_scalar_action_passthrough():
    from env_ssl_wrapper.mocks import GymnasiumDiscreteMockEnv
    from env_ssl_wrapper.auto_batched_wrapper import AutoBatchedWrapper

    env = AutoBatchedWrapper(GymnasiumDiscreteMockEnv())
    env.reset()

    for action in (torch.tensor(1), np.array(1), 1):
        env.step(action)

def test_scalar_action_full_pipeline():
    from env_ssl_wrapper.mocks import GymnasiumDiscreteMockEnv
    from env_ssl_wrapper import compose_env

    env = compose_env(GymnasiumDiscreteMockEnv(), 'auto_batch', ('tensor', dict(device = 'cpu')), 'done_tracker')
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(torch.tensor(1))
    assert env.unwrapped.last_action == 1

# time limit — never double-terminate: an env that terminates exactly at the
# cap must be flagged terminated, not truncated

class TermAtCapEnv:
    def __init__(self):
        self.t = 0

    def reset(self, **kwargs):
        self.t = 0
        return np.zeros(2), {}

    def step(self, action):
        self.t += 1
        done = self.t >= 40
        return np.zeros(2), 1.0, done, False, {}

def test_time_limit_no_double_truncate():
    env = compose_env(
        TimeLimitWrapper(TermAtCapEnv(), max_timesteps = 40),
        'auto_batch',
        ('tensor', dict(device = 'cpu')),
        'done_tracker'
    )

    obs, info = env.reset()
    saw_terminated = False

    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(np.zeros((1, 2)))
        if terminated:
            saw_terminated = True
            assert not truncated  # terminated at the cap, not truncated too
        if env.all_done:
            break

    assert saw_terminated
    assert env.episode_lengths[0] == 40

# done tracker — a done env's episode length freezes while others keep stepping

class StaggeredEnv:
    # 4 envs finishing at steps 10, 20, 30, 40
    num_envs = 4
    is_vector = True

    def __init__(self):
        self.per_env_max = np.array([10, 20, 30, 40])
        self.t = np.zeros(self.num_envs, dtype = int)

    def reset(self, **kwargs):
        self.t = np.zeros(self.num_envs, dtype = int)
        return np.zeros((4, 2)), {}

    def step(self, action):
        self.t += 1
        return np.zeros((4, 2)), np.ones(4), self.t >= self.per_env_max, np.zeros(4, dtype = bool), {}

def test_done_lengths_freeze_for_done_envs():
    from env_ssl_wrapper import compose_env

    env = compose_env(StaggeredEnv(), 'auto_batch', ('tensor', dict(device = 'cpu')), 'done_tracker')

    obs, info = env.reset()

    for _ in range(12):
        obs, reward, terminated, truncated, info = env.step(torch.randn(4, 2))

    # env 0 died at step 10; its length is frozen, the rest keep counting
    assert env.episode_lengths[0] == 10
    assert (env.episode_lengths[1:] == 12).all()

    while not env.all_done:
        obs, reward, terminated, truncated, info = env.step(torch.randn(4, 2))

    assert (env.episode_lengths == [10, 20, 30, 40]).all()

# standardize — truncation (not just termination) also surfaces final_observation

class TruncOnlyEnv:
    def reset(self, **kwargs):
        return np.zeros(2), {}

    def step(self, action):
        self.t = getattr(self, 't', 0) + 1
        return np.zeros(2), 1.0, False, self.t >= 40, {}

def test_final_observation_on_truncation():
    env = StandardizeWrapper(TruncOnlyEnv())
    env.reset()

    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(np.zeros(2))
        if truncated:
            assert 'final_observation' in info
            assert info['_final_observation'] is True
            break
    else:
        assert False, 'never truncated'

# image wrapper — refuses to clobber an existing 'image' key

def test_image_key_collision_raises():
    from env_ssl_wrapper.mocks import DMControlMockEnv

    class Env(DMControlMockEnv):
        def reset(self):
            return dict(image = np.zeros((1, 3, 8, 8)), state = self.obs()), {}

    with pytest.raises(ValueError, match = 'image'):
        ImageObservationWrapper(Env(), image_size = (16, 16)).reset()

# flatten — nested dicts flatten depth-first, string leaves dropped

def test_flatten_nested_dict():
    class NestedEnv:
        is_vector = True

        def reset(self):
            return dict(obs = dict(a = np.zeros((2, 3)), b = np.zeros((2, 2))), meta = 'x'), {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    env = FlattenObsWrapper(NestedEnv())
    out, info = env.reset()
    assert out.shape == (2, 5)

# flatten — final_observation in info follows the flattened stream, so the
# terminal obs stacks with the obs batch for SSL

def test_flatten_final_observation():
    class TerminalEnv:
        is_vector = True

        def reset(self, **kwargs):
            return dict(obs = np.zeros((1, 4)), goal = np.zeros((1, 3))), {}

        def step(self, action):
            return dict(obs = np.zeros((1, 4)), goal = np.zeros((1, 3))), 1.0, True, False, {
                'final_observation': dict(obs = np.ones((1, 4)), goal = np.ones((1, 3))),
                '_final_observation': True,
            }

    env = FlattenObsWrapper(TerminalEnv())
    obs, info = env.reset()
    assert obs.shape == (1, 7)

    obs, reward, terminated, truncated, info = env.step(dict(obs = np.zeros((1, 4)), goal = np.zeros((1, 3))))
    assert obs.shape == (1, 7)
    assert info['final_observation'].shape == (1, 7)
    assert np.array_equal(info['final_observation'], np.ones((1, 7)))

# flatten — unbatched dict obs (no auto_batch first) still flattens to a vector

def test_flatten_unbatched_dict():
    class DictEnv:
        def reset(self, **kwargs):
            return dict(obs = np.zeros(4), goal = np.zeros(3)), {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    env = FlattenObsWrapper(DictEnv())
    obs, info = env.reset()
    assert obs.shape == (4 + 3,)

def test_flatten_unbatched_equal_length_leaves():
    class SingleEnv:
        def reset(self, **kwargs):
            return dict(proprio = np.zeros(4), goal = np.zeros(4)), {}

        def step(self, action):
            return self.reset()[0], 0.0, False, False, {}

    env = FlattenObsWrapper(SingleEnv())
    obs, info = env.reset()
    assert obs.shape == (8,)

# and a full pipeline without auto_batch — done_tracker auto-batches the flat obs

def test_flatten_unbatched_full_pipeline():
    class DictEnv:
        def reset(self, **kwargs):
            return dict(obs = np.zeros(4), goal = np.zeros(3)), {}

        def step(self, action):
            return dict(obs = np.zeros(4), goal = np.zeros(3)), 1.0, False, False, {}

    env = compose_env(DictEnv(), 'flatten_obs', ('tensor', dict(device = 'cpu')), 'done_tracker')
    obs, info = env.reset()
    assert obs.shape == (1, 7)

    obs, reward, terminated, truncated, info = env.step(torch.zeros(1, 2))
    assert obs.shape == (1, 7)
    assert env.num_envs == 1

# tensor — bool observations are never cast to float (mask-type obs survive)

class BoolObsEnv:
    def reset(self):
        return np.array([True, False]), {}

    def step(self, action):
        return np.array([False]), 1.0, False, False, {}

def test_bool_obs_preserved():
    env = TensorWrapper(BoolObsEnv(), device = 'cpu')
    obs, info = env.reset()
    assert obs.dtype == torch.bool

# time limit — timers reset between episodes; a second episode still caps

def test_time_limit_timer_resets_across_episodes():
    from env_ssl_wrapper.mocks import GymnasiumMockEnv

    env = compose_env(
        TimeLimitWrapper(GymnasiumMockEnv(), max_timesteps = 5),
        'auto_batch',
        ('tensor', dict(device = 'cpu')),
        'done_tracker'
    )

    obs, info = env.reset()
    first_episode = 0

    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(np.zeros((1, 2)))
        if env.all_done:
            first_episode = env.episode_lengths[0]
            break

    assert first_episode == 5

    obs, info = env.reset()
    saw_truncated = False

    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(np.zeros((1, 2)))
        if truncated:
            saw_truncated = True
        if env.all_done:
            break

    assert saw_truncated
    assert env.episode_lengths[0] == 5

# time limit — the timer re-sizes when reset returns a different batch size

class ResizeTimeLimitEnv:
    is_vector = True
    num_envs = 4

    def __init__(self):
        self.batch = 4

    def reset(self, **kwargs):
        return np.zeros((self.batch, 2)), {}

    def step(self, action):
        return (
            np.zeros((self.batch, 2)), np.ones(self.batch),
            np.zeros(self.batch, dtype = bool), np.zeros(self.batch, dtype = bool), {}
        )

def test_time_limit_batch_size_change_on_reset():
    env = TimeLimitWrapper(ResizeTimeLimitEnv(), max_timesteps = 10)
    env.reset()

    env.env.batch = 2
    env.reset()

    obs, reward, terminated, truncated, info = env.step(np.zeros((2, 2)))
    assert truncated.shape == (2,)

# action transform — scalar (0-dim) float actions flow through auto rescaling,
# for Box(shape = (), ...) scalar action spaces

class ScalarActionSpaceEnv:
    def reset(self, **kwargs):
        return np.zeros(2), {}

    def step(self, action):
        self.last_action = action
        return np.zeros(2), 1.0, False, False, {}

def test_auto_rescale_scalar_action():
    env = ScalarActionSpaceEnv()
    env.action_space = type('ScalarBox', (), dict(low = np.array(-2.), high = np.array(2.)))()

    env = ActionTransformWrapper(env, auto = True)

    env.reset()
    env.step(torch.tensor(0.5))
    assert env.last_action.shape == ()
    assert env.last_action == 0.0

    env.reset()
    env.step(np.array(1.0))
    assert env.last_action.shape == ()
    assert env.last_action == 2.0

# standardize — legacy sims returning 0/1 integer dones must not surface a
# phantom truncated flag alongside termination

class IntDoneEnv:
    def reset(self):
        return np.zeros(2), {}

    def step(self, action):
        return np.zeros(2), 1.0, 1

def test_int_done_not_truncated():
    env = StandardizeWrapper(IntDoneEnv())
    env.reset()

    obs, reward, terminated, truncated, info = env.step(np.zeros(2))
    assert terminated
    assert not truncated

# wrapper base class — everything not defined on the wrapper delegates to the
# env, but private attributes never leak (wrappers hold their own state)

def test_wrapper_delegation_and_private_guard():
    from env_ssl_wrapper.mocks import GymnasiumMockEnv

    env = StandardizeWrapper(GymnasiumMockEnv())

    # public attrs delegate to the underlying env
    assert env.max_steps == 40
    assert env.unwrapped is env.env

    # private attrs are never delegated — they belong to the wrapper itself
    assert not hasattr(env, '_nonsense_private')

    with pytest.raises(AttributeError):
        env._nonsense_private

# is_vectorized sees through wrapper chains

def test_is_vectorized_wrapped_envs():
    from env_ssl_wrapper.helpers import is_vectorized
    from env_ssl_wrapper.mocks import GymnasiumMockEnv, IsaacMockEnv, RobosuiteMockEnv

    assert not is_vectorized(StandardizeWrapper(RobosuiteMockEnv()))
    assert not is_vectorized(TensorWrapper(GymnasiumMockEnv()))
    assert is_vectorized(StandardizeWrapper(IsaacMockEnv()))
    assert is_vectorized(StandardizeWrapper(TensorWrapper(IsaacMockEnv())))

# zero_mask — scalar rewards collapse to the fill when any slot is masked

def test_zero_mask_scalar_fill():
    from env_ssl_wrapper.episode_padding_wrapper import zero_mask

    mask = np.array([True, False])
    assert zero_mask(1.0, mask) == 1.0  # no fill_scalar -> untouched
    assert zero_mask(1.0, mask, fill_scalar = 0.0) == 0.0
    assert zero_mask(1.0, np.array([False, False]), fill_scalar = 0.0) == 1.0

# done_tracker — 0-d tensors handled without raising TypeError on len()

def test_done_tracker_zero_d_tensor():
    from env_ssl_wrapper import DoneTrackerWrapper

    class ZeroDTensorVecEnv:
        is_vector = True
        num_envs = 1

        def reset(self, **kwargs):
            return torch.tensor(1.0), {}

        def step(self, action):
            return torch.tensor(1.0), 1.0, False, False, {}

    env = DoneTrackerWrapper(ZeroDTensorVecEnv())
    obs, info = env.reset()
    assert torch.equal(obs, torch.tensor(1.0))
    obs, rew, term, trunc, info = env.step(0)
    assert not term

# new edge cases

def test_evaluate_actor_wrapper_chain_without_tensor_wrapper():
    import gymnasium as gym
    from env_ssl_wrapper import evaluate_actor
    env = TimeLimitWrapper(gym.make('CartPole-v1'), 20)
    stats = evaluate_actor(lambda obs: torch.tensor([[1.0, 0.0]]), env, episodes = 1)
    assert stats.num_episodes == 1

def test_action_chunk_wrapper_without_tensor_wrapper():
    import gymnasium as gym
    from env_ssl_wrapper import ActionChunkWrapper
    env = ActionChunkWrapper(TimeLimitWrapper(gym.make('CartPole-v1'), 20), chunk_len = 2)
    env.reset()
    obs, rew, term, trunc, info = env.step(torch.tensor([[0, 1]]))
    assert info['chunk_length'] == 2

def test_multiprocessing_vec_env_torch_actions():
    from env_ssl_wrapper import MultiprocessingVecEnv
    with MultiprocessingVecEnv('CartPole-v1', num_envs = 2) as env:
        env.reset()
        obs, reward, term, trunc, info = env.step(torch.tensor([0, 1]))
        assert len(reward) == 2

def test_multiprocessing_vec_env_trailing_dim_discrete_actions():
    from env_ssl_wrapper import MultiprocessingVecEnv
    with MultiprocessingVecEnv('CartPole-v1', num_envs = 2) as env:
        env.reset()
        obs, reward, term, trunc, info = env.step(np.array([[0], [1]]))
        assert len(reward) == 2

def test_space_dim_dictionary_of_spaces():
    from env_ssl_wrapper.standardize.spaces import space_dim, InferredSpace
    space = {'a': InferredSpace((4,)), 'b': InferredSpace((2,))}
    assert space_dim(space) == 6

def test_memory_trace_string_in_observation_dict():
    from env_ssl_wrapper import MemoryTraceWrapper
    class StringObsEnv:
        def reset(self, **kwargs):
            return {'state': torch.zeros(4), 'task': 'pick up red cup'}, {}
        def step(self, action):
            return {'state': torch.zeros(4), 'task': 'pick up red cup'}, 1.0, False, False, {}

    env = MemoryTraceWrapper(StringObsEnv(), lambdas = 0.9)
    obs, _ = env.reset()
    assert 'task' in obs and obs['task'] == 'pick up red cup'
    assert 'state_trace' in obs

def test_flatten_obs_mixed_tensor_and_numpy():
    class MixedEnv:
        def reset(self, **kwargs):
            return {'tensor': torch.zeros(2), 'numpy': np.zeros(3)}, {}
        def step(self, action):
            return {'tensor': torch.zeros(2), 'numpy': np.zeros(3)}, 1.0, False, False, {}

    env = FlattenObsWrapper(MixedEnv())
    obs, _ = env.reset()
    assert is_tensor(obs)
    assert obs.shape == (5,)

def test_compose_env_flatten_obs_and_memory_trace_order():
    import gymnasium as gym
    env = compose_env(gym.make('CartPole-v1'), 'flatten_obs', ('memory_trace', dict(lambdas = (0.9, 0.99))))
    obs, _ = env.reset()
    assert is_tensor(obs)
    assert not isinstance(obs, dict)

def test_flatten_obs_skips_string_arrays():
    class StringArrayEnv:
        def reset(self, **kwargs):
            return {'vec': np.array([1.0, 2.0]), 'task': np.array(['pick', 'place'])}, {}

        def step(self, action):
            return self.reset()

    env = FlattenObsWrapper(StringArrayEnv())
    obs, _ = env.reset()

    assert np.allclose(obs, [1.0, 2.0])

def test_pytree_any_true_and_zero_like():
    from env_ssl_wrapper.standardize.helpers import any_true, zero_like

    dones_dict = {'agent_0': False, 'agent_1': torch.tensor([False, True])}
    assert any_true(dones_dict)

    all_false_dict = {'agent_0': False, 'agent_1': torch.tensor([False, False])}
    assert not any_true(all_false_dict)

    zeros = zero_like(dones_dict)
    assert zeros['agent_0'] is False
    assert (zeros['agent_1'] == 0).all() and zeros['agent_1'].dtype == torch.bool

def test_pytree_split_actions():
    from env_ssl_wrapper.standardize.vector import split_actions, _split_actions

    nested_actions = {
        'arm': np.zeros((3, 4)),
        'gripper': (np.ones((3, 1)), np.zeros((3, 2)))
    }
    split = split_actions(nested_actions, 3)
    assert len(split) == 3
    for i in range(3):
        assert split[i]['arm'].shape == (4,)
        assert split[i]['gripper'][0].shape == (1,)
        assert split[i]['gripper'][1].shape == (2,)

    assert _split_actions is split_actions

def test_evaluate_actor_dict_action():
    from env_ssl_wrapper import evaluate_actor
    from env_ssl_wrapper.mocks import GymnasiumMockEnv

    class DictActionEnv(GymnasiumMockEnv):
        def step(self, action):
            assert isinstance(action, dict) and 'a' in action and 'b' in action
            return super().step(np.concatenate([action['a'], action['b']]))

    def dict_actor(obs):
        return {'a': torch.zeros(1, 1), 'b': torch.zeros(1, 1)}

    stats = evaluate_actor(dict_actor, DictActionEnv(), episodes = 1)
    assert stats.num_episodes == 1

def test_time_limit_integer_and_float_dones():
    class NumericDoneEnv:
        def __init__(self, dtype):
            self.dtype = dtype

        def reset(self, **kwargs):
            self.t = 0
            return np.zeros((2, 2), dtype = np.float32), {}

        def step(self, action):
            self.t += 1
            # slot 0 terminates natively at step 2; slot 1 reaches max_episode_steps = 2
            term = np.array([1 if self.t >= 2 else 0, 0], dtype = self.dtype)
            trunc = np.zeros(2, dtype = self.dtype)
            return np.zeros((2, 2), dtype = np.float32), np.ones(2), term, trunc, {}

    for dtype in (np.int64, np.float32):
        env = TimeLimitWrapper(NumericDoneEnv(dtype), max_timesteps = 2)
        env.reset()

        _, _, term, trunc, _ = env.step(None)
        assert np.array_equal(np.asarray(term, dtype = bool), [False, False])
        assert np.array_equal(np.asarray(trunc, dtype = bool), [False, False])

        _, _, term, trunc, _ = env.step(None)
        assert np.array_equal(np.asarray(term, dtype = bool), [True, False])
        assert np.array_equal(np.asarray(trunc, dtype = bool), [False, True])

def test_wrapper_adapter_render_delegates_to_inner_adapter():
    from env_ssl_wrapper import ActionTransformWrapper, get_adapter
    from env_ssl_wrapper.mocks import PyBulletMockEnv

    # wrapping a simulator should still use its adapter's render path (not bypass via __getattr__)
    env = ActionTransformWrapper(PyBulletMockEnv())
    frame = get_adapter(env).render(32, 32)
    assert frame is not None and frame.shape == (32, 32, 3)

    # wrapping a gym env without render_mode should return None cleanly
    import gymnasium as gym
    no_render = ActionTransformWrapper(gym.make('CartPole-v1'))
    assert get_adapter(no_render).render(32, 32) is None
    no_render.close()

def test_episode_padding_reset_at_no_in_place_aliasing():
    from env_ssl_wrapper import EpisodePaddingWrapper, reset_env_at

    class SlotVecEnv:
        num_envs = 2
        is_vector = True

        def reset(self, **kwargs):
            return torch.tensor([[1., 1.], [2., 2.]]), {}

        def reset_at(self, index, *, seed = None, options = None):
            return torch.tensor([9., 9.]), {}

        def step(self, action):
            return torch.tensor([[3., 3.], [4., 4.]]), torch.ones(2), torch.zeros(2, dtype = torch.bool), torch.zeros(2, dtype = torch.bool), {}

    env = EpisodePaddingWrapper(SlotVecEnv())
    obs0, _ = env.reset()
    snap = obs0.clone()

    reset_env_at(env, 0)
    assert torch.equal(obs0, snap)

# additional edge cases

def test_maybe_transform_final_observation_aliases_called_once_and_skips_none():
    from env_ssl_wrapper import has_final_observation, maybe_transform_final_observation

    calls = 0
    def transform(x):
        nonlocal calls
        calls += 1
        return x * 2

    val = torch.tensor([1., 2.])
    info = dict(final_observation = val, final_obs = val)
    maybe_transform_final_observation(info, transform)

    assert calls == 1
    assert info['final_observation'] is info['final_obs']
    assert torch.equal(info['final_observation'], torch.tensor([2., 4.]))

    none_info = dict(final_observation = None)
    assert not has_final_observation(none_info)
    maybe_transform_final_observation(none_info, transform)
    assert calls == 1

def test_unpack_vector_observations_preserves_batched_tuple_obs():
    from env_ssl_wrapper.standardize.helpers import mark_terminal_obs

    obs_diff = (np.ones((4, 3)), np.ones((4, 5)))
    info_diff = dict(final_observation = (np.full((4, 3), 2.), np.full((4, 5), 3.)))
    mark_terminal_obs(info_diff, obs_diff, np.array([True, False, False, False]), is_vector = True)
    assert isinstance(info_diff['final_observation'], tuple)
    assert info_diff['final_observation'][0].shape == (4, 3)
    assert info_diff['final_observation'][1].shape == (4, 5)

    obs_same = (np.ones((4, 3)), np.ones((4, 3)))
    info_same = dict(final_observation = (np.full((4, 3), 2.), np.full((4, 3), 3.)))
    mark_terminal_obs(info_same, obs_same, np.array([True, False, False, False]), is_vector = True)
    assert isinstance(info_same['final_observation'], tuple)
    assert info_same['final_observation'][0].shape == (4, 3)

def test_get_batch_size_skips_leading_string_leaves():
    from env_ssl_wrapper.standardize.helpers import get_batch_size

    obs = dict(instruction = 'pick block', state = torch.zeros(4, 8))
    assert get_batch_size(obs) == 4
    assert get_batch_size(dict(instruction = 'only text')) is None

def test_dones_of_float_and_mixed_types():
    from env_ssl_wrapper.standardize.helpers import dones_of

    res_t = dones_of(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 0.0]))
    assert is_tensor(res_t) and res_t.dtype == torch.bool and res_t.tolist() == [True, False]

    res_np = dones_of(np.array([1.0, 0.0], dtype = np.float32), np.array([0.0, 1.0], dtype = np.float32))
    assert res_np.dtype == bool and res_np.tolist() == [True, True]

    assert dones_of(1.0, 0.0) is True
    assert dones_of(0.0, 0.0) is False

def test_bfloat16_and_string_arrays_in_tensor_wrapper():
    from env_ssl_wrapper.standardize.helpers import to_numpy

    bf16 = torch.tensor([1.5, -2.0], dtype = torch.bfloat16)
    assert np.allclose(to_numpy(bf16), [1.5, -2.0])

    class MixedStringArrayEnv:
        def reset(self, **kwargs):
            return dict(vec = np.array([1., 2.], dtype = np.float32), labels = np.array(['a', 'b'])), {}

        def step(self, action):
            self.last_action = action
            return self.reset()[0], 1.0, False, False, {}

    env = TensorWrapper(MixedStringArrayEnv(), device = 'cpu')
    obs, _ = env.reset()
    assert is_tensor(obs['vec'])
    assert isinstance(obs['labels'], np.ndarray) and obs['labels'].dtype.kind == 'U'

    env.step(torch.tensor([0.5, -0.5], dtype = torch.bfloat16))
    assert np.allclose(env.env.last_action, [0.5, -0.5])

def test_action_transform_python_float_scalar_and_degenerate_guards():
    env = ScalarActionSpaceEnv()
    env.action_space = type('ScalarBox', (), dict(low = np.array(-2.), high = np.array(2.)))()

    wrapped = ActionTransformWrapper(env, auto = True)
    wrapped.reset()
    wrapped.step(0.75)
    assert isinstance(env.last_action, float) and env.last_action == pytest.approx(1.0)

    with pytest.raises(AssertionError):
        ActionTransformWrapper(env, auto = True, from_range = (1.0, 1.0))

    with pytest.raises(AssertionError):
        ActionTransformWrapper(env, clip = (2.0, -2.0))

def test_time_limit_column_done_mask_and_invalid_max_timesteps():
    with pytest.raises(AssertionError):
        TimeLimitWrapper(ScalarActionSpaceEnv(), max_timesteps = 0)

    class ColDoneVecEnv:
        num_envs = 3
        is_vector = True

        def reset(self, **kwargs):
            return torch.zeros(3, 2), {}

        def step(self, action):
            return (
                torch.zeros(3, 2),
                torch.ones(3),
                torch.zeros((3, 1), dtype = torch.bool),
                torch.zeros((3, 1), dtype = torch.bool),
                {},
            )

    env = TimeLimitWrapper(ColDoneVecEnv(), max_timesteps = 2)
    env.reset()
    _, _, _, trunc1, _ = env.step(None)
    assert trunc1.shape == (3, 1) and not trunc1.any()
    _, _, _, trunc2, _ = env.step(None)
    assert trunc2.shape == (3, 1) and trunc2.all()

def test_image_wrapper_grayscale_none_final_obs_and_bicubic_uint8_no_wrap():
    from env_ssl_wrapper.standardize.image_wrapper import process_image

    class GrayEnv:
        render_mode = 'rgb_array'

        def reset(self, **kwargs):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 1.0, True, False, {'final_observation': None}

        def render(self):
            return np.full((16, 16), 255, dtype = np.uint8)

    env = ImageObservationWrapper(GrayEnv(), image_size = (8, 8))
    obs, _ = env.reset()
    assert obs['image'].shape == (1, 8, 8)
    _, _, _, _, info = env.step(None)
    assert info['final_observation'] is None

    # high-contrast edge with bicubic + normalize=False must never wrap uint8 modulo 256
    checker = torch.zeros(1, 3, 8, 8, dtype = torch.uint8)
    checker[:, :, :, 4:] = 255
    resized = process_image(checker, image_size = (16, 16), mode = 'bicubic', normalize = False)
    assert resized.dtype == torch.uint8
    assert resized[:, :, :, 0].max().item() == 0
    assert resized[:, :, :, -1].min().item() == 255

def test_find_success_probe_walks_intermediate_wrappers():
    from env_ssl_wrapper.standardize.helpers import EnvWrapper, find_success_probe

    class BaseEnv:
        def reset(self):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 0.0, False, False, {}

    class MidSuccessWrapper(EnvWrapper):
        def check_success(self):
            return True

    class OuterWrapper(EnvWrapper):
        pass

    probe = find_success_probe(OuterWrapper(MidSuccessWrapper(BaseEnv())))
    assert callable(probe) and probe() is True

def test_sparse_object_array_success_and_merge_infos():
    from env_ssl_wrapper import maybe_get_success
    from env_ssl_wrapper.standardize.vector import merge_infos

    info = dict(
        is_success = np.array([True, None], dtype = object),
        _is_success = np.array([True, False], dtype = bool),
    )
    succ = maybe_get_success(info, is_vector = True)
    assert succ is not None and succ.dtype == bool and succ.tolist() == [True, False]

    merged = merge_infos([{'success': True}, {'success': None}])
    assert merged['success'].dtype == bool and merged['success'].tolist() == [True, False]

def test_multiprocessing_vec_env_legacy_seedless_reset_and_double_close():
    from env_ssl_wrapper import MultiprocessingVecEnv
    from env_ssl_wrapper.mocks import LegacyGymMockEnv

    env = MultiprocessingVecEnv(LegacyGymMockEnv, num_envs = 1, seed = 0)
    obs, _ = env.reset(seed = 5)
    assert obs.shape == (1, 4)
    slot_obs, _ = env.reset_at(0, seed = 7)
    assert slot_obs.shape == (4,)

    # double close must be idempotent
    env.close()
    env.close()
