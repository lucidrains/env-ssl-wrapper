from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import einx
import numpy as np
import torch
from einops import rearrange, reduce
from torch import Tensor, is_tensor
from torch.nn.functional import pad
from torch_einops_utils.shape import size

from .standardize.helpers import (
    EnvWrapper,
    any_true,
    copy_leaf,
    copy_tree,
    default,
    dones_of,
    env_action_space,
    env_takes_torch,
    get_attr,
    is_vectorized,
    normalize_reset_out,
    normalize_step_out,
    stack_trees,
    to_numpy,
)

# helpers

def stack_steps(steps):
    return stack_trees(steps, axis = -1)

def chunk_steps(actions):
    return rearrange(actions, 'b t ... -> t b ...')

# critic-side sliding action chunks
#
# actions: (..., time, action_dim)
# at step t the chunk is actions[t : t + chunk_len], right padded at episode end
# action_mask says which slots are real; valid says whether the whole chunk fits

class ActionChunks(NamedTuple):
    actions: Tensor       # (..., time, chunk_len * action_dim), or (..., time, chunk_len, action_dim)
    action_mask: Tensor   # (..., time, chunk_len) - False for right padding
    valid: Tensor         # (..., time) - True only when the whole chunk fits
    chunk_len: int
    action_dim: int

    @property
    def time(self):
        return size(self.action_mask, '... t k -> t')

def make_action_chunks(
    actions: Tensor,
    chunk_len: int,
    lens: Tensor | int | None = None,
    pad_value: float = 0.,
    flatten: bool = True
) -> ActionChunks:
    assert actions.ndim >= 2, 'actions must be (..., time, action_dim)'
    assert chunk_len >= 1, f'chunk_len must be at least 1, got {chunk_len}'

    time = size(actions, '... t d -> t')
    action_dim = size(actions, '... t d -> d')
    batch_shape = actions.shape[:-2]

    assert time >= 1, 'actions must have at least one time step'

    device = actions.device

    lens = torch.as_tensor(default(lens, time), device = device, dtype = torch.long)
    lens = torch.broadcast_to(lens, batch_shape).clamp(min = 0, max = time)

    # right-pad the action stream, then take every length-chunk_len window

    padded = pad(actions, (0, 0, 0, chunk_len - 1), value = pad_value)
    chunks = rearrange(padded.unfold(dimension = -2, size = chunk_len, step = 1), '... t d k -> ... t k d')

    steps = torch.arange(time, device = device)
    offsets = torch.arange(chunk_len, device = device)
    times = einx.add('t, k -> t k', steps, offsets)

    action_mask = einx.less('t k, ... -> ... t k', times, lens)
    valid = einx.less('t, ... -> ... t', steps + chunk_len - 1, lens)

    chunks = einx.where('... t k, ... t k d, -> ... t k d', action_mask, chunks, actions.new_full((), pad_value))

    if flatten:
        chunks = rearrange(chunks, '... t k d -> ... t (k d)')

    return ActionChunks(chunks, action_mask, valid, chunk_len, action_dim)

# per-env-step trace of one chunk
# next_observations are s_{t+1} .. s_{t+L}; prepend the decision obs to get s_t .. s_{t+L}

@dataclass(frozen = True)
class ChunkTrace:
    next_observations: Any   # (..., L, *obs_shape)
    actions: Any             # (..., L, *action_shape) - only executed actions
    action_mask: Any         # (..., L) - True for executed actions, False for padding
    rewards: Any             # (..., L)
    terminated: Any          # (..., L)
    truncated: Any           # (..., L)
    dones: Any               # (..., L)
    infos: tuple             # length L, one raw info dict per env step
    chunk_len: int           # requested chunk length
    executed_len: int        # number of real env steps

    def __len__(self):
        return self.executed_len

    @property
    def is_full(self):
        # a full chunk is required for ChronoSRL's chunked critic training
        return self.executed_len == self.chunk_len

    def padded_actions(self, fill = 0.):
        # right-pad the executed actions to chunk_len; the mask says which slots are real
        actions, mask = self.actions, self.action_mask
        is_batched = mask.ndim == 2
        shape = (actions.shape[0], self.chunk_len, *actions.shape[2:]) if is_batched else (self.chunk_len, *actions.shape[1:])

        if is_tensor(actions):
            padded = actions.new_full(shape, fill)
        elif isinstance(actions, np.ndarray):
            padded = np.full(shape, fill, dtype = actions.dtype)
        else:
            raise TypeError(f'padded_actions expects an array or tensor, got {type(actions).__name__}')

        if is_batched:
            padded[:, :self.executed_len] = actions
        else:
            padded[:self.executed_len] = actions

        return padded, mask

# wrapper

class ActionChunkWrapper(EnvWrapper):
    """
    Open-loop action chunking - executes a chunk of actions in one step,
    temporally compressing the environment by the chunk length.

    action chunks are shaped (num_envs, chunk_len, *action_shape), with the
    num_envs axis optional for single envs (AsyncVectorEnv workers drop it)

    trace_steps = True keeps the chunk-level step API but adds info['chunk_trace']
    with the per-env-step observations, actions, rewards, and done flags
    """

    priority = 100

    def __init__(
        self,
        env,
        chunk_len: int,
        gamma: float = 1.,
        discount: float | None = None,
        reward_mode: str = 'sum',
        trace_steps: bool = False
    ):
        super().__init__(env)

        gamma = default(discount, gamma)
        assert chunk_len >= 1, f'chunk_len must be at least 1, got {chunk_len}'
        assert 0. <= gamma <= 1., f'gamma must be between 0 and 1, got {gamma}'
        assert reward_mode in ('sum', 'mean', 'last', 'chunk'), f'unknown reward_mode {reward_mode!r}'

        self.chunk_len = chunk_len
        self.gamma = float(gamma)
        self.reward_mode = reward_mode
        self.trace_steps = trace_steps

        # vectorized gym envs expose a batched action space - the single env space defines the chunk layout

        action_space = env_action_space(env)
        self.action_shape = tuple(get_attr(action_space, 'shape', ()) or ())

        self.expects_batch = is_vectorized(env)
        self.convert_in = not env_takes_torch(env)

    @property
    def chunk_action_shape(self):
        return (self.chunk_len, *self.action_shape)

    def _normalize_chunk(self, actions):
        # canonicalize to (num_envs, chunk_len, *action_shape); the num_envs axis
        # is optional for single envs, and may be omitted entirely when chunk_len == 1

        action_shape = self.action_shape
        chunk_len = self.chunk_len
        num_leading = actions.ndim - len(action_shape)

        assert num_leading >= 0 and actions.shape[num_leading:] == action_shape, (
            f'expected trailing action shape {action_shape}, got {tuple(actions.shape)}'
        )

        leading = actions.shape[:num_leading]

        if chunk_len == 1 and num_leading < 2:
            actions = rearrange(actions, '... -> 1 1 ...') if num_leading == 0 else rearrange(actions, 'b ... -> b 1 ...')
        elif num_leading == 1 and not self.expects_batch:
            assert leading[0] == chunk_len, f'expected chunk length {chunk_len}, got {leading[0]}'
            actions = rearrange(actions, '... -> 1 ...')
        else:
            assert num_leading == 2 and leading[1] == chunk_len, (
                f'action chunks must be shaped (num_envs, chunk_len, *action_shape) or (chunk_len, *action_shape), got {tuple(actions.shape)}'
            )

        assert self.expects_batch or actions.shape[0] == 1, 'single env takes one action chunk at a time'
        return actions

    def _aggregate_rewards(self, rewards, executed_len: int):
        if self.reward_mode == 'chunk':
            return rewards

        if self.reward_mode == 'last':
            return rewards[..., -1]

        if self.reward_mode == 'mean':
            if is_tensor(rewards) and not rewards.is_floating_point():
                rewards = rewards.float()
            return reduce(rewards, '... k -> ...', 'mean')

        if self.gamma != 1.:
            if is_tensor(rewards):
                dtype = rewards.dtype if rewards.is_floating_point() else torch.float32
                discounts = (self.gamma ** torch.arange(executed_len, device = rewards.device)).to(dtype = dtype)
            else:
                dtype = rewards.dtype if np.issubdtype(rewards.dtype, np.floating) else np.float32
                discounts = (self.gamma ** np.arange(executed_len)).astype(dtype)

            return reduce(rewards * discounts, '... k -> ...', 'sum')

        return reduce(rewards, '... k -> ...', 'sum')

    def _build_trace(self, actions, recorded, executed_len: int) -> ChunkTrace:
        # obs / actions get an explicit time axis: (L, ...) for single envs,
        # (num_envs, L, ...) for batched envs; scalar signals keep time last

        time_axis = 1 if self.expects_batch else 0
        num_envs = size(actions, 'b ... -> b') if is_tensor(actions) else actions.shape[0]
        mask_shape = (num_envs, self.chunk_len) if self.expects_batch else (self.chunk_len,)
        action_mask = actions.new_zeros(mask_shape, dtype = torch.bool) if is_tensor(actions) else np.zeros(mask_shape, dtype = bool)

        if self.expects_batch:
            action_mask[:, :executed_len] = True
        else:
            action_mask[:executed_len] = True

        obs_steps, act_steps, rew_steps, term_steps, trunc_steps, done_steps, info_steps = recorded

        return ChunkTrace(
            next_observations = stack_trees(obs_steps, axis = time_axis),
            actions = stack_trees(act_steps, axis = time_axis),
            action_mask = action_mask,
            rewards = stack_trees(rew_steps, axis = -1),
            terminated = stack_trees(term_steps, axis = -1),
            truncated = stack_trees(trunc_steps, axis = -1),
            dones = stack_trees(done_steps, axis = -1),
            infos = tuple(info_steps),
            chunk_len = self.chunk_len,
            executed_len = executed_len,
        )

    def reset(self, **kwargs):
        return normalize_reset_out(self.env.reset(**kwargs))

    def step(self, actions):
        if isinstance(actions, dict):
            raise NotImplementedError('action chunking does not support dict actions yet')

        if not (is_tensor(actions) or isinstance(actions, np.ndarray)):
            actions = np.asarray(actions)

        # raw simulators only understand numpy — wrapper chains and torch-native sims take torch

        if is_tensor(actions) and self.convert_in:
            actions = to_numpy(actions)

        actions = self._normalize_chunk(actions)

        rewards = []
        recorded = tuple([] for _ in range(7)) if self.trace_steps else None
        out = None

        for action in chunk_steps(actions):
            if not self.expects_batch:
                action = rearrange(action, '1 ... -> ...')

            out = normalize_step_out(self.env.step(action))
            step_obs, raw_reward, step_term, step_trunc, step_info = out
            step_reward = copy_leaf(raw_reward)
            step_done = dones_of(step_term, step_trunc)
            rewards.append(step_reward)

            if self.trace_steps:
                for buf, val in zip(
                    recorded,
                    (
                        copy_tree(step_obs),
                        copy_tree(action),
                        step_reward,
                        copy_leaf(step_term),
                        copy_leaf(step_trunc),
                        copy_tree(step_done),
                        copy_tree(step_info),
                    ),
                ):
                    buf.append(val)

            if any_true(step_done):
                break

        obs, _, terminated, truncated, info = out

        executed_len = len(rewards)
        rewards = stack_steps(rewards)
        reward = self._aggregate_rewards(rewards, executed_len)

        info = dict(info) if isinstance(info, dict) else {}
        info['chunk_length'] = executed_len
        info['chunk_rewards'] = rewards
        info['discount'] = self.gamma ** executed_len

        if self.trace_steps:
            info['chunk_trace'] = self._build_trace(actions, recorded, executed_len)

        return obs, reward, terminated, truncated, info
