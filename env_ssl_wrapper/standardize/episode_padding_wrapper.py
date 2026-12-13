from __future__ import annotations

from functools import partial

import numpy as np
import torch
from torch import is_tensor
from torch.utils._pytree import tree_map

from .helpers import (
    EnvWrapper,
    copy_leaf,
    copy_tree,
    dones_of,
    env_autoresets,
    exists,
    first_existing,
    is_vectorized,
    to_numpy
)

# helpers

def broadcast_mask(mask, x):
    if not is_tensor(x):
        return mask

    m = torch.as_tensor(mask, device = x.device, dtype = torch.bool)
    diff = x.ndim - m.ndim

    return m.reshape(*m.shape, *((1,) * diff)) if diff > 0 else m

def zero_mask(x, mask, fill_scalar = None):
    if is_tensor(x):
        if x.ndim == 0:
            if not bool(to_numpy(mask).any()):
                return x
            return torch.tensor(fill_scalar, device = x.device, dtype = x.dtype) if exists(fill_scalar) else torch.zeros_like(x)

        return torch.where(broadcast_mask(mask, x), torch.zeros_like(x), x)

    arr = np.asarray(x)

    if arr.ndim == 0:
        if exists(fill_scalar) and bool(np.asarray(mask).any()):
            return fill_scalar
        return x

    if arr.dtype.kind not in 'biufc':
        return x

    out = arr.copy()
    out[mask] = 0
    return out

def back_to_mask_type(dones, newly):
    if is_tensor(dones):
        return torch.as_tensor(newly, device = dones.device, dtype = torch.bool)
    return np.asarray(newly, dtype = bool)

def merge_final(current, value, mask):
    if is_tensor(current):
        value = torch.as_tensor(value, device = current.device, dtype = current.dtype)
        return torch.where(broadcast_mask(mask, current), value, current)

    curr = np.asarray(current)

    if curr.ndim == 0:
        return current

    out = curr.copy()
    out[mask] = to_numpy(value)[mask]
    return out

# class

class EpisodePaddingWrapper(EnvWrapper):
    priority = 10

    def __init__(self, env, pad_autoreset: bool = True):
        super().__init__(env)
        self.is_vector = is_vectorized(env)
        self.autoreset = env_autoresets(env)
        self.pad_autoreset = pad_autoreset
        self._last_obs = None
        self._is_done = None
        self._final_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        self._is_done = None
        self._final_obs = None
        return obs, info

    def reset_at(self, index: int, seed = None, **kwargs):
        from .seeding import reset_env_at, write_slot_obs

        out = reset_env_at(self.env, index, seed = seed, **kwargs)

        if not exists(out):
            return None

        obs, info = out

        if exists(self._last_obs):
            self._last_obs = write_slot_obs(copy_tree(self._last_obs), obs, index)

        if exists(self._is_done):
            self._is_done[index] = False

        return obs, info

    def step(self, action, **kwargs):
        obs, reward, terminated, truncated, info = self.env.step(action, **kwargs) if kwargs else self.env.step(action)
        raw_obs = obs

        if self.is_vector:
            info = info if isinstance(info, dict) else {}

            dones = dones_of(terminated, truncated)
            mask = to_numpy(dones).astype(bool)
            if mask.ndim > 1:
                mask = mask.any(axis = tuple(range(1, mask.ndim)))

            if not exists(self._is_done) or len(self._is_done) != len(mask):
                self._is_done = np.zeros(len(mask), dtype = bool)

            # autoreset envs revive every done slot, so each done is a new
            # terminal transition; non-autoreset slots stay done until reset

            newly = mask if self.autoreset else mask & ~self._is_done
            self._is_done |= mask
            done_mask = mask if self.autoreset else self._is_done

            if done_mask.any():
                assert exists(self._last_obs), 'environment needs reset before calling step. call env.reset() first'

                if newly.any():
                    final_val = first_existing(info, 'final_observation', 'final_obs')
                    value = final_val if exists(final_val) else self._last_obs

                    if not exists(self._final_obs):
                        self._final_obs = tree_map(copy_leaf, value)
                    else:
                        self._final_obs = tree_map(partial(merge_final, mask = newly), self._final_obs, value)

                # zero pad done slots — non-autoresetting envs stay frozen on the terminal transition,
                # while autoresetting envs already re-emit the true terminal obs (unless told to pad anyway)

                if not self.autoreset or self.pad_autoreset:
                    obs = tree_map(partial(zero_mask, mask = done_mask), obs)
                    stale_done = done_mask & ~newly
                    reward = zero_mask(reward, stale_done, fill_scalar = 0.0)
                    if 'success' in info and exists(info['success']):
                        info['success'] = zero_mask(info['success'], stale_done, fill_scalar = False)

                info['final_observation'] = self._final_obs
                info['_final_observation'] = back_to_mask_type(dones, done_mask)

        self._last_obs = raw_obs
        return obs, reward, terminated, truncated, info

    def step_at(self, indices, actions):
        from ..latent_action.helpers import _step_at_env, take_batch_indices, write_batch_indices
        from .helpers import env_num_envs

        obs, reward, terminated, truncated, info = _step_at_env(self.env, indices, actions)
        raw_obs = obs

        if self.is_vector:
            idx = np.asarray(indices, dtype = int)
            info = info if isinstance(info, dict) else {}

            dones = dones_of(terminated, truncated)
            mask = to_numpy(dones).astype(bool)
            if mask.ndim > 1:
                mask = mask.any(axis = tuple(range(1, mask.ndim)))

            n_total = env_num_envs(self.env)
            if not exists(self._is_done) or len(self._is_done) != n_total:
                self._is_done = np.zeros(n_total, dtype = bool)

            newly = mask if self.autoreset else mask & ~self._is_done[idx]
            self._is_done[idx] |= mask
            done_mask = mask if self.autoreset else self._is_done[idx]

            if done_mask.any():
                assert exists(self._last_obs), 'environment needs reset before calling step. call env.reset() first'

                if newly.any():
                    final_val = first_existing(info, 'final_observation', 'final_obs')
                    value = final_val if exists(final_val) else take_batch_indices(self._last_obs, idx)

                    if not exists(self._final_obs):
                        self._final_obs = copy_tree(self._last_obs)
                    self._final_obs = write_batch_indices(
                        self._final_obs,
                        idx[newly],
                        take_batch_indices(value, np.where(newly)[0]),
                    )

                if not self.autoreset or self.pad_autoreset:
                    obs = tree_map(partial(zero_mask, mask = done_mask), obs)
                    stale_done = done_mask & ~newly
                    reward = zero_mask(reward, stale_done, fill_scalar = 0.0)
                    if 'success' in info and exists(info['success']):
                        info['success'] = zero_mask(info['success'], stale_done, fill_scalar = False)

                info['final_observation'] = take_batch_indices(self._final_obs, idx)
                info['_final_observation'] = back_to_mask_type(dones, done_mask)

            if exists(self._last_obs):
                self._last_obs = write_batch_indices(copy_tree(self._last_obs), idx, raw_obs)

        return obs, reward, terminated, truncated, info
