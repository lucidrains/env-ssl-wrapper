from __future__ import annotations

import numpy as np
import torch
from torch import is_tensor

from .helpers import (
    EnvWrapper,
    collapse_done_mask,
    dones_of,
    env_num_envs,
    exists,
    get_batch_size,
    is_vectorized,
    mark_terminal_obs,
    normalize_reset_out,
    normalize_step_out,
)

def back_to_like(t, numpy_arr):
    # preserve scalar / ndim / tensor-device contract of the inner env's truncated flag

    if is_tensor(t) or isinstance(t, np.ndarray):
        res = torch.from_numpy(numpy_arr).to(t.device) if is_tensor(t) else numpy_arr
        if t.ndim == 0:
            return res.squeeze()
        same_numel = (res.numel() == t.numel()) if is_tensor(t) else (res.size == t.size)
        return res.reshape(t.shape) if (res.shape != t.shape and same_numel) else res

    # python scalars (single-env dones) collapse to a scalar; foreign
    # array-likes (jax) keep the numpy array so the batch dim survives

    if numpy_arr.size == 1:
        return bool(numpy_arr.reshape(-1)[0])

    return numpy_arr

class TimeLimitWrapper(EnvWrapper):
    priority = 5

    """
    caps episode length at max_timesteps, setting truncated = True for
    capped envs (vectorized and single alike); timers reset per episode.

    Note on vector environments:
    Marking a slot as truncated signals the time limit to downstream consumers,
    but does not stop the underlying simulator slot if it runs continuously or
    autoresets. Downstream loops should check `truncated` to reset consumer state.
    """

    def __init__(self, env, max_timesteps):
        super().__init__(env)
        assert max_timesteps >= 1, f'max_timesteps must be at least 1, got {max_timesteps}'
        self.max_timesteps = int(max_timesteps)
        self.is_vector = is_vectorized(env)
        self.num_envs = env_num_envs(env)
        self.t = np.zeros(self.num_envs, dtype = int)

    def reset(self, **kwargs):
        obs, info = normalize_reset_out(self.env.reset(**kwargs))

        if self.is_vector and exists(batch_size := get_batch_size(obs)):
            self.num_envs = batch_size

        self.t = np.zeros(self.num_envs, dtype = int)
        return obs, info

    def reset_at(self, index: int, seed = None, **kwargs):
        from .seeding import reset_env_at

        out = reset_env_at(self.env, index, seed = seed, **kwargs)

        if not exists(out):
            return None

        self.t[index] = 0
        return out

    def _apply_limit(self, obs, reward, terminated, truncated, info, idx = None):
        terminated_np = collapse_done_mask(terminated)
        truncated_np = collapse_done_mask(truncated)

        if exists(idx):
            self.t[idx] += 1
            capped = self.t[idx] >= self.max_timesteps
        else:
            self.t += 1
            capped = self.t >= self.max_timesteps

        # capped envs are truncated, unless already terminated this step

        truncated_np = truncated_np | (capped & ~terminated_np)

        # a cap is a done transition like any other — the shared terminal-obs
        # rule attaches the true terminal obs, matching natural terminations

        mark_terminal_obs(info, obs, dones_of(terminated_np, truncated_np), self.is_vector)

        # timers reset for envs that ended, so the next episode starts fresh

        ended = terminated_np | truncated_np
        if exists(idx):
            self.t[idx] = np.where(ended, 0, self.t[idx])
        else:
            self.t = np.where(ended, 0, self.t)

        truncated = back_to_like(truncated, truncated_np)
        return obs, reward, terminated, truncated, info

    def step(self, action, **kwargs):
        out = self.env.step(action, **kwargs) if kwargs else self.env.step(action)
        return self._apply_limit(*normalize_step_out(out))

    def step_at(self, indices, actions, **kwargs):
        from ..latent_action.helpers import _step_at_env

        idx = np.asarray(indices, dtype = int)
        out = _step_at_env(self.env, indices, actions, **kwargs)
        return self._apply_limit(*normalize_step_out(out), idx = idx)
