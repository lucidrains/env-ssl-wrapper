from __future__ import annotations

from .adapters import get_adapter
from .helpers import (
    EnvWrapper,
    default,
    dones_of,
    exists,
    find_success_probe,
    instantiate_env,
    mark_terminal_obs,
    standardize_success,
)
from .spaces import infer_observation_space

# class

class StandardizeWrapper(EnvWrapper):
    priority = 0

    # normalizes any sim into (obs, reward, terminated, truncated, info) via its adapter

    def __init__(self, env, adapter = None):
        env = instantiate_env(env)
        super().__init__(env)
        self.adapter = default(adapter, get_adapter(env))
        self.is_vector = self.adapter.is_vectorized
        self._success_probe = find_success_probe(self.env)

        # always expose single-env spaces

        self.action_space = self.adapter.action_space
        self.observation_space = self.adapter.observation_space

    def reset(self, **kwargs):
        obs, info = self.adapter.reset(**kwargs)

        # lazily fill missing spaces from first real observation

        if not exists(self.observation_space):
            self.observation_space = infer_observation_space(obs, self.is_vector)

        if not exists(self.action_space):
            self.action_space = self.adapter.action_space

        return obs, info

    def seed(self, seed):
        self.adapter.seed(seed)

    def render(self, height = 64, width = 64, camera = None):
        return self.adapter.render(height = height, width = width, camera = camera)

    def step(self, action, **kwargs):
        if kwargs:
            from .helpers import normalize_step_out
            obs, reward, terminated, truncated, info = normalize_step_out(self.env.step(action, **kwargs))
        else:
            obs, reward, terminated, truncated, info = self.adapter.step(action)

        info = info if isinstance(info, dict) else {}

        dones = dones_of(terminated, truncated)
        mark_terminal_obs(info, obs, dones, self.is_vector)
        standardize_success(info, terminated, self.is_vector, probe = self._success_probe)

        return obs, reward, terminated, truncated, info

    def step_at(self, indices, actions, **kwargs):
        from ..latent_action.helpers import _step_at_env
        from .helpers import normalize_step_out

        obs, reward, terminated, truncated, info = normalize_step_out(_step_at_env(self.env, indices, actions, **kwargs))
        info = info if isinstance(info, dict) else {}

        dones = dones_of(terminated, truncated)
        mark_terminal_obs(info, obs, dones, self.is_vector)
        standardize_success(info, terminated, self.is_vector)

        return obs, reward, terminated, truncated, info
