from __future__ import annotations

import torch
from .helpers import EnvWrapper, exists, instantiate_env, is_vectorized
from .utils import compose_env

class StandardizeEnvWrapper(EnvWrapper):
    """
    Master environment wrapper that turns any simulator environment
    into a torch-native, batched, standardized RL environment.
    """

    def __init__(
        self,
        env,
        device: str | torch.device = 'cpu',
        auto_batch: bool = True,
        pad_episodes: bool = True,
        done_tracker: bool = True,
        flatten_obs: bool = False,
        normalize_state: bool | str | tuple[str, ...] | list[str] | set[str] | dict = False,
        action_transform: bool | dict = False,
        max_timesteps: int | None = None,
        image_size: int | tuple[int, int] | None = None,
        lambdas: tuple[float, ...] | list[float] | None = None,
        keys: str | tuple[str, ...] | None = None,
        chunk_len: int | None = None,
        chunk_gamma: float = 1.,
        chunk_reward_mode: str = 'sum',
        chunk_trace: bool = False,
        interceptor = None,
        latent_action_kwargs: dict | None = None,
        reset_configs = None,
        sgs_kwargs: dict | None = None,
    ):
        if exists(interceptor):
            from ..latent_action import LatentActionWrapper

            env = env if isinstance(env, (list, tuple)) else instantiate_env(env)
            env = LatentActionWrapper(env, interceptor, **(latent_action_kwargs or {}))
        else:
            env = instantiate_env(env)
        wrappers = []

        if exists(image_size):
            wrappers.append(('image', dict(image_size = image_size)))

        if action_transform:
            transform_kwargs = dict(auto = True) if action_transform is True else action_transform
            wrappers.append(('action_transform', transform_kwargs))

        if exists(max_timesteps):
            wrappers.append(('time_limit', dict(max_timesteps = max_timesteps)))

        if auto_batch and not is_vectorized(env):
            wrappers.append('auto_batch')

        if exists(device):
            wrappers.append(('tensor', dict(device = device)))

        if done_tracker:
            wrappers.append('done_tracker')

        if exists(lambdas):
            wrappers.append(('memory_trace', dict(lambdas = lambdas, keys = keys)))

        if exists(chunk_len):
            wrappers.append(('action_chunk', dict(chunk_len = chunk_len, gamma = chunk_gamma, reward_mode = chunk_reward_mode, trace_steps = chunk_trace)))

        if flatten_obs:
            wrappers.append('flatten_obs')

        if normalize_state:
            if isinstance(normalize_state, dict):
                normalize_kwargs = normalize_state
            elif isinstance(normalize_state, (str, tuple, list, set)):
                normalize_kwargs = dict(keys = normalize_state)
            else:
                normalize_kwargs = dict()

            wrappers.append(('state_norm', normalize_kwargs))

        if exists(reset_configs):
            wrappers.append(('sgs', dict(reset_configs = reset_configs, **(sgs_kwargs or {}))))

        wrapped = compose_env(env, *wrappers, pad_episodes = pad_episodes)

        super().__init__(wrapped)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action, **kwargs):
        return self.env.step(action, **kwargs) if kwargs else self.env.step(action)

    def step_at(self, indices, actions, **kwargs):
        from ..latent_action.helpers import _step_at_env

        return _step_at_env(self.env, indices, actions, **kwargs)

# aliases

StandardizeEnv = StandardizeEnvWrapper
StandardizedEnv = StandardizeEnvWrapper
