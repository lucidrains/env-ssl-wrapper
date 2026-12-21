from __future__ import annotations

import torch
from torch import is_tensor
import torch.nn.functional as F
import numpy as np

from einops import rearrange

from .helpers import (
    FINAL_OBSERVATION_KEYS,
    TransformObservationWrapper,
    cast_tuple,
    env_render,
    env_render_mode,
    exists,
    normalize_reset_out,
    normalize_step_out,
)

# helper functions

def render_frame(env, image_size = (64, 64), camera = None):
    # render from any sim — the shared env_render probe knows each image
    # surface (dm_control physics, pybullet client, robosuite sim); envs
    # without one fall back to the gymnasium render() contract

    height, width = cast_tuple(image_size, 2)

    img = env_render(env, height, width, camera)

    if not exists(img):
        if not exists(env_render_mode(env)):
            raise ValueError(
                'env must be created with render_mode = "rgb_array", '
                'e.g. gym.make(id, render_mode = "rgb_array")'
            )

        img = env.render()

    assert exists(img), 'environment render() returned None'

    if is_tensor(img):
        img = img.detach().cpu().contiguous()
    else:
        img = torch.from_numpy(np.ascontiguousarray(img))

    if img.ndim == 2:
        return rearrange(img, 'h w -> 1 1 h w'), False

    if img.ndim == 4:
        return rearrange(img, 'b h w c -> b c h w'), True

    return rearrange(img, 'h w c -> 1 c h w'), False

def process_image(
    img,
    image_size = (64, 64),
    mode = 'area',
    normalize = True,
    normalize_divisor = 255.0
):
    dtype = img.dtype
    img = img.float()

    if normalize:
        img = img / normalize_divisor

    img = F.interpolate(img, size = cast_tuple(image_size, 2), mode = mode)

    if not normalize:
        if dtype == torch.uint8:
            img = img.clamp(0., 255.).round()
        img = img.to(dtype)

    return img

# class

class ImageObservationWrapper(TransformObservationWrapper):
    priority = 20

    def __init__(
        self,
        env,
        image_size = (64, 64),
        image_key = 'image',
        camera = None,
        mode = 'area', # https://arxiv.org/abs/2602.21203
        normalize = True,
        normalize_divisor = 255.0
    ):
        super().__init__(env)
        self.image_size = cast_tuple(image_size, 2)
        self.image_key = image_key
        self.camera = camera
        self.mode = mode
        self.normalize = normalize
        self.normalize_divisor = normalize_divisor

    def render_frame(self):
        img, is_batched = render_frame(self.env, image_size = self.image_size, camera = self.camera)
        processed = process_image(
            img,
            image_size = self.image_size,
            mode = self.mode,
            normalize = self.normalize,
            normalize_divisor = self.normalize_divisor
        )
        return processed if is_batched else rearrange(processed, '1 c h w -> c h w')

    def observation(self, obs, img = None):
        if not exists(img):
            img = self.render_frame()

        if not isinstance(obs, dict):
            return dict(state = obs, **{self.image_key: img})

        if self.image_key in obs:
            raise ValueError(f"Key '{self.image_key}' is already present in the observation dictionary.")

        return {**obs, self.image_key: img}

    def transform_obs(self, obs, done = None):
        return self.observation(obs)

    def reset(self, **kwargs):
        obs, info = normalize_reset_out(self.env.reset(**kwargs))
        return self.observation(obs), info

    def _augment_final_obs(self, info, img):
        if not isinstance(info, dict):
            return

        seen = {}
        for key in FINAL_OBSERVATION_KEYS:
            if key not in info or not exists(info[key]):
                continue

            val = info[key]
            if isinstance(val, dict) and self.image_key in val:
                continue

            obj_id = id(val)
            if obj_id not in seen:
                seen[obj_id] = self.observation(val, img = img)

            info[key] = seen[obj_id]

    def reset_at(self, index: int, seed = None, **kwargs):
        from .seeding import reset_env_at

        out = reset_env_at(self.env, index, seed = seed, **kwargs)

        if not exists(out):
            return None

        obs, info = out
        img = self.render_frame()
        if img.ndim == 4:
            img = img[index]

        obs = self.observation(obs, img = img)
        self._augment_final_obs(info, img)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = normalize_step_out(self.env.step(action))
        img = self.render_frame()
        out = self.observation(obs, img = img)

        # terminal obs are augmented in place, preserving whatever the sim
        # or the padding wrapper froze as the true terminal observation

        self._augment_final_obs(info, img)
        return out, reward, terminated, truncated, info
