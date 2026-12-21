from __future__ import annotations

import inspect
import numpy as np
import torch
from torch import is_tensor
from torch.utils._pytree import tree_flatten, tree_map, tree_structure, tree_unflatten

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else (d() if callable(d) else d)

def divisible_by(num, den):
    return (num % den) == 0

def cast_tuple(val, length = 1):
    if isinstance(val, tuple):
        return val
    if isinstance(val, list):
        return tuple(val)
    return (val,) * length

def get_attr(obj, name, default = None):
    # properties that raise count as missing
    try:
        return getattr(obj, name, default)
    except Exception:
        return default

def truthy_attr(value):
    # flags arrive as None, methods, numpy scalars — only honest truths count.
    # gymnasium's AutoresetMode.DISABLED is a truthy enum that means "off"

    if not exists(value) or callable(value):
        return False

    if getattr(value, 'name', None) == 'DISABLED':
        return False

    try:
        return bool(value)
    except Exception:
        return False

def first_existing(obj, *names):
    for name in names:
        if isinstance(obj, dict):
            if name in obj and exists(obj[name]):
                return obj[name]
        else:
            value = get_attr(obj, name)
            if exists(value):
                return value

    return None

def accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False

    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

def accepts_varkw(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False

    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

def is_scalar(v):
    return isinstance(v, (int, float, bool, np.number, np.bool_))

def get_batch_size(tree) -> int | None:
    leaves, _ = tree_flatten(tree)

    for leaf in leaves:
        if not exists(leaf) or isinstance(leaf, (str, bytes)):
            continue

        ndim = get_attr(leaf, 'ndim')

        if exists(ndim):
            return len(leaf) if ndim > 0 else None

        if exists(get_attr(leaf, '__len__')):
            return len(leaf)

    return None

def is_array(v):
    return is_tensor(v) or isinstance(v, np.ndarray)

def is_foreign_array(v):
    # array-like types from foreign frameworks (e.g. jax.Array, pil Image)
    # that implement numpy's __array__ conversion protocol
    return not is_array(v) and callable(get_attr(v, '__array__'))

def is_array_like(v):
    return is_array(v) or is_foreign_array(v)

def to_numpy(t):
    if is_tensor(t):
        t = t.detach().cpu()
        return t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()

    return np.asarray(t)

def any_true(x):
    leaves, _ = tree_flatten(x)
    return any(bool(leaf.any()) if is_tensor(leaf) else bool(np.asarray(leaf).any()) for leaf in leaves)

def copy_leaf(x):
    if is_tensor(x):
        return x.clone()

    if isinstance(x, np.ndarray):
        return x.copy()

    return x

def copy_tree(x):
    return tree_map(copy_leaf, x)

def _or_done_leaf(a, b):
    if is_tensor(a) or is_tensor(b):
        if is_tensor(a) and is_tensor(b) and not a.is_floating_point() and not b.is_floating_point():
            return a | b
        dev = a.device if is_tensor(a) else b.device
        ta = a.bool() if is_tensor(a) else torch.as_tensor(a, device = dev, dtype = torch.bool)
        tb = b.bool() if is_tensor(b) else torch.as_tensor(b, device = dev, dtype = torch.bool)
        return ta | tb

    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype.kind in 'biu' and b.dtype.kind in 'biu':
            return a | b
        return np.asarray(a, dtype = bool) | np.asarray(b, dtype = bool)

    if is_scalar(a) and is_scalar(b):
        if isinstance(a, bool) and isinstance(b, bool):
            return a | b
        return bool(a) or bool(b)

    return a | b

def dones_of(terminated, truncated):
    return tree_map(_or_done_leaf, terminated, truncated)

def collapse_done_mask(done) -> np.ndarray:
    mask = to_numpy(done).astype(bool)
    if mask.ndim > 1:
        mask = mask.any(axis = tuple(range(1, mask.ndim)))
    return mask

# sim step / reset normalization

def is_time_step(out):
    return exists(get_attr(out, 'step_type')) and exists(get_attr(out, 'observation'))

def zero_bool_leaf(x):
    if is_tensor(x):
        return torch.zeros_like(x, dtype = torch.bool)

    arr = np.asarray(x)
    return np.zeros_like(arr, dtype = bool) if arr.ndim > 0 else False

def zero_like(x):
    return tree_map(zero_bool_leaf, x)

def normalize_obs(obs):
    # raw arrays / scalars / text / containers pass through — custom observation
    # objects (rlbench, ...) flatten via get_low_dim_data or unpack their
    # public array, scalar, or container attributes

    if is_array_like(obs) or is_scalar(obs) or isinstance(obs, (str, bytes, dict, list, tuple)):
        return obs

    low_dim = get_attr(obs, 'get_low_dim_data')

    if callable(low_dim):
        try:
            flattened = low_dim()
            if exists(flattened):
                return flattened
        except Exception:
            pass

    out = {}
    for key in dir(obs):
        if key.startswith('_'):
            continue

        value = get_attr(obs, key)

        if callable(value):
            continue

        if is_array_like(value) or is_scalar(value) or isinstance(value, (dict, list, tuple)):
            out[key] = value

    return out if out else obs

def contains_array(x):
    leaves, _ = tree_flatten(x)
    return any(map(is_array_like, leaves))

def is_instruction(x):
    if isinstance(x, str):
        return True

    return isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(d, str) for d in x)

def as_descriptions(x):
    return [x] if isinstance(x, str) else list(x)

def normalize_reset_out(out):
    if is_time_step(out):
        return normalize_obs(out.observation), {}

    if isinstance(out, tuple):
        if len(out) == 2:
            first, second = out

            # language-conditioned robotics (e.g. rlbench, calvin, language-table):
            # (instruction(s), obs) — a plain info dict in second means text observation

            if is_instruction(first) and (not isinstance(second, dict) or contains_array(second)):
                return normalize_obs(second), dict(descriptions = as_descriptions(first))

            info = second if isinstance(second, dict) else {}
            return normalize_obs(first), info

        if len(out) == 3 and is_instruction(out[0]):
            obs = normalize_obs(out[1])
            info = out[2] if isinstance(out[2], dict) else {}
            return obs, {**info, 'descriptions': as_descriptions(out[0])}

    return normalize_obs(out), {}

def normalize_step_out(out):
    if is_time_step(out):
        last = out.last() if callable(get_attr(out, 'last')) else out.step_type == 2
        return normalize_obs(out.observation), out.reward, last, False, dict(discount = out.discount)

    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return normalize_obs(obs), reward, terminated, truncated, info if isinstance(info, dict) else {}

    if len(out) in (3, 4):
        obs, reward, done, *rest = out
        info = rest[0] if rest and isinstance(rest[0], dict) else {}
        return normalize_obs(obs), reward, done, zero_like(done), info

    raise ValueError(f'could not standardize step output of length {len(out)}')

def zero_leaf(x):
    if is_tensor(x):
        return torch.zeros_like(x)
    if isinstance(x, np.ndarray):
        return np.zeros_like(x)
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float, np.number)):
        return np.zeros_like(x)
    if is_foreign_array(x):
        return np.zeros_like(np.asarray(x))
    return 0

_zero_leaf = zero_leaf

def stack_leaves(leaves, axis = 0):
    if all(map(is_tensor, leaves)):
        return torch.stack(leaves, dim = axis)
    return np.stack(leaves, axis = axis)

def stack_trees(trees, axis = 0):
    first = trees[0]

    if is_tensor(first):
        return torch.stack(trees, dim = axis)

    if isinstance(first, np.ndarray):
        return np.stack(trees, axis = axis)

    leaves = [tree_flatten(tree)[0] for tree in trees]
    stacked = [stack_leaves(col, axis = axis) for col in zip(*leaves)]
    return tree_unflatten(stacked, tree_structure(first))

def unpack_vector_observations(arr, obs = None):
    # unpacks a 1D sequence / numpy object array of unbatched single-env observations
    # (or None for un-terminated slots) into the canonical batched pytree format matching obs

    if not isinstance(arr, (np.ndarray, list, tuple)):
        return arr

    if isinstance(arr, np.ndarray) and arr.dtype != object:
        return arr

    # already a batched tuple / list observation matching `obs` — do not stack its elements as slots

    if isinstance(arr, (list, tuple)):
        if exists(obs) and isinstance(obs, (list, tuple)) and len(arr) == len(obs) and all(map(exists, arr)):
            return arr

        if isinstance(arr, tuple) and len(arr) > 0 and all(map(exists, arr)):
            shapes = {getattr(x, 'shape', None) for x in arr if is_array_like(x)}
            if len(shapes) > 1:
                return arr

    sample = next((x for x in arr if exists(x)), None)
    if not exists(sample):
        return arr

    trees = [tree_map(zero_leaf, sample) if not exists(x) else x for x in arr]
    return stack_trees(trees)

# environment probes

def get_adapter(env):
    from .adapters import get_adapter as _get_adapter
    return _get_adapter(env)

def env_action_space(env):
    return default(first_existing(env, 'single_action_space', 'action_space'), get_adapter(env).action_space)

def env_observation_space(env):
    return default(first_existing(env, 'single_observation_space', 'observation_space'), get_adapter(env).observation_space)

def env_num_envs(env) -> int:
    return get_adapter(env).num_envs

def env_autoresets(env) -> bool:
    return get_adapter(env).autoresets

def env_render_mode(env):
    return get_attr(env, 'render_mode', 'custom')

def env_render(env, height, width, camera = None):
    return get_adapter(env).render(height, width, camera)

def is_vectorized(env) -> bool:
    return get_adapter(env).is_vectorized

def env_takes_torch(env) -> bool:
    if get_adapter(env).torch_native:
        return True

    current = env
    while isinstance(current, EnvWrapper):
        if type(current).__name__ == 'TensorWrapper' and getattr(current, 'convert_in', True):
            return True
        current = getattr(current, 'env', None)

    return False

# gymnasium 1.x surfaces final observations as 'final_obs' / '_final_obs', everything here uses 'final_observation' / '_final_observation'

FINAL_OBSERVATION_KEYS = ('final_observation', 'final_obs')
FINAL_OBSERVATION_MASK_KEYS = ('_final_observation', '_final_obs')

# (gymnasium 1.x name, standard name)

FINAL_OBS_ALIASES = (('final_obs', 'final_observation'), ('_final_obs', '_final_observation'))

def has_final_observation(info):
    return isinstance(info, dict) and any(key in info and exists(info[key]) for key in FINAL_OBSERVATION_KEYS)

def maybe_get_final_observation(info):
    return first_existing(info, *FINAL_OBSERVATION_KEYS) if isinstance(info, dict) else None

def get_final_observation(info, default = None):
    final_obs = maybe_get_final_observation(info)

    if exists(final_obs):
        return final_obs

    if exists(default):
        return default

    raise KeyError("no 'final_observation' found in info")

def maybe_transform_final_observation(info, fn):
    if not has_final_observation(info):
        return info

    # gymnasium 1.x aliases 'final_obs' and 'final_observation' to the same object — transform once

    seen = {}
    for key in FINAL_OBSERVATION_KEYS:
        if key not in info or not exists(info[key]):
            continue

        val = info[key]
        obj_id = id(val)
        if obj_id not in seen:
            seen[obj_id] = fn(val)

        info[key] = seen[obj_id]

    return info

def mark_terminal_obs(info, obs, dones, is_vector):
    if not isinstance(info, dict) or not any_true(dones):
        return

    # vector envs: gymnasium provides final_obs as a 1D object array of single-env obs (or None).
    # unpack into the standardized batched pytree format matching obs.

    if is_vector:
        for key in FINAL_OBSERVATION_KEYS:
            if key in info and exists(info[key]):
                info[key] = unpack_vector_observations(info[key], obs = obs)

    # gymnasium 1.x names these 'final_obs' / '_final_obs' — alias to the standard names when provided

    for src, dst in FINAL_OBS_ALIASES:
        if src in info and dst not in info:
            info[dst] = info[src]

    # single envs get the final observation synthesized on termination if the sim provided none

    if not is_vector and 'final_observation' not in info:
        info['final_observation'] = obs
        info['_final_observation'] = True

# success standardization — normalizes heterogeneous simulator conventions
# (success, is_success, solved, task_success, done['success'], episode['is_success'],
# metrics['success'], extras['success'], final_info, robomimic is_success(), robosuite _check_success())
# into canonical boolean `info['success']` matching `terminated`

SUCCESS_INFO_KEYS = (
    'success',
    'is_success',
    'task_success',
    'episode_success',
    'solved',
    'goal_achieved',
    'reached_goal',
)

SUCCESS_NESTED_DICTS = (
    'done',
    'episode',
    'metrics',
    'extras',
)

SUCCESS_ENV_METHODS = (
    'is_success',
    'check_success',
    '_check_success',
)

def _as_bool_leaf(val):
    if not exists(val) or isinstance(val, (str, bytes, dict, set)):
        return None

    if is_tensor(val):
        if val.is_complex():
            return None
        if val.dtype == torch.bool:
            return val
        return (val > 0.5) if val.is_floating_point() else (val != 0)

    try:
        arr = np.asarray(val)
    except Exception:
        return None

    if arr.dtype == object and arr.ndim == 1 and arr.size > 0:
        present = [x for x in arr if exists(x)]
        if not present:
            return None

        out = np.zeros(arr.size, dtype = bool)
        for i, elem in enumerate(arr):
            if not exists(elem):
                continue
            leaf = _as_bool_leaf(elem)
            if not exists(leaf) or (leaf.numel() if is_tensor(leaf) else leaf.size) != 1:
                return None
            out[i] = bool(to_numpy(leaf).item())

        return out

    if arr.dtype.kind not in 'biuf':
        return None

    if arr.dtype.kind == 'b':
        return arr.astype(bool, copy = False)
    if arr.dtype.kind == 'f':
        return arr > 0.5
    return arr != 0

def _align_bool_mask(mask, target, is_vec: bool):
    m = _as_bool_leaf(mask)
    if not exists(m):
        return None

    if m.ndim == 2 and m.shape[-1] == 1:
        m = m[..., 0]

    if is_vec:
        n = target.shape[0]
        if m.ndim == 0 and n == 1:
            m = m.reshape(1)
        if m.ndim != 1 or m.shape[0] != n:
            return None
    else:
        sz = m.numel() if is_tensor(m) else m.size
        if sz != 1:
            return None
        m = m.reshape(())

    if is_tensor(target) and not is_tensor(m):
        m = torch.as_tensor(m, device = target.device, dtype = torch.bool)
    elif is_tensor(m) and not is_tensor(target):
        m = m.detach().cpu().numpy().astype(bool, copy = False)

    return m

def _coerce_success_value(val, *, is_vector: bool | None = None, batch_size: int | None = None, masks = ()):
    if isinstance(val, dict):
        val = first_existing(val, 'task', *SUCCESS_INFO_KEYS)
        if not exists(val):
            return None

    b = _as_bool_leaf(val)
    if not exists(b):
        return None

    if b.ndim == 2 and b.shape[-1] == 1:
        b = b[..., 0]

    is_vec = (b.ndim >= 1) if not exists(is_vector) else bool(is_vector)

    if is_vec:
        if b.ndim == 0:
            if batch_size == 1:
                b = b.reshape(1)
            else:
                return None
        if b.ndim != 1:
            return None
        if exists(batch_size) and b.shape[0] != batch_size:
            return None
        present = torch.ones_like(b, dtype = torch.bool) if is_tensor(b) else np.ones_like(b, dtype = bool)
    else:
        if b.ndim > 0:
            sz = b.numel() if is_tensor(b) else b.size
            if sz != 1:
                return None
            b = b.reshape(())
        present = torch.ones((), device = b.device, dtype = torch.bool) if is_tensor(b) else np.bool_(True)

    for raw_mask in masks:
        if not exists(raw_mask):
            continue
        m = _align_bool_mask(raw_mask, b, is_vec)
        if exists(m):
            present = present & m
            b = b & m

    if not any_true(present):
        return None

    return b, present

def _extract_success_from_dict(info, *, is_vector: bool | None = None, batch_size: int | None = None, outer_mask = None):
    for key in SUCCESS_INFO_KEYS:
        if key in info and exists(info[key]):
            res = _coerce_success_value(
                info[key],
                is_vector = is_vector,
                batch_size = batch_size,
                masks = (outer_mask, info.get(f'_{key}')),
            )
            if exists(res):
                return res

    for ns in SUCCESS_NESTED_DICTS:
        sub = info.get(ns)
        if not isinstance(sub, dict):
            continue
        ns_mask = info.get(f'_{ns}')
        for key in SUCCESS_INFO_KEYS:
            if key in sub and exists(sub[key]):
                res = _coerce_success_value(
                    sub[key],
                    is_vector = is_vector,
                    batch_size = batch_size,
                    masks = (outer_mask, ns_mask, sub.get(f'_{key}')),
                )
                if exists(res):
                    return res

    return None, None

def _extract_final_info_success(info, *, is_vector: bool | None = None, batch_size: int | None = None):
    final_info = info.get('final_info')
    if not exists(final_info):
        return None, None

    final_mask = info.get('_final_info')

    if isinstance(final_info, dict):
        return _extract_success_from_dict(
            final_info,
            is_vector = is_vector,
            batch_size = batch_size,
            outer_mask = final_mask,
        )

    if is_vector is not False and isinstance(final_info, (list, tuple, np.ndarray)):
        if isinstance(final_info, np.ndarray) and final_info.ndim != 1:
            return None, None

        n = len(final_info)
        if n == 0 or (exists(batch_size) and n != batch_size):
            return None, None

        fm_np = None
        if exists(final_mask):
            fm_leaf = _as_bool_leaf(final_mask)
            if exists(fm_leaf):
                fm_flat = to_numpy(fm_leaf).reshape(-1)
                if fm_flat.size == n:
                    fm_np = fm_flat

        vals = np.zeros(n, dtype = bool)
        pres = np.zeros(n, dtype = bool)
        tensor_dev = None

        for i, item in enumerate(final_info):
            if exists(fm_np) and not bool(fm_np[i]):
                continue
            if not isinstance(item, dict):
                continue
            v_i, _ = _extract_success_from_dict(item, is_vector = False)
            if exists(v_i):
                if is_tensor(v_i) and not exists(tensor_dev):
                    tensor_dev = v_i.device
                vals[i] = bool(to_numpy(v_i).item())
                pres[i] = True

        if pres.any():
            if exists(tensor_dev):
                return (
                    torch.as_tensor(vals, device = tensor_dev, dtype = torch.bool),
                    torch.as_tensor(pres, device = tensor_dev, dtype = torch.bool),
                )
            return vals, pres

    return None, None

def _format_success_like(val, *, is_vector: bool | None = None, like = None):
    if exists(like):
        like_is_tensor = is_tensor(like)
        like_ndim = like.ndim if like_is_tensor else np.asarray(like).ndim
        is_vec = bool(is_vector) if exists(is_vector) else (like_ndim >= 1)

        if like_is_tensor:
            t = val.to(device = like.device, dtype = torch.bool) if is_tensor(val) else torch.as_tensor(val, device = like.device, dtype = torch.bool)
            return t.reshape(-1) if is_vec else t.reshape(())

        arr = to_numpy(val).astype(bool, copy = False)
        return arr.reshape(-1) if is_vec else bool(arr.item())

    if is_tensor(val):
        return val.bool()

    arr = np.asarray(val, dtype = bool)
    return arr if (is_vector or arr.ndim > 0) else bool(arr.item())

def maybe_get_success(info, *, is_vector: bool | None = None, batch_size: int | None = None, like = None):
    if not isinstance(info, dict) or not info:
        return None

    if exists(like):
        like_ndim = like.ndim if is_tensor(like) else np.asarray(like).ndim
        if not exists(is_vector):
            is_vector = like_ndim >= 1
        if not exists(batch_size) and is_vector and like_ndim >= 1:
            batch_size = int(like.shape[0] if is_tensor(like) else np.asarray(like).shape[0])

    top_val, top_pres = _extract_success_from_dict(info, is_vector = is_vector, batch_size = batch_size)

    fin_is_vec = is_vector
    fin_batch = batch_size
    if not exists(fin_is_vec) and exists(top_val):
        fin_is_vec = top_val.ndim >= 1
        if fin_is_vec and not exists(fin_batch):
            fin_batch = int(top_val.shape[0])

    fin_val, fin_pres = _extract_final_info_success(info, is_vector = fin_is_vec, batch_size = fin_batch)

    if not exists(top_val) and not exists(fin_val):
        return None

    if exists(fin_val) and exists(top_val):
        if is_tensor(top_val) or is_tensor(fin_val):
            dev = top_val.device if is_tensor(top_val) else fin_val.device
            tv = top_val.to(device = dev, dtype = torch.bool) if is_tensor(top_val) else torch.as_tensor(top_val, device = dev, dtype = torch.bool)
            fv = fin_val.to(device = dev, dtype = torch.bool) if is_tensor(fin_val) else torch.as_tensor(fin_val, device = dev, dtype = torch.bool)
            fp = fin_pres.to(device = dev, dtype = torch.bool) if is_tensor(fin_pres) else torch.as_tensor(fin_pres, device = dev, dtype = torch.bool)
            merged = torch.where(fp, fv, tv)
        else:
            merged = np.where(np.asarray(fin_pres, dtype = bool), np.asarray(fin_val, dtype = bool), np.asarray(top_val, dtype = bool))
    else:
        merged = fin_val if exists(fin_val) else top_val

    return _format_success_like(merged, is_vector = is_vector, like = like)

def has_success(info, *, is_vector: bool | None = None, batch_size: int | None = None, like = None) -> bool:
    return exists(maybe_get_success(info, is_vector = is_vector, batch_size = batch_size, like = like))

def get_success(info, default = None, *, is_vector: bool | None = None, batch_size: int | None = None, like = None):
    succ = maybe_get_success(info, is_vector = is_vector, batch_size = batch_size, like = like)

    if exists(succ):
        return succ

    if exists(default):
        return default

    raise KeyError("no 'success' signal found in info")

def maybe_transform_success(info, fn):
    if not isinstance(info, dict):
        return info

    if 'success' in info and exists(info['success']):
        info['success'] = fn(info['success'])

    if isinstance(info.get('lower_info'), dict):
        maybe_transform_success(info['lower_info'], fn)

    return info

def _takes_no_required_args(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    return all(
        p.default is not inspect.Parameter.empty or p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in sig.parameters.values()
    )

def find_success_probe(env):
    seen = set()
    queue = [env]

    while queue:
        cur = queue.pop(0)
        if not exists(cur) or id(cur) in seen:
            continue
        seen.add(id(cur))

        for method_name in SUCCESS_ENV_METHODS:
            fn = get_attr(cur, method_name)
            if callable(fn) and _takes_no_required_args(fn):
                return fn

        queue.extend((get_attr(cur, 'env'), get_attr(cur, 'unwrapped')))

    return None

def standardize_success(info, terminated, is_vector: bool, *, probe = None):
    if not isinstance(info, dict):
        return None

    succ = maybe_get_success(info, is_vector = is_vector, like = terminated)

    if not exists(succ) and callable(probe):
        try:
            raw = probe()
        except Exception:
            raw = None

        if exists(raw):
            batch_size = None
            if is_vector:
                term_shape = terminated.shape if is_tensor(terminated) else np.asarray(terminated).shape
                if len(term_shape) >= 1:
                    batch_size = int(term_shape[0])

            res = _coerce_success_value(raw, is_vector = is_vector, batch_size = batch_size)
            if exists(res):
                succ = _format_success_like(res[0], is_vector = is_vector, like = terminated)

    if exists(succ):
        info['success'] = succ

    return succ

# SMDP telemetry keys emitted by LatentActionWrapper (always gated on 'duration' in info)

SMDP_FLOAT_INFO_KEYS = ('duration', 'discount', 'raw_reward', 'last_reward')
SMDP_INT_INFO_KEYS = ('executed_steps', 'planned_steps')
SMDP_BOOL_INFO_KEYS = ('aborted',)
SMDP_INFO_KEYS = (*SMDP_FLOAT_INFO_KEYS, *SMDP_INT_INFO_KEYS, *SMDP_BOOL_INFO_KEYS)

def maybe_transform_smdp_info(info, fn):
    if not isinstance(info, dict) or 'duration' not in info:
        return info

    for key in SMDP_INFO_KEYS:
        if key in info:
            info[key] = fn(info[key])

    if isinstance(info.get('lower_info'), dict):
        maybe_transform_smdp_info(info['lower_info'], fn)

    return info

def instantiate_env(env):
    if isinstance(env, (list, tuple)):
        assert len(env) > 0, 'env sequence must be non-empty'
        from ..latent_action.helpers import _SubEnvList
        return _SubEnvList(env)

    if isinstance(env, str):
        import gymnasium as gym
        return gym.make(env)

    if isinstance(env, type) or (callable(env) and not exists(get_attr(env, 'reset'))):
        return env()

    return env

def safe_close(env):
    if not exists(env):
        return

    close_fn = get_attr(env, 'close')

    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass

# base wrapper

class EnvWrapper:
    priority = 50

    def __init__(self, env):
        self.env = env

    def close(self):
        safe_close(self.env)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(f"attempted to get missing private attribute '{name}'")
        return getattr(self.env, name)

def accepts_done_param(fn):
    try:
        params = inspect.signature(fn).parameters
        return 'done' in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (ValueError, TypeError):
        return False

class TransformObservationWrapper(EnvWrapper):
    """
    Base observation wrapper that automatically handles:
    - Calling transform_obs on observations in reset() and step()
    - Detecting environment autoreset and passing `done` to stateful transforms
    - Propagating transformed observations to info['final_observation']
    """

    def __init__(self, env):
        super().__init__(env)
        self.autoresets = env_autoresets(env)
        self.takes_done = accepts_done_param(self.transform_obs)

    def transform_obs(self, obs, done = None):
        return obs

    def transform(self, obs, done = None):
        return self.transform_obs(obs, done = done) if self.takes_done else self.transform_obs(obs)

    def reset(self, **kwargs):
        obs, info = normalize_reset_out(self.env.reset(**kwargs))
        obs = self.transform(obs, done = None)
        maybe_transform_final_observation(info, self.transform)
        return obs, info

    def reset_at(self, index: int, seed = None, **kwargs):
        from .seeding import reset_env_at

        out = reset_env_at(self.env, index, seed = seed, **kwargs)

        if not exists(out):
            return None

        obs, info = out
        obs = self.transform(obs, done = None)
        maybe_transform_final_observation(info, self.transform)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = normalize_step_out(self.env.step(action))
        done = dones_of(terminated, truncated) if self.autoresets else None

        out = self.transform(obs, done = done)

        if not self.takes_done:
            maybe_transform_final_observation(info, self.transform)
        elif not self.autoresets:
            maybe_transform_final_observation(info, lambda _: out)

        return out, reward, terminated, truncated, info

ObservationWrapper = TransformObservationWrapper
