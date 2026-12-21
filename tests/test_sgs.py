from __future__ import annotations

import inspect
from functools import partial

import numpy as np
import pytest
import torch

from env_ssl_wrapper import (
    MultiprocessingVecEnv,
    SGSWrapper,
    SGSSampler,
    StandardizeEnvWrapper,
    SuccessGuidedSamplingWrapper,
    build_difficulty_bank,
    compose_env,
    difficulty_frontier,
    difficulty_score_fn,
    group_ladder_score_fn,
    ladder_frontier_index,
    ladder_score_fn,
    reset_env_at,
    sgs_sample_fn,
    sgs_score_fn,
    uniform_score_fn,
    variance_score_fn,
)

# deterministic mocks

class ConfigurableGoalEnv:
    def __init__(self):
        self.state = np.zeros(2, dtype = np.float32)
        self.t = 0

    def reset(self, *, seed = None, options = None):
        self.t = 0
        if isinstance(options, dict) and 'reset_to_state' in options:
            self.state = np.asarray(options['reset_to_state'], dtype = np.float32).copy()
        else:
            self.state = np.zeros(2, dtype = np.float32)
        return self.state.copy(), {}

    def step(self, action):
        self.t += 1
        # difficulty encoded by state[0]: state[0] <= 0.5 succeeds on step 2, else fails on step 2
        done = self.t >= 2
        is_success = bool(done and self.state[0] <= 0.5)
        reward = 1.0 if is_success else 0.0
        return self.state.copy(), reward, done, False, {'is_success': is_success}

# score function tests

def test_sgs_score_fn_peaks_at_target():
    p = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, float('nan')])
    counts = torch.tensor([10, 10, 10, 10, 10, 0])

    weights = sgs_score_fn(p, counts, target = 0.5, kappa = 2.0, eps = 0.05, unvisited_weight = 0.8)

    # symmetric around 0.5 for visited configs
    assert torch.isclose(weights[0], weights[4], atol = 1e-6)
    assert torch.isclose(weights[1], weights[3], atol = 1e-6)
    # peak at p = 0.5 among visited configs
    assert weights[2] > weights[1] > weights[0]
    # unvisited config gets unvisited_weight
    assert torch.isclose(weights[5], torch.tensor(0.8))

def test_sgs_score_fn_asymmetric_target():
    p = torch.tensor([0.2, 0.5, 0.7, 0.9])
    counts = torch.tensor([5, 5, 5, 5])

    weights = sgs_score_fn(p, counts, target = 0.7, kappa = 4.0, eps = 0.01)
    assert int(weights.argmax().item()) == 2

def test_ladder_score_fn_retains_and_probes_around_the_frontier():
    p = torch.tensor([1., 1., 1., 0.5, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.])
    counts = torch.full_like(p, 10, dtype = torch.long)

    k_star = ladder_frontier_index(p, counts)
    assert 3 <= k_star <= 4

    weights = ladder_score_fn(p, counts, probe_offset = 5., probe_width = 2., envelope_span = 15., envelope_width = 2.)

    # mastered rungs keep at least the retain floor, the probe peaks just past the frontier
    assert torch.all(weights[:k_star + 1] >= 0.35 - 1e-6)
    assert weights[k_star + 5] > weights[k_star + 15]
    assert torch.all(weights >= 0.)

def test_rare_probe_and_tail_across_frontier_scores():
    # wall at rung 3, then a lone rare success at rung 15
    p = torch.tensor([1., 1., 1., .5, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., .1])
    counts = torch.full_like(p, 10, dtype = torch.long)
    tail = torch.zeros_like(p, dtype = torch.bool)
    tail[15:] = True

    k_star = ladder_frontier_index(p, counts)
    kwargs = dict(probe_offset = 5., probe_width = 2., envelope_span = 15., envelope_width = 2.)
    base = ladder_score_fn(p, counts, **kwargs)
    rare = ladder_score_fn(p, counts, **kwargs, rare_gain = .75, rare_width = 2., rare_gap = 5., rare_min_count = 5, rare_min_p = .05)
    floored = ladder_score_fn(p, counts, **kwargs, tail_mask = tail, tail_gain = .1)

    # the rare probe beats the standard probe, the tail boost is constant
    assert k_star < 15
    assert rare[15] > base[15] and rare[15] > rare[k_star + 5]
    assert torch.allclose(floored[tail] - base[tail], torch.full_like(base[tail], .1))
    assert torch.allclose(floored[~tail], base[~tail])
    assert torch.allclose(base, ladder_score_fn(p, counts, **kwargs, rare_gain = 0., tail_gain = 0.))

    # the probe needs a real, well visited success at least `rare_gap` past the wall

    def bump(pp, cc, **over):
        opts = {**kwargs, 'rare_width': 2., 'rare_min_p': .05, **over}
        return ladder_score_fn(pp, cc, rare_gain = .75, **opts) - ladder_score_fn(pp, cc, rare_gain = 0., **opts)

    low_count, no_success = counts.clone(), p.clone()
    low_count[15], no_success[15] = 1, 0.

    assert bump(p, counts, rare_gap = 5.)[15] > 0.
    for weights in (
        bump(p, low_count, rare_gap = 5., rare_min_count = 5),
        bump(no_success, counts, rare_gap = 5.),
        bump(no_success, counts, rare_gap = 5., rare_min_p = 0.),
        bump(p, counts, rare_gap = 20.),
        bump(p, counts, rare_gap = 5., rare_min_p = .2),
    ):
        assert torch.isclose(weights[15], torch.tensor(0.))

    # the same options work against an explicit difficulty

    difficulty = torch.tensor([0., .25, .5, .75, 1.])
    p = torch.tensor([1., 1., .5, 0., .1])
    counts = torch.full_like(p, 10, dtype = torch.long)
    kwargs = dict(probe_offset = .05, probe_width = .05, envelope_span = .1, envelope_width = .05)
    frontier_mask = difficulty < 1.

    base = difficulty_score_fn(p, counts, difficulty = difficulty, frontier_mask = frontier_mask, **kwargs)
    rare = difficulty_score_fn(
        p, counts, difficulty = difficulty, frontier_mask = frontier_mask, **kwargs,
        rare_gain = .75, rare_width = .05, rare_gap = .4, rare_min_p = .05
    )

    assert rare[4] > base[4]

def test_group_ladder_score_fn_scores_each_group():
    p = torch.tensor([1., 1., 0., 0., 0., 1., 1., 1., .5, 0.])
    counts = torch.full_like(p, 10, dtype = torch.long)
    groups = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    kwargs = dict(probe_offset = 2., probe_width = 1., envelope_span = 4., envelope_width = 2.)

    weights = group_ladder_score_fn(p, counts, group_ids = groups, **kwargs)
    per_group = torch.cat([ladder_score_fn(p[groups == group], counts[groups == group], **kwargs) for group in groups.unique()])

    assert torch.allclose(weights, per_group)
    # one global ladder cannot give both groups their own probe
    assert not torch.allclose(weights, ladder_score_fn(p, counts, **kwargs))

    normed = group_ladder_score_fn(p, counts, group_ids = groups, normalize_groups = True, **kwargs)
    weighted = group_ladder_score_fn(p, counts, group_ids = groups, group_weights = {0: 2., 1: 1.}, **kwargs)

    for group, size in ((0, 5), (1, 5)):
        mask = groups == group
        assert torch.allclose(normed[mask], per_group[mask] / size)
        assert torch.allclose(weighted[mask], per_group[mask] * (2. if group == 0 else 1.))

    assert group_ladder_score_fn(torch.empty(0), group_ids = torch.empty(0)).numel() == 0

def test_rare_probe_tail_and_group_validation():
    p = torch.tensor([1., 0.])
    counts = torch.full_like(p, 10, dtype = torch.long)

    for kwargs, match in (
        (dict(rare_gain = -1.), 'rare_gain'),
        (dict(rare_gain = 1., rare_width = 0.), 'rare_width'),
        (dict(rare_gain = 1., rare_gap = -1.), 'rare_gap'),
        (dict(rare_gain = 1., rare_min_count = -1), 'rare_min_count'),
        (dict(rare_gain = 1., rare_min_p = 1.1), 'rare_min_p'),
        (dict(tail_gain = -.1), 'tail_gain'),
        (dict(tail_gain = .1), 'tail_mask'),
        (dict(tail_mask = torch.tensor([True]), tail_gain = .1), 'tail_mask length'),
    ):
        with pytest.raises(AssertionError, match = match):
            ladder_score_fn(p, counts, **kwargs)

    for kwargs, match in (
        (dict(group_ids = torch.tensor([0])), 'group_ids length'),
        (dict(group_ids = torch.tensor([0, 1]), tail_mask = torch.tensor([True])), 'tail_mask length'),
        (dict(group_ids = torch.tensor([0, 1]), group_weights = [1.]), 'group_weights length'),
    ):
        with pytest.raises(AssertionError, match = match):
            group_ladder_score_fn(p, counts, **kwargs)

def test_difficulty_score_fn_collapses_replicas_and_smooths_by_difficulty():
    # six replicas at each of four difficulty levels; the frontier is the level
    # whose aggregate success clears the threshold
    difficulty = torch.tensor([0., 0., 0., .25, .25, .25, .5, .5, .5, 1., 1., 1.])
    p = torch.tensor([1., 1., 1., 1., .8, .9, .2, .3, .1, 0., 0., 0.])
    counts = torch.full_like(p, 10, dtype = torch.long)

    assert difficulty_frontier(p, counts, difficulty) == .25

    weights = difficulty_score_fn(p, counts, difficulty = difficulty, probe_offset = .03, probe_width = .02, envelope_span = .09)

    # all replicas at the same difficulty share one weight
    assert torch.allclose(weights[:3], weights[:1].expand(3))
    assert torch.allclose(weights[3:6], weights[3:4].expand(3))
    # probe is above the frontier, native tail is suppressed
    assert weights[6:9].max() > weights[9:].max()

def test_build_difficulty_bank_layout():
    def family(name):
        return lambda w: (lambda rng, idx = 0, step = 0: np.array([w, int(idx), name]))

    configs, difficulty, native = build_difficulty_bank(
        (family(0), family(1), family(2)), family(3),
        ladder_size = 12, native_size = 4, max_difficulty = .9,
        schedule = (0, 1, 0, 2),
    )

    assert len(configs) == 16 and native.sum() == 4
    assert np.all(np.diff(difficulty[:12]) >= 0.)
    assert difficulty[11] <= .9 + 1e-6
    assert np.all(difficulty[12:] == 1.)

    kinds = [int(configs[i](np.random.default_rng(0))[2]) for i in range(4)]
    assert kinds == [0, 1, 0, 2]

def test_difficulty_frontier_can_ignore_the_native_tail():
    difficulty = torch.tensor([0., .25, .5, .75, 1., 1., 1.])
    p = torch.tensor([1., 1., 0., 0., 1., 1., 1.])
    counts = torch.full_like(p, 10, dtype = torch.long)

    assert difficulty_frontier(p, counts, difficulty, frontier_mask = difficulty < 1.) == .25
    # without the mask the solved native tail pulls the frontier up
    assert difficulty_frontier(p, counts, difficulty) > .25

def test_difficulty_score_fn_matches_ladder_score_fn_on_a_uniform_rung():
    n = 20
    p = torch.linspace(1., 0., n)
    counts = torch.full((n,), 10, dtype = torch.long)
    difficulty = torch.linspace(0., .96, n)

    index_weights = ladder_score_fn(p, counts, probe_offset = 5., probe_width = 2., envelope_span = 15., envelope_width = 2.)
    diff_weights = difficulty_score_fn(
        p, counts, difficulty = difficulty,
        probe_offset = 5. / n, probe_width = 2. / n, envelope_span = 15. / n, envelope_width = 2. / n,
    )

    assert torch.allclose(index_weights, diff_weights, atol = 2e-2)

def test_score_functions_handle_empty_banks():
    p = torch.empty(0)
    counts = torch.empty(0, dtype = torch.long)

    assert sgs_score_fn(p, counts).numel() == 0
    assert ladder_score_fn(p, counts).numel() == 0
    assert difficulty_score_fn(p, counts, difficulty = torch.empty(0)).numel() == 0
    assert ladder_frontier_index(p, counts) == 0
    assert difficulty_frontier(p, counts, torch.empty(0)) == 0.05

def test_score_functions_accept_missing_counts():
    p = torch.tensor([.2, .8])

    assert ladder_score_fn(p).shape == (2,)
    assert difficulty_score_fn(p, difficulty = torch.tensor([0., 1.])).shape == (2,)
    assert ladder_frontier_index(p) >= 0

def test_ladder_frontier_fallback_is_clamped_and_kernel_must_be_odd():
    p = torch.tensor([1., 0., 0.])
    counts = torch.zeros(3, dtype = torch.long)

    assert ladder_frontier_index(p, counts, fallback = 99) == 2

    with pytest.raises(AssertionError, match = 'odd'):
        ladder_frontier_index(p, counts, kernel = 4)

    with pytest.raises(AssertionError, match = 'counts length'):
        ladder_frontier_index(p, torch.zeros(2, dtype = torch.long))

def test_difficulty_score_fn_validates_and_handles_masked_native():
    p = torch.tensor([1., .5, 0., 1.])
    counts = torch.full_like(p, 10, dtype = torch.long)
    difficulty = torch.tensor([0., .5, 1., 1.])

    with pytest.raises(AssertionError, match = 'difficulty length'):
        difficulty_score_fn(p, counts, difficulty = torch.tensor([0., .5]))

    with pytest.raises(AssertionError, match = 'finite'):
        difficulty_score_fn(p, counts, difficulty = torch.tensor([0., .5, float('nan'), 1.]))

    with pytest.raises(AssertionError, match = 'frontier_mask length'):
        difficulty_frontier(p, counts, difficulty, frontier_mask = torch.tensor([True, False]))

    with pytest.raises(AssertionError, match = 'positive'):
        ladder_score_fn(p, counts, probe_width = 0.)

    with pytest.raises(AssertionError, match = 'non-negative'):
        difficulty_score_fn(p, counts, difficulty = difficulty, envelope_span = -1.)

    # all native configs masked out -> no ladder frontier available
    assert difficulty_frontier(p, counts, difficulty, frontier_mask = difficulty < 1.) == .5

def test_difficulty_group_normalization_splits_replica_mass():
    p = torch.tensor([1., .5, .5, 0.])
    counts = torch.full_like(p, 10, dtype = torch.long)
    difficulty = torch.tensor([0., .5, .5, 1.])

    raw = difficulty_score_fn(p, counts, difficulty = difficulty, normalize_groups = False)
    grouped = difficulty_score_fn(p, counts, difficulty = difficulty, normalize_groups = True)

    assert torch.allclose(grouped[1], grouped[2])
    assert torch.isclose(grouped[1] + grouped[2], raw[1])

def test_build_difficulty_bank_edge_cases():
    def family(tag):
        return lambda w: (lambda rng, idx = 0, step = 0: np.array([w, tag, idx]))

    configs, difficulty, native = build_difficulty_bank(
        (family(0), family(1), family(2)), family(3),
        ladder_size = 2, native_size = 0,
    )
    assert len(configs) == 2 and difficulty.shape == (2,) and native.sum() == 0
    assert difficulty[0] == 0. and difficulty[1] == 1.

    configs, _, _ = build_difficulty_bank(
        (family(0), family(1), family(2)), family(3),
        ladder_size = 6, native_size = 2,
    )
    assert [int(configs[i](np.random.default_rng(0))[1]) for i in range(6)] == [0, 1, 2, 0, 1, 2]

    with pytest.raises(AssertionError, match = 'invalid schedule'):
        build_difficulty_bank((family(0), family(1)), family(3), schedule = (0, 2))

    with pytest.raises(AssertionError, match = 'non-empty'):
        build_difficulty_bank((), family(3))

def test_variance_and_uniform_score_fns():
    p = torch.tensor([0.0, 0.5, 1.0, float('nan')])
    counts = torch.tensor([5, 5, 5, 0])

    v_weights = variance_score_fn(p, counts, eps = 0.05, unvisited_weight = 1.0)
    assert v_weights[1] > v_weights[0]
    assert torch.isclose(v_weights[0], v_weights[2])
    assert torch.isclose(v_weights[3], torch.tensor(1.0))

    u_weights = uniform_score_fn(p, counts)
    assert torch.allclose(u_weights, torch.ones(4))

# sampler tests

def test_sgs_sampler_frontier_names_and_paper_aliases():
    configs = [np.array([0.]), np.array([1.]), np.array([2.])]
    named = SGSSampler(configs, frontier_success_rate = .4, kernel_sharpness = 3., seed = 0)
    paper = SGSSampler(configs, target = .4, kappa = 3., seed = 0)

    for sampler in (named, paper):
        sampler.update([0, 1, 2], [1., .5, 0.])

    assert named.frontier_success_rate == named.target == .4
    assert named.kernel_sharpness == named.kappa == 3.
    assert torch.allclose(named.probs, paper.probs)

def test_sgs_sampler_concentrates_on_frontier():
    configs = [np.array([0.1, 0.0]), np.array([0.5, 0.0]), np.array([0.9, 0.0])]
    sampler = SGSSampler(configs, target = 0.5, kappa = 2.0, eps = 0.02, window = 10, seed = 42)

    # config 0: mastered (p = 1.0), config 1: frontier (p = 0.5), config 2: too hard (p = 0.0)
    for _ in range(10):
        sampler.update(0, 1.0)
        sampler.update(2, 0.0)

    for i in range(10):
        sampler.update(1, float(i % 2 == 0))

    p = sampler.success_rates
    assert torch.allclose(p, torch.tensor([1.0, 0.5, 0.0]))

    probs = sampler.probs
    assert probs[1] > 0.75
    assert probs[1] > probs[0] and probs[1] > probs[2]
    frontier = (sampler.success_rates >= 0.1) & (sampler.success_rates <= 0.9)
    assert torch.isclose(probs[frontier].sum(), probs[1])

def test_sgs_sampler_uniform_prob():
    configs = [np.array([0.0]), np.array([1.0])]
    sampler = SGSSampler(configs, uniform_prob = 0.2, seed = 0)

    sampler.update(0, 1.0)
    sampler.update(0, 0.0)
    assert torch.isclose(sampler.success_rates[0], torch.tensor(0.5))

    sampler.update(1, 1.0)
    probs = sampler.probs
    # with uniform_prob = 0.2, each config has at least 0.2 / 2 = 0.1 probability
    assert (probs >= 0.1 - 1e-6).all()
    assert abs(float(probs.sum()) - 1.0) < 1e-6

def test_sgs_sampler_applies_the_eps_floor_and_temperature():
    # the paper's Eq. (2) - kernels floored at eps, logits formed, softmaxed at T (floored at 1)
    configs = [np.array([0.]), np.array([1.]), np.array([2.])]
    sampler = SGSSampler(configs, target = 0.5, kappa = 4., eps = 0.1, temperature = 2., seed = 0)

    sampler.update([0, 1, 2], [1., 0.5, 0.])  # mastered, frontier, hopeless
    weights = sampler.weights

    assert float(weights.min()) < 0.1  # the mastered and hopeless kernels sit under the floor

    floored = weights.clamp(min = 0.1) + 0.1
    tempered = floored ** (1. / 2.)
    assert torch.allclose(sampler.probs, tempered / tempered.sum(), atol = 1e-6)

    # the temperature itself is floored at one, so a lower setting behaves the same
    cool = SGSSampler(configs, target = 0.5, kappa = 4., eps = 0.1, temperature = 0.01, seed = 0)
    cool.update([0, 1, 2], [1., 0.5, 0.])
    assert torch.allclose(cool.probs, floored / floored.sum(), atol = 1e-6)

def test_sgs_add_config_invalidates_cached_statistics():
    sampler = SGSSampler([np.array([0.]), np.array([1.])], seed = 0)
    sampler.update([0], [1.])

    # materialize the caches, then grow the bank

    assert sampler.success_rates.shape == (2,)
    assert sampler.probs.shape == (2,)

    idx = sampler.add_config(np.array([2.]), init_p = 0.5)

    assert idx == 2
    assert sampler.counts[-1] == 1
    assert sampler.success_rates.shape == (3,)
    assert sampler.success_rates[-1] == 0.5
    assert sampler.probs.shape == (3,)

def test_sgs_sampler_custom_hooks_and_schedules():
    configs = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]

    # custom 3-arg score_fn, callable target schedule, and state_transform
    sampler = SGSSampler(
        configs,
        target = lambda step: 0.3 + 0.01 * step,
        score_fn = lambda p, counts, step: (1.0 - p.nan_to_num(0.0)) * torch.tensor([2.0, 1.0]),
        state_transform = lambda cfg, idx, step: cfg + 0.5,
        seed = 0,
    )

    sampler.update([0, 1], [0.5, 0.5])
    assert sampler.weights[0] == 2.0 * sampler.weights[1]

    cfg, idx = sampler.sample()
    assert np.allclose(cfg, configs[idx] + 0.5)

    new_idx = sampler.add_config(np.array([5.0, 6.0]), init_p = 0.5)
    assert new_idx == 2
    assert len(sampler) == 3

def test_sgs_sampler_callable_configs_and_default_prob():
    # entries may be callables drawing states from their own distribution, zero-arg or fed the sampler rng
    bank = [lambda rng: np.full(2, rng.random()), lambda: np.array([3.0, 4.0])]
    sampler = SGSSampler(bank, seed = 0)

    draws = [sampler.sample()[0] for _ in range(20)]
    assert all(d.shape == (2,) for d in draws)
    assert any(np.allclose(d, [3.0, 4.0]) for d in draws)          # zero-arg entry
    assert any(not np.allclose(d, [3.0, 4.0]) for d in draws)      # rng-fed entry

    # same seed reproduces the same draws
    assert np.allclose(SGSSampler(bank, seed = 0).sample()[0], SGSSampler(bank, seed = 0).sample()[0])

    # default_prob = 1. always yields the env-native default arm
    state, idx = SGSSampler(bank, default_prob = 1., seed = 0).sample()
    assert state is None and idx == -1

    # batched draws mix both arms
    cfgs, ids = SGSSampler([np.array([i, 0.]) for i in range(4)], default_prob = 0.5, seed = 0).sample(batch_size = 64)
    assert (ids == -1).any() and (ids >= 0).any()
    assert all(c is None for c, i in zip(cfgs, ids) if i < 0)

# wrapper integration tests

def test_sgs_wrapper_on_top_of_standardize_env_wrapper():
    configs = [np.array([0.2, 0.0]), np.array([0.4, 0.0]), np.array([0.8, 0.0])]

    env = StandardizeEnvWrapper(ConfigurableGoalEnv)
    env = SuccessGuidedSamplingWrapper(env, reset_configs = configs, window = 5, seed = 0)

    for _ in range(12):
        obs, info = env.reset()
        assert obs.shape == (1, 2)
        assert 'sgs_config_id' in info

        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(torch.zeros(1, 2))
            done = bool((terminated | truncated).any())

    assert int(env.counts.sum().item()) == 12
    # configs 0 and 1 always succeed (p = 1.0), config 2 always fails (p = 0.0)
    rates = env.success_rates
    if env.counts[0] > 0:
        assert rates[0].item() == 1.0
    if env.counts[2] > 0:
        assert rates[2].item() == 0.0

def test_sgs_wrapper_via_standardize_env_kwargs_and_compose_env():
    configs = [np.array([0.1, 0.0]), np.array([0.9, 0.0])]

    env1 = StandardizeEnvWrapper(
        ConfigurableGoalEnv,
        reset_configs = configs,
        sgs_kwargs = dict(target = 0.6, kappa = 3.0, seed = 0)
    )
    obs, info = env1.reset()
    assert obs.shape == (1, 2)
    assert 'sgs_config_id' in info

    env2 = compose_env(
        ConfigurableGoalEnv,
        'tensor',
        ('sgs', dict(reset_configs = configs, seed = 0))
    )
    obs2, info2 = env2.reset()
    assert 'sgs_config_id' in info2

def test_sgs_wrapper_harvest_and_custom_success_fn():
    configs = [np.array([0.2, 0.0])]

    # harvest new state when episode terminates with reward > 0
    def harvest_fn(obs, reward, terminated, truncated, info):
        if bool(terminated.any()):
            return np.array([0.3, 1.0], dtype = np.float32)
        return None

    env = SGSWrapper(
        StandardizeEnvWrapper(ConfigurableGoalEnv),
        reset_configs = configs,
        success_fn = lambda obs, reward, term, trunc, info: reward * 0.5,
        harvest_fn = harvest_fn,
        seed = 0,
    )

    env.reset()
    env.step(torch.zeros(1, 2))
    env.step(torch.zeros(1, 2))

    # harvested 1 new config and recorded continuous competence 0.5
    assert len(env.sampler) == 2
    assert torch.isclose(env.success_rates[0], torch.tensor(0.5))

def test_sgs_wrapper_vectorized_multiprocessing():
    configs = [np.array([0.1, 1.0]), np.array([0.2, 2.0]), np.array([0.8, 3.0])]

    with MultiprocessingVecEnv(ConfigurableGoalEnv, num_envs = 2, seed = 0) as vec:
        env = StandardizeEnvWrapper(vec)
        env = SuccessGuidedSamplingWrapper(env, reset_configs = configs, seed = 0)

        obs, info = env.reset()
        assert obs.shape == (2, 2)
        assert info['sgs_config_id'].shape == (2,)

        for _ in range(6):
            obs, reward, terminated, truncated, info = env.step(torch.zeros(2, 2))
            assert obs.shape == (2, 2)

        assert int(env.counts.sum().item()) >= 4

def test_sgs_wrapper_explicit_options_override_and_disable():
    configs = [np.array([0.1, 0.0])]
    env = SuccessGuidedSamplingWrapper(StandardizeEnvWrapper(ConfigurableGoalEnv), reset_configs = configs)

    # explicit reset_to_state bypasses sampler
    obs, info = env.reset(options = {'reset_to_state': np.array([9.0, 9.0])})
    assert torch.allclose(obs, torch.tensor([[9.0, 9.0]]))
    assert info['sgs_config_id'][0] == -1

    # disabling wrapper also bypasses sampler
    env.enabled = False
    obs, info = env.reset()
    assert torch.allclose(obs, torch.tensor([[0.0, 0.0]]))
    assert info['sgs_config_id'][0] == -1

def test_sgs_default_score_is_sgs_score_fn():
    configs = [np.array([0.]), np.array([1.]), np.array([2.])]
    sampler, explicit = SGSSampler(configs, seed = 1), SGSSampler(configs, score_fn = sgs_score_fn, seed = 1)

    for s in (sampler, explicit):
        s.update([0, 1], [1., 0.])

    assert torch.allclose(sampler.weights, explicit.weights)

def test_sgs_score_fn_swappable():
    # the beta kernel is just the default - any rule of the bank goes, declaring only what it needs
    sampler = SGSSampler([np.array([0.]), np.array([1.]), np.array([2.])], score_fn = lambda p: 1. - p.nan_to_num(0.), seed = 0)
    sampler.update([0], [1.])

    assert torch.allclose(sampler.weights, torch.tensor([0., 1., 1.]))  # mastered states drop out
    assert len(sampler.trace) == 0  # logging stays opt in

def test_sgs_score_fn_is_injected_with_the_bank_history_and_hparams():
    seen = {}

    def score_fn(p, counts, history, step, window, target):
        seen.update(counts = counts.tolist(), history = [len(h) for h in history], step = step, window = window, target = target)
        return torch.ones_like(p)

    sampler = SGSSampler([np.array([0.]), np.array([1.])], score_fn = score_fn, target = lambda step: 0.1 * step, window = 5, seed = 0)
    sampler.update([0], [1.])
    sampler.update([0], [1.])

    assert sampler.weights.sum() == 2.  # the score is computed lazily, on sampling
    assert seen == dict(counts = [2, 0], history = [2, 0], step = 2, window = 5, target = 0.2)

def test_sgs_score_fn_swapped_for_learning_progress():
    # chase whichever reset state is moving fastest (Baranes & Oudeyer) - only expressible
    # because the raw per state history is injected
    def learning_progress(history):
        older = torch.tensor([np.mean(list(h)[:len(h) // 2]) for h in history])
        recent = torch.tensor([np.mean(list(h)[len(h) // 2:]) for h in history])
        return (recent - older).abs()

    sampler = SGSSampler([np.array([0.]), np.array([1.])], score_fn = learning_progress, window = 4, seed = 0)

    for outcome in (0., 0., 1., 1.):  # state 0 just started succeeding
        sampler.update([0], [outcome])
    for _ in range(4):
        sampler.update([1], [1.])  # state 1 is mastered, no longer moving

    assert torch.allclose(sampler.weights, torch.tensor([1., 0.]))
    assert {sampler.sample()[1] for _ in range(5)} == {0}

def test_sgs_default_sample_is_sgs_sample_fn():
    configs = [np.array([0.]), np.array([1.]), np.array([2.])]
    sampler, explicit = SGSSampler(configs, seed = 3), SGSSampler(configs, sample_fn = sgs_sample_fn, seed = 3)

    for s in (sampler, explicit):
        s.update([0], [1.])
        s.update([2], [0.])

    assert [sampler.sample()[1] for _ in range(8)] == [explicit.sample()[1] for _ in range(8)]

def test_sgs_sample_fn_is_injected_with_the_bank_state_and_rng():
    seen = {}

    def sample_fn(p, counts, history, configs, weights, probs, rng, size, step, window,
                  target, kappa, eps, unvisited_weight, uniform_prob, temperature):
        seen.update(
            p = p.tolist(),
            counts = counts.tolist(),
            history = [len(h) for h in history],
            num_configs = len(configs),
            num_weights = len(weights),
            num_probs = len(probs),
            size = size,
            step = step,
            window = window,
            target = target,
            kappa = kappa,
            eps = eps,
            unvisited_weight = unvisited_weight,
            uniform_prob = uniform_prob,
            temperature = temperature,
            is_rng = isinstance(rng, np.random.Generator),
        )
        return torch.zeros(size, dtype = torch.long)  # tensors are accepted, not just numpy

    sampler = SGSSampler([np.array([0.]), np.array([1.]), np.array([2.])], sample_fn = sample_fn, seed = 0)
    sampler.update([0, 1, 2], [1., 1., 0.])

    states, ids = sampler.sample(batch_size = 2)
    assert (ids == 0).all() and all(np.allclose(state, [0.]) for state in states)
    assert seen == dict(
        p = [1., 1., 0.], counts = [1, 1, 1], history = [1, 1, 1], num_configs = 3,
        num_weights = 3, num_probs = 3, size = 2, step = 3, window = 20, target = 0.5,
        kappa = 2., eps = 0.05, unvisited_weight = 1., uniform_prob = 0., temperature = 1., is_rng = True,
    )

def test_sgs_sample_fn_swapped_for_unvisited_first():
    # breadth before depth - try every config before trusting the scores; with
    # unvisited_weight = 0. the raw scores alone would never pick the untried ones
    def unvisited_first(probs, counts, rng, size):
        untried = np.flatnonzero(counts.cpu().numpy() == 0)
        if len(untried) > 0:
            return rng.choice(untried, size = size)
        return sgs_sample_fn(probs, rng, size)  # defer to the default draw

    configs = [np.array([0.]), np.array([1.]), np.array([2.])]
    sampler = SGSSampler(configs, unvisited_weight = 0., sample_fn = unvisited_first, seed = 0)
    sampler.update([0], [1.])

    assert (sampler.weights[1:] == 0.).all()
    assert {sampler.sample()[1] for _ in range(20)} == {1, 2}

    # once every config has been credited, the hook hands back to the default draw
    sampler.update([1], [1.])
    sampler.update([2], [1.])
    assert {sampler.sample()[1] for _ in range(30)} == {0, 1, 2}

def test_sgs_sample_fn_swapped_for_a_custom_sampling_distribution():
    # the beta shape is only the default - a custom sampler builds its own from the injected
    # success rates and hparams, here re-centered on a lower competence, much sharper
    def shifted_beta_sample_fn(p, counts, rng, size, kappa, eps):
        weights = sgs_score_fn(p, counts, target = 0.2, kappa = 20. * kappa, eps = eps)
        probs = weights / weights.sum()
        return rng.choice(len(probs), size = size, p = probs.numpy())

    configs = [np.array([0.]), np.array([1.]), np.array([2.])]
    sampler = SGSSampler(configs, sample_fn = shifted_beta_sample_fn, seed = 0)
    sampler.update([0, 1, 2], [0.2, 0.5, 0.8])

    assert {sampler.sample()[1] for _ in range(20)} == {0}

def test_sgs_sampler_logs_progression_to_memory_and_file(tmp_path):
    log_path = tmp_path / 'nested' / 'sgs.csv'
    sampler = SGSSampler([np.array([0.]), np.array([1.])], log_every = 2, log_path = log_path, seed = 0)

    sampler.update([0], [1.])
    assert len(sampler.trace) == 0  # nothing until log_every episodes are credited

    sampler.update([1], [0.])
    assert sampler.trace[0]['step'] == 2
    assert torch.allclose(sampler.trace[0]['success_rates'], torch.tensor([1., 0.]))

    log = log_path.read_text().strip().split('\n')
    assert log[0] == 'step,success_rate_0,success_rate_1,prob_0,prob_1' and len(log) == 2
    assert len(SGSSampler([np.array([0.])]).trace) == 0  # off by default

def test_sgs_wrapper_progression_logging(tmp_path):
    log_path = tmp_path / 'sgs.csv'
    env = SuccessGuidedSamplingWrapper(
        StandardizeEnvWrapper(ConfigurableGoalEnv),
        reset_configs = [np.array([0.2, 0.0])], log_every = 1, log_path = log_path, seed = 0
    )

    for _ in range(2):
        env.reset()
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(torch.zeros(1, 2))
            done = bool((terminated | truncated).any())

    assert len(env.trace) == 2 and len(log_path.read_text().strip().split('\n')) == 3  # header + 2 rows

class AutoResettingGoalEnv(ConfigurableGoalEnv):
    autoreset_mode = True

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)

        if term or trunc:
            self.state, self.t = np.zeros(2, dtype = np.float32), 0  # resets itself, ignoring requested configs

        return obs, reward, term, trunc, info

def test_sgs_wrapper_autoreset_without_slot_reset_does_not_credit_configs():
    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SuccessGuidedSamplingWrapper(StandardizeEnvWrapper(AutoResettingGoalEnv), reset_configs = configs, seed = 0)
    assert env.autoresets and reset_env_at(env.env, 0) is None

    env.reset()
    for _ in range(12):
        env.step(torch.zeros(1, 2))  # env autoresets internally afterwards, with no explicit reset calls

    # only the explicitly initialized episode count is credited, not the env's own autoreset episodes

    assert int(env.counts.sum().item()) == 1

def test_sgs_wrapper_autoresets_single_env_without_env_autoreset():
    # an AsyncVectorEnv worker is a single env with no slot-reset path; the
    # wrapper can own the reset and apply the next sampled config itself
    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SuccessGuidedSamplingWrapper(
        StandardizeEnvWrapper(ConfigurableGoalEnv),
        reset_configs = configs,
        autoresets = True,
        seed = 0,
    )

    obs, _ = env.reset()
    for _ in range(6):
        obs, _, terminated, truncated, _ = env.step(torch.zeros(1, 2))
        if bool(terminated.any()) or bool(truncated.any()):
            idx = int(env.current_config_ids[0])
            assert idx in (0, 1)
            assert np.allclose(obs.numpy().reshape(-1), configs[idx])

    assert int(env.counts.sum().item()) >= 3

def test_sgs_wrapper_can_disable_reseeding():
    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SuccessGuidedSamplingWrapper(
        StandardizeEnvWrapper(ConfigurableGoalEnv),
        reset_configs = configs,
        autoresets = False,
        seed = 0,
    )

    env.reset()
    initial = env.current_config_ids.copy()

    for _ in range(2):
        _, _, terminated, truncated, _ = env.step(torch.zeros(1, 2))

    assert np.array_equal(env.current_config_ids, initial)
    assert int(env.counts.sum().item()) == 1
    assert bool(terminated.any()) or bool(truncated.any())

def test_sgs_wrapper_set_state_fn_still_credits_configs():
    reset_ids = []

    def set_state_fn(env, state, cfg_id, obs):
        reset_ids.append(int(cfg_id))

    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SuccessGuidedSamplingWrapper(
        StandardizeEnvWrapper(AutoResettingGoalEnv),
        reset_configs = configs,
        set_state_fn = set_state_fn,
        seed = 0
    )

    env.reset()
    for _ in range(12):
        env.step(torch.zeros(1, 2))

    # a set_state hook re-initializes every autoreset slot, so all episodes are credited

    assert len(reset_ids) > 0
    assert int(env.counts.sum().item()) > 1

def test_sgs_wrapper_default_p_uses_native_reset():
    configs = [np.array([0.9, 0.9])]
    env = SuccessGuidedSamplingWrapper(StandardizeEnvWrapper(ConfigurableGoalEnv), reset_configs = configs, default_prob = 1., seed = 0)

    for _ in range(3):
        obs, info = env.reset()
        assert info['sgs_config_id'][0] == -1              # no config credited
        assert torch.allclose(obs, torch.zeros_like(obs))  # env-native reset, not the config
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(torch.zeros(1, 2))
            done = bool((terminated | truncated).any())

    assert int(env.counts.sum().item()) == 0

def test_sgs_wrapper_default_p_mixes_both_arms():
    configs = [np.array([0.9, 0.9])]
    env = SuccessGuidedSamplingWrapper(StandardizeEnvWrapper(ConfigurableGoalEnv), reset_configs = configs, default_prob = 0.5, seed = 0)

    ids = {int(env.reset()[1]['sgs_config_id'][0]) for _ in range(30)}
    assert ids == {-1, 0}

def test_sgs_wrapper_default_p_on_autoreset_does_not_credit():
    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SuccessGuidedSamplingWrapper(StandardizeEnvWrapper(AutoResettingGoalEnv), reset_configs = configs, default_prob = 1., seed = 0)

    env.reset()
    for _ in range(12):
        env.step(torch.zeros(1, 2))

    assert int(env.counts.sum().item()) == 0

# realistic PushT samples: easy / medium / hard, one bank per task

PUSHT2D_BANK = np.array([
    [272.97055, 239.02942, 226.30151, 240.69849, 0.7853982],
    [170.81690, 177.15855, 288.44583, 263.36810, 0.7077053],
    [438.00000, 341.00000, 289.00000, 263.00000, 2.7336407],
], dtype = np.float32)

PUSHT3D_BANK = np.array([
    [-0.317898, 0.248795, -1.047198, -0.313688, 0.239724, -1.047198, 0.370400, 0.282700, 0.417400, -2.759700, -0.277800, 3.205000, 2.116500],
    [-0.149759, 0.010774, -0.971576, -0.180564, 0.055424, -1.047198, 0.543312, 0.239741, 0.165077, -2.625493, 0.068437, 2.994516, 1.857625],
    [-0.250336, -0.162715, -2.069528, -0.156000, -0.100000, -1.047198, 0.669030, 0.230069, 0.087880, -2.699870, -0.133435, 2.888845, 1.677404],
], dtype = np.float32)

@pytest.mark.parametrize('bank, state_dim', [(PUSHT2D_BANK, 5), (PUSHT3D_BANK, 13)], ids = ['pusht2d', 'pusht3d'])
def test_sgs_realistic_easy_medium_hard(bank, state_dim):
    assert bank.shape == (3, state_dim)
    assert np.isfinite(bank).all()

    sampler = SGSSampler(bank, target = .5, kappa = 2., eps = .05, window = 5, seed = 0)

    for _ in range(2):
        sampler.update([0, 1, 2], [1., .5, 0.])

    probs = sampler.probs
    assert probs.shape == (3,)
    assert torch.isclose(probs.sum(), torch.tensor(1.), atol = 1e-6)
    assert int(probs.argmax()) == 1

def test_frontier_ignores_unvisited_and_isolated_rungs():
    frontier = lambda p, counts: ladder_frontier_index(p, counts, threshold = .25, min_count = 2, kernel = 5, fallback = 0)

    # rungs 0..4 visited, rungs 5..19 untouched
    p, counts = torch.full((20,), float('nan')), torch.zeros(20, dtype = torch.long)
    p[:5], counts[:5] = torch.tensor([.7, .5, .4, .35, .35]), torch.tensor([6, 6, 4, 3, 2])

    # unvisited neighbors must not dilute rung 4 into a fake failure
    assert frontier(p, counts) == 4

    # a lone lucky rung far ahead must not teleport the frontier
    p[15], counts[15] = 1., 2
    assert frontier(p, counts) == 4

    # nor when it is the only visited rung in the bank
    lone, lone_counts = torch.full((20,), float('nan')), torch.zeros(20, dtype = torch.long)
    lone[15], lone_counts[15] = 1., 2
    assert frontier(lone, lone_counts) == 0

def test_frontier_small_banks_and_unweighted_boundary_smoothing():
    # banks shorter than kernel (e.g. 1, 2, 3 rungs with kernel = 5) and kernel = 1 must never pad-fail
    for n in (1, 2, 3):
        p = torch.full((n,), 0.8)
        counts = torch.full((n,), 5, dtype = torch.long)
        assert ladder_frontier_index(p, counts, threshold = 0.5, kernel = 5) == n - 1
        assert ladder_frontier_index(p, None, threshold = 0.5, kernel = 5) == n - 1
        assert ladder_frontier_index(p, counts, threshold = 0.5, kernel = 1) == n - 1

    # unweighted smoothing (counts = None or min_count = 0) must not depress boundaries via zero-padding
    p_uniform = torch.full((6,), 0.8)
    assert ladder_frontier_index(p_uniform, None, threshold = 0.75, kernel = 5) == 5
    assert ladder_frontier_index(p_uniform, torch.ones(6, dtype = torch.long), threshold = 0.75, min_count = 0, kernel = 5) == 5

    diffs = torch.linspace(0., 1., 3)
    assert difficulty_frontier(torch.tensor([0.9, 0.9, 0.1]), torch.tensor([5, 5, 5]), diffs, threshold = 0.5, kernel = 5) == pytest.approx(float(diffs[1]))

def test_sgs_logging_skips_uncredited_and_hits_batched_milestones():
    sampler = SGSSampler([np.array([0.]), np.array([1.])], log_every = 2, seed = 0)

    # uncredited (-1) updates must never produce a step-0 snapshot
    sampler.update([-1, -1], [1., 0.])
    assert len(sampler.trace) == 0

    # batched update crossing multiple milestones must record each one
    sampler.update([0, 1, 0, 1], [1., 0., 1., 1.])
    assert [snap['step'] for snap in sampler.trace] == [2, 4]

    # trailing uncredited update must not duplicate step 4
    sampler.update([-1], [1.])
    assert [snap['step'] for snap in sampler.trace] == [2, 4]

def test_sgs_wrapper_owns_reset_with_default_prob_fallback():
    env = SGSWrapper(
        StandardizeEnvWrapper(ConfigurableGoalEnv),
        [np.array([0.2, 0.0])],
        autoresets = True,
        default_prob = 1.,
        seed = 0,
    )
    env.reset()

    # episode finishes and default_prob = 1 draws None — wrapper must still reset the inner env
    for _ in range(12):
        obs, _, term, trunc, _ = env.step(torch.zeros(1, 2))
        if bool((term | trunc).any()):
            break

    # next step must succeed rather than crashing DoneTrackerWrapper.needs_reset
    obs, *_ = env.step(torch.zeros(1, 2))
    assert obs.shape == (1, 2)

def test_sgs_wrapper_reset_at_updates_slot_state():
    class SlotEnv:
        num_envs = 2
        is_vector = True

        def __init__(self):
            self.states = np.zeros((2, 2), dtype = np.float32)

        def reset(self, *, options = None, **kwargs):
            self.states[:] = 0.
            return self.states.copy(), {}

        def reset_at(self, index, *, seed = None, options = None):
            if isinstance(options, dict) and 'reset_to_state' in options:
                self.states[index] = np.asarray(options['reset_to_state'], dtype = np.float32)
            return self.states[index].copy(), {}

        def step(self, action):
            return self.states.copy(), np.ones(2, dtype = np.float32), np.array([True, False]), np.zeros(2, dtype = bool), {}

    bank = [np.array([1., 1.], dtype = np.float32), np.array([2., 2.], dtype = np.float32)]
    env = SGSWrapper(SlotEnv(), bank, default_prob = 0., seed = 0)
    env.reset()
    env.step(None)

    out = reset_env_at(env, 0)
    assert out is not None
    slot_obs, slot_info = out
    assert slot_obs.shape == (2,)
    assert slot_info['sgs_config_id'] == int(env.current_config_ids[0])
    assert not env._done_since_reset[0]

def test_frontier_score_fns_work_directly_and_via_partial_in_sampler():
    configs = [np.array([float(i)]) for i in range(6)]
    difficulty = torch.linspace(0., 1., 6)
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1])

    for fn in (ladder_score_fn, difficulty_score_fn, group_ladder_score_fn):
        params = inspect.signature(fn).parameters
        assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in params.values())
        assert {'target', 'kappa', 'eps', 'unvisited_weight', 'probe_offset', 'threshold'} <= set(params)

    for score_fn in (
        ladder_score_fn,
        partial(difficulty_score_fn, difficulty = difficulty),
        partial(group_ladder_score_fn, group_ids = group_ids),
    ):
        sampler = SGSSampler(configs, frontier_success_rate = .35, score_fn = score_fn, seed = 0)
        sampler.update(list(range(6)), [1., 1., .5, .2, 0., 0.])
        assert sampler.probs.shape == (6,)
        assert torch.isclose(sampler.probs.sum(), torch.tensor(1.), atol = 1e-6)

    # partial-bound hparams must win over the sampler's defaults instead of being overwritten
    pinned = SGSSampler(
        configs[:3],
        target = 0.5,
        kappa = 2.,
        score_fn = partial(sgs_score_fn, target = 0.9, kappa = 10.),
        seed = 0,
    )
    pinned.update([0, 1, 2], [0.1, 0.5, 0.9])
    assert int(pinned.weights.argmax()) == 2

def test_sgs_score_fn_large_kappa_no_underflow():
    p = torch.tensor([0.0, 0.5, 1.0])
    w = sgs_score_fn(p, target = 0.5, kappa = 500., eps = 0.05)

    assert torch.isfinite(w).all()
    assert torch.isclose(w[1], torch.tensor(1.), atol = 1e-6)
    assert w[0] < 1e-6 and w[2] < 1e-6

    # lists / numpy arrays work seamlessly, mismatched counts length raises
    w_list = sgs_score_fn([0.0, 0.5, 1.0], [5, 5, 5], target = 0.5, kappa = 2.)
    assert w_list.shape == (3,)

    with pytest.raises(AssertionError, match = 'counts length'):
        sgs_score_fn(p, torch.tensor([1, 2]))

def test_sgs_sampler_synced_aliases_and_live_hparam_invalidation():
    sampler = SGSSampler([np.array([0.]), np.array([1.]), np.array([2.])], target = 0.2, kappa = 6., seed = 0)
    sampler.update([0, 1, 2], [0.2, 0.5, 0.9])

    assert int(sampler.probs.argmax()) == 0

    sampler.frontier_success_rate = 0.9
    assert sampler.target == 0.9
    assert int(sampler.probs.argmax()) == 2

    sampler.target = 0.5
    assert sampler.frontier_success_rate == 0.5
    assert int(sampler.probs.argmax()) == 1

    before = sampler.probs.clone()
    sampler.kernel_sharpness = 1.
    assert sampler.kappa == 1.
    assert not torch.allclose(sampler.probs, before)

def test_sgs_sampler_deep_copies_dict_configs():
    cfg = {'qpos': np.array([1., 2.], dtype = np.float32)}
    sampler = SGSSampler([cfg], seed = 0)

    drawn, _ = sampler.sample()
    drawn['qpos'][:] = 99.
    assert np.allclose(sampler.configs[0]['qpos'], [1., 2.])

    added = {'qpos': np.array([3., 4.], dtype = np.float32)}
    idx = sampler.add_config(added)
    added['qpos'][:] = -1.
    assert np.allclose(sampler.configs[idx]['qpos'], [3., 4.])

def test_sgs_wrapper_disable_clears_stale_ids_and_still_resets_when_owned():
    # autoresetting env: disabling must clear stale config ids so subsequent native episodes aren't falsely credited
    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SGSWrapper(StandardizeEnvWrapper(AutoResettingGoalEnv), reset_configs = configs, set_state_fn = lambda *_: None, seed = 0)

    env.reset()
    assert int(env.current_config_ids[0]) in (0, 1)

    env.enabled = False
    for _ in range(10):
        env.step(torch.zeros(1, 2))

    # only the episode started before disabling is credited; subsequent native episodes have id -1
    assert int(env.counts.sum().item()) == 1
    assert int(env.current_config_ids[0]) == -1

    # owned autoreset: disabling must still reset the inner env so DoneTrackerWrapper does not crash
    owned = SGSWrapper(StandardizeEnvWrapper(ConfigurableGoalEnv), reset_configs = configs, autoresets = True, seed = 0)
    owned.reset()
    owned.enabled = False

    for _ in range(6):
        obs, *_ = owned.step(torch.zeros(1, 2))
        assert obs.shape == (1, 2)

    assert int(owned.counts.sum().item()) == 1
    assert int(owned.current_config_ids[0]) == -1

def test_sgs_wrapper_owns_reset_with_set_state_fn():
    applied = []

    def set_state_fn(env, state, cfg_id, obs):
        applied.append(int(cfg_id))
        return torch.as_tensor(state, dtype = obs.dtype).reshape_as(obs)

    configs = [np.array([0.2, 0.0]), np.array([0.8, 0.0])]
    env = SGSWrapper(
        StandardizeEnvWrapper(ConfigurableGoalEnv),
        reset_configs = configs,
        autoresets = True,
        set_state_fn = set_state_fn,
        seed = 0,
    )

    env.reset()
    for _ in range(6):
        obs, *_ = env.step(torch.zeros(1, 2))
        assert obs.shape == (1, 2)

    assert len(applied) >= 3
    assert int(env.counts.sum().item()) >= 3



# self-play multi-player coupled matches

class _SelfPlayVecEnv:
    """Mock 2-player self-play batched env: M matches exposed as 2*M player streams."""

    def __init__(self, num_matches: int = 4, layout: str = 'stacked'):
        self.num_matches = num_matches
        self.num_envs = 2 * num_matches
        self.layout = layout
        self.autoresets = False
        self.difficulties = np.zeros(num_matches, dtype = np.float32)

    def _obs(self):
        if self.layout == 'stacked':
            return np.concatenate([self.difficulties, -self.difficulties])[:, None]
        return np.stack([self.difficulties, -self.difficulties], axis = 1).reshape(-1, 1)

    def reset(self, *, seed = None, options = None):
        if isinstance(options, dict) and 'reset_to_state' in options:
            states = options['reset_to_state']
            self.difficulties = np.asarray(states, dtype = np.float32).reshape(self.num_matches)
        return self._obs(), {}

    def reset_at(self, match_idx: int, seed = None, options = None):
        if isinstance(options, dict) and 'reset_to_state' in options:
            self.difficulties[match_idx] = float(options['reset_to_state'])
        d = self.difficulties[match_idx]
        return np.array([[d], [-d]], dtype = np.float32), {}

    def step(self, actions):
        # Player 0 scores (+1) when skill >= difficulty, player 1 scores 0 -> decisive match!
        skill = float(np.asarray(actions).reshape(-1)[0])
        p0_win = (skill >= self.difficulties).astype(np.float32)
        p1_win = np.zeros(self.num_matches, dtype = np.float32)
        if self.layout == 'stacked':
            rew = np.concatenate([p0_win, p1_win])
        else:
            rew = np.stack([p0_win, p1_win], axis = 1).reshape(-1)
        term = np.ones(self.num_envs, dtype = bool)
        trunc = np.zeros(self.num_envs, dtype = bool)
        return self._obs(), rew, term, trunc, {}


@pytest.mark.parametrize('layout', ['stacked', 'interleaved'])
def test_sgs_self_play_coupled_matches_and_any_reduction(layout):
    bank = [0.2, 0.4, 0.6, 0.8]
    raw = _SelfPlayVecEnv(num_matches = 4, layout = layout)
    env = SGSWrapper(
        raw,
        bank,
        num_players = 2,
        player_layout = layout,
        match_success_reduce = 'any',
        success_fn = lambda obs, rew, term, trunc, info: rew > 0.5,
        autoresets = True,
        frontier_success_rate = 0.5,
        kernel_sharpness = 4.,
        window = 20,
        seed = 0,
    )

    obs, info = env.reset()
    assert env.num_matches == 4
    assert len(env.current_config_ids) == 4
    assert len(info['sgs_config_id']) == 4

    # Both players in each match share the exact same sampled court difficulty
    for m in range(4):
        expected = bank[env.current_config_ids[m]]
        if layout == 'stacked':
            assert np.isclose(obs[m, 0], expected)
            assert np.isclose(obs[4 + m, 0], -expected)
        else:
            assert np.isclose(obs[2 * m, 0], expected)
            assert np.isclose(obs[2 * m + 1, 0], -expected)

    # With skill=0.5, bank[0..1] (0.2, 0.4) have 100% decisive match success (NOT capped at 0.5!)
    # and bank[2..3] (0.6, 0.8) have 0% match success.
    for _ in range(30):
        obs, rew, term, trunc, info = env.step(np.full((8, 1), 0.5, dtype = np.float32))

    rates = env.success_rates
    assert int(env.counts.sum().item()) == 30 * 4  # 1 update per match, not 2!
    assert rates[0].item() > 0.99 and rates[1].item() > 0.99
    assert rates[2].item() < 0.01 and rates[3].item() < 0.01

def test_parse_bank_no_auto_name_collision_with_explicit_group_name():
    from env_ssl_wrapper.sgs import parse_bank

    bank = [
        dict(name = 'group_1', configs = [0.1, 0.2]),
        [0.3, 0.4],
        [0.5, 0.6],
    ]
    leaves, root, groups = parse_bank(bank)
    assert len(leaves) == 6
    assert 'group_1' in groups
    assert len(groups) == 4  # 3 child groups + root

def test_sgs_write_match_obs_no_aliasing_and_nested_multiplayer():
    class AliasingFinalObsVecEnv:
        num_envs = 2
        is_vector = True
        autoresets = True

        def reset(self, **kwargs):
            return torch.tensor([[1., 1.], [2., 2.]]), {}

        def reset_at(self, index, seed = None, options = None):
            val = options['reset_to_state'] if isinstance(options, dict) and 'reset_to_state' in options else 9.
            return torch.full((2,), float(val)), {}

        def step(self, action):
            obs = torch.tensor([[5., 5.], [6., 6.]])
            # intentionally alias final_observation to the same tensor as obs
            info = dict(final_observation = obs, _final_observation = torch.tensor([True, False]), is_success = torch.tensor([True, False]))
            return obs, torch.ones(2), torch.tensor([True, False]), torch.zeros(2, dtype = torch.bool), info

    env = SGSWrapper(AliasingFinalObsVecEnv(), [10., 20.], seed = 0)
    env.reset()
    obs, _, _, _, info = env.step(None)
    # slot 0 was reseeded to 10 or 20, while aliased final_observation must stay untouched at 5.0
    assert obs[0, 0].item() in (10., 20.)
    assert torch.allclose(info['final_observation'][0], torch.tensor([5., 5.]))

    # nested dict obs in multi-player self-play
    class NestedSelfPlayEnv:
        num_envs = 4
        is_vector = True

        def reset(self, **kwargs):
            return dict(state = dict(pos = torch.zeros(4, 2))), {}

        def reset_at(self, match_idx, seed = None, options = None):
            val = float(options['reset_to_state'])
            return dict(state = dict(pos = torch.tensor([[val, val], [-val, -val]]))), {}

        def step(self, action):
            return (
                dict(state = dict(pos = torch.zeros(4, 2))),
                torch.ones(4),
                torch.tensor([True, False, True, False]),
                torch.zeros(4, dtype = torch.bool),
                {},
            )

    sp = SGSWrapper(NestedSelfPlayEnv(), [3., 4.], num_players = 2, autoresets = True, seed = 0)
    sp.reset()
    obs_sp, *_ = sp.step(None)
    assert obs_sp['state']['pos'][0, 0].item() in (3., 4.)
    assert obs_sp['state']['pos'][2, 0].item() == -obs_sp['state']['pos'][0, 0].item()

def test_frontier_ignores_nan_entries_with_counts():
    from env_ssl_wrapper import difficulty_frontier

    p = torch.tensor([1.0, float('nan'), 0.0])
    counts = torch.tensor([5, 5, 5])
    diff = torch.tensor([0.1, 0.5, 0.5])
    # the NaN replica at 0.5 must not count as 5 visited samples inflating level_c
    star = difficulty_frontier(p, counts, diff, threshold = 0.25, min_count = 6, kernel = 1, fallback = 0.0)
    assert star == pytest.approx(0.0)
