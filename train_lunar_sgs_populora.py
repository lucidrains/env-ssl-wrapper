# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "ccbp-pytorch>=0.0.4",
#     "einops>=0.8.1",
#     "env-ssl-wrapper",
#     "fire",
#     "gymnasium[box2d]",
#     "mean-conc-beta",
#     "numpy>=1.24",
#     "populora>=0.6.3",
#     "torch>=2.5",
#     "x-mlps-pytorch",
#     "x-ppo>=0.0.7",
# ]
# ///
#
# Success-Guided Sampling + PopuLoRA elite preservation on sparse continuous LunarLander-v3
#
#   uv run train_lunar_sgs_populora.py                     # PopuLoRA 2+1 + stage-advance elite merge
#   uv run train_lunar_sgs_populora.py --ablate            # monolithic PPO ablation
#   uv run train_lunar_sgs_populora.py --compare           # run both arms on the same seed
#   uv run train_lunar_sgs_populora.py --use-ccbp          # wrap AdamW with ccbp-pytorch

from __future__ import annotations

import math
import time

import fire
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ccbp_pytorch import CCBP, NeuronConfig
from einops import rearrange
from gymnasium.envs.box2d.lunar_lander import FPS, LEG_AWAY, LEG_DOWN, SCALE, VIEWPORT_H, VIEWPORT_W, LunarLander
from mean_conc_beta import Beta
from populora import HallOfFame, Population
from x_mlps_pytorch.residual_normed_mlp import ResidualNormedMLP
from x_ppo import calc_gae, hpo_actor_loss

from env_ssl_wrapper import SGSSampler, ladder_frontier_index, ladder_score_fn

# constants

DIM_OBS = 9
DIM_ACT = 2
NUM_STAGES = 4
RUNGS_PER_STAGE = 12

HALF_W = VIEWPORT_W / SCALE / 2.
HALF_H = VIEWPORT_H / SCALE / 2.
FOOT = LEG_DOWN / SCALE

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def reset_adam_slot_(opt, slot):
    for group in opt.param_groups:
        for p in group['params']:
            state = opt.state.get(p)
            if not state:
                continue
            for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                if key in state and state[key].ndim >= 1 and state[key].shape[0] > slot:
                    state[key][slot].zero_()

# sparse continuous lunar lander with exact rigid-body reset

class SparseLunarEnv(LunarLander):
    def __init__(self, max_steps = 250):
        super().__init__(continuous = True)
        self.max_steps = max_steps
        self._settled = 0
        self._steps = 0

    def _obs(self):
        pos, vel = self.lander.position, self.lander.linearVelocity
        ang = float(self.lander.angle)

        return np.array([
            (pos.x - HALF_W) / HALF_W,
            (pos.y - (self.helipad_y + FOOT)) / HALF_H,
            vel.x * HALF_W / FPS,
            vel.y * HALF_H / FPS,
            math.sin(ang),
            math.cos(ang),
            20. * self.lander.angularVelocity / FPS,
            float(self.legs[0].ground_contact),
            float(self.legs[1].ground_contact),
        ], dtype = np.float32)

    def _set_state(self, s):
        x, y = float(s[0]) * HALF_W + HALF_W, float(s[1]) * HALF_H + self.helipad_y + FOOT
        vx, vy, om = float(s[2]) * FPS / HALF_W, float(s[3]) * FPS / HALF_H, float(s[5]) * FPS / 20.
        ang = float(s[4])
        c, sn = math.cos(ang), math.sin(ang)

        self.world.ClearForces()
        self.lander.position, self.lander.angle = (x, y), ang
        self.lander.linearVelocity, self.lander.angularVelocity = (vx, vy), om
        self.lander.awake = True

        for leg, sign in zip(self.legs, (-1, 1)):
            lx = -sign * LEG_AWAY / SCALE
            leg.position, leg.angle = (x + c * lx, y + sn * lx), ang + sign * 0.05
            leg.linearVelocity, leg.angularVelocity = (vx, vy), om
            leg.ground_contact, leg.awake = False, True

        self.game_over, self.prev_shaping = False, None

    def reset(self, *, seed = None, options = None):
        _, info = super().reset(seed = seed, options = options)
        self._settled, self._steps = 0, 0

        state = (options or {}).get('reset_to_state')
        if exists(state):
            self._set_state(state)

        return self._obs(), dict(info, success = False)

    def step(self, action):
        raw, r, term, trunc, info = super().step(np.clip(action, -1., 1.))
        self._steps += 1
        x, y, vx, vy, ang, vang, l1, l2 = map(float, raw)

        crashed = bool(self.game_over or abs(x) >= 1. or (term and r < 0.))
        on_pad = abs(x) <= 0.24 and y <= 0.09 and l1 > 0.5 and l2 > 0.5
        calm = abs(vx) < 0.12 and abs(vy) < 0.12 and abs(ang) < 0.20 and abs(vang) < 0.15
        self._settled = (self._settled + 1) if (on_pad and calm and not crashed) else 0

        slept = not self.lander.awake and not crashed and abs(x) <= 0.25 and abs(ang) < 0.25
        success = bool(self._settled >= 4 or slept)
        done_term = success or crashed
        done_trunc = not done_term and (trunc or self._steps >= self.max_steps)

        return self._obs(), float(success), done_term, done_trunc, dict(info, success = success)

# 4-stage reverse-altitude SGS ladder

def build_sgs_ladder():
    configs = []

    def add_stage(y_lo, y_hi, x, vx, vy_lo, vy_hi, ang, vang):
        for r in range(RUNGS_PER_STAGE):
            w = (r + 1) / RUNGS_PER_STAGE
            def sample(rng, *_, w = w):
                return np.array([
                    rng.uniform(-x[0] - x[1] * w, x[0] + x[1] * w),
                    rng.uniform(y_lo[0] + y_lo[1] * w, y_hi[0] + y_hi[1] * w),
                    rng.uniform(-vx[0] - vx[1] * w, vx[0] + vx[1] * w),
                    rng.uniform(vy_lo[0] - vy_lo[1] * w, vy_hi),
                    rng.uniform(-ang[0] - ang[1] * w, ang[0] + ang[1] * w),
                    rng.uniform(-vang[0] - vang[1] * w, vang[0] + vang[1] * w),
                ], dtype = np.float32)
            configs.append(sample)

    add_stage((0.06, 0.08), (0.14, 0.16), (0.04, 0.11), (0.04, 0.10), (-0.18, 0.14), 0.02, (0.04, 0.14), (0.05, 0.10))
    add_stage((0.28, 0.20), (0.44, 0.28), (0.16, 0.26), (0.15, 0.22), (-0.36, 0.16), 0.05, (0.18, 0.24), (0.15, 0.20))
    add_stage((0.68, 0.22), (0.88, 0.26), (0.40, 0.26), (0.35, 0.28), (-0.50, 0.22), 0.10, (0.40, 0.48), (0.35, 0.35))

    for r in range(RUNGS_PER_STAGE):
        w = (r + 1) / RUNGS_PER_STAGE
        def sample_top(rng, *_, w = w, r = r):
            if divisible_by(r, 2):
                return None  # native LunarLander-v3 spawn
            side = 1. if rng.random() < 0.5 else -1.
            return np.array([
                side * rng.uniform(0.25, 0.55 + 0.15 * w),
                rng.uniform(1.10, 1.38),
                side * rng.uniform(0.10, 0.35 + 0.25 * w),
                rng.uniform(-0.55, 0.10),
                rng.uniform(-0.75 - 0.35 * w, 0.75 + 0.35 * w),
                rng.uniform(-0.50 - 0.30 * w, 0.50 + 0.30 * w),
            ], dtype = np.float32)
        configs.append(sample_top)

    return configs

def build_eval_banks(configs, per_stage = 24):
    rng = np.random.default_rng(77_777)
    banks = []
    for st in range(NUM_STAGES):
        r0 = st * RUNGS_PER_STAGE
        if st == NUM_STAGES - 1:
            half = per_stage // 2
            bank = [None] * half + [configs[r0 + 2 * (i % (RUNGS_PER_STAGE // 2)) + 1](rng) for i in range(half)]
        else:
            bank = [configs[r0 + (i % RUNGS_PER_STAGE)](rng) for i in range(per_stage)]
        banks.append(bank)
    return banks

def sgs_score_fn(p, counts, target = 0.45, kappa = 4., eps = 1e-4, unvisited_weight = 0.25):
    w = ladder_score_fn(
        p, counts, target = target, kappa = kappa, eps = eps, unvisited_weight = unvisited_weight,
        kernel = 3, threshold = 0.30, probe_offset = 2., probe_width = 3., envelope_span = 7., envelope_width = 3.,
    )
    k_star = ladder_frontier_index(p, counts, threshold = 0.30, min_count = 2, kernel = 3, fallback = 2)
    idx = torch.arange(len(w), device = w.device, dtype = w.dtype)
    return w * torch.exp(-(idx - (float(k_star) + 7.)).clamp(min = 0.) / 4.5)

# policy & populora elite wrapper

def make_mlp(dim_out, hidden = 128, depth = 4):
    return ResidualNormedMLP(
        dim_in = DIM_OBS, dim = hidden, depth = depth, dim_out = dim_out,
        residual_every = 2, activation = nn.SiLU(), final_norm = True,
    )

def mlp_neuron_configs(net):
    configs = [NeuronConfig(param = net.proj_in.weight, bias = net.proj_in.bias)]
    for block in net.layers:
        linears = [seq[0] for seq in block.layers]
        for i, lin in enumerate(linears):
            outgoing = linears[i + 1].weight if i + 1 < len(linears) else None
            configs.append(NeuronConfig(param = lin.weight, bias = lin.bias, outgoing_param = outgoing))
    return configs

class BetaActor(nn.Module):
    def __init__(self, hidden = 176, depth = 4):
        super().__init__()
        self.net = make_mlp(DIM_ACT * 2, hidden = hidden, depth = depth)
        self.beta = Beta()
        self.pop_size = 1

    def dist(self, x):
        return self.beta(rearrange(self.net(x), '... (a d) -> ... a d', d = 2))

    def eval_action(self, x):
        return self.dist(x).mean

    def anchor_reg(self):
        return 0.

    def trainable_params(self):
        return list(self.net.parameters())

    def neuron_configs(self):
        return mlp_neuron_configs(self.net)

class PopuLoRAActor(nn.Module):
    def __init__(self, hidden = 128, depth = 4, pop_size = 2, low_rank = 20, init_std = 0.03):
        super().__init__()
        self.pop_size = pop_size
        self.base_locked = False
        self.net = make_mlp(DIM_ACT * 2, hidden = hidden, depth = depth)
        self.beta = Beta()
        self.pop = Population(self.net, pop_size = pop_size, low_rank = low_rank)
        self.hof = HallOfFame(capacity = 32)

        with torch.no_grad():
            for wu in self.pop.weight_up.values():
                wu.data.normal_(0., init_std)
        self.pop.clear_routing_cache()

        # diverse per-slot exploration and L2 anchor toward the preserved base elite (dW = 0)
        self.slot_ent = torch.tensor([5e-4] if pop_size == 1 else np.geomspace(3e-4, 1.5e-3, pop_size), dtype = torch.float32)
        self.slot_wd = torch.tensor([3e-4] if pop_size == 1 else np.linspace(8e-4, 1e-4, pop_size), dtype = torch.float32)
        self._sync_grad_flags()

    def _sync_grad_flags(self):
        for p in self.net.parameters():
            p.requires_grad_(not self.base_locked)
        for p in (*self.pop.weight_down.parameters(), *self.pop.weight_up.parameters()):
            p.requires_grad_(True)

    def _to_beta(self, params):
        return self.beta(rearrange(params, '... (a d) -> ... a d', d = 2))

    def dist(self, x):
        return self._to_beta(self.pop(x, all_individuals = True))

    def dist_individual(self, x, idx):
        return self._to_beta(self.pop(x, individual = int(idx)))

    def dist_base(self, x):
        hooked = self.pop._hooks_registered
        if hooked:
            self.pop.remove_hooks()
        try:
            return self._to_beta(self.net(x))
        finally:
            if hooked:
                self.pop.register_hooks()

    def eval_action(self, x):
        return self.dist_base(x).mean if self.base_locked else self.dist_individual(x, 0).mean

    def anchor_reg(self):
        if not self.base_locked:
            return 0.
        return sum((wu.square().mean(dim = (1, 2)) * self.slot_wd).sum() for wu in self.pop.weight_up.values())

    def trainable_params(self):
        lora = [*self.pop.weight_down.parameters(), *self.pop.weight_up.parameters()]
        return lora if self.base_locked else [*lora, *self.net.parameters()]

    def neuron_configs(self):
        lora = [
            NeuronConfig(
                param = wd,
                axis = -1,
                outgoing_param = self.pop.weight_up[k],
                outgoing_axis = -1,
                init_fn = lambda t: t.normal_(0., t.shape[1] ** -0.5),
            )
            for k, wd in self.pop.weight_down.items()
        ]
        return lora if self.base_locked else [*lora, *mlp_neuron_configs(self.net)]

    @torch.no_grad()
    def merge_elite_(self, idx, reseed_std = 0.02):
        # archive and fold winning LoRA into base at full rank, then recenter explorers around 0
        self.hof.add(self.pop, int(idx))
        self.pop.select_and_merge_(indices = int(idx), remove_hooks = False, scale = 1.)

        for k, wu in self.pop.weight_up.items():
            wd = self.pop.weight_down[k].data
            for j in range(self.pop_size):
                if j == 0:
                    wu.data[j].zero_()
                elif j == idx:
                    wu.data[j].normal_(0., reseed_std)
                    wd[j].normal_(0., wd.shape[1] ** -0.5)
                else:
                    wu.data[j].mul_(0.35).add_(torch.randn_like(wu.data[j]) * reseed_std)

        self.pop.clear_routing_cache()
        self.base_locked = True
        self._sync_grad_flags()

    @torch.no_grad()
    def heal_slot_(self, bad, donor = None, noise = 0.02):
        # reset a regressed explorer toward the preserved base elite (blended with any healthy sibling)
        for k, wu in self.pop.weight_up.items():
            wd = self.pop.weight_down[k].data
            if exists(donor) and donor != bad:
                wd[bad].copy_(wd[donor])
                wu.data[bad].copy_(0.5 * wu.data[donor] + torch.randn_like(wu.data[bad]) * noise)
            else:
                wd[bad].normal_(0., wd.shape[1] ** -0.5)
                wu.data[bad].normal_(0., noise)
        self.pop.clear_routing_cache()

# batched deterministic rollouts (shared by stage eval and CRN advance probes)

@torch.no_grad()
def run_episodes(envs, states, act_fn, seed_base, max_steps = 250):
    n = len(states)
    obs = np.stack([envs[i].reset(seed = seed_base + i, options = dict(reset_to_state = s))[0] for i, s in enumerate(states)])
    done, succ, steps = np.zeros(n, bool), np.zeros(n, np.float32), 0

    for _ in range(max_steps):
        if done.all():
            break
        active = np.where(~done)[0]
        steps += len(active)
        acts = act_fn(torch.from_numpy(obs[active])).clamp(-1., 1.).numpy()

        for act, i in zip(acts, active):
            obs[i], _, term, trunc, info = envs[i].step(act)
            if term or trunc:
                succ[i], done[i] = float(info['success']), True

    return succ, steps

def evaluate_stages(envs, banks, act_fn):
    return [float(run_episodes(envs, bank, act_fn, seed_base = 20_000 + st * 100)[0].mean()) for st, bank in enumerate(banks)]

# training

def run_arm(
    use_populora = True,
    seed = 0,
    updates = 180,
    num_envs = 24,
    rollout_len = 128,
    pop_size = 2,
    low_rank = 20,
    merge_delta = 12,
    eval_every = 15,
    use_ccbp = False,
    ccbp_continuous = True,
    ccbp_rate = 0.015,
    ccbp_steepness = 16.0,
    ccbp_reset_interval = 1000,
    ccbp_maturity_steps = None,
    save_ckpt = '',
):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 10_000)
    t0 = time.perf_counter()

    configs = build_sgs_ladder()
    eval_banks = build_eval_banks(configs)
    sampler = SGSSampler(
        configs = configs, target = 0.45, kappa = 4., eps = 1e-4, window = 12,
        unvisited_weight = 0.25, uniform_prob = 0., score_fn = sgs_score_fn, seed = seed,
    )

    envs = [SparseLunarEnv() for _ in range(num_envs)]
    eval_envs = [SparseLunarEnv() for _ in range(24)]

    def make_opt(params, neuron_configs):
        opt = torch.optim.AdamW(params, lr = 4e-4, weight_decay = 1e-4)
        if not use_ccbp:
            return opt
        return CCBP(
            opt,
            neuron_configs = neuron_configs,
            continuous = ccbp_continuous,
            replacement_rate = ccbp_rate,
            steepness = ccbp_steepness,
            reset_interval = ccbp_reset_interval,
            maturity_steps = ccbp_maturity_steps,
        )

    value = make_mlp(1, hidden = 128, depth = 4)
    value_opt = make_opt(value.parameters(), mlp_neuron_configs(value))

    if use_populora:
        assert divisible_by(num_envs, pop_size), f'num_envs ({num_envs}) must be divisible by pop_size ({pop_size})'
        actor = PopuLoRAActor(hidden = 128, depth = 4, pop_size = pop_size, low_rank = low_rank)
        label = f'PopuLoRA({pop_size}+1,r={low_rank},dk={merge_delta})'
    else:
        actor = BetaActor(hidden = 176, depth = 4)
        label = 'Monolithic(ablation)'

    if use_ccbp:
        label += f'+{"CCBP" if ccbp_continuous else "CBP"}'

    actor_opt = make_opt(actor.trainable_params(), actor.neuron_configs())

    obs = np.zeros((num_envs, DIM_OBS), np.float32)
    cids = np.zeros(num_envs, np.int64)

    def reset_slot(i, ep_seed = None):
        st, cid = sampler.sample()
        obs[i], _ = envs[i].reset(seed = ep_seed, options = dict(reset_to_state = st))
        cids[i] = cid

    for i in range(num_envs):
        reset_slot(i, ep_seed = seed * 1000 + i)

    k_high, merges, heals, total_steps = 4, 0, 0, 0
    peak, max_drop, mastered = [0.] * NUM_STAGES, [0.] * NUM_STAGES, [False] * NUM_STAGES

    print(f'\n{label} | seed={seed} | updates={updates}', flush = True)

    for upd in range(1, updates + 1):
        buf_s, buf_ns, buf_a, buf_lp, buf_r, buf_term, buf_trunc = [], [], [], [], [], [], []

        for _ in range(rollout_len):
            with torch.no_grad():
                d = actor.dist(torch.from_numpy(obs))
                act = d.sample()
                a_np, lp_np = act.numpy(), d.log_prob(act).sum(-1).numpy()

            buf_s.append(obs.copy())
            buf_a.append(a_np)
            buf_lp.append(lp_np)

            ns = np.empty_like(obs)
            rew = np.zeros(num_envs, np.float32)
            term, trunc = np.zeros(num_envs, bool), np.zeros(num_envs, bool)

            for i in range(num_envs):
                ns[i], rew[i], term[i], trunc[i], info = envs[i].step(a_np[i])
                if term[i] or trunc[i]:
                    sampler.update([cids[i]], [float(info['success'])])
                    reset_slot(i)
                else:
                    obs[i] = ns[i]

            total_steps += num_envs
            buf_ns.append(ns); buf_r.append(rew); buf_term.append(term); buf_trunc.append(trunc)

        S = torch.from_numpy(np.stack(buf_s, axis = 1))
        NS = torch.from_numpy(np.stack(buf_ns, axis = 1))
        A = torch.from_numpy(np.stack(buf_a, axis = 1))
        LP = torch.from_numpy(np.stack(buf_lp, axis = 1))
        R = torch.from_numpy(np.stack(buf_r, axis = 1))
        TERM = torch.from_numpy(np.stack(buf_term, axis = 1))
        TRUNC = torch.from_numpy(np.stack(buf_trunc, axis = 1))

        with torch.no_grad():
            V, NV = value(S).squeeze(-1), value(NS).squeeze(-1)

        ret, adv = calc_gae(R, V, next_values = NV, terminated = TERM, truncated = TRUNC, gamma = 0.99, lam = 0.95, finite_time = False, return_advantages = True)

        p_grp = actor.pop_size
        Sp, Ap, LPp, Advp, Retp = [rearrange(z, '(p e) t ... -> p (e t) ...', p = p_grp) for z in (S, A, LP, adv, ret)]
        Advp = (Advp - Advp.mean(dim = 1, keepdim = True)) / Advp.std(dim = 1, keepdim = True).clamp(min = 1e-6)
        mb = 256 // p_grp

        for _ in range(4):
            perm = torch.randperm(Sp.shape[1])
            for start in range(0, Sp.shape[1], mb):
                idx = perm[start : start + mb]
                xb, ab, lpb, advb, retb = [rearrange(z[:, idx], 'p b ... -> (p b) ...') for z in (Sp, Ap, LPp, Advp, Retp)]

                vloss = F.mse_loss(value(xb).squeeze(-1), retb)
                value_opt.zero_grad(); vloss.backward(); nn.utils.clip_grad_norm_(value.parameters(), 0.5); value_opt.step()

                d = actor.dist(xb)
                pg = hpo_actor_loss(d.log_prob(ab).sum(-1), lpb, advb, eps_clip = 0.2, normalize_advantages = False)
                ent_c = actor.slot_ent.repeat_interleave(len(idx)) if use_populora else 5e-4
                loss = (pg - ent_c * d.entropy().sum(-1)).mean() + actor.anchor_reg()

                actor_opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.trainable_params(), 0.5); actor_opt.step()

        # stage-advance elite preservation

        k_star = int(ladder_frontier_index(sampler.success_rates, sampler.counts, threshold = 0.30, min_count = 2, kernel = 3, fallback = 2))
        sgs_adv = k_star >= k_high + merge_delta

        if use_populora and upd >= 20 and (sgs_adv or divisible_by(upd, 45) or upd == updates):
            n_half = 12 if (not actor.base_locked or upd == updates) else 6
            anc_hi = max(1, min(k_high + 1, len(configs)))
            fr_lo, fr_hi = min(max(0, k_star - 2), len(configs) - 1), min(len(configs), k_star + 6)
            probe = [configs[int(rng.integers(0, anc_hi))](rng) for _ in range(n_half)] + \
                    [configs[int(rng.integers(fr_lo, max(fr_lo + 1, fr_hi)))](rng) for _ in range(n_half)]

            anc_sc, fr_sc = [], []
            for cid in range(-1, actor.pop_size):
                fn = (lambda x: actor.dist_base(x).mean) if cid < 0 else (lambda x, c = cid: actor.dist_individual(x, c).mean)
                succ, psteps = run_episodes(eval_envs, probe, fn, seed_base = 90_000 + upd * 50)
                total_steps += psteps
                anc_sc.append(float(succ[:n_half].mean()))
                fr_sc.append(float(succ[n_half:].mean()))

            base_anc, ind_anc = anc_sc[0], np.array(anc_sc[1:])
            combo = 0.55 * ind_anc + 0.45 * np.array(fr_sc[1:])
            base_combo = 0.55 * base_anc + 0.45 * fr_sc[0]
            best = int(np.argmax(combo))

            if not actor.base_locked and ind_anc.max() >= 0.80:
                actor.merge_elite_(best)
                actor_opt = make_opt(actor.trainable_params(), actor.neuron_configs())
                k_high, merges = max(k_high, k_star), merges + 1
            elif actor.base_locked:
                margin = 0.02 if (sgs_adv or upd == updates) else 0.07
                if combo[best] > base_combo + margin and ind_anc[best] >= base_anc - 0.06:
                    actor.merge_elite_(best)
                    for slot in range(actor.pop_size):
                        reset_adam_slot_(actor_opt, slot)
                    if isinstance(actor_opt, CCBP):
                        actor_opt.reset()
                    k_high, merges = max(k_high, k_star), merges + 1
                else:
                    healthy = [p for p in range(actor.pop_size) if ind_anc[p] >= base_anc - 0.10]
                    donor = max(healthy, key = lambda p: combo[p]) if healthy else None
                    for p in range(actor.pop_size):
                        if ind_anc[p] < base_anc - 0.16 or combo[p] < base_combo - 0.18:
                            actor.heal_slot_(p, donor = donor)
                            reset_adam_slot_(actor_opt, p)
                            heals += 1
                    if sgs_adv:
                        k_high = max(k_high, k_star)

        if upd == 1 or divisible_by(upd, eval_every) or upd == updates:
            rates = evaluate_stages(eval_envs, eval_banks, actor.eval_action)
            for st, r in enumerate(rates):
                mastered[st] |= r >= 0.80
                if mastered[st]:
                    peak[st] = max(peak[st], r)
                    max_drop[st] = max(max_drop[st], peak[st] - r)

            extra = f' | mrg={merges} heal={heals}' if use_populora else ''
            print(f'  u={upd:3d} ({time.perf_counter() - t0:5.1f}s) | k*={k_star:2d} | S0..3={[round(r, 2) for r in rates]} | mean={np.mean(rates):.3f} | drop={[round(d, 2) for d in max_drop[:3]]}{extra}', flush = True)

    if save_ckpt:
        torch.save(dict(policy = actor.net.state_dict(), use_populora = use_populora, use_ccbp = use_ccbp, final_rates = rates), save_ckpt)

    for e in envs + eval_envs:
        e.close()

    return dict(label = label, mean = float(np.mean(rates)), native = float(rates[3]), max_drop = max_drop, merges = merges, heals = heals, steps = total_steps, elapsed = time.perf_counter() - t0)

def main(
    ablate = False,
    compare = False,
    seed = 0,
    updates = 180,
    pop_size = 2,
    low_rank = 20,
    merge_delta = 12,
    eval_every = 15,
    use_ccbp = False,
    ccbp_continuous = True,
    ccbp_rate = 0.015,
    ccbp_steepness = 16.0,
    ccbp_reset_interval = 1000,
    ccbp_maturity_steps = None,
    save_ckpt = '',
):
    ccbp_kwargs = dict(
        use_ccbp = use_ccbp,
        ccbp_continuous = ccbp_continuous,
        ccbp_rate = ccbp_rate,
        ccbp_steepness = ccbp_steepness,
        ccbp_reset_interval = ccbp_reset_interval,
        ccbp_maturity_steps = ccbp_maturity_steps,
    )

    if not compare:
        run_arm(not ablate, seed = seed, updates = updates, pop_size = pop_size, low_rank = low_rank, merge_delta = merge_delta, eval_every = eval_every, save_ckpt = save_ckpt, **ccbp_kwargs)
        return

    results = [
        run_arm(True, seed = seed, updates = updates, pop_size = pop_size, low_rank = low_rank, merge_delta = merge_delta, eval_every = eval_every, **ccbp_kwargs),
        run_arm(False, seed = seed, updates = updates, eval_every = eval_every, **ccbp_kwargs),
    ]
    print('\nsummary')
    for r in results:
        print(f"  {r['label']:32s} | mean={r['mean']:.3f} | native={r['native']:.3f} | drop={[round(d, 2) for d in r['max_drop'][:3]]} | mrg={r['merges']} heal={r['heals']} | steps={r['steps']} | {r['elapsed']:.1f}s")

if __name__ == '__main__':
    fire.Fire(main)
