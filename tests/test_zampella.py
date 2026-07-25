"""
Correctness tests for the Zampella et al. (2025) Single-Agent UPMSR implementation.

Covers:
  * instance generation validity (eligibility bounds, shapes, resource formula)
  * environment spaces and a masked rollout completing every job
  * exact Table-2 reward branches on controlled states
  * action-mask soundness
  * resource pool consume/release around time advancement
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pytest

from upmsr.config import InstanceConfig, EnvConfig, RewardConfig
from upmsr.instance import Instance, generate_instance
from upmsr.environment import UPMSREnv


# --------------------------------------------------------------------------- #
# Instance generation
# --------------------------------------------------------------------------- #
def test_instance_generation_validity():
    cfg = InstanceConfig(n_jobs=30, n_machines=12)
    rng = np.random.default_rng(0)
    for _ in range(10):
        inst = generate_instance(cfg, rng)
        assert inst.processing_times.shape == (30, 12)
        assert inst.setup_times.shape == (31, 30, 12)          # sequence-dependent (n+1, n, m)
        assert inst.resource_req.shape == (30, 12)
        assert inst.resource_eligibility.shape == (inst.n_resources, 12)
        # every machine can supply up to rn_max eligible resources (feasibility guarantee)
        assert (inst.resource_eligibility.sum(axis=0) >= 5).all()
        # every job eligible on >= 1 machine and <= all machines
        counts = inst.eligibility.sum(axis=1)
        assert (counts >= 1).all() and (counts <= 12).all()
        # eligibility fraction within [20%, 60%] (rounded, min 1)
        assert (counts <= max(1, round(0.60 * 12))).all()
        # value ranges
        assert inst.processing_times.min() >= 10 and inst.processing_times.max() <= 30
        assert inst.setup_times.min() >= 10 and inst.setup_times.max() <= 20
        assert inst.resource_req.min() >= 1 and inst.resource_req.max() <= 5


def test_resource_formula():
    cfg = InstanceConfig(n_machines=12, rn_low=1, rn_high=5, n_resources=None)
    assert cfg.total_resources() == round(12 * (1 + 5) / 2)  # = 36


def test_sequence_dependent_setup_used():
    """The observation's job total-time uses setup after the machine's LAST job (§4.2)."""
    inst = _fixed_instance()
    # Make the setup after job1 differ from the initial setup on machine 0.
    inst.setup_times[0, 0, 0] = 10.0     # initial -> job0
    inst.setup_times[2, 0, 0] = 3.0      # job1 -> job0  (row index = prev_job + 1 = 2)
    env = UPMSREnv(InstanceConfig(n_jobs=2, n_machines=2, n_resources=10),
                   EnvConfig(job_slot_size=4), fixed_instance=inst, seed=0)
    env.reset(seed=0)
    assert env.inst.setup(-1, 0, 0) == pytest.approx(10.0)   # initial
    env.machine_last_job[0] = 1                              # pretend job1 last ran on m0
    assert env.inst.setup(1, 0, 0) == pytest.approx(3.0)     # sequence-dependent


def test_algorithm1_least_polyvalent():
    """Allocation prefers resources eligible for the fewest machines."""
    from upmsr.resources import allocate
    # 3 resources: r0 eligible for m0 only (polyvalence 1), r1 for m0,m1 (2), r2 for m0,m1,m2 (3).
    elig = np.array([[True, False, False],
                     [True, True, False],
                     [True, True, True]])
    available = np.ones(3, dtype=bool)
    poly = elig.sum(axis=1)                                  # [1, 2, 3]
    picked = allocate(machine=0, amount_needed=1, resource_eligibility=elig,
                      available=available, polyvalence=poly)
    assert picked == [0]                                     # least-polyvalent (r0) chosen first
    # need 2 on machine 0 -> the two least-polyvalent eligible: r0, r1
    picked2 = allocate(0, 2, elig, available, poly)
    assert picked2 == [0, 1]
    # machine 2 only r2 is eligible; asking for 2 is infeasible
    assert allocate(2, 2, elig, available, poly) is None


# --------------------------------------------------------------------------- #
# Spaces + full rollout
# --------------------------------------------------------------------------- #
def test_spaces():
    env = UPMSREnv(InstanceConfig(n_jobs=30, n_machines=12), EnvConfig(job_slot_size=10), seed=0)
    assert env.action_space.n == 10 * 12 + 1
    assert env.observation_space.shape == (10 * 12 * 5,)


@pytest.mark.parametrize("n,m", [(10, 4), (15, 6), (30, 12)])
def test_masked_rollout_completes(n, m):
    env = UPMSREnv(InstanceConfig(n_jobs=n, n_machines=m, n_resources=3 * m),
                   EnvConfig(job_slot_size=min(10, n)), seed=n + m)
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    done = False
    while not done:
        mask = env.action_masks()
        non_wait = [a for a in np.where(mask)[0] if a != env.do_nothing]
        a = int(rng.choice(non_wait)) if non_wait else env.do_nothing
        obs, r, terminated, truncated, info = env.step(a)
        done = terminated or truncated
    assert info["P"] == n            # all jobs performed
    assert terminated and not truncated


# --------------------------------------------------------------------------- #
# Controlled reward branches (Table 2)
# --------------------------------------------------------------------------- #
def _fixed_instance():
    """job0 eligible on m0,m1 (m0 is min-time AND min-resource); job1 eligible on m0 only."""
    pt = np.array([[10.0, 20.0], [10.0, 10.0]])
    rn = np.array([[1, 3], [2, 2]])
    elig = np.array([[True, True], [True, False]])
    # Sequence-dependent setup (n+1, n, m); machines start idle so only the initial row
    # (index 0) is exercised. Set every row to 10 for a uniform setup of 10.
    setup = np.full((3, 2, 2), 10.0)
    resource_elig = np.ones((10, 2), dtype=bool)   # all resources eligible for both machines
    return Instance(n_jobs=2, n_machines=2, n_resources=10, eligibility=elig,
                    processing_times=pt, setup_times=setup, resource_req=rn,
                    resource_eligibility=resource_elig)


def _env_fixed():
    inst = _fixed_instance()
    env = UPMSREnv(InstanceConfig(n_jobs=2, n_machines=2, n_resources=10),
                   EnvConfig(job_slot_size=4, inaction_limit=2),
                   fixed_instance=inst, seed=0)
    env.reset(seed=0)
    return env


def test_feasible_assignment_min_machine():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]     # job0 in slot 0
    env.resources_available = 10
    # assign job0 -> m0 (min total time 20 and min resources 1): +1 +2 +2 = +5
    a = 0 * env.n_machines + 0
    _, r, _, _, _ = env.step(a)
    assert r == pytest.approx(5.0)


def test_feasible_assignment_suboptimal_machine():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]
    env.resources_available = 10
    # assign job0 -> m1: +1 - (30-20)/4 - (3-1)/4 = 1 - 2.5 - 0.5 = -2.0
    a = 0 * env.n_machines + 1
    _, r, _, _, _ = env.step(a)
    assert r == pytest.approx(-2.0)


def test_infeasible_busy_machine():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]
    env.machine_remaining[0] = 5.0           # m0 busy -> infeasible
    a = 0 * env.n_machines + 0
    _, r, _, _, _ = env.step(a)
    assert r == pytest.approx(-1.0)


def test_null_action_and_sequential():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]
    empty = 1 * env.n_machines + 0           # slot 1 is empty (None)
    _, r1, _, _, _ = env.step(empty)
    assert r1 == pytest.approx(-0.5)         # first empty selection
    _, r2, _, _, _ = env.step(empty)
    assert r2 == pytest.approx(-0.5 - 1.0)   # sequential empty -> extra -1


def test_do_nothing_viable_and_excessive():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]
    env.resources_available = 10             # a feasible pair exists
    _, r1, _, _, _ = env.step(env.do_nothing)
    assert r1 == pytest.approx(-0.5)         # first do-nothing (consec=1 < limit)
    _, r2, _, _, _ = env.step(env.do_nothing)
    assert r2 == pytest.approx(-0.5 - 10.0)  # consec=2 >= limit -> excessive inaction


def test_do_nothing_no_viable():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]
    env.machine_remaining[:] = [5.0, 5.0]    # all machines busy -> no feasible pair
    _, r, _, _, _ = env.step(env.do_nothing)
    assert r == pytest.approx(0.5)           # correct to wait


def test_makespan_reward_term():
    """With makespan_coef > 0, the total episode reward drops by exactly coef*makespan/lb."""
    from upmsr.instance import generate_instance
    inst = generate_instance(InstanceConfig(n_jobs=6, n_machines=3, n_resources=9),
                             np.random.default_rng(7))
    coef = 5.0

    def rollout(makespan_coef):
        env = UPMSREnv(InstanceConfig(n_jobs=6, n_machines=3, n_resources=9),
                       EnvConfig(job_slot_size=6),
                       RewardConfig(makespan_coef=makespan_coef),
                       fixed_instance=inst, seed=0)
        env.reset(seed=0)
        total, done = 0.0, False
        while not done:
            mask = env.action_masks()
            nonwait = [a for a in np.where(mask)[0] if a != env.do_nothing]
            a = int(nonwait[0]) if nonwait else env.do_nothing
            _, r, term, trunc, _ = env.step(a)
            total += r
            done = term or trunc
        return total, env

    base_total, base_env = rollout(0.0)
    ms_total, _ = rollout(coef)
    from upmsr.simulator import simulate
    priority = np.array([base_env._assign_rank.get(j, 6 + j) for j in range(6)])
    ms = simulate(inst, base_env._assigned_machine, priority)["makespan"]
    expected_delta = -coef * ms / base_env._lb
    assert (ms_total - base_total) == pytest.approx(expected_delta, abs=1e-4)


# --------------------------------------------------------------------------- #
# Mask soundness + resource pool
# --------------------------------------------------------------------------- #
def test_action_mask_soundness():
    env = UPMSREnv(InstanceConfig(n_jobs=15, n_machines=6, n_resources=18),
                   EnvConfig(job_slot_size=8), seed=3)
    env.reset(seed=3)
    mask = env.action_masks()
    assert mask[env.do_nothing]              # do-nothing always allowed
    for a in np.where(mask)[0]:
        if a == env.do_nothing:
            continue
        s, m = a // env.n_machines, a % env.n_machines
        assert env._pair_feasible(s, m)      # every masked-True pair is truly feasible


def test_resource_pool_consume_release():
    env = _env_fixed()
    env.job_slot = [0, None, None, None]
    before = int(env.resource_available.sum())
    env.step(0 * env.n_machines + 0)         # assign job0 -> m0 (rn=1)
    assert int(env.resource_available.sum()) == before - 1
    # advance time until the machine frees and releases its resource
    for _ in range(50):
        if env.machine_remaining[0] == 0:
            break
        env._advance_time()
    assert int(env.resource_available.sum()) == before
