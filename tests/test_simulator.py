"""
Tests for the resource-constrained schedule simulator and the metaheuristics.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pytest

from upmsr.config import InstanceConfig
from upmsr.instance import Instance, generate_instance
from upmsr.simulator import simulate, random_schedule
from upmsr.metaheuristics import GeneticAlgorithm, SimulatedAnnealing


def _inst(pt, st, rn, elig, n_resources):
    """`st` is a per-(job, machine) setup; broadcast across all previous-job rows so the
    simulator's sequence-dependent setup reduces to a uniform st[j, m] for these tests."""
    pt, st, rn, elig = map(np.array, (pt, st, rn, elig))
    n, m = pt.shape
    setup = np.broadcast_to(st.astype(float), (n + 1, n, m)).copy()   # (n+1, n, m)
    resource_elig = np.ones((n_resources, m), dtype=bool)
    return Instance(n_jobs=n, n_machines=m, n_resources=n_resources,
                    eligibility=elig, processing_times=pt.astype(float),
                    setup_times=setup, resource_req=rn.astype(int),
                    resource_eligibility=resource_elig)


def test_two_jobs_one_machine_sequential():
    inst = _inst(pt=[[10], [10]], st=[[10], [10]], rn=[[1], [1]],
                 elig=[[True], [True]], n_resources=10)
    r = simulate(inst, machine_of_job=[0, 0], priority=[0, 1])
    assert r["feasible"]
    assert r["makespan"] == pytest.approx(40.0)   # 20 + 20 back-to-back
    assert r["total_setup"] == pytest.approx(20.0)
    assert r["T"] == pytest.approx(40.0)


def test_two_jobs_two_machines_parallel():
    inst = _inst(pt=[[10, 10], [10, 10]], st=[[10, 10], [10, 10]], rn=[[1, 1], [1, 1]],
                 elig=[[True, True], [True, True]], n_resources=10)
    r = simulate(inst, machine_of_job=[0, 1], priority=[0, 1])
    assert r["makespan"] == pytest.approx(20.0)   # run in parallel


def test_resource_contention_serializes():
    # Two jobs on two machines, each needs 3 resources, pool only 3 -> cannot overlap.
    inst = _inst(pt=[[10, 10], [10, 10]], st=[[10, 10], [10, 10]], rn=[[3, 3], [3, 3]],
                 elig=[[True, True], [True, True]], n_resources=3)
    r = simulate(inst, machine_of_job=[0, 1], priority=[0, 1])
    assert r["makespan"] == pytest.approx(40.0)   # forced to serialize despite 2 machines


def test_metaheuristics_beat_random_makespan():
    cfg = InstanceConfig(n_jobs=20, n_machines=6, n_resources=18)
    rng = np.random.default_rng(0)
    inst = generate_instance(cfg, rng)

    rnd_best = min(simulate(inst, *random_schedule(inst, rng))["makespan"] for _ in range(50))
    (mo, pr), ga_ms = GeneticAlgorithm(pop_size=30, generations=40, seed=1).solve(inst)
    (mo2, pr2), sa_ms = SimulatedAnnealing(iterations=3000, seed=1).solve(inst)

    assert simulate(inst, mo, pr)["feasible"]
    assert ga_ms <= rnd_best      # GA no worse than best-of-50 random
    assert sa_ms <= rnd_best      # SA no worse than best-of-50 random
