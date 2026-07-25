"""
Resource-constrained schedule simulator (a neutral evaluator shared by all methods).

A *schedule* is encoded as:
  - machine_of_job : (n_jobs,) int   — the machine each job is assigned to (must be eligible)
  - priority       : (n_jobs,) int   — a priority value per job; on each machine, its jobs
                     run in ascending-priority order.

`simulate` runs an event-driven simulation with **sequence-dependent setup times**
(the setup of a job depends on the previous job in its machine's sequence) and
**Algorithm 1 resource allocation** (a job holds `rn[j,m]` machine-eligible resources,
chosen least-polyvalent-first, for its `setup + processing` time, released on completion).

Returns: makespan, total_setup, T (machine busy time), U (avg concurrent resources), feasible.
"""

from typing import Dict
import numpy as np

from .instance import Instance
from .resources import allocate


def simulate(inst: Instance, machine_of_job: np.ndarray, priority: np.ndarray) -> Dict:
    n, m = inst.n_jobs, inst.n_machines
    machine_of_job = np.asarray(machine_of_job, dtype=int)
    infeasible = {"makespan": np.inf, "total_setup": np.inf, "T": np.inf, "U": 0.0, "feasible": False}

    # A job is impossible only if its machine can never supply enough eligible resources.
    for j in range(n):
        mm = machine_of_job[j]
        if inst.resource_eligibility[:, mm].sum() < inst.resource_req[j, mm]:
            return infeasible

    sequences = {k: [] for k in range(m)}
    for j in np.argsort(priority, kind="stable"):
        sequences[int(machine_of_job[j])].append(int(j))

    ptr = {k: 0 for k in range(m)}
    machine_busy = {k: False for k in range(m)}
    machine_last_job = {k: -1 for k in range(m)}
    available = np.ones(inst.n_resources, dtype=bool)
    poly = inst.polyvalence()
    running = []                       # (completion_time, machine, job, resource_ids)
    completion = np.zeros(n, dtype=float)
    total_setup = 0.0
    resource_time = 0.0
    t = 0.0
    scheduled = 0

    guard = 0
    while scheduled < n or running:
        guard += 1
        if guard > 20 * (n + 1):
            break
        progressed = True
        while progressed:
            progressed = False
            for k in range(m):
                if machine_busy[k] or ptr[k] >= len(sequences[k]):
                    continue
                j = sequences[k][ptr[k]]
                ids = allocate(k, int(inst.resource_req[j, k]),
                               inst.resource_eligibility, available, poly)
                if ids is None:
                    continue                      # not enough resources free yet — wait
                setup = inst.setup(machine_last_job[k], j, k)
                dur = setup + inst.processing_times[j, k]
                available[ids] = False
                comp = t + dur
                running.append((comp, k, j, ids))
                completion[j] = comp
                total_setup += setup
                resource_time += len(ids) * dur
                machine_busy[k] = True
                machine_last_job[k] = j
                ptr[k] += 1
                scheduled += 1
                progressed = True
        if not running:
            break
        running.sort(key=lambda e: e[0])
        t = running[0][0]
        while running and running[0][0] <= t + 1e-9:
            _, k, j, ids = running.pop(0)
            available[ids] = True
            machine_busy[k] = False

    feasible = scheduled == n
    makespan = float(completion.max()) if feasible else np.inf
    T = float(sum(inst.processing_times[j, machine_of_job[j]] for j in range(n)) + total_setup)
    U = resource_time / makespan if feasible and makespan > 0 else 0.0
    return {"makespan": makespan, "total_setup": total_setup, "T": T, "U": U, "feasible": feasible}


def random_schedule(inst: Instance, rng: np.random.Generator):
    """A random schedule: random eligible machine per job + random priority."""
    machine_of_job = np.array([int(rng.choice(np.where(inst.eligibility[j])[0]))
                               for j in range(inst.n_jobs)], dtype=int)
    priority = rng.permutation(inst.n_jobs)
    return machine_of_job, priority
