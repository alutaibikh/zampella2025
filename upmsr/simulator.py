"""
Resource-constrained schedule simulator (a neutral evaluator shared by all methods).

A *schedule* is encoded as:
  - machine_of_job : (n_jobs,) int   — the machine each job is assigned to (must be eligible)
  - priority       : (n_jobs,) int   — a priority value per job; on each machine, its jobs
                     run in ascending-priority order.

`simulate` runs an event-driven simulation with a shared resource pool (a job holds
`rn[j,m]` resources for `st[j,m] + pt[j,m]` time, released on completion) and returns the
standard scheduling metrics used to compare RL against the metaheuristics:

  makespan, total_setup, T (sum of machine busy time), U (avg concurrent resources), feasible.
"""

from typing import Dict
import numpy as np

from .instance import Instance


def simulate(inst: Instance, machine_of_job: np.ndarray, priority: np.ndarray) -> Dict:
    n, m = inst.n_jobs, inst.n_machines
    machine_of_job = np.asarray(machine_of_job, dtype=int)

    # Per-machine job sequences, ordered by ascending priority.
    sequences = {k: [] for k in range(m)}
    for j in np.argsort(priority, kind="stable"):
        sequences[int(machine_of_job[j])].append(int(j))

    ptr = {k: 0 for k in range(m)}
    machine_busy = {k: False for k in range(m)}
    resources = int(inst.n_resources)
    running = []                       # list of (completion_time, machine, job, resources_held)
    completion = np.zeros(n, dtype=float)
    total_setup = 0.0
    t = 0.0
    scheduled = 0
    total = n

    # A job is infeasible only if it can never fit the resource pool at all.
    for j in range(n):
        if inst.resource_req[j, machine_of_job[j]] > inst.n_resources:
            return {"makespan": np.inf, "total_setup": np.inf, "T": np.inf,
                    "U": 0.0, "feasible": False}

    guard = 0
    while scheduled < total or running:
        guard += 1
        if guard > 10 * (n + 1):
            break
        # Start every job that can start now (machine idle + resources available).
        progressed = True
        while progressed:
            progressed = False
            for k in range(m):
                if machine_busy[k] or ptr[k] >= len(sequences[k]):
                    continue
                j = sequences[k][ptr[k]]
                need = int(inst.resource_req[j, k])
                if need <= resources:
                    setup = inst.setup_times[j, k]
                    dur = setup + inst.processing_times[j, k]
                    resources -= need
                    comp = t + dur
                    running.append((comp, k, j, need))
                    completion[j] = comp
                    total_setup += setup
                    machine_busy[k] = True
                    ptr[k] += 1
                    scheduled += 1
                    progressed = True
        if not running:
            break
        # Advance time to the next completion(s); release their resources.
        running.sort(key=lambda e: e[0])
        t = running[0][0]
        while running and running[0][0] <= t + 1e-9:
            _, k, j, need = running.pop(0)
            resources += need
            machine_busy[k] = False

    feasible = scheduled == total
    makespan = float(completion.max()) if feasible else np.inf
    # T(z): total machine busy time = sum of (setup + processing) over assignments.
    T = float(sum(inst.setup_times[j, machine_of_job[j]] + inst.processing_times[j, machine_of_job[j]]
                  for j in range(n)))
    # U(z): average concurrent resources in use over the makespan.
    resource_time = float(sum(inst.resource_req[j, machine_of_job[j]] *
                              (inst.setup_times[j, machine_of_job[j]] + inst.processing_times[j, machine_of_job[j]])
                              for j in range(n)))
    U = resource_time / makespan if feasible and makespan > 0 else 0.0
    return {"makespan": makespan, "total_setup": total_setup, "T": T, "U": U, "feasible": feasible}


def random_schedule(inst: Instance, rng: np.random.Generator):
    """A random feasible schedule: random eligible machine per job + random priority."""
    machine_of_job = np.zeros(inst.n_jobs, dtype=int)
    for j in range(inst.n_jobs):
        elig = np.where(inst.eligibility[j])[0]
        machine_of_job[j] = int(rng.choice(elig))
    priority = rng.permutation(inst.n_jobs)
    return machine_of_job, priority
