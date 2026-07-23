"""
Metaheuristic baselines for UPMSR — Genetic Algorithm and Simulated Annealing.

Both search over a schedule (machine assignment per job + a priority permutation) to
minimize makespan under the shared resource-constrained simulator. Assignments are always
restricted to each job's eligible machines, so every candidate is feasible by construction.
"""

import time
import numpy as np

from .instance import Instance
from .simulator import simulate, random_schedule


def _makespan(inst, machine_of_job, priority):
    return simulate(inst, machine_of_job, priority)["makespan"]


# --------------------------------------------------------------------------- #
# Genetic Algorithm
# --------------------------------------------------------------------------- #
class GeneticAlgorithm:
    def __init__(self, pop_size=40, generations=60, tournament=3,
                 crossover_rate=0.9, mutation_rate=0.2, time_limit=None, seed=0):
        self.pop_size = pop_size
        self.generations = generations
        self.tournament = tournament
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.time_limit = time_limit
        self.rng = np.random.default_rng(seed)

    def _random_individual(self, inst):
        return random_schedule(inst, self.rng)

    def _tournament(self, pop, fits):
        idx = self.rng.choice(len(pop), self.tournament, replace=False)
        return pop[min(idx, key=lambda i: fits[i])]

    def _crossover(self, inst, p1, p2):
        m1, pr1 = p1
        m2, pr2 = p2
        n = inst.n_jobs
        # Machine assignment: uniform crossover (both parents are eligibility-valid).
        pick = self.rng.random(n) < 0.5
        child_m = np.where(pick, m1, m2)
        # Priority: order crossover (OX) on the permutation.
        a, b = sorted(self.rng.choice(n, 2, replace=False))
        child_pr = -np.ones(n, dtype=int)
        child_pr[a:b + 1] = pr1[a:b + 1]
        taken = set(pr1[a:b + 1].tolist())
        fill = [x for x in pr2 if x not in taken]
        k = 0
        for i in range(n):
            if child_pr[i] == -1:
                child_pr[i] = fill[k]; k += 1
        return child_m, child_pr

    def _mutate(self, inst, ind):
        machine_of_job, priority = ind[0].copy(), ind[1].copy()
        if self.rng.random() < self.mutation_rate:
            j = self.rng.integers(inst.n_jobs)                     # reassign one job
            elig = np.where(inst.eligibility[j])[0]
            machine_of_job[j] = int(self.rng.choice(elig))
        if self.rng.random() < self.mutation_rate:
            a, b = self.rng.choice(inst.n_jobs, 2, replace=False)  # swap two priorities
            priority[a], priority[b] = priority[b], priority[a]
        return machine_of_job, priority

    def solve(self, inst: Instance):
        pop = [self._random_individual(inst) for _ in range(self.pop_size)]
        fits = [_makespan(inst, *ind) for ind in pop]
        best_i = int(np.argmin(fits))
        best, best_fit = pop[best_i], fits[best_i]
        start = time.time()

        for _ in range(self.generations):
            if self.time_limit and time.time() - start > self.time_limit:
                break
            new_pop = [best]                                       # elitism
            while len(new_pop) < self.pop_size:
                p1, p2 = self._tournament(pop, fits), self._tournament(pop, fits)
                child = self._crossover(inst, p1, p2) if self.rng.random() < self.crossover_rate else p1
                child = self._mutate(inst, child)
                new_pop.append(child)
            pop = new_pop
            fits = [_makespan(inst, *ind) for ind in pop]
            i = int(np.argmin(fits))
            if fits[i] < best_fit:
                best, best_fit = pop[i], fits[i]
        return best, best_fit


# --------------------------------------------------------------------------- #
# Simulated Annealing
# --------------------------------------------------------------------------- #
class SimulatedAnnealing:
    def __init__(self, iterations=3000, t0=50.0, cooling=0.995, time_limit=None, seed=0):
        self.iterations = iterations
        self.t0 = t0
        self.cooling = cooling
        self.time_limit = time_limit
        self.rng = np.random.default_rng(seed)

    def _neighbor(self, inst, machine_of_job, priority):
        m2, pr2 = machine_of_job.copy(), priority.copy()
        if self.rng.random() < 0.5:
            j = self.rng.integers(inst.n_jobs)
            elig = np.where(inst.eligibility[j])[0]
            m2[j] = int(self.rng.choice(elig))
        else:
            a, b = self.rng.choice(inst.n_jobs, 2, replace=False)
            pr2[a], pr2[b] = pr2[b], pr2[a]
        return m2, pr2

    def solve(self, inst: Instance):
        cur_m, cur_pr = random_schedule(inst, self.rng)
        cur_fit = _makespan(inst, cur_m, cur_pr)
        best, best_fit = (cur_m.copy(), cur_pr.copy()), cur_fit
        temp = self.t0
        start = time.time()

        for _ in range(self.iterations):
            if self.time_limit and time.time() - start > self.time_limit:
                break
            nm, npr = self._neighbor(inst, cur_m, cur_pr)
            nfit = _makespan(inst, nm, npr)
            delta = nfit - cur_fit
            if delta < 0 or self.rng.random() < np.exp(-delta / max(temp, 1e-9)):
                cur_m, cur_pr, cur_fit = nm, npr, nfit
                if nfit < best_fit:
                    best, best_fit = (nm.copy(), npr.copy()), nfit
            temp *= self.cooling
        return best, best_fit
