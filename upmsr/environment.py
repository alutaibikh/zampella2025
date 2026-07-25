"""
Single-Agent UPMSR environment — Zampella et al. (2025), Section 4.

A Gymnasium environment for the Unrelated Parallel Machine Scheduling Problem with
Setup times and Resources.

Job-slot mechanism (Section 4)
  A fixed-size `job_slot` holds a subset of the remaining jobs; the rest wait in the
  `backlog`. As jobs are assigned, empty slot positions are refilled from the backlog.

Action space (Section 4.1)
  Discrete(job_slot_size * n_machines + 1). Action a < N decodes to
  (slot_index = a // n_machines, machine = a % n_machines); a == N is `do-nothing`.

Observation (Section 4.2)
  Five features per (slot job, machine) pair, flattened:
    [ RT(m), AR_m, T(m), pt_jm + st_jm, rn_jm ]
  (remaining processing time, available resources, machine total scheduled time,
   job total time, required resources). Empty slot positions are zero-filled.

Resource allocation (Section 4.3, Algorithm 1)
  Resources are a shared pool of size r_R; a job consumes rn_jm while running and
  releases them on completion (the greedy least-polyvalent selection of Algorithm 1
  reduces to pool availability in the count-based experimental setup).

Reward (Section 4.4, Table 2)
  Shaped multi-objective reward implementing every row of Table 2.
"""

from typing import Optional
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import InstanceConfig, EnvConfig, RewardConfig
from .instance import Instance, generate_instance
from .simulator import simulate

N_FEATURES = 5   # per (job, machine) pair


class UPMSREnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, instance_cfg: InstanceConfig, env_cfg: EnvConfig = None,
                 reward_cfg: RewardConfig = None, fixed_instance: Instance = None,
                 seed: int = None):
        super().__init__()
        self.instance_cfg = instance_cfg
        self.env_cfg = env_cfg or EnvConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.fixed_instance = fixed_instance
        self._rng = np.random.default_rng(seed)

        self.n_machines = instance_cfg.n_machines
        self.slot = self.env_cfg.job_slot_size
        self.n_actions = self.slot * self.n_machines + 1   # +1 do-nothing
        self.do_nothing = self.n_actions - 1

        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_space = spaces.Box(
            low=0.0, high=np.inf,
            shape=(self.slot * self.n_machines * N_FEATURES,), dtype=np.float32,
        )

    # ------------------------------------------------------------------ #
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # A fresh random instance each episode (dynamic) unless a fixed one was given.
        if self.fixed_instance is not None:
            self.inst = self.fixed_instance
        elif self.env_cfg.randomize_on_reset:
            self.inst = generate_instance(self.instance_cfg, self._rng)
        else:
            if not hasattr(self, "inst"):
                self.inst = generate_instance(self.instance_cfg, self._rng)

        self.n = self.inst.n_jobs
        m = self.n_machines

        # Machine state
        self.machine_remaining = np.zeros(m, dtype=float)   # RT(m): time until free
        self.machine_total = np.zeros(m, dtype=float)       # T(m): total scheduled time
        self.machine_alloc = np.zeros(m, dtype=int)         # resources held by running job
        self.resources_available = int(self.inst.n_resources)

        # Job pools: slot (front) + backlog (rest). Pad the slot with None if there are
        # fewer remaining jobs than slot positions.
        order = [int(j) for j in self._rng.permutation(self.n)]
        self.job_slot = (order[: self.slot] + [None] * self.slot)[: self.slot]
        self.backlog = order[self.slot:]
        self.n_performed = 0
        self.clock = 0.0
        self.total_setup = 0.0

        # Track the produced schedule (assigned machine + assignment order) so the
        # optional terminal makespan reward can score it via the simulator.
        self._assigned_machine = np.full(self.n, -1, dtype=int)
        self._assign_rank = {}

        # Load-balanced makespan lower bound (ignores resources/sequencing) for normalization.
        d_min = np.array([
            (self.inst.processing_times[j, self.inst.eligibility[j]]
             + self.inst.setup_times[j, self.inst.eligibility[j]]).min()
            for j in range(self.n)
        ])
        self._lb = max(d_min.sum() / self.n_machines, d_min.max())

        # counters for shaped penalties
        self._consec_donothing = 0
        self._consec_empty = 0
        self.n_steps = 0

        return self._obs(), self._info()

    # ------------------------------------------------------------------ #
    def _pair_feasible(self, slot_idx: int, machine: int) -> bool:
        job = self.job_slot[slot_idx]
        if job is None:
            return False
        if not self.inst.eligibility[job, machine]:
            return False
        if self.machine_remaining[machine] > 0:       # machine busy
            return False
        if self.inst.resource_req[job, machine] > self.resources_available:
            return False
        return True

    def action_masks(self) -> np.ndarray:
        """Boolean feasibility mask over all actions (used by Maskable PPO)."""
        mask = np.zeros(self.n_actions, dtype=bool)
        for s in range(self.slot):
            for m in range(self.n_machines):
                if self._pair_feasible(s, m):
                    mask[s * self.n_machines + m] = True
        mask[self.do_nothing] = True                  # do-nothing always allowed
        return mask

    def _any_feasible_pair(self) -> bool:
        for s in range(self.slot):
            for m in range(self.n_machines):
                if self._pair_feasible(s, m):
                    return True
        return False

    # ------------------------------------------------------------------ #
    def step(self, action: int):
        self.n_steps += 1
        r = self.reward_cfg
        reward = 0.0

        if action == self.do_nothing:
            if self._any_feasible_pair():
                reward = r.do_nothing_viable
                self._consec_donothing += 1
                if self._consec_donothing >= self.env_cfg.inaction_limit:
                    reward += r.excessive_inaction
            else:
                reward = r.do_nothing_no_viable
                self._consec_donothing = 0
            self._consec_empty = 0
            self._advance_time()

        else:
            slot_idx = action // self.n_machines
            machine = action % self.n_machines
            job = self.job_slot[slot_idx]

            if job is None:
                # Null action: selected an empty job-slot position.
                reward = r.null_action
                self._consec_empty += 1
                if self._consec_empty >= 2:
                    reward += r.sequential_empty
            elif not self._pair_feasible(slot_idx, machine):
                reward = r.infeasible
            else:
                reward = r.feasible + self._assignment_bonus(job, machine)
                self._assign(slot_idx, machine)
                self._consec_donothing = 0
                self._consec_empty = 0

        terminated = self._all_done()
        truncated = self.n_steps >= self.env_cfg.max_steps_factor * self.n

        # Optional makespan-alignment: terminal reward -coef * (makespan / lb).
        if terminated and self.reward_cfg.makespan_coef > 0:
            priority = np.array([self._assign_rank.get(j, self.n + j) for j in range(self.n)])
            ms = simulate(self.inst, self._assigned_machine, priority)["makespan"]
            if np.isfinite(ms) and self._lb > 0:
                reward += -self.reward_cfg.makespan_coef * (ms / self._lb)

        return self._obs(), float(reward), terminated, truncated, self._info()

    def _assignment_bonus(self, job: int, machine: int) -> float:
        """+2 for choosing the min-total-time / min-resource machine, else -diff/divisor."""
        r = self.reward_cfg
        elig = np.where(self.inst.eligibility[job])[0]

        total_times = self.inst.processing_times[job, elig] + self.inst.setup_times[job, elig]
        chosen_tt = self.inst.processing_times[job, machine] + self.inst.setup_times[job, machine]
        min_tt = total_times.min()
        bonus = r.min_time_bonus if chosen_tt <= min_tt + 1e-9 else -(chosen_tt - min_tt) / r.diff_divisor

        reqs = self.inst.resource_req[job, elig]
        chosen_req = self.inst.resource_req[job, machine]
        min_req = reqs.min()
        bonus += r.min_resource_bonus if chosen_req <= min_req + 1e-9 else -(chosen_req - min_req) / r.diff_divisor
        return bonus

    def _assign(self, slot_idx: int, machine: int) -> None:
        job = self.job_slot[slot_idx]
        setup = self.inst.setup_times[job, machine]
        proc = self.inst.processing_times[job, machine]
        duration = setup + proc

        self.machine_remaining[machine] = duration
        self.machine_total[machine] += duration
        self.machine_alloc[machine] = self.inst.resource_req[job, machine]
        self.resources_available -= self.inst.resource_req[job, machine]
        self.total_setup += setup
        self._assigned_machine[job] = machine
        self._assign_rank[job] = self.n_performed
        self.n_performed += 1

        # Refill this slot position from the backlog (else leave it empty).
        self.job_slot[slot_idx] = self.backlog.pop(0) if self.backlog else None

    def _advance_time(self) -> None:
        """Fast-forward to the next machine completion; release its resources."""
        busy = self.machine_remaining[self.machine_remaining > 0]
        if busy.size == 0:
            return
        dt = busy.min()
        self.clock += dt
        for m in range(self.n_machines):
            if self.machine_remaining[m] > 0:
                self.machine_remaining[m] -= dt
                if self.machine_remaining[m] <= 1e-9:
                    self.machine_remaining[m] = 0.0
                    self.resources_available += self.machine_alloc[m]
                    self.machine_alloc[m] = 0

    def _all_done(self) -> bool:
        return (not self.backlog) and all(j is None for j in self.job_slot)

    # ------------------------------------------------------------------ #
    def _obs(self) -> np.ndarray:
        obs = np.zeros((self.slot, self.n_machines, N_FEATURES), dtype=np.float32)
        for s in range(self.slot):
            job = self.job_slot[s]
            if job is None:
                continue
            for m in range(self.n_machines):
                obs[s, m, 0] = self.machine_remaining[m]                       # RT(m)
                obs[s, m, 1] = self.resources_available                        # AR_m
                obs[s, m, 2] = self.machine_total[m]                           # T(m)
                obs[s, m, 3] = self.inst.processing_times[job, m] + self.inst.setup_times[job, m]
                obs[s, m, 4] = self.inst.resource_req[job, m]                  # rn_jm
        return obs.reshape(-1)

    def _info(self) -> dict:
        # Multi-objective components (paper eq. 4): T(z), U(z), P(z).
        return {
            "T": float(self.machine_total.sum()),
            "U": int(self.inst.n_resources - self.resources_available),
            "P": int(self.n_performed),
            "makespan": float(self.clock + self.machine_remaining.max()),
            "n_performed": int(self.n_performed),
        }
