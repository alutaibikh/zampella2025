"""
Configuration for the Zampella et al. (2025) Single-Agent UPMSR implementation.

Defaults follow the paper:
  - Section 6.1 (instance generation)
  - Section 6.2 (representative training scenario: 30 jobs, 12 machines, 34 resources,
    job-slot of 10)
"""

from dataclasses import dataclass, field


@dataclass
class InstanceConfig:
    """UPMSR instance-generation parameters (paper Section 6.1)."""
    n_jobs: int = 30
    n_machines: int = 12
    # Machine eligibility: each job is assignable to U(20%, 60%) of machines (min 1).
    eligibility_low: float = 0.20
    eligibility_high: float = 0.60
    # Processing time pt_jm ~ U(10, 30) minutes.
    pt_low: int = 10
    pt_high: int = 30
    # Setup time st_jm ~ U(10, 20) minutes (job-machine dependent).
    st_low: int = 10
    st_high: int = 20
    # Resource requirement rn_jm ~ U(1, 5) employees.
    rn_low: int = 1
    rn_high: int = 5
    # Total resources r_R = m_M * (rn_min + rn_max) / 2  (eq. 16). Override to pin a value
    # (the paper used 34 for the 30x12 scenario); None => computed from the formula.
    n_resources: int = None
    # Probability a given resource is eligible to operate a given machine (Algorithm 1,
    # Section 4.3). The paper does not specify this; 0.5 is a documented assumption.
    resource_machine_prob: float = 0.5

    def total_resources(self) -> int:
        if self.n_resources is not None:
            return self.n_resources
        return int(round(self.n_machines * (self.rn_low + self.rn_high) / 2.0))


@dataclass
class EnvConfig:
    """Environment parameters (paper Section 4)."""
    job_slot_size: int = 10          # fixed job-slot size
    inaction_limit: int = 2          # consecutive do-nothing (with feasible actions) -> -10 malus
    max_steps_factor: int = 20       # episode truncates after max_steps_factor * n_jobs steps
    randomize_on_reset: bool = True  # generate a fresh random instance each episode (dynamic)


@dataclass
class RewardConfig:
    """Reward components (paper Table 2). Signs/magnitudes taken directly from the table."""
    do_nothing_viable: float = -0.5      # do-nothing while feasible actions exist
    do_nothing_no_viable: float = 0.5    # do-nothing when nothing is feasible (correct wait)
    null_action: float = -0.5            # selecting an empty job-slot
    infeasible: float = -1.0             # infeasible [job, machine]
    feasible: float = 1.0                # feasible [job, machine]
    min_time_bonus: float = 2.0          # chosen machine has min total time for the job
    min_resource_bonus: float = 2.0      # chosen machine needs min resources for the job
    diff_divisor: float = 4.0            # non-min penalties are -difference / diff_divisor
    excessive_inaction: float = -10.0    # repeated do-nothing while alternatives feasible
    sequential_empty: float = -1.0       # repeated empty job-slot selection
    # Reward realignment (not in the paper): a terminal reward -makespan_coef * (makespan / lb)
    # added when the episode completes, to align the policy with makespan minimization.
    # 0.0 = pure Table-2 shaped reward (paper); > 0 mixes in the makespan objective.
    makespan_coef: float = 0.0


@dataclass
class TrainConfig:
    """Training parameters (paper Section 6). SB3 defaults with an MLP policy."""
    algo: str = "maskableppo"        # maskableppo | ppo | a2c | dqn
    total_timesteps: int = 5_000_000  # paper trains for 5M timesteps
    seed: int = 0


@dataclass
class Config:
    instance: InstanceConfig = field(default_factory=InstanceConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
