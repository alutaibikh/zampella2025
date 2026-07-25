"""
UPMSR instance generator — Zampella et al. (2025), Sections 3 & 6.1.

Generates one instance matching the paper's model as closely as possible:
  - machine eligibility : each job assignable to U(20%, 60%) of machines (min 1)
  - processing times     pt_jm ~ U(10, 30)
  - setup times          s_{i,j,m} ~ U(10, 20)   -- SEQUENCE- and machine-dependent
                         (setup to process job j after job i on machine m; Section 3)
  - resource needs       rn_jm ~ U(1, 5)         -- number of resources (employees)
  - total resources      r_R = m_M * (rn_min + rn_max) / 2   (eq. 16)
  - resource eligibility : which resources may operate each machine (for Algorithm 1's
                         least-polyvalent allocation, Section 4.3). The paper does not
                         specify how this is generated, so each (resource, machine) pair
                         is eligible with probability `resource_machine_prob` (documented
                         assumption), guaranteeing every machine can supply up to rn_max.
"""

from dataclasses import dataclass
import numpy as np

from .config import InstanceConfig


@dataclass
class Instance:
    n_jobs: int
    n_machines: int
    n_resources: int
    eligibility: np.ndarray          # (n_jobs, n_machines) bool
    processing_times: np.ndarray     # (n_jobs, n_machines) float  pt_jm
    setup_times: np.ndarray          # (n_jobs+1, n_jobs, n_machines) float  s_{i,j,m}, index 0 = initial
    resource_req: np.ndarray         # (n_jobs, n_machines) int    rn_jm
    resource_eligibility: np.ndarray  # (n_resources, n_machines) bool

    def setup(self, prev_job: int, job: int, machine: int) -> float:
        """Sequence-dependent setup for `job` after `prev_job` (-1 = initial) on `machine`."""
        return self.setup_times[prev_job + 1, job, machine]

    def polyvalence(self) -> np.ndarray:
        """Number of machines each resource is eligible for (for least-polyvalent sorting)."""
        return self.resource_eligibility.sum(axis=1)


def generate_instance(cfg: InstanceConfig, rng: np.random.Generator) -> Instance:
    n, m = cfg.n_jobs, cfg.n_machines
    n_res = cfg.total_resources()

    pt = rng.integers(cfg.pt_low, cfg.pt_high + 1, size=(n, m)).astype(float)
    rn = rng.integers(cfg.rn_low, cfg.rn_high + 1, size=(n, m)).astype(int)

    # Sequence-dependent setup: s[i+1, j, m] = setup to run job j after job i on machine m.
    # Row 0 is the initial setup (no previous job). Diagonal (i == j) is unused.
    setup = rng.integers(cfg.st_low, cfg.st_high + 1, size=(n + 1, n, m)).astype(float)

    # Machine eligibility: each job assignable to U(low, high) fraction of machines, min 1.
    eligibility = np.zeros((n, m), dtype=bool)
    for j in range(n):
        k = max(1, int(round(rng.uniform(cfg.eligibility_low, cfg.eligibility_high) * m)))
        eligibility[j, rng.choice(m, size=k, replace=False)] = True

    # Resource-machine eligibility (Algorithm 1). Each (resource, machine) eligible with
    # probability resource_machine_prob; guarantee each machine has >= rn_max eligible
    # resources so every rn_jm requirement is satisfiable.
    resource_elig = rng.random((n_res, m)) < cfg.resource_machine_prob
    for k in range(m):
        deficit = cfg.rn_high - int(resource_elig[:, k].sum())
        if deficit > 0:
            missing = np.where(~resource_elig[:, k])[0]
            add = rng.choice(missing, size=min(deficit, len(missing)), replace=False)
            resource_elig[add, k] = True
    # Ensure no resource is eligible for zero machines.
    for r in range(n_res):
        if not resource_elig[r].any():
            resource_elig[r, rng.integers(m)] = True

    return Instance(
        n_jobs=n, n_machines=m, n_resources=n_res,
        eligibility=eligibility, processing_times=pt, setup_times=setup,
        resource_req=rn, resource_eligibility=resource_elig,
    )
