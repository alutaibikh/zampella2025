"""
UPMSR instance generator — Zampella et al. (2025), Section 6.1.

Generates one instance with:
  - machine eligibility : each job assignable to U(20%, 60%) of machines (min 1)
  - processing times    pt_jm ~ U(10, 30)
  - setup times         st_jm ~ U(10, 20)   (job-machine dependent)
  - resource needs      rn_jm ~ U(1, 5)
  - total resources     r_R = m_M * (rn_min + rn_max) / 2   (eq. 16)
"""

from dataclasses import dataclass
import numpy as np

from .config import InstanceConfig


@dataclass
class Instance:
    n_jobs: int
    n_machines: int
    n_resources: int
    eligibility: np.ndarray      # (n_jobs, n_machines) bool
    processing_times: np.ndarray  # (n_jobs, n_machines) float  pt_jm
    setup_times: np.ndarray       # (n_jobs, n_machines) float  st_jm
    resource_req: np.ndarray      # (n_jobs, n_machines) int    rn_jm


def generate_instance(cfg: InstanceConfig, rng: np.random.Generator) -> Instance:
    n, m = cfg.n_jobs, cfg.n_machines

    # Processing / setup / resource matrices.
    pt = rng.integers(cfg.pt_low, cfg.pt_high + 1, size=(n, m)).astype(float)
    st = rng.integers(cfg.st_low, cfg.st_high + 1, size=(n, m)).astype(float)
    rn = rng.integers(cfg.rn_low, cfg.rn_high + 1, size=(n, m)).astype(int)

    # Machine eligibility: each job assignable to U(low, high) fraction of machines, min 1.
    eligibility = np.zeros((n, m), dtype=bool)
    for j in range(n):
        frac = rng.uniform(cfg.eligibility_low, cfg.eligibility_high)
        k = max(1, int(round(frac * m)))
        machines = rng.choice(m, size=k, replace=False)
        eligibility[j, machines] = True

    return Instance(
        n_jobs=n,
        n_machines=m,
        n_resources=cfg.total_resources(),
        eligibility=eligibility,
        processing_times=pt,
        setup_times=st,
        resource_req=rn,
    )
