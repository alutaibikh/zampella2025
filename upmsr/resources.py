"""
Greedy resource allocation — Zampella et al. (2025), Section 4.3, Algorithm 1.

Allocates the `amount_needed` resources a job requires on a machine, choosing from the
resources that are (a) eligible to operate that machine and (b) currently available,
preferring the **least-polyvalent** resources first (those eligible for the fewest
machines), so that more flexible resources are kept free for other machines.

Returns the list of allocated resource ids, or None if the requirement cannot be met.
"""

from typing import Optional, List
import numpy as np


def allocate(machine: int, amount_needed: int, resource_eligibility: np.ndarray,
             available: np.ndarray, polyvalence: np.ndarray) -> Optional[List[int]]:
    """
    Parameters
    ----------
    machine            : target machine index
    amount_needed      : number of resources required (rn_jm)
    resource_eligibility : (n_resources, n_machines) bool
    available          : (n_resources,) bool — currently free resources
    polyvalence        : (n_resources,) int  — #machines each resource is eligible for
    """
    if amount_needed <= 0:
        return []
    eligible = np.where(resource_eligibility[:, machine] & available)[0]
    if eligible.size < amount_needed:
        return None
    # SortBy least polyvalent first (Algorithm 1); stable for determinism.
    order = eligible[np.argsort(polyvalence[eligible], kind="stable")]
    return order[:amount_needed].tolist()


def count_available(machine: int, resource_eligibility: np.ndarray,
                    available: np.ndarray) -> int:
    """Number of available resources eligible for `machine` (observation feature AR_m)."""
    return int((resource_eligibility[:, machine] & available).sum())
