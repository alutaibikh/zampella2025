# Single-Agent RL for Unrelated Parallel Machine Scheduling with Resources (UPMSR)

A from-scratch implementation of the **Single-Agent** reinforcement-learning method from:

> Maria Zampella, Urtzi Otamendi, Xabier Belaunzaran, Arkaitz Artetxe, Igor G. Olaizola,
> Basilio Sierra, Giuseppe Longo (2025).
> **Exploring multi-agent reinforcement learning for unrelated parallel machine
> scheduling.** *The Journal of Supercomputing, 81:521.*
> https://doi.org/10.1007/s11227-025-07030-2

The paper compares Single-Agent and Multi-Agent RL for the **UPMSR** problem — unrelated
parallel machines with **setup times** and **resource (employee) constraints** — and finds
that the Single-Agent **Maskable PPO** variant performs best in smaller-scale scenarios.
This repository implements that Single-Agent approach.

> Independent re-implementation for research use; not the authors' official code.

## Problem (UPMSR, paper Section 3)

Assign jobs to eligible unrelated machines and sequence them, optimizing the multi-objective
function (eq. 4):

```
minimize   f(z) = w1 · T(z) + w2 · U(z) − w3 · P(z)
```

- **T(z)** — total task-completion time (processing + setup)
- **U(z)** — resource utilization
- **P(z)** — number of jobs performed

with per-job processing time `pt_jm`, setup time `st_jm`, and resource requirement `rn_jm`.

## Method (Single-Agent, paper Sections 4–5.1)

- **Job-slot mechanism** — a fixed-size slot exposes a subset of jobs; the rest wait in a
  backlog and refill the slot as jobs are assigned, keeping the action/observation size fixed.
- **Action space** — `job_slot_size × n_machines + 1` (a `(job, machine)` pair, or `do-nothing`).
- **Observation** — 5 features per `(job, machine)` pair: remaining processing time `RT(m)`,
  available resources `AR_m`, machine total time `T(m)`, job total time `pt+st`, required
  resources `rn`.
- **Greedy resource allocation** (Algorithm 1) — resources are a shared pool consumed while a
  job runs and released on completion.
- **Shaped reward** (Table 2) — feasibility ±1, `+2` for choosing the min-total-time / min-
  resource machine (else `−difference/4`), inaction and empty-slot penalties.
- **Algorithm** — **Maskable PPO** (sb3-contrib) with an MLP policy; PPO / A2C / DQN
  (Stable-Baselines3) are also supported for comparison.

## Method → file map

| Paper section | Component | File |
|---|---|---|
| §6.1 | Instance generator | `upmsr/instance.py` |
| §4.1–4.4, Table 2 | Gymnasium env: job-slot, resources, reward | `upmsr/environment.py` |
| §5.1 | Maskable PPO / PPO / A2C / DQN training | `upmsr/train.py` |
| §6.2 | Evaluation (mean reward, T/U/P) | `upmsr/evaluate.py` |
| §6.1–6.2 | Hyperparameters / scenario | `upmsr/config.py` |
| — | Resource-constrained schedule simulator | `upmsr/simulator.py` |
| — | Metaheuristic baselines (GA, SA) | `upmsr/metaheuristics.py` |
| — | RL vs GA/SA comparison on makespan | `upmsr/compare.py` |

*Note:* the simulator, metaheuristics, comparison, and the `--makespan-coef` reward
realignment are additions beyond the paper, for validating and improving the RL policy.

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Train the best single-agent algorithm (Maskable PPO) on the paper's 30x12 scenario.
python -m upmsr.train --algo maskableppo --jobs 30 --machines 12 --resources 34 \
    --job-slot 10 --timesteps 5000000 --save models/maskableppo.zip

# Other single-agent algorithms:
python -m upmsr.train --algo ppo   ...
python -m upmsr.train --algo a2c   ...
python -m upmsr.train --algo dqn   ...

# Evaluate (mean episode reward + T/U/P vs a random-feasible baseline).
python -m upmsr.evaluate --model models/maskableppo.zip --algo maskableppo --episodes 50

# Compare against metaheuristics (GA, SA) on makespan.
python -m upmsr.compare --model models/maskableppo.zip --instances 20

# Reward realignment: mix in a terminal makespan objective (see below).
python -m upmsr.train --algo maskableppo --makespan-coef 10 --timesteps 5000000 \
    --save models/maskableppo_ms.zip

# Tests.
python -m pytest tests/test_zampella.py -q
```

## Faithfulness notes

- **Reward** implements every row of Table 2; the "excessive inaction" (`−10`) and
  "sequential empty slot" (`−1`) correctives trigger after `inaction_limit` repeats.
- **Setup times** are modeled as job-machine `st_jm` (matching the Section 6.1 generation);
  the Section 3 sequence-dependent `st_{ji,jj,m}` is a documented generalization.
- **Resources** use the count-based pool of the experiments; Algorithm 1's least-polyvalent
  typed selection reduces to pool availability in this setting.
- **Dynamic scheduling** — a fresh random instance is generated each episode (Section 6.2);
  set `randomize_on_reset=False` (or pass a `fixed_instance`) for a static instance.

## Reward realignment (beyond the paper)

The paper's Table-2 reward is a **myopic, per-job** signal (bonuses for the min-total-time /
min-resource machine *for each job*). It does not encode **makespan**, which is a global,
temporal property driven by load balancing and resource contention. Empirically, a fully
trained agent optimizing the shaped reward beats a random baseline but trails GA/SA on
makespan — because chasing per-job bonuses can concentrate load.

`--makespan-coef C` adds a **terminal reward `−C · (makespan / lb)`** (with `lb` a
load-balanced lower bound) on top of the Table-2 reward, aligning the policy with makespan
minimization. Set `C = 0` (default) for the paper's exact reward; `C > 0` to trade some
shaped-reward behavior for lower makespan. Retrain and re-run `upmsr.compare` to see the
effect on the RL column.

## Status

All components implemented and covered by a passing test suite (`tests/test_zampella.py`,
14 tests) including exact Table-2 reward checks, mask soundness, and resource
consume/release. Maskable PPO is confirmed to learn (mean episode reward rises from the
random-feasible baseline within a short run).
