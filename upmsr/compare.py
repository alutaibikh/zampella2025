"""
Compare the Single-Agent RL policy against metaheuristic baselines (GA, SA) on a fixed
set of UPMSR instances, using the shared resource-constrained simulator.

Primary metric: makespan (lower is better). Also reports total setup time, T(z), U(z).
All methods are scored by the SAME simulator, so the comparison is apples-to-apples.

Example
-------
    python -m upmsr.compare --model models/maskableppo.zip --instances 20 \
        --jobs 30 --machines 12 --resources 34
"""

import argparse
import time
import numpy as np

from .config import InstanceConfig, EnvConfig
from .instance import generate_instance
from .simulator import simulate, random_schedule
from .metaheuristics import GeneticAlgorithm, SimulatedAnnealing


def best_random(inst, rng, tries=50):
    best, best_ms = None, np.inf
    for _ in range(tries):
        mo, pr = random_schedule(inst, rng)
        ms = simulate(inst, mo, pr)["makespan"]
        if ms < best_ms:
            best, best_ms = (mo, pr), ms
    return best


def extract_rl_schedule(model, inst, instance_cfg, env_cfg):
    """Run the deterministic RL policy on a fixed instance and read off its schedule."""
    from sb3_contrib.common.maskable.utils import get_action_masks
    from .environment import UPMSREnv

    env = UPMSREnv(instance_cfg, env_cfg, fixed_instance=inst, seed=0)
    obs, _ = env.reset(seed=0)
    machine_of_job = np.full(inst.n_jobs, -1, dtype=int)
    order, rank = [], {}
    done = False
    while not done:
        masks = get_action_masks(env)
        action, _ = model.predict(obs, action_masks=masks, deterministic=True)
        action = int(action)
        if action != env.do_nothing:
            slot_idx, machine = action // env.n_machines, action % env.n_machines
            job = env.job_slot[slot_idx]
            if job is not None and env._pair_feasible(slot_idx, machine):
                machine_of_job[job] = machine
                rank[job] = len(order)
                order.append(job)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    # Any job the policy failed to assign: put on a random eligible machine, lowest priority.
    priority = np.array([rank.get(j, inst.n_jobs + j) for j in range(inst.n_jobs)])
    for j in range(inst.n_jobs):
        if machine_of_job[j] < 0:
            machine_of_job[j] = int(np.where(inst.eligibility[j])[0][0])
    return machine_of_job, priority


def main():
    p = argparse.ArgumentParser(description="Compare RL vs GA/SA on UPMSR (makespan).")
    p.add_argument("--model", default=None, help="trained RL model (.zip); omit to skip RL")
    p.add_argument("--algo", default="maskableppo",
                   choices=["maskableppo", "ppo", "a2c", "dqn"])
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--machines", type=int, default=12)
    p.add_argument("--resources", type=int, default=34)
    p.add_argument("--job-slot", type=int, default=10)
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--ga-time", type=float, default=5.0, help="GA time limit per instance (s)")
    p.add_argument("--sa-iters", type=int, default=4000)
    args = p.parse_args()

    instance_cfg = InstanceConfig(n_jobs=args.jobs, n_machines=args.machines,
                                  n_resources=args.resources)
    env_cfg = EnvConfig(job_slot_size=args.job_slot)
    gen_rng = np.random.default_rng(args.seed)
    instances = [generate_instance(instance_cfg, gen_rng) for _ in range(args.instances)]

    model = None
    if args.model:
        from stable_baselines3 import PPO, A2C, DQN
        from sb3_contrib import MaskablePPO
        loader = {"maskableppo": MaskablePPO, "ppo": PPO, "a2c": A2C, "dqn": DQN}[args.algo]
        model = loader.load(args.model)

    methods = ["Random", "GA", "SA"] + (["RL"] if model else [])
    agg = {mth: {"makespan": [], "setup": [], "T": [], "U": [], "time": []} for mth in methods}

    for i, inst in enumerate(instances):
        rng = np.random.default_rng(1000 + i)

        t0 = time.time(); mo, pr = best_random(inst, rng); dt = time.time() - t0
        _record(agg["Random"], simulate(inst, mo, pr), dt)

        t0 = time.time()
        (mo, pr), _ = GeneticAlgorithm(time_limit=args.ga_time, seed=1000 + i).solve(inst)
        _record(agg["GA"], simulate(inst, mo, pr), time.time() - t0)

        t0 = time.time()
        (mo, pr), _ = SimulatedAnnealing(iterations=args.sa_iters, seed=1000 + i).solve(inst)
        _record(agg["SA"], simulate(inst, mo, pr), time.time() - t0)

        if model:
            t0 = time.time()
            mo, pr = extract_rl_schedule(model, inst, instance_cfg, env_cfg)
            _record(agg["RL"], simulate(inst, mo, pr), time.time() - t0)

        print(f"  instance {i + 1}/{len(instances)} done", end="\r")

    print(f"\n\nUPMSR comparison: {args.jobs} jobs, {args.machines} machines, "
          f"{args.resources} resources, {args.instances} instances\n")
    print(f"{'Method':<10}{'Makespan':>10}{'Setup':>10}{'T(z)':>9}{'U(z)':>8}{'Time(s)':>9}")
    print("-" * 56)
    for mth in methods:
        a = agg[mth]
        print(f"{mth:<10}{np.mean(a['makespan']):>10.1f}{np.mean(a['setup']):>10.1f}"
              f"{np.mean(a['T']):>9.0f}{np.mean(a['U']):>8.2f}{np.mean(a['time']):>9.2f}")
    print("\n(Makespan: lower is better. GA/SA minimize makespan directly; the RL policy "
          "optimizes the shaped reward and is scored here on the same simulator.)")


def _record(bucket, metrics, dt):
    bucket["makespan"].append(metrics["makespan"])
    bucket["setup"].append(metrics["total_setup"])
    bucket["T"].append(metrics["T"])
    bucket["U"].append(metrics["U"])
    bucket["time"].append(dt)


if __name__ == "__main__":
    main()
