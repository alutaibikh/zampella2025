"""
Training entry point — Zampella et al. (2025), Section 5.1 (Single-Agent).

Trains one of the four single-agent algorithms on the UPMSR environment:
  maskableppo (best, sb3-contrib) | ppo | a2c | dqn  (Stable-Baselines3)

Example
-------
    python -m upmsr.train --algo maskableppo --jobs 30 --machines 12 \
        --timesteps 5000000 --save models/maskableppo.zip
"""

import argparse

from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from .config import InstanceConfig, EnvConfig, RewardConfig
from .environment import UPMSREnv


def _mask_fn(env):
    return env.action_masks()


def make_env(instance_cfg: InstanceConfig, env_cfg: EnvConfig, masked: bool, seed: int = 0,
             reward_cfg: RewardConfig = None):
    env = UPMSREnv(instance_cfg, env_cfg, reward_cfg=reward_cfg, seed=seed)
    if masked:
        env = ActionMasker(env, _mask_fn)
    return Monitor(env)


def build_model(algo: str, env, seed: int):
    algo = algo.lower()
    kw = dict(policy="MlpPolicy", env=env, verbose=1, seed=seed)
    if algo == "maskableppo":
        return MaskablePPO(**kw)
    if algo == "ppo":
        return PPO(**kw)
    if algo == "a2c":
        return A2C(**kw)
    if algo == "dqn":
        return DQN(**kw)
    raise ValueError(f"Unknown algo '{algo}' (choose maskableppo | ppo | a2c | dqn).")


def main():
    p = argparse.ArgumentParser(description="Train a Single-Agent RL policy for UPMSR.")
    p.add_argument("--algo", default="maskableppo",
                   choices=["maskableppo", "ppo", "a2c", "dqn"])
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--machines", type=int, default=12)
    p.add_argument("--resources", type=int, default=34, help="total resources r_R")
    p.add_argument("--job-slot", type=int, default=10)
    p.add_argument("--timesteps", type=int, default=5_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default="models/model.zip", help="path to save the trained model")
    p.add_argument("--progress", action="store_true",
                   help="show a progress bar (requires tqdm + rich)")
    p.add_argument("--makespan-coef", type=float, default=0.0,
                   help="terminal makespan-alignment weight (0 = paper's shaped reward only)")
    args = p.parse_args()

    instance_cfg = InstanceConfig(n_jobs=args.jobs, n_machines=args.machines,
                                  n_resources=args.resources)
    env_cfg = EnvConfig(job_slot_size=args.job_slot)
    reward_cfg = RewardConfig(makespan_coef=args.makespan_coef)
    masked = args.algo.lower() == "maskableppo"

    env = make_env(instance_cfg, env_cfg, masked=masked, seed=args.seed, reward_cfg=reward_cfg)
    model = build_model(args.algo, env, args.seed)

    print(f"Training {args.algo} on UPMSR: {args.jobs} jobs, {args.machines} machines, "
          f"{args.resources} resources, job-slot {args.job_slot}, "
          f"makespan_coef {args.makespan_coef}")
    model.learn(total_timesteps=args.timesteps, progress_bar=args.progress)

    import os
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    model.save(args.save)
    print(f"\nSaved model to {args.save}")


if __name__ == "__main__":
    main()
