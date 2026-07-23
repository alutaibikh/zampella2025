"""
Evaluation entry point — Zampella et al. (2025), Section 6.2.

Loads a trained model and reports the paper's primary metric (mean episode reward),
plus the multi-objective components T(z), U(z), P(z), over random evaluation episodes.
A random-feasible-action baseline is included for reference.

Example
-------
    python -m upmsr.evaluate --model models/maskableppo.zip --algo maskableppo --episodes 50
"""

import argparse
import numpy as np

from stable_baselines3 import PPO, A2C, DQN
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from .config import InstanceConfig, EnvConfig
from .environment import UPMSREnv

_ALGOS = {"maskableppo": MaskablePPO, "ppo": PPO, "a2c": A2C, "dqn": DQN}


def run_episode(env, model=None, masked=False, rng=None):
    obs, info = env.reset()
    total_r, done = 0.0, False
    while not done:
        if model is None:                      # random-feasible baseline
            mask = env.action_masks()
            choices = np.where(mask)[0]
            action = int(rng.choice(choices))
        elif masked:
            masks = get_action_masks(env)
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, info = env.step(int(action))
        total_r += r
        done = terminated or truncated
    return total_r, info


def evaluate(env, model, masked, episodes, rng):
    rewards, Ts, Us, Ps = [], [], [], []
    for _ in range(episodes):
        r, info = run_episode(env, model, masked, rng)
        rewards.append(r); Ts.append(info["T"]); Us.append(info["U"]); Ps.append(info["P"])
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_T": float(np.mean(Ts)),
        "mean_U": float(np.mean(Us)),
        "mean_P": float(np.mean(Ps)),
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate a Single-Agent UPMSR policy.")
    p.add_argument("--model", required=True)
    p.add_argument("--algo", default="maskableppo", choices=list(_ALGOS))
    p.add_argument("--jobs", type=int, default=30)
    p.add_argument("--machines", type=int, default=12)
    p.add_argument("--resources", type=int, default=34)
    p.add_argument("--job-slot", type=int, default=10)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    instance_cfg = InstanceConfig(n_jobs=args.jobs, n_machines=args.machines,
                                  n_resources=args.resources)
    env = UPMSREnv(instance_cfg, EnvConfig(job_slot_size=args.job_slot), seed=args.seed)
    masked = args.algo == "maskableppo"

    model = _ALGOS[args.algo].load(args.model)
    rng = np.random.default_rng(args.seed)

    agent = evaluate(env, model, masked, args.episodes, rng)
    base = evaluate(env, None, masked, args.episodes, np.random.default_rng(args.seed))

    print(f"\nUPMSR eval: {args.jobs} jobs, {args.machines} machines, "
          f"{args.episodes} episodes\n")
    print(f"{'Method':<18}{'MeanReward':>12}{'T(z)':>10}{'U(z)':>8}{'P(z)':>8}")
    print("-" * 56)
    print(f"{'Random-feasible':<18}{base['mean_reward']:>12.1f}{base['mean_T']:>10.0f}"
          f"{base['mean_U']:>8.1f}{base['mean_P']:>8.1f}")
    print(f"{args.algo:<18}{agent['mean_reward']:>12.1f}{agent['mean_T']:>10.0f}"
          f"{agent['mean_U']:>8.1f}{agent['mean_P']:>8.1f}")


if __name__ == "__main__":
    main()
