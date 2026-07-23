"""
Single-Agent Reinforcement Learning for the Unrelated Parallel Machine Scheduling
Problem with Setup times and Resources (UPMSR).

Implementation of the Single-Agent method from:

    Zampella, Otamendi, Belaunzaran, Artetxe, Olaizola, Sierra, Longo (2025).
    "Exploring multi-agent reinforcement learning for unrelated parallel machine
    scheduling." The Journal of Supercomputing, 81:521.

Single-Agent components (paper Sections 3, 4, 5.1, 6):
  - instance      : UPMSR instance generator (Section 6.1)
  - environment   : Gymnasium env with the job-slot mechanism, greedy resource
                    allocation, and the shaped multi-objective reward (Section 4)
  - train/evaluate: Maskable PPO / PPO / A2C / DQN via Stable-Baselines3 (Section 5.1)
"""

__version__ = "0.1.0"
