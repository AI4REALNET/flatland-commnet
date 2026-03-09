import os

from datetime import datetime
from loguru import logger
from flatland_base.utils.config_loader import load_config
from flatland_base.reinforcement_learning.multi_agent_training import train_agent, init_wandb
from types import SimpleNamespace

"""
run_experiment.py

This script launches training runs for different multi-agent reinforcement learning 
(MARL) policies within the Flatland simulation environment. It iterates over specified 
combinations of agent communication policies (e.g., PPO, DDDQN, CommNet variants) and 
random seeds to ensure consistent and reproducible evaluations.

The script loads modular experiment configurations from JSON files using `load_config()`, 
sets up logging via `loguru`, and initializes training using the `train_agent()` function.
Weights & Biases (WandB) integration is supported for experiment tracking, with 
configurable project names and run metadata.

Supported Policies:
    - PPO
    - DDDQN
    - CommNetDDDQN
    - CommNetPPO
    - (Extensible for additional policies)

Usage:
    Run directly via command line:
    $ python run_experiment.py

    Configure paths and settings in:
        - experiment_config.json (base policy)
        - default_env_config.json (environment structure)

Authors:
    Minh-Khan Nguyen & Andres Mock - BSc Data Science, ZHAW
"""


# === Policy Configuration ===
# ["PPO", "DDDQN", "CommNetDDDQN", "CommNetPPO"]
POLICIES = ["PPO", "DDDQN", "CommNetDDDQN", "CommNetPPO"]

# [0, 1, 101, 202, 303] # For reproducibility, set to a single seed
SEEDS = [0, 1, 101, 202, 303]

WANDB_PROJECT_NAME = "commnet-fl_experiment"

LOAD_POLICY = "" # ".\flatland_base\\checkpoints\\CommNetDDDQN_2A_30x30_0_250519192218\\CommNetDDDQN_2A_30x30_0_250519192218_ep0100.pth"


if __name__ == "__main__":
    for policy in POLICIES:
        for seed in SEEDS:

            # Load full config
            cfg = load_config(base_config_path="experiment_config.json")

            cfg.update({"policy": policy,
                         "load_policy": LOAD_POLICY,
                           "wandb_project_name":WANDB_PROJECT_NAME,
                             "seed": seed})
        

            # Set num_threads
            os.environ["OMP_NUM_THREADS"] = str(cfg["num_threads"])

            cfg["training_env_params"]["seed"] = seed
            cfg["evaluation_env_params"]["seed"] = seed

            # Init wandb if not disabled
            if not cfg["disable_wandb"]:
                init_wandb(cfg)

            # region log setup information

            # Log config summary with loguru
            logger.info("\nTraining parameters:")
            logger.info(cfg)
            logger.info(f"\nTraining environment parameters (Test_{cfg['training_env_config']}):")
            logger.info(cfg["training_env_params"])
            logger.info(f"\nEvaluation environment parameters (Test_{cfg['evaluation_env_config']}):")
            logger.info(cfg["evaluation_env_params"])
            logger.info("\nObservation parameters:")
            logger.info(cfg["obs_params"])

            # endregion log setup information

            # Start training
            train_agent(
                SimpleNamespace(**cfg),
                SimpleNamespace(**cfg["training_env_params"]),
                SimpleNamespace(**cfg["evaluation_env_params"]),
                SimpleNamespace(**cfg["obs_params"])
            )

            # Log completion with loguru
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            logger.info(f"{timestamp} - Policy: {policy}, Seed: {seed}, Status: done")

