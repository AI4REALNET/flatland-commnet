import os
import json
from pathlib import Path
from loguru import logger
from datetime import datetime

"""
config_loader.py

This module provides a flexible configuration loader for Flatland-based 
multi-agent reinforcement learning experiments. It reads base policy settings 
and environment setups from external JSON files and merges them with optional 
user-defined overrides. This approach improves modularity and reproducibility 
for training and evaluation experiments.

The configuration also derives secondary settings such as observation 
parameters, run identifiers, and relevant file paths (e.g., checkpoints, logs, 
renders). These configurations are used throughout the project to instantiate 
environments, agents, and logging infrastructure.

Usage:
    from flatland_base.utils.config_loader import load_config
    cfg = load_config(user_config=custom_dict)

Author:
    Minh-Khan Nguyen & Andres Mock (ZHAW BSc Data Science)
"""

# === Project Paths ===
PROJ_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_DIR = PROJ_ROOT / "checkpoints"
REPLAY_BUFFERS_DIR = PROJ_ROOT / "replay_buffers"
IMAGES_DIR = PROJ_ROOT / "images"
EVAL_RENDER_DIR = IMAGES_DIR / "eval"
DEADLOCK_RENDER_DIR = IMAGES_DIR / "deadlock_render"
LOGS_DIR = PROJ_ROOT / "logs"
WANDB_DIR = PROJ_ROOT
CONFIG_DIR = PROJ_ROOT / "configurations"
BASE_CONFIG_DIR = CONFIG_DIR / "base_configs"
ENV_CONFIG_DIR = CONFIG_DIR / "env_configs"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
EVAL_RENDER_DIR.mkdir(parents=True, exist_ok=True)
DEADLOCK_RENDER_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
REPLAY_BUFFERS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

# === Logging Setup ===

logger.add(LOGS_DIR / "flatland_eval.log", rotation="5 MB", level="INFO")
logger.info("========== Flatland Config ==========")

def load_config(
    user_config: dict = None,
    base_config_path: str = "default_base_config.json",
    env_config_path: str = "default_env_config.json"
    ):
    """
    Load configuration from JSON files with optional user overrides.

    Args:
        user_config (dict, optional): Dictionary with overrides for base config.
        base_config_path (str): Path to base configuration JSON.
        env_config_path (str): Path to environment configuration JSON.

    Returns:
        dict: Fully expanded configuration dictionary.
    """

    # Load base and env configs from JSON
    with open(BASE_CONFIG_DIR / base_config_path, "r") as f:
        cfg = json.load(f)

    with open(ENV_CONFIG_DIR / env_config_path, "r") as f:
        env_configs = json.load(f)

    # Apply overrides
    if user_config:
        cfg.update(user_config)

    # Validate env config IDs
    for key in ["training_env_config", "evaluation_env_config"]:
        if not (0 <= cfg[key] < len(env_configs)):
            raise ValueError(f"Invalid {key}, must be between 0 and {len(env_configs)-1}")

    # Derived flags
    cfg["regenerate_rail"] = not cfg.get("no_regeneration", False)
    cfg["regenerate_schedule"] = not cfg.get("no_regeneration", False)

    # Environment params
    cfg["training_env_params"] = env_configs[cfg["training_env_config"]].copy()
    cfg["evaluation_env_params"] = env_configs[cfg["evaluation_env_config"]].copy()

    if cfg.get("seed") is not None:
        cfg["training_env_params"]["seed"] = cfg["seed"]
        cfg["evaluation_env_params"]["seed"] = cfg["seed"]

    # Observation setup
    cfg["obs_params"] = {
        "observation_tree_depth": cfg.get("max_depth", 2),
        "observation_radius": cfg.get("observation_radius", 10),
        "observation_max_path_depth": cfg.get("observation_max_path_depth", 30)
    }

    # Run name
    run_id = datetime.now().strftime('%y%m%d%H%M%S')
    cfg["run_id"] = run_id
    cfg["run_name"] = f"{cfg['policy']}_{cfg['training_env_params']['n_agents']}A_" \
                      f"{cfg['training_env_params']['x_dim']}x{cfg['training_env_params']['y_dim']}_" \
                      f"{cfg['seed']}_{run_id}"

    # Attach project paths
    cfg["PROJ_ROOT"] = PROJ_ROOT
    cfg["EVAL_RENDER_DIR"] = EVAL_RENDER_DIR
    cfg["CHECKPOINTS_DIR"] = CHECKPOINTS_DIR
    cfg["REPLAY_BUFFERS_DIR"] = REPLAY_BUFFERS_DIR
    cfg["LOGS_DIR"] = LOGS_DIR
    cfg["WANDB_DIR"] = WANDB_DIR
    cfg["DEADLOCK_RENDER_DIR"] = DEADLOCK_RENDER_DIR

    return cfg
