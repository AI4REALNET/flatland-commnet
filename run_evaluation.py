import os, json
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import pandas as pd, os

from flatland_base.utils.config_loader import load_config
from flatland_base.reinforcement_learning.multi_agent_training import (
    create_agent, create_rail_env, safe_env_reset, eval_policy
)
from flatland_base.utils.flatland_observation import FlatlandFastTreeObservation


"""
This is highly experimental and hardcoded for our experiment run.

This needs a total overhaul and should not be used as a template for other experiments.

But for reproducibility, we keep it here.

This script evaluates trained policies on a set of predefined map seeds.
It loads checkpoints and replay buffers, evaluates the policies on the maps,
and logs the results to CSV files.
"""


CKPT_ROOT   = Path("flatland_base/checkpoints")
BUFFER_ROOT = Path("flatland_base/replay_buffers")
EVAL_MAPS_FILE = Path("flatland_base/eval_seed/eval_maps.json")
WANDB_PROJECT_NAME = "commnet-fl_evaluation"

os.makedirs("flatland_base/eval_logs", exist_ok=True)

def load_or_create_eval_map_seeds(seed_file: Path, n_maps: int = 100, base_seed: int = 42):
    if seed_file.exists():
        return json.loads(seed_file.read_text())

    rng = np.random.default_rng(base_seed)
    seeds = set()

    while len(seeds) < n_maps:
        new_seed = int(rng.integers(400, 1000))
        seeds.add(new_seed)  # set automatically handles duplicates

    seeds = sorted(seeds)  
    seed_file.parent.mkdir(parents=True, exist_ok=True)
    seed_file.write_text(json.dumps(seeds))
    return seeds


seeds = load_or_create_eval_map_seeds(EVAL_MAPS_FILE)
tree_observation = FlatlandFastTreeObservation()

checkpoints = []
for ckpt_dir in CKPT_ROOT.iterdir():
    if not ckpt_dir.is_dir():
        continue
    ckpt_file = ckpt_dir / f"{ckpt_dir.name}_ep50000.pth"
    checkpoints.append((ckpt_dir.name, ckpt_file))

replay_buffers = []
for rpl_dir in BUFFER_ROOT.iterdir():
    if not rpl_dir.is_dir():
        continue
    rpl_file = rpl_dir / f"{rpl_dir.name}_ep50000.pkl"
    replay_buffers.append((rpl_dir.name, rpl_file))


for (ckpt_name, ckpt_path), (_, rpl_path) in zip(checkpoints, replay_buffers):
    print(f"\n=== Loading {ckpt_name} ===")

    # Extract seed
    policy_seed = ckpt_name.split("_")[3]

    policy_name = ckpt_name.split("_")[0]  

    if not policy_name == "CommNetDDDQN":
        continue

    cfg = load_config(base_config_path="experiment_config.json")

    cfg.update({"policy": policy_name, 
        "load_policy": str(ckpt_path),
        #"restore_replay_buffer": str(rpl_path),
        "seed": int(policy_seed),
        "wandb_project_name": WANDB_PROJECT_NAME,})

    train_params = type("cfg", (), cfg)
    env_params = type("env", (), cfg.get("evaluation_env_params", {}))
    agent = create_agent(train_params, env_params, tree_observation)

    train_params    = SimpleNamespace(**cfg)
    eval_env_params = SimpleNamespace(**cfg["evaluation_env_params"])
    obs_params      = SimpleNamespace(**cfg["obs_params"])

    agent = create_agent(train_params, eval_env_params, tree_observation)

    sm_score = sm_comp = sm_dead = 0.0
    α = 0.9                                  # smoothing coefficient

    log_entries = []

    for step, seed in enumerate(seeds):
        print(f"→ Evaluating with seed {seed}...")
        step += 1 # start with 1

        env = create_rail_env(eval_env_params, tree_observation, random_seed=seed)
        safe_env_reset(env, regenerate_rail=True, regenerate_schedule=True, seed=seed)

        scores, completions, _, deadlocked = eval_policy(
            env, tree_observation, agent, train_params, obs_params
        )

        sm_score = α * sm_score + (1 - α) * np.mean(scores)
        sm_comp  = α * sm_comp  + (1 - α) * np.mean(completions)
        sm_dead  = α * sm_dead  + (1 - α) * np.mean(deadlocked)

        log_entries.append({
            "step": step,
            "seed": seed,
            "smoothed_score": sm_score,
            "smoothed_completion": sm_comp,
            "smoothed_deadlock": sm_dead,
            })
        

    df = pd.DataFrame(log_entries)

    df.to_csv(f"flatland_base/eval_logs/{policy_name}_{policy_seed}.csv", index=False)
        
    
    print(f"→ final smoothed score {sm_score:.3f}  "
          f"completion {sm_comp:.3f}  deadlock {sm_dead:.3f}")

