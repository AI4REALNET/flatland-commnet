# region imports / packages
import random
import sys

from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np
import psutil

from loguru import logger
import wandb
import torch

# from flatland.core.env_observation_builder import ObservationBuilder
from flatland.envs.line_generators import sparse_line_generator
from flatland.envs.rail_generators import sparse_rail_generator
from flatland.envs.malfunction_generators import MalfunctionParameters, ParamMalfunctionGen
from flatland.envs.rail_env import RailEnv, RailEnvActions
from flatland.envs.step_utils.states import TrainState
from flatland.envs.predictions import ShortestPathPredictorForRailEnv
from flatland.utils.rendertools import RenderTool, AgentRenderVariant

base_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(base_dir))

from flatland_base.reinforcement_learning.policy.DDDQN import FLATLand_DDDQN_Policy
from flatland_base.reinforcement_learning.policy.DDDQN_CommNet import FLATLand_DDDQN_CommNet_Policy
from flatland_base.reinforcement_learning.policy.PPO import FLATLand_PPO_Policy
from flatland_base.reinforcement_learning.policy.PPO_CommNet import FLATLand_PPO_CommNet_Policy
from utils.agent_action_config import get_flatland_full_action_size, get_action_size, map_actions, \
    map_action, \
    set_action_size_reduced, set_action_size_full, convert_default_rail_env_action
from utils.deadlock_check import find_and_punish_deadlock
from flatland.envs.observations import TreeObsForRailEnv
from utils.observation_utils import normalize_observation
from utils.flatland_observation import FlatlandObservation, FlatlandTreeObservation, \
    FlatlandFastTreeObservation

from utils.timer import Timer

# endregion


"""
multi_agent_training.py

Main training script for multi-agent reinforcement learning experiments in the Flatland environment.
This script supports multiple policies including DDDQN, PPO, and their communication-enhanced variants
(CommNetDDDQN, CommNetPPO). It handles environment setup, agent instantiation, training loops, evaluation,
and logging to Weights & Biases (WandB).

The script is modular and designed for reproducibility. It includes utilities for action mapping,
deadlock detection, and reward shaping. Observations can be selected via configuration, supporting
standard TreeObs as well as accelerated FastTreeObs.

Authors:
    Minh-Khan Nguyen (nguyemi1@students.zhaw.ch) - Bachelor Student in Data Science
    Andres Mock (mockand1@students.zhaw.ch) - Bachelor Student in Data Science

With foundational inspiration and technical basis from:
    Adrian Egli - For his early contributions and framework insights on Flatland MARL.

"""


def init_wandb(cfg):
    """
    Initialize a Weights & Biases (wandb) run for logging training metrics and configuration.

    Parameters:
        cfg (dict): The configuration dictionary containing run metadata, 
                    environment parameters, and wandb settings.
    """

    if wandb.run is not None:
        wandb.finish()

    wandb.init(
        project=cfg["wandb_project_name"],
        name=cfg["run_name"],
        sync_tensorboard=False,
        group=cfg.get("wandb_group", cfg["policy"]),
        dir=cfg["WANDB_DIR"],
        config={
            "policy": cfg["policy"],
            "n_agents": cfg["training_env_params"]["n_agents"],
            "grid_size": f"{cfg['training_env_params']['x_dim']}x{cfg['training_env_params']['y_dim']}",
            "env_config": f"Test_{cfg['training_env_config']}",
            "eps_start": cfg["eps_start"],
            "eps_end": cfg["eps_end"],
            "eps_decay": cfg["eps_decay"],
            "buffer_size": cfg["buffer_size"],
            "learning_rate": cfg["learning_rate"],
            "gamma": cfg["gamma"],
            "hidden_size": cfg["hidden_size"],
            "run_id": cfg["run_id"],
            "seed": cfg["seed"],
            "commnet_rounds": cfg.get("commnet_rounds", 0),
        }
    )


def create_rail_env(env_params, tree_observation, random_seed = None):
    """
    Create a new Flatland RailEnv simulation with the given configuration.

    Parameters:
        env_params (SimpleNamespace): Environment parameters.
        tree_observation (BaseObservationBuilder): Observation builder.
        random_seed (int, optional): Seed for reproducibility.

    Returns:
        RailEnv: Initialized Flatland simulation environment.
    """

    n_agents = env_params.n_agents
    x_dim = env_params.x_dim
    y_dim = env_params.y_dim
    n_cities = env_params.n_cities
    max_rails_between_cities = env_params.max_rails_between_cities
    max_rail_pairs_in_city = env_params.max_rail_pairs_in_city
    seed = random_seed

    # Break agents from time to time
    malfunction_parameters = MalfunctionParameters(
        malfunction_rate=env_params.malfunction_rate,
        min_duration=1,
        max_duration=5
    )

    return RailEnv(
        width=x_dim, height=y_dim,
        rail_generator=sparse_rail_generator(
            max_num_cities=n_cities,
            grid_mode=False,
            max_rails_between_cities=max_rails_between_cities,
            max_rail_pairs_in_city=max_rail_pairs_in_city,
            seed=seed
        ),
        line_generator=sparse_line_generator(),
        number_of_agents=n_agents,
        malfunction_generator=ParamMalfunctionGen(malfunction_parameters),
        obs_builder_object=tree_observation,
        random_seed=seed
    )


def safe_env_reset(env, regenerate_rail=True, regenerate_schedule=True, max_retries=5, seed=None):
    """
    Reset the environment with retries if the episode is invalid (e.g., no agents scheduled).
    TODO DEBUG: Some Environments may not have agents scheduled, which can lead to invalid episodes.

    Parameters:
        env (RailEnv): Flatland simulation environment.
        regenerate_rail (bool): Whether to regenerate rail layout.
        regenerate_schedule (bool): Whether to regenerate agent schedules.
        max_retries (int): Max number of reset attempts.
        seed (int, optional): Random seed.

    Returns:
        Tuple of (observations, info) if successful, otherwise logs a warning.
    """
    
    for attempt in range(max_retries):
        obs, info = env.reset(regenerate_rail=regenerate_rail, regenerate_schedule=regenerate_schedule)

        if env._max_episode_steps > 0:
            return obs, info

        logger.info(f"⚠️ Invalid episode (no scheduled agents or max_steps=0), retrying reset... [Attempt {attempt+1}]")

    logger.warning("❌ Failed to reset environment after multiple attempts.")


def create_agent(train_params, train_env_params, tree_observation):
    """
    Instantiate an RL agent according to the configuration.

    Parameters:
        train_params (SimpleNamespace): Training configuration parameters.
        train_env_params (SimpleNamespace): Environment configuration parameters.
        tree_observation (BaseObservationBuilder): Observation builder.

    Returns:
        BasePolicy: Instantiated RL policy class.
    """

    restore_replay_buffer = train_params.restore_replay_buffer

    skip_unfinished_agent = train_params.skip_unfinished_agent

    dummy_env = create_rail_env(train_env_params, tree_observation)
    obs, _ = safe_env_reset(dummy_env, regenerate_schedule=train_params.regenerate_schedule, regenerate_rail=train_params.regenerate_schedule)
    sample_obs = obs[0]
    state_size = len(sample_obs)

    # region agent creation
    logger.info(
        "---------------------------------------- CREATE AGENT --------------------------------------")
    logger.info('Using', train_params.policy)
    if train_params.policy == "DDDQN":
        policy = FLATLand_DDDQN_Policy(
                                    state_size=state_size, 
                                    action_size=get_action_size(), 
                                    in_parameters=train_params,
                                    evaluation_mode=train_params.eval_mode, 
                                    enable_delayed_transition_push_at_episode_end=True,
                                    skip_unfinished_agent=skip_unfinished_agent)
    elif train_params.policy == "CommNetDDDQN":
        policy = FLATLand_DDDQN_CommNet_Policy(
                                    state_size=state_size, 
                                    action_size=get_action_size(), 
                                    evaluation_mode=train_params.eval_mode, 
                                    in_parameters=train_params
                                    )
    elif train_params.policy == "PPO":
        policy = FLATLand_PPO_Policy(
                                    state_size=state_size, 
                                    action_size=get_action_size(),
                                    use_replay_buffer=train_params.buffer_size > 0,
                                    enable_replay_curiosity_sampling=False,
                                    in_parameters=train_params,
                                    skip_unfinished_agent=skip_unfinished_agent,
                                    K_epoch=train_params.K_epoch)
    elif train_params.policy == "CommNetPPO":
        policy = FLATLand_PPO_CommNet_Policy(
                                    state_size=state_size, 
                                    action_size=get_action_size(), 
                                    use_replay_buffer=train_params.buffer_size > 0, 
                                    in_parameters=train_params)
    else:
        logger.error(f"❌ Unknown policy '{train_params.policy}'. Please check the configuration.")
        raise ValueError(f"Unsupported policy: {train_params.policy}")

    # Load existing policy checkpoints
    if train_params.load_policy != "":
        policy.load(train_params.load_policy)

    # Loads existing replay buffer
    if restore_replay_buffer:
        try:
            policy.load_replay_buffer(restore_replay_buffer)
            policy.test()
        except RuntimeError as e:
            logger.error("❌ Could not load replay buffer. Please check the file path and format.")
            logger.error(e)
            exit(1)

    return policy



def train_agent(train_params, train_env_params, eval_env_params, obs_params):
    """
    Run the training loop for a multi-agent reinforcement learning (MARL) policy in the Flatland environment.

    This function handles environment creation, agent initialization, training over multiple episodes,
    periodic evaluation, and logging (e.g., via wandb and loguru). It supports various policy types 
    such as PPO, DDDQN, and their CommNet-enhanced variants. Can be extended to support more policies in the future.

    Parameters:
        train_params (SimpleNamespace): Contains the training configuration such as learning rate,
                                        number of episodes, epsilon settings, etc.
        train_env_params (SimpleNamespace): Parameters for creating the training environment 
                                            (e.g., grid size, agent count, malfunction rate).
        eval_env_params (SimpleNamespace): Parameters for the evaluation environment, typically similar
                                           to `train_env_params` but with fixed seeds.
        obs_params (SimpleNamespace): Configuration of the observation space used by agents 
                                      (e.g., depth, radius, path depth).

    Workflow:
        - Creates training and evaluation RailEnv instances
        - Initializes a policy model based on configuration
        - Runs a loop for `n_episodes`, where agents interact and learn from the environment
        - Periodically evaluates the policy on fixed test maps
        - Saves policy checkpoints and logs training metrics

    Raises:
        ValueError: If the specified policy type is not recognized.
    """

    # region Parameters
    # Environment parameters
    n_agents = train_env_params.n_agents
    x_dim = train_env_params.x_dim
    y_dim = train_env_params.y_dim
    n_cities = train_env_params.n_cities
    max_rails_between_cities = train_env_params.max_rails_between_cities
    max_rail_pairs_in_city = train_env_params.max_rail_pairs_in_city
    seed = train_env_params.seed

    # Unique ID for this training
    now = datetime.now()
    training_id = now.strftime('%y%m%d%H%M%S')

    # Observation parameters
    observation_tree_depth = obs_params.observation_tree_depth
    observation_radius = obs_params.observation_radius
    observation_max_path_depth = obs_params.observation_max_path_depth

    # Training parameters
    eps_start = train_params.eps_start
    eps_end = train_params.eps_end
    eps_decay = train_params.eps_decay
    n_episodes = train_params.n_episodes
    checkpoint_interval = train_params.checkpoint_interval
    n_eval_episodes = train_params.n_evaluation_episodes
    save_replay_buffer = train_params.save_replay_buffer


    # Set the seeds
    random.seed(seed)
    np.random.seed(seed)

    # endregion Parameters

    # region Observation
    # Observation builder
    logger.info(
        "------------------------------------- CREATE OBSERVATION -----------------------------------")
    if train_params.use_observation == 'TreeObs':
        logger.info("Using FlatlandTreeObservation (standard)")
        predictor = ShortestPathPredictorForRailEnv(observation_max_path_depth)
        tree_observation = TreeObsForRailEnv(max_depth=observation_tree_depth, predictor=predictor)
        #print(f"DEBUG: TreeObsForRailEnv Dimension: {tree_observation.observation_dim}") # DEBUG
    elif train_params.use_observation == 'FastTreeObs':
        logger.info("Using FlatlandFastTreeObservation")
        tree_observation = FlatlandFastTreeObservation()
    else:  # train_params.use_observation == 'FlatlandObs':
        logger.info("Using FlatlandObservation")
        predictor = ShortestPathPredictorForRailEnv(observation_max_path_depth)
        tree_observation = TreeObsForRailEnv(max_depth=observation_tree_depth, predictor=predictor)

    # endregion Observation

    if train_params.regenerate_rail:
        seed = None

    # region Environment parameters

    train_env = create_rail_env(train_env_params, tree_observation, seed)
    eval_env = create_rail_env(eval_env_params, tree_observation, seed)

    # Setup the environments
   
    safe_env_reset(train_env, regenerate_schedule=train_params.regenerate_schedule, regenerate_rail=train_params.regenerate_schedule)

    safe_env_reset(eval_env, regenerate_schedule=train_params.regenerate_schedule, regenerate_rail=train_params.regenerate_schedule)
    
    action_count = [0] * get_flatland_full_action_size()
    action_dict = dict()

    # Smoothed values used as target for hyperparameter tuning
    smoothed_eval_normalized_score = -1.0
    smoothed_eval_completion = 0.0
    smoothed_eval_deadlocked = 0.0

    scores_window = deque(maxlen=checkpoint_interval)  # todo smooth when rendering instead
    completion_window = deque(maxlen=checkpoint_interval)
    deadlocked_window = deque(maxlen=checkpoint_interval)

    if train_params.action_size == "reduced":
        set_action_size_reduced()
    else:
        set_action_size_full()

    # endregion Environment parameters

    policy = create_agent(train_params, train_env_params, tree_observation)

    # region information / log

    logger.info("\n💾 Replay buffer status: {}/{} experiences".format(len(policy.memory.memory),
                                                                train_params.buffer_size))

    hdd = psutil.disk_usage('/')
    if save_replay_buffer and (hdd.free / (2 ** 30)) < 500.0:
        logger.warning(
            "⚠️  Careful! Saving replay buffers will quickly consume a lot of disk space. You have {:.2f}gb left."
                .format(hdd.free / (2 ** 30)))

    training_timer = Timer()
    training_timer.start()

    logger.info(
        "\n🚉 Training {} trains on {}x{} grid for {} episodes, evaluating {} trains on {} episodes every {} episodes. "
        "Training id '{}'.\n".format(
            train_env.get_num_agents(),
            x_dim, y_dim,
            n_episodes,
            eval_env.get_num_agents(),
            n_eval_episodes,
            checkpoint_interval,
            training_id
        ))
    
    # endregion information / log
    

    logger.info(
        "---------------------------------------- START TRAINING --------------------------------------")

    for episode_idx in range(n_episodes + 1):
        # region timer

        reset_timer = Timer()
        policy_start_episode_timer = Timer()
        policy_start_step_timer = Timer()
        policy_act_timer = Timer()
        env_step_timer = Timer()
        policy_shape_reward_timer = Timer()
        policy_step_timer = Timer()
        policy_end_step_timer = Timer()
        policy_end_episode_timer = Timer()
        total_episode_timer = Timer()

        total_episode_timer.start()

        # endregion timer

        # region reset variables
        action_count = [0] * get_flatland_full_action_size()
        agent_prev_obs = [None] * n_agents
        agent_prev_action = [convert_default_rail_env_action(RailEnvActions.STOP_MOVING)] * n_agents
        update_values = [False] * n_agents

        # Reset environment
        reset_timer.start()
        if train_params.n_agent_fixed:
            number_of_agents = n_agents
        else:
            number_of_agents = int(min(n_agents, 1 + np.floor(max(0, episode_idx - 1) / 200)))

        if train_params.n_agent_iterate:
            train_env_params.n_agents = \
                train_params.agent_iterate_step * \
                ((episode_idx % int(max(1, number_of_agents / train_params.agent_iterate_step))) + 1)
        else:
            train_env_params.n_agents = number_of_agents


        agent_obs, info = safe_env_reset(env=train_env, regenerate_rail=train_params.regenerate_rail,
                                          regenerate_schedule=train_params.regenerate_schedule)
        

        policy.reset(train_env)
        reset_timer.end()

        if train_params.render > 0 and episode_idx % train_params.render == 0:
            # Setup renderer
            env_renderer = RenderTool(train_env, gl="PGL",
                                      show_debug=True,
                                      agent_render_variant=AgentRenderVariant.AGENT_SHOWS_OPTIONS)

            env_renderer.set_new_rail()

        score = 0
        nb_steps = 0
        actions_taken = []

        message_counter = 0
        agent_context = {}
        has_spawned = [False] * train_env.get_num_agents()

        # endregion reset variables

        # Start of an episode, it checks existing agents on the map
        # Normalize observations (info about env) and stores as initial obs as in "previous observation"
        # Like a baby being born seing the world for the first time

        # region initialization

        # Build initial agent-specific observations
        for agent_handle in train_env.get_agent_handles():
            agent_prev_obs[agent_handle] = agent_obs[agent_handle].copy()


        # Max number of steps per episode
        # This is the official formula used during evaluations
        # See details in flatland.envs.line_generators.line_generator
        # max_steps = int(4 * 2 * (env.height + env.width + (n_agents / n_cities)))
        max_steps = train_env._max_episode_steps

        # Run episode
        policy_start_episode_timer.start()
        policy.start_episode(train=True)
        policy_start_episode_timer.end()

        # endregion initialization

        # EPISODE LOOP
        for step in range(max_steps - 1):
            # policy.start_step ---------------------------------------------------------------------------------------
            policy_start_step_timer.start()
            policy.start_step(train=True)
            policy_start_step_timer.end()

            # policy.act ----------------------------------------------------------------------------------------------
            policy_act_timer.start()
            action_dict = {}

            # region actions

            for i, agent in enumerate(train_env.agents):
                if not has_spawned[i] and agent.position is not None:
                    has_spawned[i] = True


            for agent_handle in policy.get_agent_handles(train_env):
                if info['action_required'][agent_handle]:
                    update_values[agent_handle] = True

                    if train_params.policy == "CommNetDDDQN" or train_params.policy == "CommNetPPO":
                        
                        other_obs = [
                            agent_obs[other_handle]
                            for other_handle in range(train_env.get_num_agents())
                            if other_handle != agent_handle and agent_obs[other_handle] is not None
                        ]

                        agent_context[agent_handle] = other_obs
                        action = policy.act(agent_handle, agent_obs[agent_handle], eps=eps_start, others_context=other_obs)
                    else:
                        action = policy.act(agent_handle, agent_obs[agent_handle], eps=eps_start)
                    mapped_action = map_action(action)
                    action_count[mapped_action] += 1
                    actions_taken.append(mapped_action)
                else:
                    update_values[agent_handle] = False
                    action = convert_default_rail_env_action(RailEnvActions.DO_NOTHING)

                action_dict.update({agent_handle: action})
            policy_act_timer.end()

            # policy.end_step -----------------------------------------------------------------------------------------
            policy_end_step_timer.start()
            policy.end_step(train=True)
            policy_end_step_timer.end()
            # endregion actions

            # Apply actions taken to the environment
            # region Environment step ----------------------------------------------------------------------------------------
            env_step_timer.start()

            next_obs, all_rewards, dones, info = train_env.step(map_actions(action_dict))

            for agent_handle in train_env.get_agent_handles():
                dones[agent_handle] = (train_env.agents[agent_handle].state == TrainState.DONE)

            env_step_timer.end()
            # endregion Environment step

            # region REWARD -------------------------------------------------------------------------------------
            policy_shape_reward_timer.start()

            deadlocked_agents, all_rewards, = find_and_punish_deadlock(train_env, all_rewards,
                                                                       0)
            
            for agent_handle in train_env.get_agent_handles():
                all_rewards[agent_handle] = policy.shape_reward(agent_handle,
                                                                action_dict[agent_handle],
                                                                agent_obs[agent_handle],
                                                                all_rewards[agent_handle],
                                                                dones[agent_handle],
                                                                deadlocked_agents[agent_handle],
                                                                env = train_env,
                                                                )
                
            # print("DEBUG: all_rewards", all_rewards) # DEBUG
        
            policy_shape_reward_timer.end()
            # endregion REWARD

            # Render an episode at some interval
            if train_params.render:
                if env_renderer is not None:
                    env_renderer.render_env(
                        show=True,
                        frames=False,
                        show_observations=True,
                        show_predictions=False
                    )

            # Update replay buffer and train agent
            for agent_handle in train_env.get_agent_handles():
                if update_values[agent_handle] or dones['__all__'] or deadlocked_agents[agent_handle]:
                    # Only learn from timesteps where somethings happened
                    policy_step_timer.start()

                    if train_params.policy == "CommNetDDDQN" or train_params.policy == "CommNetPPO":
                        policy.step(agent_handle,
                                    agent_prev_obs[agent_handle],
                                    agent_prev_action[agent_handle],
                                    all_rewards[agent_handle],
                                    agent_obs[agent_handle],
                                    dones[agent_handle] or (deadlocked_agents[agent_handle] > 0),
                                    others_context=agent_context.get(agent_handle, None))
                    else:
                        policy.step(agent_handle,
                                    agent_prev_obs[agent_handle],
                                    agent_prev_action[agent_handle],
                                    all_rewards[agent_handle],
                                    agent_obs[agent_handle],
                                    dones[agent_handle] or (deadlocked_agents[agent_handle] > 0))
                    policy_step_timer.end()

                    agent_prev_obs[agent_handle] = agent_obs[agent_handle].copy()
                    agent_prev_action[agent_handle] = action_dict[agent_handle]

                score += all_rewards[agent_handle]

                # update_observation (step)
                agent_obs[agent_handle] = next_obs[agent_handle].copy()

            nb_steps = step

            if dones['__all__']:
                break

            if deadlocked_agents['__all__']:  # deadlocked_agents['__has__']:
                if train_params.render_deadlocked:
                    # Setup renderer
                    env_renderer = RenderTool(train_env,
                                              gl="PGL",
                                              show_debug=True,
                                              agent_render_variant=AgentRenderVariant.AGENT_SHOWS_OPTIONS,
                                              screen_width=2000,
                                              screen_height=1200)

                    env_renderer.set_new_rail()
                    env_renderer.render_env(
                        show=False,
                        frames=True,
                        show_observations=False,
                        show_predictions=False
                    )
                    env_renderer.gl.save_image("{}/flatland_{:04d}.png".format(
                        train_params.DEADLOCK_RENDER_DIR,
                        episode_idx))
                    if hasattr(env_renderer.gl, "window") and env_renderer.gl.window:
                        env_renderer.gl.close_window()
                    break

        # policy.end_episode
        policy_end_episode_timer.start()
        policy.end_episode(train=True)
        policy_end_episode_timer.end()

        # Epsilon decay
        eps_start = max(eps_end, eps_decay * eps_start)

        total_episode_timer.end()

        # region training info collection

        try:
            # Collect information about training
            spawned_agents = sum(has_spawned)
            tasks_finished = sum(dones[idx] for idx in range(spawned_agents))
            tasks_deadlocked = sum(deadlocked_agents[idx] for idx in range(spawned_agents))
            completion = tasks_finished / max(1, spawned_agents)
            deadlocked = tasks_deadlocked / max(1, spawned_agents)
            normalized_score = score / max(max_steps, spawned_agents)
            action_probs = action_count / max(1, np.sum(action_count))

            scores_window.append(normalized_score)
            completion_window.append(completion)
            deadlocked_window.append(deadlocked)
            smoothed_normalized_score = np.mean(scores_window)
            smoothed_completion = np.mean(completion_window)
            smoothed_deadlocked = np.mean(deadlocked_window)

        except Exception as e:
            import traceback
            print("ERROR!!!!!!!!!!!! since Flatland 3")
            print('Exception:', e)
            print('Traceback:', traceback.format_exc())  # Gibt den vollständigen Stacktrace aus
            print('score', score)
            print('all_rewards', all_rewards)
            print('dones', dones)
            print('train_env.get_num_agents()', train_env.get_num_agents())
            print('spawned agents', spawned_agents)
            print('normalized_score', normalized_score)
            print('scores_window', scores_window)
            print('max_steps', max_steps)
        if train_params.render and hasattr(env_renderer.gl, 'window') and env_renderer.gl.window is not None:
            env_renderer.close_window()

        # Print logs
        if episode_idx % checkpoint_interval == 0 and episode_idx > 49:
            
            checkpoint_root = train_params.CHECKPOINTS_DIR / train_params.run_name
            replay_root     = train_params.REPLAY_BUFFERS_DIR / train_params.run_name
            checkpoint_root.mkdir(parents=True, exist_ok=True)
            replay_root.mkdir(parents=True, exist_ok=True)

            ckpt_fname = f"{train_params.run_name}_ep{episode_idx:04d}.pth"
            policy.save(str(checkpoint_root / ckpt_fname))

            if train_params.save_replay_buffer:
                rb_fname = f"{train_params.run_name}_ep{episode_idx:04d}.pkl"
                
                if hasattr(policy, "save_replay_buffer"):
                    policy.save_replay_buffer(str(replay_root / rb_fname))
                else:
                    print("Kein Replay Buffer vorhanden bei dieser Policy - skip save_replay_buffer")
                    logger.warning("Kein Replay Buffer vorhanden bei dieser Policy - skip save_replay_buffer")

            # Reset action count
            action_count = [0] * get_flatland_full_action_size()

        # endregion training info collection

        # region logging

        print(
            '\r🚂 Episode {}'
            '\t 🚉 nAgents {:2}/{:2}'
            ' 🏆 Score: {:7.3f}'
            ' Avg: {:7.3f}'
            ' 💯 Done: {:6.2f}%'
            ' Avg: {:6.2f}%'
            '\t 🎲 Epsilon: {:.3f}'
            ' ❌ Deadlock: {:.2f}'
            ' Avg: {:6.3f}%'.format(
                episode_idx,
                spawned_agents, number_of_agents,
                normalized_score,
                smoothed_normalized_score,
                100 * completion,
                100 * smoothed_completion,
                eps_start,
                100 * deadlocked,
                100 * smoothed_deadlocked,
            ), end="\n") 
        
        if episode_idx % checkpoint_interval == 0 and n_eval_episodes > 0 and episode_idx > 0:
                scores, completions, nb_steps_eval, deadlocked_eval = eval_policy(eval_env,
                                                                tree_observation,
                                                                policy,
                                                                train_params,
                                                                obs_params)

                smoothing = 0.9
                smoothed_eval_normalized_score = smoothed_eval_normalized_score * smoothing + np.mean(scores) * (1.0 - smoothing)
                smoothed_eval_completion = smoothed_eval_completion * smoothing + np.mean(completions) * (1.0 - smoothing)
                smoothed_eval_deadlocked = smoothed_eval_deadlocked * smoothing + np.mean(deadlocked_eval) * (1.0 - smoothing)


        if not train_params.disable_wandb:
            if episode_idx % checkpoint_interval == 0 and n_eval_episodes > 0 and episode_idx > 0:
                wandb.log({
                    """
                    "evaluation/scores_min": np.min(scores),
                    "evaluation/scores_max": np.max(scores),
                    "evaluation/scores_mean": np.mean(scores),
                    "evaluation/scores_std": np.std(scores),
                    "evaluation/scores": wandb.Histogram(np.array(scores)),

                    "evaluation/completions_min": np.min(completions),
                    "evaluation/completions_max": np.max(completions),
                    "evaluation/completions_mean": np.mean(completions),
                    "evaluation/completions_std": np.std(completions),
                    "evaluation/completions": wandb.Histogram(np.array(completions)),

                    "evaluation/nb_steps_min": np.min(nb_steps_eval),
                    "evaluation/nb_steps_max": np.max(nb_steps_eval),
                    "evaluation/nb_steps_mean": np.mean(nb_steps_eval),
                    "evaluation/nb_steps_std": np.std(nb_steps_eval),
                    "evaluation/nb_steps": wandb.Histogram(np.array(nb_steps_eval)),
                    """

                    "evaluation/smoothed_score": smoothed_eval_normalized_score,
                    "evaluation/smoothed_completion": smoothed_eval_completion,
                    "evaluation/smoothed_deadlocked": smoothed_eval_deadlocked,
                }, step=episode_idx)

            # Log regular training metrics
            if episode_idx > 49:
                try:

                    # Timer metrics
                    wandb.log({
                        "timer/00_reset": reset_timer.get(),
                        "timer/01_policy_start_episode": policy_start_episode_timer.get(),
                        "timer/02_policy_start_step": policy_start_step_timer.get(),
                        "timer/03_policy_act": policy_act_timer.get(),
                        "timer/04_env_step": env_step_timer.get(),
                        "timer/05_policy_shape_reward": policy_shape_reward_timer.get(),
                        "timer/06_policy_step": policy_step_timer.get(),
                        "timer/07_policy_end_step": policy_end_step_timer.get(),
                        "timer/08_policy_end_episode": policy_end_episode_timer.get(),
                        "timer/09_total_episode": total_episode_timer.get_current(),
                        "timer/10_total": training_timer.get_current(),
                    }, step=episode_idx)

                    # Training metrics
                    wandb.log({
                        "training/normalized_score": normalized_score,
                        "training/smoothed_normalized_score": smoothed_normalized_score,
                        "training/completion": np.mean(completion),
                        "training/deadlocked": np.mean(deadlocked),
                        "training/smoothed_completion": smoothed_completion,
                        "training/smoothed_deadlocked": smoothed_deadlocked,
                        "training/epsilon": eps_start,
                        "training/buffer_size": len(policy.memory),
                        "training/loss": policy.loss,
                        "training/n_trains": spawned_agents,
                        "training/total_steps_per_episode": nb_steps,
                        "training/messages": message_counter
                    }, step=episode_idx)

                    # KPI metrics
                    wandb.log({
                        "kpi/smoothed_normalized_score": smoothed_normalized_score,
                        "kpi/smoothed_completion": smoothed_completion,
                        "kpi/total_steps_per_episode": nb_steps,
                        "kpi/deadlock_rate": smoothed_deadlocked,
                    }, step=episode_idx)

                    # Action distribution
                    if len(actions_taken) > 0:
                        wandb.log({
                            "actions/distribution": wandb.Histogram(np.array(actions_taken))
                        }, step=episode_idx)

                    wandb.log({
                        "actions/nothing": action_probs[RailEnvActions.DO_NOTHING],
                        "actions/left": action_probs[RailEnvActions.MOVE_LEFT],
                        "actions/forward": action_probs[RailEnvActions.MOVE_FORWARD],
                        "actions/right": action_probs[RailEnvActions.MOVE_RIGHT],
                        "actions/stop": action_probs[RailEnvActions.STOP_MOVING],
                    }, step=episode_idx)

                except Exception as e:
                    logger.info("⚠️ Fehler beim Loggen in wandb:", e)


            #endregion logging

def format_action_prob(action_probs):
    action_probs = np.round(action_probs, 3)
    actions = ["↻", "←", "↑", "→", "◼"]

    buffer = ""
    for action, action_prob in zip(actions, action_probs):
        buffer += action + " " + "{:.3f}".format(action_prob) + " "

    return buffer


def eval_policy(env, tree_observation, policy, train_params, obs_params):
    """
    Evaluate a trained multi-agent reinforcement learning (MARL) policy in the Flatland environment.

    This function tests the performance of a given policy over a fixed number of episodes using 
    predefined environment settings. It computes key evaluation metrics such as completion rate, 
    deadlock rate, and total score, and optionally renders the environment or saves visualizations.

    Parameters:
        eval_env (RailEnv): The evaluation environment created using `create_rail_env()`.
        agent (object): A trained policy object (e.g., PPO, DDDQN, CommNet-enhanced) with a `.test()` method.
        train_params (SimpleNamespace): General training/evaluation parameters like skip thresholds, rendering options, etc.
        eval_env_params (SimpleNamespace): Parameters defining the evaluation scenario, including agent count, map size, and malfunction rate.
        obs_params (SimpleNamespace): Observation configuration (tree depth, radius, path depth).
        render (bool): Whether to render each evaluation episode in real-time.
        n_eval_episodes (int): Number of episodes to run for evaluation.
        save_render (bool): Whether to save the render output (images) to disk.

    Returns:
        metrics (dict): Dictionary containing evaluation metrics:
            - "completion": Percentage of agents that completed their routes
            - "deadlocks": Number or percentage of agents that encountered deadlocks
            - "score": Cumulative reward earned by all agents
            - "timesteps": Total timesteps taken during evaluation

    Notes:
        - This function does not modify the agent’s policy and should be used only for evaluation.
        - Rendering output (if enabled) is saved to `flatland_base/images/` depending on settings.
        - WandB logging is supported if enabled via `train_params`.

    Raises:
        AssertionError: If agent or environment objects are incorrectly initialized.
    """

    logger.info(
        "---------------------------------------- EVALUATION --------------------------------------")
    n_eval_episodes = train_params.n_evaluation_episodes
    max_steps = env._max_episode_steps

    action_dict = dict()
    scores = []
    completions = []
    nb_steps = []
    deadlocked = []

    deadlocked_agents = [0] * env.get_num_agents()

    agent_context = {}

    has_spawned = [False] * env.get_num_agents()

    for episode_idx in range(n_eval_episodes):
        score = 0.0

        agent_obs, info = safe_env_reset(env, regenerate_rail=True, regenerate_schedule=True)

        policy.reset(env)
        final_step = 0

        if train_params.eval_render:
            # Setup renderer
            env_renderer = RenderTool(env, gl="PGL",
                                      show_debug=True,
                                      agent_render_variant=AgentRenderVariant.AGENT_SHOWS_OPTIONS)
            env_renderer.set_new_rail()

        policy.start_episode(train=False)
        for step in range(max_steps - 1):
            policy.start_step(train=False)
            for agent in env.get_agent_handles():
                action = convert_default_rail_env_action(RailEnvActions.DO_NOTHING)
                if info['action_required'][agent]:
                    if train_params.policy == "CommNetDDDQN" or train_params.policy == "CommNetPPO":
                        other_obs = [
                            agent_obs[other_handle]
                            for other_handle in range(env.get_num_agents())
                            if other_handle != agent and agent_obs[other_handle] is not None
                        ]

                        agent_context[agent] = other_obs
                        action = policy.act(agent, agent_obs[agent], eps=0.0, others_context=other_obs)
                    else:
                        action = policy.act(agent, agent_obs[agent], eps=0.0)
                action_dict.update({agent: action})
            policy.end_step(train=False)
            agent_obs, all_rewards, dones, info = env.step(map_actions(action_dict))

            deadlocked_agents, all_rewards, = find_and_punish_deadlock(env, all_rewards, 0)

            for agent in  env.get_agent_handles():
                dones[agent] = env.agents[agent].state == TrainState.DONE

            for i, agent in enumerate(env.agents):
                if not has_spawned[i] and agent.position is not None:
                    has_spawned[i] = True

            for agent in env.get_agent_handles():
                score += all_rewards[agent]

            final_step = step

            if dones['__all__']:
                break

            # Render an episode at some interval
            if train_params.eval_render:
                env_renderer.render_env(
                    show=True,
                    frames=False,
                    show_observations=True,
                    show_predictions=False
                )

        policy.end_episode(train=False)

        spawned_agents = sum(has_spawned)

        
        normalized_score = score / max(max_steps, spawned_agents)

        scores.append(normalized_score)

        tasks_finished = sum(dones.get(idx, False) for idx in range(spawned_agents))
        tasks_deadlocked = sum(deadlocked_agents[idx] for idx in range(spawned_agents))
        completion = tasks_finished / max(1, spawned_agents)
        completions.append(completion)

        deadlocks = tasks_deadlocked / max(1, spawned_agents)
        deadlocked.append(deadlocks)

        nb_steps.append(final_step)

        if train_params.eval_render:
            image_path = train_params.EVAL_RENDER_DIR / f"flatland_eval_{episode_idx:04d}.png"
            env_renderer.gl.save_image(str(image_path))
            env_renderer.close_window()
            logger.info(f" ✅ {episode_idx} : score {normalized_score:.3f} done {completion * 100.0:.1f}%")

    logger.info(" ✅ Eval: score {:.3f} done {:.1f}% deadlocked {:.1f}%"
                .format(np.mean(scores),
                        np.mean(completions) * 100.0,
                        np.mean(deadlocked) * 100.0))

    return scores, completions, nb_steps, deadlocked


