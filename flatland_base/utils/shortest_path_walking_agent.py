import numpy as np
from flatland.core.grid.grid4_utils import get_new_position
from flatland.envs.rail_env import RailEnv, RailEnvActions

from flatland_base.reinforcement_learning.network.policy import HeuristicPolicy
from utils.agent_action_config import convert_default_rail_env_action
from utils.fast_methods import fast_count_nonzero

"""
shortest_path_walking_agent.py

This module defines a simple rule-based heuristic agent for the Flatland environment, named `ShortestPathWalkingAgent`.
The agent uses the distance map to greedily follow the shortest path toward its target. If there is only one possible
transition, it moves forward; otherwise, it selects the direction (left, forward, right) with the minimum estimated
distance to the target.

Classes:
--------
- ShortestPathWalkingAgent:
    A subclass of `HeuristicPolicy` that implements a shortest-path-following heuristic using distance maps
    provided by the Flatland environment.

Methods:
--------
- __init__(self, env: RailEnv):
    Initializes the agent with the given Flatland environment.

- reset(self, env):
    Resets the environment reference in case of reinitialization.

- act(self, handle, state, eps=0.):
    Decides the action for the agent based on the current or initial position and distance map.

- get_action(self, handle, possible_transitions):
    Chooses the best action among available directions (left, forward, right) that leads closest to the goal.

Usage:
------
This heuristic agent is primarily useful for debugging and evaluating the Flatland environment. It is not trainable
and does not use the state or reward signal—it simply acts based on the shortest distance to the goal using Flatland's
built-in distance map.
"""



class ShortestPathWalkingAgent(HeuristicPolicy):
    def __init__(self, env: RailEnv):
        print(">> ShortestPathWalkingAgent")
        self.env = env

    def reset(self, env):
        self.env = env

    def act(self, handle, state, eps=0.):
        agent = self.env.agents[handle]

        if agent.position is not None:
            possible_transitions = self.env.rail.get_transitions(*agent.position, agent.direction)
        else:
            possible_transitions = self.env.rail.get_transitions(*agent.initial_position, agent.direction)

        num_transitions = fast_count_nonzero(possible_transitions)
        if num_transitions == 1:
            return convert_default_rail_env_action(RailEnvActions.MOVE_FORWARD)

        return self.get_action(handle, possible_transitions)

    def get_action(self, handle, possible_transitions):
        agent = self.env.agents[handle]
        # Start from the current orientation, and see which transitions are available;
        # organize them as [left, forward, right], relative to the current orientation
        # If only one transition is possible, the forward branch is aligned with it.
        min_distances = []
        for direction in [(agent.direction + i) % 4 for i in range(-1, 3)]:
            if possible_transitions[direction]:
                new_position = get_new_position(agent.position, direction)
                min_distances.append(
                    self.env.distance_map.get()[handle, new_position[0], new_position[1], direction])
            else:
                min_distances.append(np.inf)

        distance_estimator = [0, 0, 0]
        distance_estimator[np.argmin(min_distances)] = 1

        return convert_default_rail_env_action(np.argmax(distance_estimator) + 1)
