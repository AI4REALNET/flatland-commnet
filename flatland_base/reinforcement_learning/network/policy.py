from flatland.envs.rail_env import RailEnv

"""
policy.py

This module defines base policy interfaces for different types of agent controllers used in the Flatland reinforcement
learning framework. Policies encapsulate how agents choose actions and how they learn from experience. The module
includes abstract base classes for heuristic, learning, and hybrid strategies, as well as a dummy memory container.

Classes:
--------

- DummyMemory:
    A placeholder memory object with no actual storage, used in heuristic or stateless policies.

- Policy (abstract base class):
    Defines the common interface for any policy (heuristic, learning-based, or hybrid).
    Methods include `step`, `act`, `save`, `load`, lifecycle hooks (`start_step`, `end_step`, etc.), and utility
    functions like cloning and resetting.

    Subclasses should implement:
    - `act`: Select an action given a state.
    - `step`: Handle learning logic per time step.
    - `save` / `load`: Optional model serialization.
    - `shape_reward`: (Optional) Apply custom reward shaping.
    - `reset`: Reinitialize the policy or environment-specific state.

- HeuristicPolicy:
    A non-learning policy that typically follows hand-crafted rules for decision-making.

- LearningPolicy:
    A policy that learns from environment feedback using RL algorithms (e.g., DQN, PPO).

- HybridPolicy:
    A combined policy that can integrate both heuristic rules and learning-based logic.

These classes form the backbone for agent behavior in Flatland simulations and are extended for custom implementations.
"""


class DummyMemory:
    def __init__(self):
        self.memory = []

    def __len__(self):
        return 0


class Policy:
    def step(self, handle, state, action, reward, next_state, done, others_context=None):
        raise NotImplementedError

    def act(self, handle, state, eps=0., others_context=None):
        raise NotImplementedError

    def shape_reward(self, handle, action, state, reward, done, deadlocked=None, env=None):
        return reward

    def save(self, filename):
        raise NotImplementedError

    def load(self, filename):
        raise NotImplementedError

    def start_step(self, train):
        pass

    def get_agent_handles(self, env):
        return range(env.get_num_agents())

    def end_step(self, train):
        pass

    def start_episode(self, train):
        pass

    def end_episode(self, train):
        pass

    def load_replay_buffer(self, filename):
        pass

    def test(self):
        pass

    def reset(self, env: RailEnv):
        pass

    def clone(self):
        return self


class HeuristicPolicy(Policy):
    def __init__(self):
        super(HeuristicPolicy).__init__()


class LearningPolicy(Policy):
    def __init__(self):
        super(LearningPolicy).__init__()


class HybridPolicy(Policy):
    def __init__(self):
        super(HybridPolicy).__init__()
