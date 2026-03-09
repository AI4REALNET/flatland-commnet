import copy
import os
import pickle
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim


from flatland.envs.rail_env_action import RailEnvActions

from flatland_base.reinforcement_learning.network.DuelingQNetwork import DuelingQNetwork
from flatland_base.reinforcement_learning.network.policy import Policy, LearningPolicy
from flatland_base.reinforcement_learning.network.episode_buffer import EpisodeBuffers
from flatland_base.reinforcement_learning.network.replay_buffer import ReplayBuffer


"""
dddqn_policy.py

This module implements Dueling Double Deep Q-Network (DDDQN) policies for single and multi-agent reinforcement 
learning environments such as Flatland. It incorporates techniques like delayed experience pushing, 
target networks, and dueling network architectures to improve stability and performance.

Classes
-------

1. DDDQN_Policy
    - Implements the Dueling Double DQN algorithm:
        - Dueling network architecture separates value and advantage estimation.
        - Double DQN avoids overestimation bias via a separate target network.
        - Optional delayed transition insertion at episode end.
    - Includes:
        - Soft target network updates.
        - Replay buffer sampling.
        - Epsilon-greedy action selection.
        - Evaluation mode for inference-only deployment.
    - Can be used as a base RL policy in various discrete action environments.

2. FLATLand_DDDQN_Policy (inherits from DDDQN_Policy)
    - Specializes the DDDQN policy for the Flatland railway simulator.
    - Adds domain-specific reward shaping:
        - Penalizes deadlocks.
        - Rewards successful completion.
        - Small penalties for inaction (e.g., stopping unnecessarily).
        - Global reward boost if all agents complete without deadlocks.
    - Tracks agent deadlocks to shape rewards accordingly.

Notes
-----
- Replay buffer supports optional saving/loading via pickle.
- Transitions can be delayed and pushed all at once at the end of episodes.
- Compatible with centralized training, decentralized execution paradigms.

References
----------
- Hasselt et al., 2016: "Deep Reinforcement Learning with Double Q-learning" [https://arxiv.org/abs/1509.06461]
- Wang et al., 2016: "Dueling Network Architectures for Deep Reinforcement Learning" [https://arxiv.org/abs/1511.06581]
- Flatland Challenge: Multi-agent path finding with scheduling [https://www.aicrowd.com/challenges/flatland]

"""



class DDDQN_Policy(LearningPolicy):
    def __init__(self, state_size, action_size, in_parameters, evaluation_mode=False,
                 enable_delayed_transition_push_at_episode_end=False,
                 skip_unfinished_agent=0.0):
        print(">> DDDQN_Policy")
        super(Policy, self).__init__()

        self.ddqn_parameters = in_parameters
        self.evaluation_mode = evaluation_mode

        self.state_size = state_size
        self.action_size = action_size
        self.double_dqn = True
        self.hidsize = 128

        if not evaluation_mode:
            self.hidsize = self.ddqn_parameters.hidden_size
            self.buffer_size = self.ddqn_parameters.buffer_size
            self.batch_size = self.ddqn_parameters.batch_size
            self.update_every = self.ddqn_parameters.update_every
            self.learning_rate = self.ddqn_parameters.learning_rate
            self.tau = self.ddqn_parameters.tau
            self.gamma = self.ddqn_parameters.gamma
            self.buffer_min_size = self.ddqn_parameters.buffer_min_size

            # Device
        if self.ddqn_parameters.use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            # print("🐇 Using GPU")
        else:
            self.device = torch.device("cpu")
            # print("🐢 Using CPU")

        # Q-Network
        self.qnetwork_local = DuelingQNetwork(state_size,
                                              action_size,
                                              hidsize1=self.hidsize,
                                              hidsize2=self.hidsize,
                                              hidsize3=self.hidsize).to(self.device)

        if not evaluation_mode:
            self.qnetwork_target = copy.deepcopy(self.qnetwork_local)
            self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=self.learning_rate)
            self.memory = ReplayBuffer(action_size, self.buffer_size, self.batch_size, self.device)
            self.t_step = 0
            self.loss = 0.0
        else:
            self.memory = ReplayBuffer(action_size, 1, 1, self.device)
            self.loss = 0.0

        self.enable_delayed_transition_push_at_episode_end = enable_delayed_transition_push_at_episode_end
        self.skip_unfinished_agent = skip_unfinished_agent
        self.current_episode_memory = EpisodeBuffers()
        self.agent_done = {}

    def act(self, handle, state, eps=0., others_context=None):
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)

        self.qnetwork_local.train()

        # Epsilon-greedy action selection
        if random.random() >= eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))

    def step(self, handle, state, action, reward, next_state, done, others_context=None):
        if self.agent_done.get(handle, False):
            return  # remove? if not Flatland?

        assert not self.evaluation_mode, "Policy has been initialized for evaluation only."

        # Save transition (episode)
        if self.enable_delayed_transition_push_at_episode_end:
            transition = (state, action, reward, next_state, 0, done)
            self.current_episode_memory.push_transition(handle, transition)
        else:
            # Save experience in replay memory
            self.memory.add(state, action, reward, next_state, done)

        # Learn every UPDATE_EVERY time steps.
        self.t_step = (self.t_step + 1) % self.update_every
        if self.t_step == 0:
            # If enough samples are available in memory, get random subset and learn
            self._learn()

        if done:
            self.agent_done.update({handle: done})


    def end_episode(self, train):
        if train:
            if self.enable_delayed_transition_push_at_episode_end:
                # All agents have to propagate their experiences made during past episode
                all_done = all(self.agent_done.get(handle, False) for handle in range(len(self.current_episode_memory)))

                for handle in range(len(self.current_episode_memory)):
                    if (not self.agent_done.get(handle, False)) and (np.random.random() < self.skip_unfinished_agent):
                        continue
                    # Extract agent's episode history (list of all transitions)
                    agent_episode_history = self.current_episode_memory.get_transitions(handle)

                    
                    # Calculate extra reward once (based on all transitions)
                    extra_reward = self.rollout_extra_reward(agent_episode_history, all_done)

                    for i, transition in enumerate(agent_episode_history):
                        state_i, action_i, reward_i, state_next_i, prob_i, done_i = transition

                        # Apply the extra reward to the first transition only (or modify logic as needed)
                        if i == 0 and extra_reward != 0:
                            reward_i += extra_reward

                        self.memory.add(state_i, action_i, reward_i, state_next_i, done_i)
            # update / learn
            self._learn()
        # Reset all collect transition data
        self.current_episode_memory.reset()
        self.agent_done = {}

    def rollout_extra_reward(self, transitions_array, all_done):
        return 0

    def _learn(self):

        if len(self.memory) < self.batch_size:
            print(">> Not enough samples in memory to learn")
            return  # Not enough data to sample
        
        experiences = self.memory.sample()
        states, actions, rewards, next_states, dones, _, _ = experiences

        # Get expected Q values from local model
        q_expected = self.qnetwork_local(states).gather(1, actions)

        if self.double_dqn:
            # Double DQN
            q_best_action = self.qnetwork_local(next_states).max(1)[1]
            q_targets_next = self.qnetwork_target(next_states).gather(1, q_best_action.unsqueeze(-1))
        else:
            # DQN
            q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(-1)

        # Compute Q targets for current states
        q_targets = rewards + (self.gamma * q_targets_next * (1 - dones))

        # Compute loss
        self.loss = F.mse_loss(q_expected, q_targets)

        # Minimize the loss
        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()

        # Update target network
        self._soft_update(self.qnetwork_local, self.qnetwork_target, self.tau)


    def _soft_update(self, local_model, target_model, tau):
        # Soft update model parameters.
        # θ_target = τ*θ_local + (1 - τ)*θ_target
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, filename):
        torch.save(self.qnetwork_local.state_dict(), filename + ".local")
        torch.save(self.qnetwork_target.state_dict(), filename + ".target")

    def load(self, filename):
        try:
            if os.path.exists(filename + ".local") and os.path.exists(filename + ".target"):
                self.qnetwork_local.load_state_dict(torch.load(filename + ".local", map_location=self.device))
                print("qnetwork_local loaded ('{}')".format(filename + ".local"))
                if not self.evaluation_mode:
                    self.qnetwork_target.load_state_dict(torch.load(filename + ".target", map_location=self.device))
                    print("qnetwork_target loaded ('{}' )".format(filename + ".target"))
            else:
                print(">> Checkpoint not found, using untrained policy! ('{}', '{}')".format(filename + ".local",
                                                                                             filename + ".target"))
        except Exception as exc:
            print(exc)
            print("Couldn't load policy from, using untrained policy! ('{}', '{}')".format(filename + ".local",
                                                                                           filename + ".target"))

    def save_replay_buffer(self, filename):
        memory = self.memory.memory
        with open(filename, 'wb') as f:
            pickle.dump(list(memory)[-500000:], f)

    def load_replay_buffer(self, filename):
        with open(filename, 'rb') as f:
            self.memory.memory = pickle.load(f)

    def test(self):
        self.act(0, np.array([[0] * self.state_size]))
        self._learn()

    def clone(self):
        me = DDDQN_Policy(self.state_size, self.action_size, self.ddqn_parameters, evaluation_mode=True)
        me.qnetwork_target = copy.deepcopy(self.qnetwork_local)
        me.qnetwork_target = copy.deepcopy(self.qnetwork_target)
        return me


class FLATLand_DDDQN_Policy(DDDQN_Policy):
    def __init__(self, state_size, action_size, in_parameters, evaluation_mode=False,
                 enable_delayed_transition_push_at_episode_end=False,
                 skip_unfinished_agent=0.0):

        print(">> FLATLand_DDDQN_Policy")
        super(FLATLand_DDDQN_Policy, self).__init__(state_size, action_size, in_parameters, evaluation_mode,
                                                  enable_delayed_transition_push_at_episode_end,
                                                  skip_unfinished_agent)
        self.deadlocked_agent = {}

    def act(self, handle, state, eps=0.0, others_context=None):
        return super(FLATLand_DDDQN_Policy, self).act(handle, state, eps)
    
    def rollout_extra_reward(self, transitions_array, all_done):
        if all_done and len(self.deadlocked_agent.keys()) == 0:
            return pow(len(self.agent_done), 2.0)
        return 0

    def end_episode(self, train):
        super(FLATLand_DDDQN_Policy, self).end_episode(train)
        self.deadlocked_agent = {}

    def shape_reward(self, handle, action, state, reward, done, deadlocked=None, env=None, delay=0):
        if self.deadlocked_agent.get(handle, False):
            return -0.01
        if self.agent_done.get(handle, False):
            return 0.1

        is_deadlocked = False
        if deadlocked is not None:
            is_deadlocked = deadlocked
        if is_deadlocked:
            self.deadlocked_agent.update({handle: True})
            return -10.0
        if done:
            return 1.0

        if action == RailEnvActions.STOP_MOVING:
            return -0.01

        return -0.001