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
dddqn_commnet_policy.py

This module defines extensions of the Dueling Double DQN (DDDQN) policy using a CommNet-style communication
mechanism to improve coordination and performance in multi-agent environments such as Flatland.

Classes
-------

1. DDDQN_CommNet_Policy
    - A Dueling Double DQN variant that supports simple agent communication via context averaging (CommNet).
    - Observations are extended with the average context vector from other agents to inform better decision-making.
    - Supports standard DQN features:
        - Target network for stable Q-value estimation.
        - Experience replay buffer.
        - Epsilon-greedy exploration.
        - Soft parameter updates.
    - Can delay experience insertion until the end of an episode.
    - Supports replay buffer saving/loading for resuming training.

2. FLATLand_DDDQN_CommNet_Policy
    - Specializes DDDQN_CommNet_Policy for use with the Flatland simulator.
    - Implements custom reward shaping to:
        - Penalize deadlocks heavily.
        - Reward completion and penalize idle actions.
        - Provide a global reward boost if all agents complete without any deadlocks.
    - Tracks deadlocked agents to shape future rewards appropriately.

Features
--------
- Contextual decision making via CommNet-style mean pooling.
- Delayed transition recording for improved episode-level reasoning.
- GPU support.
- Policy cloning for evaluation.
- Robust loading and saving of both network parameters and replay buffers.

References
----------
- CommNet: Sukhbaatar et al., "Learning Multiagent Communication with Backpropagation", NeurIPS 2016.
- Dueling DQN: Wang et al., "Dueling Network Architectures for Deep Reinforcement Learning", ICML 2016.
- Double DQN: Hasselt et al., "Deep Reinforcement Learning with Double Q-learning", AAAI 2016.
- Flatland Challenge: [https://www.aicrowd.com/challenges/flatland]

"""


# ================================================
# DDDQN_CommNet_Policy: Extension of DDDQNPolicy
# ================================================
class DDDQN_CommNet_Policy(LearningPolicy):
    """
    Extension of the DDDQNPolicy with a communication mechanism.
    Uses a CommNetNetwork to aggregate information about all agents.
    """
    def __init__(self, state_size, action_size, in_parameters, evaluation_mode=False,
                 enable_delayed_transition_push_at_episode_end=False,
                 skip_unfinished_agent=0.0, comm_rounds=1):
        print(">> DDDQN_CommNet_Policy")
        super(Policy, self).__init__()
        
        self.last_distances = {}

        self.parameters = in_parameters
        self.evaluation_mode = evaluation_mode

        self.state_size = state_size
        self.action_size = action_size
        self.hidsize = 128

        if not evaluation_mode:
            self.hidsize = self.parameters.hidden_size
            self.buffer_size = self.parameters.buffer_size
            self.batch_size = self.parameters.batch_size
            self.update_every = self.parameters.update_every
            self.learning_rate = self.parameters.learning_rate
            self.tau = self.parameters.tau
            self.gamma = self.parameters.gamma
            self.buffer_min_size = self.parameters.buffer_min_size

            

        # GPU usage
        if in_parameters.use_gpu and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            # print("🐇 Using GPU")
        else:
            self.device = torch.device("cpu")
            # print("🐢 Using CPU")

        self.input_size = self.state_size + 60 # context size
        

        # Initializing the CommNet local and target networks
        self.commnet_local = DuelingQNetwork(self.input_size, action_size, self.hidsize).to(self.device)
        
        if not evaluation_mode:
            self.commnet_target = copy.deepcopy(self.commnet_local)
            self.optimizer = optim.Adam(self.commnet_local.parameters(), lr=self.parameters.learning_rate)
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
        

    def reset(self, env):
        pass

    def rollout_extra_reward(self, transitions_array, all_done):
        return 0


    def act(self, handle, state, eps=0.0, others_context=None):
        # Convert own observation to tensor
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)

        context_tensor = torch.stack([torch.from_numpy(ctx).float().to(self.device) for ctx in others_context])

        mean_context = context_tensor.mean(dim=0, keepdim=True)  # shape: (1, obs_dim)

        # Concatenate own obs with average context (CommNet-style communication)
        input_tensor = torch.cat((state_tensor, mean_context), dim=1)

        # print(f"input_tensor: {input_tensor.shape}, state_tensor: {state_tensor.shape}, mean_context: {mean_context.shape}")
        # Q-network forward pass
        self.commnet_local.eval()
        with torch.no_grad():
            action_values = self.commnet_local(input_tensor)
        self.commnet_local.train()

        # Epsilon-greedy action selection
        if random.random() >= eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))


    def step(self, handle, state, action, reward, next_state, done, others_context=None):
        """
        Saves the transition in the replay buffer and updates the policy if necessary.
        """
        if self.agent_done.get(handle, False):
            return
        assert not self.evaluation_mode, "Policy wurde nur für die Evaluation initialisiert."
         # If context is provided, concatenate it to the state
        if others_context is not None:
            context = np.mean(np.array(others_context), axis=0)
            state = np.concatenate([state, context])
            if next_state is not None:
                next_state = np.concatenate([next_state, context])  # optional: or recalculate context

        if self.enable_delayed_transition_push_at_episode_end:
            transition = (state, action, reward, next_state, 0, done)
            self.current_episode_memory.push_transition(handle, transition)
        else:
            self.memory.add(state, action, reward, next_state, done)
        
        self.t_step = (self.t_step + 1) % self.update_every

        if self.t_step == 0:
            self._learn()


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



    def _learn(self):
        if len(self.memory) < self.batch_size:
            print(">> Not enough samples in memory to learn")
            return  # Not enough data to sample
        
        experiences = self.memory.sample()
        states, actions, rewards, next_states, dones, _, _ = experiences
        
        # calculate Q-values
        q_expected = self.commnet_local(states).gather(1, actions)
        # double DQN: get the best action from the local network
        q_best_action = self.commnet_local(next_states).max(1)[1]
        q_targets_next = self.commnet_target(next_states).gather(1, q_best_action.unsqueeze(-1))
        
        q_targets = rewards + (self.gamma * q_targets_next * (1 - dones))
        
        self.loss = F.mse_loss(q_expected, q_targets)

        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()

        self._soft_update(self.commnet_local, self.commnet_target, self.tau)

    def _soft_update(self, local_model, target_model, tau):
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)


    def save(self, filename):
        torch.save(self.commnet_local.state_dict(), filename + ".local")
        torch.save(self.commnet_target.state_dict(), filename + ".target")

    def load(self, filename):
        try:
            if os.path.exists(filename + ".local") and os.path.exists(filename + ".target"):
                self.commnet_local.load_state_dict(torch.load(filename + ".local", map_location=self.device))
                print("commnet_local loaded ('{}')".format(filename + ".local"))
                if not self.evaluation_mode:
                    self.commnet_target.load_state_dict(torch.load(filename + ".target", map_location=self.device))
                    print("commnet_target loaded ('{}')".format(filename + ".target"))
            else:
                print(">> Checkpoint nicht gefunden, untrainierte Policy wird genutzt! ('{}', '{}')".format(
                    filename + ".local", filename + ".target"))
        except Exception as exc:
            print(exc)
            print("Policy konnte nicht geladen werden, untrainierte Policy wird genutzt! ('{}', '{}')".format(
                filename + ".local", filename + ".target"))

    def save_replay_buffer(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(list(self.memory.memory)[-500000:], f)

    def load_replay_buffer(self, filename):
        print(">> Loading replay buffer from file: {}".format(filename))
        with open(filename, 'rb') as f:
            self.memory.memory = pickle.load(f)

    def test(self):
        self.act(0, np.array([[0] * self.state_size]))
        self._learn()


    def clone(self):
        cloned = DDDQN_CommNet_Policy(self.input_size, self.action_size, self.parameters, evaluation_mode=True)
        cloned.commnet_target = copy.deepcopy(self.commnet_local)
        cloned.commnet_target = copy.deepcopy(cloned.commnet_target)
        return cloned



class FLATLand_DDDQN_CommNet_Policy(DDDQN_CommNet_Policy):
    def __init__(self, state_size, action_size, in_parameters, evaluation_mode=False,
                 enable_delayed_transition_push_at_episode_end=False,
                 skip_unfinished_agent=0.0, comm_rounds=1):

        print(">> FLATLand_DDDQN_CommNet_Policy")
        super(FLATLand_DDDQN_CommNet_Policy, self).__init__(state_size, action_size, in_parameters, evaluation_mode,
                                                  enable_delayed_transition_push_at_episode_end,
                                                  skip_unfinished_agent)
        self.deadlocked_agent = {}

    def act(self, handle, state, eps=0.0, others_context=None):
        return super(FLATLand_DDDQN_CommNet_Policy, self).act(handle, state, eps, others_context)
    
    def rollout_extra_reward(self, transitions_array, all_done):
        if all_done and len(self.deadlocked_agent.keys()) == 0:
            return pow(len(self.agent_done), 2.0)
        return 0


    def end_episode(self, train):
        super(FLATLand_DDDQN_CommNet_Policy, self).end_episode(train)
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