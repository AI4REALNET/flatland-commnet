
import os
import torch
import torch.nn as nn

"""
ActorCriticNetwork.py

This module defines the neural network architectures for a Proximal Policy Optimization (PPO) agent,
including optional shared feature extractors, actor, and critic networks.

Components:
-----------

1. **FeatureExtractorNetwork**
    - Optional pre-processing network that transforms the input state before being fed into
      the actor and critic networks.
    - Useful for shared representation learning.
    - Architecture:
        - Linear(state_size → hidsize1) → Tanh
        - Linear(hidsize1 → hidsize2) → Tanh

2. **ActorNetwork**
    - Outputs a probability distribution over actions for a given state.
    - If a feature extractor is provided, it uses the processed features.
    - Architecture:
        - [Optional Feature Extractor]
        - Linear → Tanh → Linear → Tanh → Linear → Softmax
    - Key Methods:
        - `get_actor_dist(state)`: Returns a `Categorical` distribution over actions.
        - `evaluate(states, actions)`: Computes log probabilities and entropy for training.

3. **CriticNetwork**
    - Outputs a scalar value estimating the expected return from a state.
    - Can also use a shared feature extractor if provided.
    - Architecture:
        - [Optional Feature Extractor]
        - Linear → Tanh → Linear
    - Key Methods:
        - `evaluate(states)`: Returns predicted state values.

All models support `.save(filename)` and `.load(filename)` functionality for checkpointing.

File Extensions:
----------------
- Feature Extractor: `filename.ppo_feature_extractor`
- Actor Network: `filename.ppo_actor`
- Critic Network: `filename.ppo_critic`
- Actor Optimizer: `filename.ppo_optimizer_actor`
- Critic Optimizer: `filename.ppo_optimizer_critic`

Note:
-----
Ensure the `device` (e.g., 'cpu' or 'cuda') is consistent during training and loading.

References:
-----------
- Schulman et al., 2017. "Proximal Policy Optimization Algorithms."
  https://arxiv.org/abs/1707.06347
"""


# ================================
# Optional Feature Extractor Module
# ================================
class FeatureExtractorNetwork(nn.Module):
    """
    Optional module for pre-processing input states.
    Can be shared between Actor and Critic for more efficient learning.
    """
    def __init__(self, state_size, device, hidsize1=512, hidsize2=256):
        super(FeatureExtractorNetwork, self).__init__()
        self.device = device
        self.nn_layer_outputsize = hidsize2
        self.model = nn.Sequential(
            nn.Linear(state_size, hidsize1),
            nn.Tanh(),
            nn.Linear(hidsize1, hidsize2),
            nn.Tanh()
        ).to(self.device)

    def forward(self, X):
        return self.model(X)

    def save(self, filename):
        # print("Saving model from checkpoint:", filename)
        torch.save(self.model.state_dict(), filename + ".ppo_feature_extractor")

    def _load(self, obj, filename):
        if os.path.exists(filename):
            print(' >> ', filename)
            try:
                obj.load_state_dict(torch.load(filename, map_location=self.device))
            except:
                print(" >> failed!")
        return obj

    def load(self, filename):
        print("load model from file", filename)
        self.model = self._load(self.model, filename + ".ppo_feature_extractor")


# ======================
# Actor Network
# ======================
class ActorNetwork(nn.Module):
    """
    Actor module of PPO, outputs action probabilities.
    Uses feature extractor if provided.
    """
    def __init__(self, state_size, action_size, device, feature_extractor_model: FeatureExtractorNetwork = None,
                 hidsize=256,
                 learning_rate=0.5e-3):
        super(ActorNetwork, self).__init__()
        self.device = device
        self.feature_extractor_model = feature_extractor_model
        self.model = nn.Sequential(
            nn.Linear(state_size, hidsize) if (self.feature_extractor_model is None)
            else nn.Linear(feature_extractor_model.nn_layer_outputsize, hidsize),
            nn.Tanh(),
            nn.Linear(hidsize, hidsize),
            nn.Tanh(),
            nn.Linear(hidsize, action_size),
            nn.Softmax(dim=-1)
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, input):
        """
        Forward pass through the network.
        """
        if self.feature_extractor_model is None:
            return self.model(input)
        return self.model(self.feature_extractor_model(input))

    def get_actor_dist(self, state):
        """
        Returns the action distribution for a given state.
        """
        probs = self.forward(state)

        # Schutz vor NaNs:
        if torch.any(torch.isnan(probs)) or torch.any(torch.isinf(probs)):
            print("❌ [PPO] NaNs/Infs in probs erkannt, Werte:", probs)
            probs = torch.ones_like(probs) / probs.shape[-1]

        dist = torch.distributions.Categorical(probs=probs)
        return dist, probs

    def evaluate(self, states, actions):
        """
        Evaluate log-probs and entropy for the given actions.
        """
        dist, action_probs = self.get_actor_dist(states)
        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, dist_entropy

    def save(self, filename):
        torch.save(self.model.state_dict(), filename + ".ppo_actor")
        torch.save(self.optimizer.state_dict(), filename + ".ppo_optimizer_actor")

    def _load(self, obj, filename):
        if os.path.exists(filename):
            print(' >> ', filename)
            try:
                obj.load_state_dict(torch.load(filename, map_location=self.device))
            except:
                print(" >> failed!")
        return obj

    def load(self, filename):
        print("load model from file", filename)
        self.model = self._load(self.model, filename + ".ppo_actor")
        self.optimizer = self._load(self.optimizer, filename + ".ppo_optimizer_actor")


# ======================
# Critic Network
# ======================
class CriticNetwork(nn.Module):
    """
    Critic module of PPO, estimates state values.
    Uses shared feature extractor if provided.
    """
    def __init__(self, state_size, device, feature_extractor_model: FeatureExtractorNetwork = None, hidsize=256,
                 learning_rate=0.5e-3):
        super(CriticNetwork, self).__init__()
        self.device = device
        self.feature_extractor_model = feature_extractor_model
        self.model = nn.Sequential(
            nn.Linear(state_size, hidsize) if (self.feature_extractor_model is None)
            else nn.Linear(feature_extractor_model.nn_layer_outputsize, hidsize),
            nn.Tanh(),
            nn.Linear(hidsize, 1)
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, input):
        """
        Forward pass through the critic.
        """
        if self.feature_extractor_model is None:
            return self.model(input)
        return self.model(self.feature_extractor_model(input))

    def evaluate(self, states):
        """
        Estimate state values for a batch of states.
        """
        state_value = self.forward(states)
        return torch.squeeze(state_value)

    def save(self, filename):
        torch.save(self.model.state_dict(), filename + ".ppo_critic")
        torch.save(self.optimizer.state_dict(), filename + ".ppo_optimizer_critic")

    def _load(self, obj, filename):
        if os.path.exists(filename):
            print(' >> ', filename)
            try:
                obj.load_state_dict(torch.load(filename, map_location=self.device))
            except:
                print(" >> failed!")
        return obj

    def load(self, filename):
        print("load model from file", filename)
        self.model = self._load(self.model, filename + ".ppo_critic")
        self.optimizer = self._load(self.optimizer, filename + ".ppo_optimizer_critic")
