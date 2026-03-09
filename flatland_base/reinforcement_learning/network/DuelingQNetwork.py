import torch.nn as nn
import torch.nn.functional as F

"""
DuelingQNetwork.py

This module defines the Dueling Q-Network architecture used in Deep Q-Learning algorithms,
specifically the Dueling DQN variant. The Dueling architecture improves value estimation by 
decoupling state-value and advantage estimation, enhancing learning stability and performance 
in environments with many similar-valued actions.

Class:
------

- DuelingQNetwork:
    A PyTorch neural network module implementing the dueling architecture:
    - The **value stream** estimates the value of being in a given state.
    - The **advantage stream** estimates the relative advantage of each action in that state.
    The final Q-values are computed as:
        Q(s, a) = V(s) + A(s, a) - mean(A(s, ·))

    Attributes:
    - state_size (int): Dimensionality of input state vector.
    - action_size (int): Number of discrete actions available to the agent.
    - hidsize1/2/3 (int): Hidden layer sizes for both value and advantage networks.

    Methods:
    - forward(x): Computes Q-values for input states using the dueling formulation.

References:
-----------
Wang et al., 2016. "Dueling Network Architectures for Deep Reinforcement Learning."
https://arxiv.org/abs/1511.06581
"""



class DuelingQNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidsize1=128, hidsize2=128, hidsize3=128):
        super(DuelingQNetwork, self).__init__()

        # value network
        self.fc1_val = nn.Linear(state_size, hidsize1)
        self.fc2_val = nn.Linear(hidsize1, hidsize2)
        self.fc3_val = nn.Linear(hidsize2, hidsize3)
        self.fc4_val = nn.Linear(hidsize3, 1)

        # advantage network
        self.fc1_adv = nn.Linear(state_size, hidsize1)
        self.fc2_adv = nn.Linear(hidsize1, hidsize2)
        self.fc3_adv = nn.Linear(hidsize2, hidsize3)
        self.fc4_adv = nn.Linear(hidsize3, action_size)

    def forward(self, x):
        val = F.relu(self.fc1_val(x))
        val = F.relu(self.fc2_val(val))
        val = F.relu(self.fc3_val(val))
        val = self.fc4_val(val)

        # advantage calculation
        adv = F.relu(self.fc1_adv(x))
        adv = F.relu(self.fc2_adv(adv))
        adv = F.relu(self.fc3_adv(adv))
        adv = self.fc4_adv(adv)

        return val + adv - adv.mean()
