# Sturctured project directory

```
├── flatland_base/                      # Main project code base
│   ├── configurations/                 # Configuration Files for Environment Setup
│   ├── reinforcement_learning/         # Core RL implementation
│   │   ├── network/                    # Policy headers (actor, critic, etc.)
│   │   ├── policy/                     # Models (PPO, DDDQN, CommNet)
│   │   └── multi_agent_training.py     # Main training logic
│   ├── utils/                          # Utility functions (e.g., observation wrappers)
```

# configurations folder

A default environment and hyperparameter configuration file are provided. These can be modified or used as a template to create a custom configuration file for future tests.

# multi_agent_training.py

This is the core, heart or loop of the whole pipeline. Agent, environment, model loop (action, state, reward) logic gets handled here. The only modification was the added "message" for the CommNet model in the loop, it's a cumulated state by all agents in the environment.

# Future research

- Test CommNet on a fixed smaller environment (intersection) and evaluate the communication with more agents.
- CommNet does not work well with only 2 agents, as the mean of 2 agents observation do not aid a lot in our initial testing.
- Another problem with CommNet is that, since it is fully connected and uses fully-connected message passing, computational bottlenecks arise with additional agents.