# dynamic-fight-public
The public repository with hand-picked versions of the project: 

A Python-based 2D boss fight inspired by Deltarune, featuring an adaptive AI opponent that learns from the player's behavior using reinforcement learning.

The boss collects gameplay telemetry, such as player positioning and movement patterns, to build a model of the player's playstyle. Using Q-learning, it learns which attacks are most effective in different situations and gradually adapts its strategy based on the outcomes of previous attacks.

Markov chains and transition matrices are used to analyze movement patterns and estimate the player's likely next position, allowing the boss to make more educated predictions.
