from flax import linen as nn
from typing import Callable, Sequence

class ActorNetwork(nn.Module):
    h_dims: Sequence[int]
    n_actions: int
    activation_fn: Callable = nn.relu

    @nn.compact
    def __call__(self, state):
        for h in self.h_dims:
            state = nn.Dense(h)(state)
            state = self.activation_fn(state)

        # Output the mean action for each action
        means = nn.Dense(self.n_actions)(state)
        return means 

class CriticNetwork(nn.Module):
    h_dims: Sequence[int]
    activation_fn: Callable = nn.relu

    @nn.compact
    def __call__(self, state):
        for h in self.h_dims:
            state = nn.Dense(h)(state)
            state = self.activation_fn(state)

        values = nn.Dense(1)(state)
        return values
