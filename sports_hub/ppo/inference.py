from pathlib import Path

from orbax import checkpoint as ocp

from .custom_types import RunningMeanStd
from .networks import ActorNetwork


def load_actor(checkpoint_path: Path, action_size: int):
    """Restore the actor and its observation normaliser from a PPO checkpoint"""
    checkpoint_path = checkpoint_path.expanduser().resolve()
    with ocp.StandardCheckpointer() as checkpointer:
        checkpoint = checkpointer.restore(checkpoint_path)

    actor_params = checkpoint["actor_params"]
    layers       = actor_params["params"]
    widths       = tuple(layers[f"Dense_{i}"]["kernel"].shape[-1] for i in range(len(layers)))
    actor        = ActorNetwork(widths[:-1], action_size)
    normaliser   = RunningMeanStd(**checkpoint["actor_normaliser_params"])
    return actor, actor_params, normaliser
