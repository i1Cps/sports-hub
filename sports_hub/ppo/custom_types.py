from collections.abc import Callable
from typing import Any, Dict
from flax.training.train_state import TrainState
import jax.numpy as jp
from flax import struct

@struct.dataclass
class RunningMeanStd:
    mean  : jp.ndarray
    var   : jp.ndarray
    count : jp.ndarray


@struct.dataclass
class CustomTrainState(TrainState):
    apply_fn: Dict[str,Callable] = struct.field(pytree_node=False)
    normaliser_params: Dict[str, Any]

@struct.dataclass
class Transition:
    observations         : jp.ndarray
    actions              : jp.ndarray
    raw_actions          : jp.ndarray
    log_probs            : jp.ndarray
    rewards              : jp.ndarray
    terminations         : jp.ndarray
    truncations          : jp.ndarray
    next_observations    : jp.ndarray
    baseline_values      : jp.ndarray | None = None
    baseline_next_values : jp.ndarray | None = None

