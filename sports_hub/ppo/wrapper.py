import jax
from jax import numpy as jp
from mujoco_playground._src import mjx_env


class TrainingWrapper:
    """Vectorise environments and handle auto reset logic"""

    def __init__(self, env: mjx_env.MjxEnv, episode_length: int):
        self.episode_length = episode_length
        self._reset_env = jax.vmap(env.reset)
        self._step_env    = jax.vmap(env.step)

    def reset(self, keys: jax.Array) -> mjx_env.State:
        reset_keys, env_keys = jax.vmap(jax.random.split, out_axes=1)(keys)
        state = self._reset_env(env_keys)

        state.info["reset_rng"]  = reset_keys
        state.info["steps"]      = jp.zeros_like(state.done, dtype=jp.int32)
        state.info["truncation"] = jp.zeros_like(state.done)
        return state

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        steps = jp.where(state.done, 0, state.info["steps"])
        state = state.replace(
            done=jp.zeros_like(state.done),
            info={**state.info, "steps": steps},
        )
        state = self._step_env(state, action)

        steps      = steps + 1
        truncation = jp.logical_and(steps >= self.episode_length, state.done == 0)
        done       = jp.logical_or(state.done, truncation)

        reset_keys, env_keys = jax.vmap(jax.random.split, out_axes=1)(state.info["reset_rng"])
        reset_state = self.reset(env_keys)

        # Use done as mask for resetting the obs
        obs = {
            "actor": jp.where(done[:,None], reset_state.obs["actor"], state.obs["actor"]),
            "critic": jp.where(done[:,None], reset_state.obs["critic"], state.obs["critic"]),
        }

        # Mostly following Brax's wrapper logic here
        def apply_reset_mask(array_after_reset, array_after_step):
            if array_after_step.shape[:1] != done.shape:
                return array_after_step
            reset_mask = done.reshape(done.shape + (1,) * (array_after_step.ndim - 1))
            return jp.where(reset_mask, array_after_reset, array_after_step)

        # Reset environment state and keep the bookkeeping for the step just taken.
        info = jax.tree.map(apply_reset_mask, reset_state.info, state.info)
        info.update(
            reset_rng=reset_keys,
            steps=steps,
            truncation=truncation.astype(state.done.dtype),
        )
        return state.replace(
            data=jax.tree.map(apply_reset_mask, reset_state.data, state.data),
            obs=obs,
            done=done.astype(state.done.dtype),
            info=info,
        )
