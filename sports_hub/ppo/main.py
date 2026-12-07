import time
import jax
from mujoco_playground._src import mjx_env
from jax import numpy as jp
from .policy import create_train_state, choose_actions, update
from collections.abc import Sequence
from typing import Any
from .custom_types import Transition
from functools import partial
from .networks import ActorNetwork, CriticNetwork
from .loss import ppo_loss_fn
from .normalise import normalise_obs, update_running_mean_std
from .logger import EpisodeRewardTracker, format_episode_metrics, log_iteration
from .wrapper import TrainingWrapper

def train(
    environment      : mjx_env.MjxEnv,
    rng              : int,
    log_metrics      : Any = None,
    *,
    num_iterations   : int   = 1000,
    num_envs         : int   = 4096,
    unroll_length    : int   = 20,
    num_epochs       : int   = 8,
    num_minibatches  : int   = 8,
    episode_length   : int   = 1000,
    learning_rate    : float = 0.0003,
    discount         : float = 0.99,
    lambda_          : float = 0.95,
    entropy_cost     : float = 0.001,
    max_grad_norm    : float = 1.0,
    clipping_epsilon : float = 0.2,
    actor_layers     : Sequence[int] = [512,256,128],
    critic_layers    : Sequence[int] = [512,256,128],
):

    """PPO algorithm for highlty parallelised environments"""

    training_start = time.perf_counter()

    print("lets train!")

    # Wrap the environments for vectorised training, auto resets etc
    env = TrainingWrapper(environment, episode_length)

    reset_fn = jax.jit(env.reset)

    # Prep keys
    master_key = jax.random.PRNGKey(rng)
    master_key, env_key, train_state_key = jax.random.split(master_key, 3)

    # Initialise environments
    env_keys   = jax.random.split(env_key, num_envs) 
    env_states = reset_fn(env_keys)
    task_metrics_key = "task_metrics" if "task_metrics" in env_states.metrics else "step_metrics"

    env_action_dim      = environment.action_size
    env_observation_dim = environment.observation_size

    # Create networks
    actor_network  = ActorNetwork(actor_layers, env_action_dim)
    critic_network = CriticNetwork(critic_layers)

    # Create train state
    train_state = create_train_state(
        critic_network,
        actor_network,
        env_observation_dim["actor"], 
        env_observation_dim["critic"],
        learning_rate,
        train_state_key,
        max_grad_norm = max_grad_norm,
    )

    # Pre-load loss function
    loss_fn = partial(
        ppo_loss_fn, 
        lambda_          = lambda_,
        discount         = discount, 
        entropy_cost     = entropy_cost,
        clipping_epsilon = clipping_epsilon,
    )

    @jax.jit
    def get_values_and_next_values(train_state, transitions, next_states):
        # Join the last observation, for next_values array
        critic_obs            = transitions.observations["critic"]
        last_critic_obs       = next_states.obs["critic"][None]
        critic_obs            = jp.concatenate([critic_obs, last_critic_obs], axis=0)
        normalised_critic_obs = normalise_obs(critic_obs, train_state.normaliser_params["critic"])

        # Get values
        values = train_state.apply_fn["critic"](train_state.params["critic"], normalised_critic_obs)
        values = values.squeeze(-1)  # (unroll_length + 1, num_envs)

        next_values = values[1:]
        values      = values[:-1]

        return values, next_values

    def step(carry, _, train_state):
        """ Step the environment and return the transition of data """
        env_states, key = carry

        key, action_key = jax.random.split(key)

        # Get the actions
        agent_outputs = choose_actions(train_state, env_states.obs["actor"], action_key)
        actions     = agent_outputs["actions"]
        raw_actions = agent_outputs["raw_actions"]
        log_probs   = agent_outputs["log_probs"]

        # Step the environment engine
        next_env_states = env.step(env_states, actions)
        
        # Build transition
        transition = Transition(
            observations      = env_states.obs,
            actions           = actions,
            rewards           = next_env_states.reward,
            terminations      = next_env_states.done,
            truncations       = next_env_states.info["truncation"],
            next_observations = next_env_states.obs,
            raw_actions       = raw_actions,
            log_probs         = log_probs,
        )
        step_record = (transition, next_env_states.metrics, next_env_states.info["steps"])
        return (next_env_states, key), step_record


    @jax.jit
    def rollout(env_states, train_state, key):
        """ Generate a trajectory of steps on each parallel environment"""

        step_fn = partial(step, train_state=train_state)
        (next_states, key), (transitions, rollout_metrics, episode_steps) = jax.lax.scan(
            f      = step_fn,
            xs     = None,
            init   = (env_states, key),
            length = unroll_length,
        )
        reward_terms = rollout_metrics["rewards"]
        mean_task_metrics = jax.tree.map(jp.mean, rollout_metrics[task_metrics_key])
        return next_states, transitions, key, reward_terms, episode_steps, mean_task_metrics

    update_key, rollout_key = jax.random.split(master_key)

    jax.block_until_ready((env_states, train_state))

    episode_reward_tracker = EpisodeRewardTracker(
        {
            "reward": env_states.reward,
            **env_states.metrics["rewards"],
        }
    )

    total_steps = 0

    # Handle training loop
    for iteration in range(num_iterations):
        iteration_start = time.perf_counter()

        # Call rollout function which will step the environment and collect trajectories
        (
            next_env_states, transitions, rollout_key, reward_terms,
            episode_steps, mean_task_metrics,
        ) = rollout(env_states, train_state, rollout_key)

        # Calculate critic values here, so they act as a baseline for GAE
        baseline_values, baseline_next_values = get_values_and_next_values(train_state, transitions, next_env_states)
        transitions = transitions.replace(
            baseline_values      = baseline_values,
            baseline_next_values = baseline_next_values,
        )

        # Transitions is of shape: (unroll_length, num_envs, Transition)
        # swap so num_envs, or quantity of unrolls is leading
        trajectories = jax.tree_util.tree_map(lambda x:jp.swapaxes(x,0,1), transitions)

        # Update PPO
        train_state, losses, update_key = update(
            train_state,
            trajectories,
            num_minibatches,
            num_epochs,
            loss_fn,
            update_key,
        )
        env_states = next_env_states

        # Update normaliser
        train_state = train_state.replace(
            normaliser_params={
                "actor"  : update_running_mean_std(
                    train_state.normaliser_params["actor"],
                    trajectories.observations["actor"]
                ),
                "critic" : update_running_mean_std(
                    train_state.normaliser_params["critic"],
                    trajectories.observations["critic"]
                )
            }
        )

        #NOTE: Below code is all related to logging
        episode_reward_tracker.update_episode_metrics(
            metrics = {
                **reward_terms, 
                "reward": transitions.rewards
            },
            terminations  = transitions.terminations,
            episode_steps = episode_steps,
        )

        jax.block_until_ready(train_state)

        mean_task_metrics = jax.device_get(mean_task_metrics)
        iteration_seconds = time.perf_counter() - iteration_start
        rollout_steps     = transitions.rewards.size
        total_steps      += rollout_steps
        steps_per_second  = rollout_steps / iteration_seconds
        episode_means     = episode_reward_tracker.mean_episode_metrics()

        # Console logging
        log_iteration(
            iteration        = iteration + 1,
            total_iterations = num_iterations,
            metrics = {
                **format_episode_metrics(episode_means),
                **{
                    f"Mean {name.replace('_', ' ')}": f"{value:.4f}"
                    for name, value in mean_task_metrics.items()
                },
                "Total steps"      : str(total_steps),
                "SPS"              : f"{steps_per_second:,.0f}",
                "Iteration time"   : f"{iteration_seconds:.3f}s",
            },
        )

        # WandB logging
        if log_metrics is not None:
            log_metrics({
                **{f"episode/{name}": value for name, value in episode_means.items() if value is not None},
                **{f"rollout/{name}": float(value) for name, value in mean_task_metrics.items()},
                "total_steps": total_steps,
                "sps": steps_per_second,
                "iteration_seconds": iteration_seconds,
            })

    # Done
    print(f"Training time: {time.perf_counter() - training_start:.2f}s", flush=True)
    return train_state

