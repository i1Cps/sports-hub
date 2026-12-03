import jax
import jax.numpy as jp
import optax
import distrax

from sports_hub.ppo.custom_types import CustomTrainState, Transition
from .networks import ActorNetwork, CriticNetwork
from .normalise import init_running_mean_std
from collections.abc import Callable
from sports_hub.ppo.normalise import normalise_obs

def create_train_state(
    critic_network    : CriticNetwork,
    actor_network     : ActorNetwork,
    actor_input_dims  : tuple,
    critic_input_dims : tuple,
    learning_rate     : float,
    key,
    *,
    max_grad_norm     : float,
) -> CustomTrainState:

    """Creates a train state object containing key RL params, it can be passed through jax.jit"""

    actor_key, critic_key = jax.random.split(key)

    # Create dummy obs for initilaistion of params
    actor_dummy_obs  = jp.zeros((1, actor_input_dims))
    critic_dummy_obs = jp.zeros((1, critic_input_dims))

    # Initialise the params
    actor_params  = actor_network.init(actor_key, actor_dummy_obs)
    critic_params = critic_network.init(critic_key, critic_dummy_obs)

    params = {
        "actor"   : actor_params,
        "critic"  : critic_params,
        "action_log_std" : jp.zeros((actor_network.n_actions,)) # Learnable log_std seperate from actor network
    }

    return CustomTrainState.create(
        tx       = optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(learning_rate),
        ),
        params   = params,
        apply_fn = {
            "actor": actor_network.apply,
            "critic": critic_network.apply
        },
        normaliser_params = {
            "actor"  : init_running_mean_std((actor_input_dims,)),
            "critic" : init_running_mean_std((critic_input_dims,))
        }
    )

def choose_actions(
    train_state: CustomTrainState,
    raw_observations,
    key
) -> dict:

    """ Output actions, raw actions and log probabilities from Actor network """

    observations = normalise_obs(raw_observations, train_state.normaliser_params["actor"])

    # Get the action means and stds to create our action distribution
    means    = train_state.apply_fn["actor"](train_state.params["actor"], observations)
    log_stds = train_state.params["action_log_std"]
    stds     = jp.exp(log_stds)
    stds     = jp.broadcast_to(stds, means.shape)
    dist     = distrax.MultivariateNormalDiag(means, stds)

    # Sample action and log probablities
    raw_actions, raw_log_probs = dist.sample_and_log_prob(seed=key)

    # Sample in tanh space and apply probability density correction
    actions, log_det = distrax.Tanh().forward_and_log_det(raw_actions)
    log_probs = raw_log_probs - log_det.sum(-1)

    return {
        "actions": actions,
        "raw_actions": raw_actions,
        "log_probs": log_probs,
    }

@jax.jit(static_argnames=("num_epochs", "num_minibatches", "loss_fn"))
def update(
    train_state          : CustomTrainState,
    trajectories         : Transition,
    num_minibatches      : int,
    num_epochs           : int,
    loss_fn              : Callable,
    key
):
    """ Update function for PPO """

    def epoch_fn(carry, _):
        """ Shuffle and batch trajectories into minibatches"""

        def minibatch_fn(carry, minibatch):
            """ Process a single minibatch of trajectories using PPO loss function """
            train_state, minibatch_key = carry

            next_minibatch_key, entropy_key = jax.random.split(minibatch_key)

            # Call loss function
            minibatch_loss, gradients = jax.value_and_grad(loss_fn)(
                train_state.params,
                train_state          = train_state,
                trajectories         = minibatch,
                key                  = entropy_key,
            )


            # Update weights using gradients from loss func
            updated_train_state = train_state.apply_gradients(grads=gradients)
            return (updated_train_state, next_minibatch_key), minibatch_loss

        train_state, epoch_key = carry

        epoch_key, shuffle_key, minibatch_key = jax.random.split(epoch_key, 3)

        # Shuffles and batches trajectories into mini batches
        def shuffle_and_batch_data(x: jp.ndarray):
            x = jax.random.permutation(shuffle_key, x)
            x = jp.reshape(x, (num_minibatches, -1) + x.shape[1:])
            return x

        # The trajectories are now shuffled and batched for this epoch
        minibatches = jax.tree_util.tree_map(shuffle_and_batch_data, trajectories)

        (new_train_state, _), epoch_loss = jax.lax.scan(
            f      = minibatch_fn,
            xs     = minibatches,
            init   = (train_state, minibatch_key),
            length = num_minibatches,
        )

        return (new_train_state, epoch_key), epoch_loss

    (final_train_state, epoch_key), total_losses = jax.lax.scan(
        f      = epoch_fn,
        xs     = None,
        init   = (train_state, key),
        length = num_epochs
    )

    return final_train_state, total_losses, epoch_key
