import jax
import jax.numpy as jp
import distrax

from sports_hub.ppo.custom_types import CustomTrainState, Transition
from .normalise import normalise_obs

def gae(
    rewards,
    values,
    next_values,
    terminations,
    truncations,
    lambda_,
    discount,
):
    termination_mask = 1 - terminations
    truncation_mask  = 1 - truncations

    # Calculate the deltas
    deltas = rewards +  discount * next_values * termination_mask  - values
    deltas *= truncation_mask

    # This needs to be shape (Batch size,) so it gets stacked to shape (Batch size, unroll length) after lax.scan
    advantages = jp.zeros(deltas.shape)

    # Reverse backwards through time to get set of advantages
    def advantage_calc_fn(prev_advantage, xs):
        """ 
        Calculate the advantage this time step, 
        then pass it forwards for the t-1 advantage calculation
        """

        delta, truncation_mask, termination_mask = xs
        advantage = delta + lambda_ * discount * prev_advantage * termination_mask * truncation_mask
        return advantage, advantage

    _, advantages = jax.lax.scan(
        f       = advantage_calc_fn,
        reverse = True,
        init    = advantages[0],
        xs      = (deltas, truncation_mask, termination_mask),
    )


    returns = advantages + values

    # normalise advantages or else small rewards don't blah blah blah
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    return jax.lax.stop_gradient(advantages), jax.lax.stop_gradient(returns)

def ppo_loss_fn(
    params,
    train_state: CustomTrainState,
    trajectories: Transition,
    lambda_: float,
    discount: float,
    clipping_epsilon: float,
    entropy_cost: float,
    key
):
    # Swap axes so the time step dimension is leading: (batch, unroll, Transition) -> (unroll, batch, Transition)
    trajectories = jax.tree_util.tree_map(lambda x: jp.swapaxes(x,0,1), trajectories)

    advantages, returns = gae(
        trajectories.rewards,
        trajectories.baseline_values,
        trajectories.baseline_next_values,
        trajectories.terminations,
        trajectories.truncations,
        lambda_, 
        discount
    )

    # Calculate the actor loss using advantages and action probabilities
    raw_actions   = trajectories.raw_actions
    old_log_probs = trajectories.log_probs
    raw_actor_obs = trajectories.observations["actor"]

    normalised_actor_observations = normalise_obs(raw_actor_obs, train_state.normaliser_params["actor"])

    action_means    = train_state.apply_fn["actor"](params["actor"], normalised_actor_observations)
    log_action_stds = params["action_log_std"]
    dist            = distrax.MultivariateNormalDiag(action_means, jp.exp(log_action_stds))

    # We need the new probabilities of these raw actions under the new dist
    raw_log_probs = dist.log_prob(raw_actions)
    log_det       = distrax.Tanh().forward_log_det_jacobian(raw_actions)
    new_log_probs = raw_log_probs - log_det.sum(-1)

    prob_ratio = jp.exp(new_log_probs - old_log_probs)

    actor_loss1 = advantages * prob_ratio
    actor_loss2 = advantages * jp.clip(prob_ratio, 1-clipping_epsilon, 1+clipping_epsilon)
    actor_loss  = -jp.mean(jp.minimum(actor_loss1, actor_loss2))

    # Handle entropy bonus
    sample          = dist.sample(seed=key)
    raw_entropy     = dist.entropy()
    entropy_log_det = distrax.Tanh().forward_log_det_jacobian(sample)
    entropy         = jp.mean(raw_entropy + entropy_log_det.sum(-1))
    entropy_loss    = entropy_cost * -entropy

    # Calculate the critic loss, using new values for the critics prediction
    raw_critic_obs        = trajectories.observations["critic"]
    normalised_critic_obs = normalise_obs(raw_critic_obs, train_state.normaliser_params["critic"])

    new_values   = train_state.apply_fn["critic"](params["critic"], normalised_critic_obs)
    new_values   = new_values.squeeze(-1)
    critic_error = returns - new_values
    critic_loss  = jp.mean(critic_error * critic_error) * 0.5 * 0.5

    return critic_loss + actor_loss + entropy_loss
