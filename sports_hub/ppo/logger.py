from collections import deque
from statistics import mean

import jax.numpy as jp
import jax

"""Formatting helpers for PPO training output"""


@jax.jit
def accumulate_rollout(running_totals, metrics, done_mask):
    def accumulate_step(current_running_totals, step_inputs):
        step_metrics, step_done_mask = step_inputs
        next_running_totals = {}
        completed_running_totals = {}

        for name, value in step_metrics.items():
            total = current_running_totals[name] + value
            completed_running_totals[name] = jp.where(step_done_mask, total, 0)
            next_running_totals[name] = jp.where(step_done_mask, 0, total)
        return next_running_totals, completed_running_totals

    return jax.lax.scan(
        f=accumulate_step,
        init=running_totals,
        xs=(metrics, done_mask),
    )


class EpisodeRewardTracker:
    def __init__(self, initial_metrics):
        self.running_total_rewards = {
            name: jp.zeros_like(values)
            for name, values in initial_metrics.items()
        }

        # Summed reward per episode
        self.episode_total_reward = {
            name: deque(maxlen=100)
            for name in initial_metrics
        }
        self.episode_lengths = deque(maxlen=100)

    # BUG: tidy this
    def update_episode_metrics(self, metrics, terminations, episode_steps):
        """ Updates the queue of rewards using recent rollout """

        # Update the running total first
        # for step, dones in enumerate(terminations):
        #     for name, values in metrics.items():
        #         self.running_totals[name] += values[step]
        #         # Use dones as a mask to select terminated episodes
        #         self.completed_totals[name] += self.running_totals[name][dones]
        #         # Reset running totals of terminated episodes
        #         self.running_totals = jp.where(dones, 0, self.running_totals)

        done_mask = terminations.astype(bool)
        self.running_total_rewards, stack_of_completed_totals = accumulate_rollout(
            self.running_total_rewards, metrics, done_mask
        )

        # Move to the CPU to avoid recompilation when the number of finished episodes varies.
        completed_totals, host_done_mask, host_episode_steps = jax.device_get(
            (stack_of_completed_totals, done_mask, episode_steps)
        )
        self.episode_lengths.extend(host_episode_steps[host_done_mask].tolist())
        for name, totals in completed_totals.items():
            finished_totals = totals[host_done_mask]
            self.episode_total_reward[name].extend(finished_totals.tolist())

    def mean_episode_metrics(self) -> dict[str, float | None]:
        metrics = {
            name: mean(totals) if totals else None
            for name, totals in self.episode_total_reward.items()
        }
        metrics["length"] = mean(self.episode_lengths) if self.episode_lengths else None
        return metrics


def format_episode_metrics(metrics: dict[str, float | None]) -> dict[str, str]:
    labels = {"reward": "Mean reward", "length": "Mean episode length"}
    formatted = {}
    for name, value in metrics.items():
        label = labels.get(name, name.replace("_", " "))
        precision = 2 if name == "length" else 4
        formatted[label] = f"{value:.{precision}f}" if value is not None else "—"
    return formatted


def log_iteration(iteration: int, total_iterations: int, metrics: dict[str, str]) -> None:
    # Formatting
    line_width = 80
    label_width = line_width // 2
    heading = f"Learning iteration {iteration}/{total_iterations}"

    lines = ["", "#" * line_width, heading.center(line_width), ""]
    for metric, value in metrics.items():
        label = f"{metric}:"
        lines.append(f"{label:>{label_width}} {value}")
    print("\n".join(lines) + "\n", flush=True)
