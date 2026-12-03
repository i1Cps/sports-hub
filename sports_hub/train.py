import os

# Set the native XLA log threshold before loading JAX.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import warp as wp
import wandb
import jax
import json
import datetime
import functools
from pathlib import Path
from orbax import checkpoint as ocp
from mujoco_playground import registry
import argparse
from .ppo.main import train
import sports_hub.registry as registry_init

# Limit Triton GEMM candidates to avoid compiler diagnostics during autotuning.
xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=false"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["MUJOCO_GL"] = "egl"
wp.config.log_level = wp.LOG_WARNING


def save_inference_model(train_state, model_path: Path, *, overwrite: bool = False):
    """Save the PPO actor, its observation normaliser, and action log std"""
    model_path = model_path.resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    inference_checkpoint = {
        "actor_params": train_state.params["actor"],
        "actor_normaliser_params": train_state.normaliser_params["actor"],
        "action_log_std": train_state.params["action_log_std"],
    }
    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(model_path, jax.device_get(inference_checkpoint), force=overwrite)
        checkpointer.wait_until_finished()
    print(f"Saved inference model to {model_path}")


def main(args):
    """Run training and evaluation for the specified environment"""

    # My 5090 is "0"
    gpu = jax.devices("gpu")[0]
    print(f"JAX using GPU: {gpu.device_kind} (platform={gpu.platform}, id={gpu.id})")

    env_name = args.env

    # Load the options for specific environment
    with open(f"sports_hub/environments/{env_name}/options.json") as f:
        options = json.load(f)

    ppo_options    = options["ppo"]
    engine_options = options["engine"]

    # Prepare PPO arguments
    training_params = dict(ppo_options)
    seed = training_params.pop("seed")

    train_fn = functools.partial(train, **training_params)

    # Apply sim options
    env_cfg            = registry.get_default_config(env_name)
    env_cfg["impl"]    = engine_options["impl"]
    env_cfg["sim_dt"]  = engine_options["sim_dt"]
    env_cfg["ctrl_dt"] = engine_options["ctrl_dt"]
    env_cfg["episode_length"] = ppo_options["episode_length"]

    env = registry.load(env_name, config=env_cfg)

    config = {"env": env_name, **options}
    print(f"\nEnvironment  {config['env']}")
    for section, heading in (("engine", "ENGINE"), ("ppo", "PPO")):
        print(f"\n{heading}")
        for name, value in config[section].items():
            print(f"  {name:<18} {value}")
    print(flush=True)

    now = datetime.datetime.now()
    timestamp = now.strftime("%Y%m%d-%H%M%S")
    exp_name = f"env_name-{timestamp}"

    project = "sports hub"
    run_name = f"{env_name} {now:%Y-%m-%d %H:%M:%S}"

    with wandb.init(
        project=project,
        name=run_name,
        config=config,
        settings=wandb.Settings(quiet=True, console="off"),
    ) as run:

        # Call main RL training function
        final_trained_state = train_fn(environment=env, rng=seed, log_metrics=run.log)

    models_dir = Path(__file__).resolve().parent / "models" / env_name
    run_models_dir = models_dir / exp_name

    # A separate run folder keeps earlier evaluation snapshots intact
    run_models_dir.mkdir(parents=True, exist_ok=False)
    save_inference_model(final_trained_state, models_dir / "model", overwrite=True)

    print("Done training.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="sprint_humanoid")
    parser.add_argument("--use_wandb", action="store_true")
    args = parser.parse_args()
    main(args)
