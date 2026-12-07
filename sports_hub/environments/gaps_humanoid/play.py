from pathlib import Path
import json

import mujoco
from mujoco_playground._src import mjx_env
from jax import numpy as jp
import jax

from sports_hub.ppo.inference import load_actor
from sports_hub.ppo.normalise import normalise_obs


class GapsHumanoid_Play():
    """ Environment to evaluate the humanoid's gaps policy"""
    def __init__(self):
        env_dir     = Path(__file__).resolve().parent
        sim_options = json.loads((env_dir / "options.json").read_text())["engine"]

        self._mj_model  = mujoco.MjModel.from_xml_path(str(env_dir / "model.xml"))
        self.sim_dt     = sim_options["sim_dt"]
        self.ctrl_dt    = sim_options["ctrl_dt"]
        self._mj_model.opt.timestep = self.sim_dt
        self.skipped_frames = round(self.ctrl_dt / self.sim_dt)

        # prepare the trained policy for inference
        checkpoint_path = env_dir.parents[1] / "models" / "gaps_humanoid" / "model"
        self.actor, self.actor_params, self.normaliser_params = load_actor(checkpoint_path, self._mj_model.nu)

        # Environment constants
        self._reset_noise_scale    = 0.01
        self._humanoid_healthy_height = 0.50
        self._humanoid_site_id        = self._mj_model.site("humanoid").id

        humanoid_joint_names = []

        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "humanoid" in joint_name and "root" not in joint_name:
                humanoid_joint_names.append(joint_name)

        self._humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, humanoid_joint_names)

        self._humanoid_rangefinder_names = []
        for sensor_id in range(self._mj_model.nsensor):
            sensor_name = self._mj_model.sensor(sensor_id).name
            if sensor_name.startswith("humanoid_ray_"):
                self._humanoid_rangefinder_names.append(sensor_name)

        self._unhealthy_ticks = jp.array(1)

    # Resets the environment to an initial state.
    def reset(self, data: mujoco.MjData, rng: jax.Array) -> tuple[mujoco.MjData, jax.Array]:
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # Reset agent joint position
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self._mj_model.qpos0 + jax.random.uniform(rng1, (self._mj_model.nq,), minval=low, maxval=hi)
        qvel = jax.random.uniform(rng2, (self._mj_model.nv,), minval=low, maxval=hi)

        mujoco.mj_resetData(self._mj_model, data)
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        self._unhealthy_ticks = 0
        return data, rng

    def step(self, model, data:mujoco.MjData, rng):
        if self.calculate_termination(data):
            data, rng = self.reset(data, rng)
            return model, data, rng
        
        obs  = self.calculate_obs(data)
        normalised_obs = normalise_obs(obs, self.normaliser_params)
        actions        = self.actor.apply(self.actor_params, normalised_obs)
        data.ctrl[:]   = self.preprocess_actions(actions)

        # Step the environment 
        for frame in range(int(self.skipped_frames)):
            mujoco.mj_step(model, data)

        return model, data, rng

    def preprocess_actions(self, actions) -> jp.ndarray:
        return jp.tanh(actions)

    def calculate_termination(self, data: mujoco.MjData):
        # Terminate if the height of the humanoid is below a threshold for several ticks
        torso_height = data.site_xpos[self._humanoid_site_id][2]
        healthy      = torso_height > self._humanoid_healthy_height
        unhealthy    = jp.logical_not(healthy)

        # Use a tick system to keep track of how long the agent has been in a state of termination
        new_unhealthy_ticks   = jp.where(unhealthy, self._unhealthy_ticks + 1, self._unhealthy_ticks)
        self._unhealthy_ticks = new_unhealthy_ticks

        torso_distance  = data.site_xpos[self._humanoid_site_id][0]
        finished_sprint = torso_distance > 60

        reset_due_to_unhealthy = self._unhealthy_ticks > 80
        return reset_due_to_unhealthy or finished_sprint

    def calculate_obs(self, data: mujoco.MjData) -> jp.ndarray:
        global_linear_vel = data.sensor("global_linear_velocity").data
        base_angular_vel  = data.sensor("local_angular_velocity").data
        projected_gravity = -data.sensor("world_up_local").data
        joint_positions   = data.qpos[self._humanoid_joint_position_ids]
        joint_velocities  = data.qvel[self._humanoid_joint_velocity_ids]

        ray_readings = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, name)
            for name in self._humanoid_rangefinder_names
        ])
        ranges = jp.where(ray_readings == -1.0, 1.0, jp.tanh(ray_readings))

        return jp.concatenate(
            [
                global_linear_vel,  # 3
                base_angular_vel,   # 3
                projected_gravity,  # 3
                joint_positions,    # 21
                joint_velocities,   # 21
                ranges,             # 20
            ]
        )

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

