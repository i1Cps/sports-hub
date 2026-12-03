import json
from pathlib import Path

import jax
from jax import numpy as jp
import mujoco

from sports_hub.ppo.inference import load_actor
from sports_hub.ppo.normalise import normalise_obs

class SprintQuadruped_Play:
    def __init__(self):
        env_dir     = Path(__file__).resolve().parent
        sim_options = json.loads((env_dir / "options.json").read_text())["engine"]

        self._mj_model = mujoco.MjModel.from_xml_path(str(env_dir / "model.xml"))
        self.sim_dt    = sim_options["sim_dt"]
        self.ctrl_dt   = sim_options["ctrl_dt"]
        self._mj_model.opt.timestep = self.sim_dt
        self.skipped_frames = round(self.ctrl_dt / self.sim_dt)

        checkpoint_path = env_dir.parents[1] / "models" / "sprint_quadruped" / "model"
        self.actor, self.actor_params, self.normaliser_params = load_actor(checkpoint_path, self._mj_model.nu)

        self._reset_noise_scale   = 0.01
        self._agent_healthy_angle = 0.34
        self._agent_site_id       = self._mj_model.site("quadruped").id
        self._start_pose          = self._mj_model.keyframe("init").qpos
        self._unhealthy_ticks     = 0
        finish_line               = self._mj_model.geom("finish_line")
        self._finish_reset_x      = finish_line.pos[0] + finish_line.size[0] + 1.0

    def reset(self, data: mujoco.MjData, rng: jax.Array) -> tuple[mujoco.MjData, jax.Array]:
        rng, qpos_key, qvel_key = jax.random.split(rng, 3)
        low, high = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self._start_pose + jax.random.uniform(qpos_key, (self._mj_model.nq,), minval=low, maxval=high)
        qvel = jax.random.uniform(qvel_key, (self._mj_model.nv,), minval=low, maxval=high)

        root_quat = qpos[3:7]
        qpos = qpos.at[3:7].set(root_quat / jp.linalg.norm(root_quat))

        mujoco.mj_resetData(self._mj_model, data)
        data.qpos[:] = jax.device_get(qpos)
        data.qvel[:] = jax.device_get(qvel)
        self._unhealthy_ticks = 0
        return data, rng

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, rng: jax.Array):
        if self.calculate_termination(data):
            data, rng = self.reset(data, rng)
            return model, data, rng

        obs = self.calculate_obs(data)
        normalised_obs = normalise_obs(obs, self.normaliser_params)
        action         = jp.tanh(self.actor.apply(self.actor_params, normalised_obs))
        ctrl_range     = model.actuator_ctrlrange
        # Subject to change
        controls       = action * jp.where(action >= 0.0, ctrl_range[:, 1], -ctrl_range[:, 0])
        data.ctrl[:]   = jax.device_get(controls)

        for _ in range(self.skipped_frames):
            mujoco.mj_step(model, data)

        return model, data, rng

    def calculate_obs(self, data: mujoco.MjData) -> jax.Array:
        local_linear_vel  = data.sensor("local_linear_velocity").data
        base_angular_vel  = data.sensor("local_angular_velocity").data
        projected_gravity = -data.sensor("world_up_local").data
        joint_positions   = data.qpos[7:]
        joint_velocities  = data.qvel[6:]
        lane_offset       = data.site_xpos[self._agent_site_id, 1]
        lane_position     = jp.clip(lane_offset, -1.0, 1.0)

        return jp.concatenate([
            local_linear_vel,          # 3
            base_angular_vel,          # 3
            projected_gravity,         # 3
            joint_positions,           # 16
            joint_velocities,          # 16
            jp.array([lane_position]), # 1
        ])

    def calculate_termination(self, data: mujoco.MjData) -> bool:
        torso_up = data.site_xmat[self._agent_site_id, 8]
        if torso_up > self._agent_healthy_angle:
            self._unhealthy_ticks = 0
        else:
            self._unhealthy_ticks += 1

        finished_sprint = data.site_xpos[self._agent_site_id, 0] > self._finish_reset_x
        return finished_sprint or self._unhealthy_ticks >= 80

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model
