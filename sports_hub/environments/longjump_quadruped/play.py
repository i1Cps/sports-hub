import json
from pathlib import Path

import jax
from jax import numpy as jp
import mujoco
from mujoco_playground._src import mjx_env

from sports_hub.ppo.inference import load_actor
from sports_hub.ppo.normalise import normalise_obs


class LongJumpQuadruped_Play:
    """ Environment to evaluate the quadruped's long jump policy"""

    def __init__(self):
        env_dir     = Path(__file__).resolve().parent
        sim_options = json.loads((env_dir / "options.json").read_text())["engine"]

        self._mj_model = mujoco.MjModel.from_xml_path(str(env_dir / "model.xml"))
        self.sim_dt    = sim_options["sim_dt"]
        self.ctrl_dt   = sim_options["ctrl_dt"]
        self._mj_model.opt.timestep = self.sim_dt
        self.skipped_frames = round(self.ctrl_dt / self.sim_dt)

        checkpoint_path = env_dir.parents[1] / "models" / "longjump_quadruped" / "model"
        self.actor, self.actor_params, self.normaliser_params = load_actor(checkpoint_path, self._mj_model.nu)

        quadruped_joint_names = []
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "quadruped" in joint_name and "root" not in joint_name:
                quadruped_joint_names.append(joint_name)
        self._quadruped_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, quadruped_joint_names)
        self._quadruped_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, quadruped_joint_names)

        self._agent_healthy_angle = 0.34
        self._agent_site_id       = self._mj_model.site("quadruped").id
        self._start_pose          = self._mj_model.keyframe("init").qpos
        self._jumpline_x          = self._mj_model.geom("jump_line").pos[0]
        self._unhealthy_ticks     = 0
        self._past_jumpline_ticks = 0

    def reset(self, data: mujoco.MjData, rng: jax.Array) -> tuple[mujoco.MjData, jax.Array]:
        rng, qpos_key, qvel_key = jax.random.split(rng, 3)
        qpos = self._start_pose + jax.random.uniform(qpos_key, (self._mj_model.nq,), minval=-0.1, maxval=0.1)
        qvel = jax.random.uniform(qvel_key, (self._mj_model.nv,), minval=-0.1, maxval=0.1)

        mujoco.mj_resetData(self._mj_model, data)
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        self._unhealthy_ticks     = 0
        self._past_jumpline_ticks = 0
        return data, rng

    def step(
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: jax.Array
    ) -> tuple[mujoco.MjModel, mujoco.MjData, jax.Array]:
        done           = self.calculate_termination(data)
        obs            = self.calculate_obs(data)
        normalised_obs = normalise_obs(obs, self.normaliser_params)
        actions        = self.actor.apply(self.actor_params, normalised_obs)
        data.ctrl[:]   = self.preprocess_actions(actions)
        mujoco.mj_step(model, data, nstep=self.skipped_frames)

        if done:
            data, rng = self.reset(data, rng)
        return model, data, rng

    def preprocess_actions(self, actions) -> jp.ndarray:
        return jp.tanh(actions)

    def calculate_termination(self, data: mujoco.MjData) -> bool:
        torso_angle = data.site_xmat[self._agent_site_id, 8]
        torso_x     = data.site_xpos[self._agent_site_id, 0]
        if torso_angle <= self._agent_healthy_angle:
            self._unhealthy_ticks += 1
        if torso_x > self._jumpline_x:
            self._past_jumpline_ticks += 1

        return self._unhealthy_ticks > 80 or self._past_jumpline_ticks > 200

    def calculate_obs(self, data: mujoco.MjData) -> jax.Array:
        local_linear_velocity  = data.sensor("local_linear_velocity").data
        local_angular_velocity = data.sensor("local_angular_velocity").data
        projected_gravity      = -data.sensor("world_up_local").data
        joint_positions        = data.qpos[self._quadruped_joint_position_ids]
        joint_velocities       = data.qvel[self._quadruped_joint_velocity_ids]
        distance_to_jumpline   = jp.array([self._jumpline_x - data.site_xpos[self._agent_site_id, 0]])
        foot_contacts = jp.concatenate([
            data.sensor("quadruped_front_left_foot_floor_contact").data,
            data.sensor("quadruped_front_right_foot_floor_contact").data,
            data.sensor("quadruped_back_left_foot_floor_contact").data,
            data.sensor("quadruped_back_right_foot_floor_contact").data,
        ]) > 0

        return jp.concatenate([
            local_linear_velocity,    # 3
            local_angular_velocity,   # 3
            projected_gravity,        # 3
            joint_positions,          # 16
            joint_velocities,         # 16
            distance_to_jumpline,     # 1
            foot_contacts,            # 4
        ])

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model
