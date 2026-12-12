import json
from pathlib import Path

import jax
from jax import numpy as jp
import mujoco
from mujoco_playground._src import mjx_env

from sports_hub.ppo.inference import load_actor
from sports_hub.ppo.normalise import normalise_obs


class FetchQuadruped_Play:
    def __init__(self):
        env_dir     = Path(__file__).resolve().parent
        sim_options = json.loads((env_dir / "options.json").read_text())["engine"]

        self._mj_model = mujoco.MjModel.from_xml_path(str(env_dir / "model.xml"))
        self.sim_dt    = sim_options["sim_dt"]
        self.ctrl_dt   = sim_options["ctrl_dt"]
        self._mj_model.opt.timestep = self.sim_dt
        self.skipped_frames = round(self.ctrl_dt / self.sim_dt)

        checkpoint_path = env_dir.parents[1] / "models" / "fetch_quadruped" / "model"
        self.actor, self.actor_params, self.normaliser_params = load_actor(checkpoint_path, self._mj_model.nu)

        self._agent_site_id       = self._mj_model.site("quadruped").id
        self._ball_site_id        = self._mj_model.site("ball").id
        self._target_site_id      = self._mj_model.site("target").id
        self._target_radius       = self._mj_model.site("target_threshold").size[0] + 0.5
        self._spawn_radius        = self._mj_model.geom("wall_px").size[1] - 4.0
        self._reset_noise_scale   = 0.01
        self._agent_healthy_angle = 0.34

        quadruped_joint_names = []
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if joint_name.startswith("quadruped_") and joint_name != "quadruped_root":
                quadruped_joint_names.append(joint_name)

        self._quadruped_root_position_ids  = mjx_env.get_qpos_ids(self._mj_model, ["quadruped_root"])
        self._quadruped_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, quadruped_joint_names)
        self._ball_root_position_ids       = mjx_env.get_qpos_ids(self._mj_model, ["ball_root"])
        self._quadruped_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, quadruped_joint_names)
        self._ball_root_velocity_ids       = mjx_env.get_qvel_ids(self._mj_model, ["ball_root"])
        self._start_pose = self._mj_model.keyframe("init").qpos

        self._unhealthy_ticks = 0
        self._ball_reached_target_ticks = 0

    def reset(self, data: mujoco.MjData, rng: jax.Array) -> tuple[mujoco.MjData, jax.Array]:
        mujoco.mj_resetData(self._mj_model, data)
        rng, xy_key, yaw_key, joint_key, ball_xy_key, _, ball_vel_key = jax.random.split(rng, 7)

        radius   = self._spawn_radius
        agent_xy = jax.random.uniform(xy_key, (2,), minval=-radius, maxval=radius)
        yaw      = jax.random.uniform(yaw_key, (1,), minval=0.0, maxval=2 * jp.pi)[0]
        agent_quat = jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])

        data.qpos[:] = self._start_pose
        data.qpos[self._quadruped_root_position_ids[:2]] = agent_xy
        data.qpos[self._quadruped_root_position_ids[3:]] = agent_quat
        joint_ids = self._quadruped_joint_position_ids
        data.qpos[joint_ids] += jax.random.uniform(joint_key, joint_ids.shape, minval=-0.1, maxval=0.1)

        ball_xy = self._generate_ball_xy(agent_xy, ball_xy_key)
        data.qpos[self._ball_root_position_ids] = [*ball_xy, 1.0, 1.0, 0.0, 0.0, 0.0]
        data.qvel[self._ball_root_velocity_ids] = jax.random.uniform(
            ball_vel_key, (6,), minval=-1.0, maxval=1.0
        )

        self._unhealthy_ticks = 0
        self._ball_reached_target_ticks = 0
        return data, rng

    def step(
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: jax.Array
    ) -> tuple[mujoco.MjModel, mujoco.MjData, jax.Array]:
        reset_agent, reset_ball = self.calculate_termination(data)
        if reset_agent:
            data, rng = self.reset(data, rng)
            return model, data, rng

        obs            = self.calculate_obs(data)
        normalised_obs = normalise_obs(obs, self.normaliser_params)
        actions        = self.actor.apply(self.actor_params, normalised_obs)
        data.ctrl[:]   = self.preprocess_actions(actions)
        mujoco.mj_step(model, data, nstep=self.skipped_frames)

        if reset_ball:
            rng, ball_key = jax.random.split(rng)
            self._reset_ball(data, ball_key)

        return model, data, rng

    def preprocess_actions(self, actions: jax.Array) -> jax.Array:
        actions = jp.tanh(actions)
        ctrl_range = self._mj_model.actuator_ctrlrange
        return actions * jp.where(actions >= 0.0, ctrl_range[:, 1], -ctrl_range[:, 0])

    def calculate_termination(self, data: mujoco.MjData) -> tuple[bool, bool]:
        torso_up = data.site_xmat[self._agent_site_id, 8]
        if torso_up <= self._agent_healthy_angle:
            self._unhealthy_ticks += 1

        ball_xy   = data.site_xpos[self._ball_site_id, :2]
        target_xy = data.site_xpos[self._target_site_id, :2]
        offset    = ball_xy - target_xy
        if offset @ offset < self._target_radius ** 2:
            self._ball_reached_target_ticks += 1

        return self._unhealthy_ticks > 80, self._ball_reached_target_ticks > 30

    def calculate_obs(self, data: mujoco.MjData) -> jax.Array:
        local_linear_velocity = data.sensor("local_linear_velocity").data
        base_angular_velocity = data.sensor("local_angular_velocity").data
        projected_gravity     = -data.sensor("world_up_local").data
        joint_positions       = data.qpos[self._quadruped_joint_position_ids]
        joint_velocities      = data.qvel[self._quadruped_joint_velocity_ids]

        ball_relative_position            = data.sensor("ball_relative_position").data
        ball_relative_linear_velocity     = data.sensor("ball_relative_linear_velocity").data
        ball_relative_rotational_velocity = data.sensor("ball_relative_angular_velocity").data
        target_relative_position          = data.sensor("target_relative_position").data

        front_left_foot_contact  = data.sensor("quadruped_front_left_foot_ball_contact").data
        front_right_foot_contact = data.sensor("quadruped_front_right_foot_ball_contact").data
        back_left_foot_contact   = data.sensor("quadruped_back_left_foot_ball_contact").data
        back_right_foot_contact  = data.sensor("quadruped_back_right_foot_ball_contact").data

        return jp.concatenate([
            local_linear_velocity,             # 3
            base_angular_velocity,             # 3
            projected_gravity,                 # 3
            joint_positions,                   # 16
            joint_velocities,                  # 16
            ball_relative_position,            # 3
            ball_relative_linear_velocity,     # 3
            ball_relative_rotational_velocity, # 3
            target_relative_position,          # 3
            front_left_foot_contact > 0,       # 1
            front_right_foot_contact > 0,      # 1
            back_left_foot_contact > 0,        # 1
            back_right_foot_contact > 0,       # 1
        ])

    def _reset_ball(self, data: mujoco.MjData, key: jax.Array) -> None:
        agent_xy = data.qpos[self._quadruped_root_position_ids[:2]]
        ball_xy = self._generate_ball_xy(agent_xy, key)

        data.qpos[self._ball_root_position_ids] = [*ball_xy, 1.0, 1.0, 0.0, 0.0, 0.0]
        data.qvel[self._ball_root_velocity_ids] = 0.0
        data.qacc_warmstart[self._ball_root_velocity_ids] = 0.0
        self._ball_reached_target_ticks = 0

    def _generate_ball_xy(self, agent_xy: jax.Array, key: jax.Array) -> jax.Array:
        radius = self._spawn_radius
        ball_xy = agent_xy
        while jp.linalg.norm(ball_xy - agent_xy) < 2.0:
            key, sample_key = jax.random.split(key)
            ball_xy = jax.random.uniform(sample_key, (2,), minval=-radius, maxval=radius)
        return ball_xy

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model
