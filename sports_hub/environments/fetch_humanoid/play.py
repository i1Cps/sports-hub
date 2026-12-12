from pathlib import Path

import jax
from jax import numpy as jp
import mujoco
from mujoco_playground._src import mjx_env

from sports_hub.ppo.inference import load_actor
from sports_hub.ppo.normalise import normalise_obs


class FetchHumanoid_Play:
    def __init__(self):
        env_dir = Path(__file__).resolve().parent
        self._mj_model = mujoco.MjModel.from_xml_path(str(env_dir / "model.xml"))
        self.sim_dt    = 0.005
        self.ctrl_dt   = 0.02
        self._mj_model.opt.timestep = self.sim_dt
        self.skipped_frames = round(self.ctrl_dt / self.sim_dt)

        checkpoint_path = env_dir.parents[1] / "models" / "fetch_humanoid" / "model"
        self.actor, self.actor_params, self.normaliser_params = load_actor(checkpoint_path, self._mj_model.nu)

        self._agent_site_id  = self._mj_model.site("humanoid").id
        self._ball_site_id   = self._mj_model.site("ball").id
        self._target_site_id = self._mj_model.site("target").id
        self._target_radius  = self._mj_model.site("target_threshold").size[0]
        self._spawn_radius   = self._mj_model.geom("wall_px").size[1] - 4.0
        self._reset_noise_scale    = 0.01
        self._agent_healthy_height = 0.5

        humanoid_joint_names = []
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if joint_name.startswith("humanoid_") and joint_name != "humanoid_root":
                humanoid_joint_names.append(joint_name)

        self._humanoid_root_position_ids  = mjx_env.get_qpos_ids(self._mj_model, ["humanoid_root"])
        self._humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, humanoid_joint_names)
        self._ball_root_position_ids      = mjx_env.get_qpos_ids(self._mj_model, ["ball_root"])
        self._humanoid_root_velocity_ids  = mjx_env.get_qvel_ids(self._mj_model, ["humanoid_root"])
        self._humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, humanoid_joint_names)
        self._ball_root_velocity_ids      = mjx_env.get_qvel_ids(self._mj_model, ["ball_root"])
        self._start_pose = self._mj_model.keyframe("home").qpos

        self._unhealthy_ticks = 0
        self._ball_reached_target_ticks = 0

    def reset(self, data: mujoco.MjData, rng: jax.Array) -> tuple[mujoco.MjData, jax.Array]:
        mujoco.mj_resetData(self._mj_model, data)
        rng, agent_xy_key, yaw_key, ball_xy_key, phase_key, ball_vel_key, joint_key = jax.random.split(rng, 7)

        radius = self._spawn_radius
        agent_xy = jax.random.uniform(agent_xy_key, (2,), minval=-radius, maxval=radius)
        yaw = jax.random.uniform(yaw_key, (1,), minval=0.0, maxval=2 * jp.pi)[0]
        agent_quat = jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])

        data.qpos[:] = self._start_pose
        data.qpos[self._humanoid_root_position_ids[:2]] = agent_xy
        data.qpos[self._humanoid_root_position_ids[3:]] = agent_quat
        joint_ids = self._humanoid_joint_position_ids
        noise = self._reset_noise_scale
        data.qpos[joint_ids] += jax.random.uniform(joint_key, joint_ids.shape, minval=-noise, maxval=noise)

        ball_xy = self._generate_ball_xy(agent_xy, ball_xy_key)
        data.qpos[self._ball_root_position_ids] = [*ball_xy, 1.0, 1.0, 0.0, 0.0, 0.0]
        data.qvel[self._ball_root_velocity_ids] = jax.random.uniform(
            ball_vel_key, (6,), minval=-2.0, maxval=2.0
        )

        gait_freq = jax.random.uniform(phase_key, (1,), minval=1.25, maxval=1.5)
        self._phase_dt = 2 * jp.pi * self.ctrl_dt * gait_freq
        self._phase = jp.array([0.0, jp.pi])
        self._unhealthy_ticks = 0
        self._ball_reached_target_ticks = 0
        return data, rng

    def step(
        self, model: mujoco.MjModel, data: mujoco.MjData, rng: jax.Array
    ) -> tuple[mujoco.MjModel, mujoco.MjData, jax.Array]:
        reset_agent, reset_ball = self.calculate_termination(data)
        obs            = self.calculate_obs(data)
        normalised_obs = normalise_obs(obs, self.normaliser_params)
        actions        = self.actor.apply(self.actor_params, normalised_obs)
        data.ctrl[:]   = jax.device_get(jp.tanh(actions))
        mujoco.mj_step(model, data, nstep=self.skipped_frames)

        phase_tp1   = self._phase + self._phase_dt
        self._phase = jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi

        if reset_agent:
            rng, agent_key = jax.random.split(rng)
            self._reset_agent(data, agent_key)
        if reset_ball:
            rng, ball_key = jax.random.split(rng)
            self._reset_ball(data, ball_key)

        return model, data, rng

    def calculate_termination(self, data: mujoco.MjData) -> tuple[bool, bool]:
        torso_height = data.site_xpos[self._agent_site_id, 2]
        if torso_height <= self._agent_healthy_height:
            self._unhealthy_ticks += 1

        ball_xy   = data.site_xpos[self._ball_site_id, :2]
        target_xy = data.site_xpos[self._target_site_id, :2]
        offset    = ball_xy - target_xy
        if offset @ offset < self._target_radius ** 2:
            self._ball_reached_target_ticks += 1

        return self._unhealthy_ticks > 80, self._ball_reached_target_ticks > 30

    def calculate_obs(self, data: mujoco.MjData) -> jax.Array:
        local_linear_velocity = data.sensor("local_linear_velocity").data
        base_angular_vel      = data.sensor("local_angular_velocity").data
        projected_gravity     = -data.sensor("world_up_local").data
        joint_positions       = data.qpos[self._humanoid_joint_position_ids]
        joint_velocities      = data.qvel[self._humanoid_joint_velocity_ids]

        ball_relative_pos            = data.sensor("ball_relative_position").data
        ball_relative_linear_vel     = data.sensor("ball_relative_linear_velocity").data
        ball_relative_rotational_vel = data.sensor("ball_relative_angular_velocity").data
        target_relative_pos          = data.sensor("target_relative_position").data

        phase_features    = jp.concatenate([jp.cos(self._phase), jp.sin(self._phase)])
        left_leg_contact  = data.sensor("humanoid_left_leg_ball_contact").data
        right_leg_contact = data.sensor("humanoid_right_leg_ball_contact").data

        return jp.concatenate([
            local_linear_velocity,      # 3
            base_angular_vel,           # 3
            projected_gravity,          # 3
            joint_positions,            # 21
            joint_velocities,           # 21
            ball_relative_pos,          # 3
            ball_relative_linear_vel,   # 3
            ball_relative_rotational_vel, # 3
            target_relative_pos,        # 3
            phase_features,             # 4
            left_leg_contact > 0,       # 1
            right_leg_contact > 0,      # 1
        ])

    def _reset_agent(self, data: mujoco.MjData, key: jax.Array) -> None:
        xy_key, yaw_key, joint_key, vel_key, phase_key = jax.random.split(key, 5)
        radius = self._spawn_radius
        noise  = self._reset_noise_scale

        agent_xy   = jax.random.uniform(xy_key, (2,), minval=-radius, maxval=radius)
        half_yaw   = jax.random.uniform(yaw_key, (), minval=0.0, maxval=jp.pi)
        agent_quat = jp.array([jp.cos(half_yaw), 0.0, 0.0, jp.sin(half_yaw)])
        root_ids = self._humanoid_root_position_ids
        joint_ids = self._humanoid_joint_position_ids
        start_joints = self._start_pose[joint_ids]
        joint_pos = start_joints + jax.random.uniform(joint_key, start_joints.shape, minval=-noise, maxval=noise)

        data.qpos[root_ids[:2]] = agent_xy
        data.qpos[root_ids[2]] = self._start_pose[root_ids[2]]
        data.qpos[root_ids[3:]] = agent_quat
        data.qpos[joint_ids] = joint_pos

        velocity_ids = jp.concatenate([self._humanoid_root_velocity_ids, self._humanoid_joint_velocity_ids])
        data.qvel[velocity_ids] = jax.random.uniform(vel_key, velocity_ids.shape, minval=-noise, maxval=noise)
        data.qacc_warmstart[velocity_ids] = 0.0
        self._unhealthy_ticks = 0
        gait_freq      = jax.random.uniform(phase_key, (), minval=1.25, maxval=1.5)
        self._phase_dt = 2 * jp.pi * self.ctrl_dt * gait_freq
        self._phase    = jp.array([0.0, jp.pi])

    def _reset_ball(self, data: mujoco.MjData, key: jax.Array) -> None:
        xy_key, pose_key, _ = jax.random.split(key, 3)
        noise = self._reset_noise_scale
        agent_xy = data.qpos[self._humanoid_root_position_ids[:2]]
        ball_xy = self._generate_ball_xy(agent_xy, xy_key)

        ball_pose = jp.array([*ball_xy, 1.0, 1.0, 0.0, 0.0, 0.0])
        pose_noise = jax.random.uniform(pose_key, ball_pose.shape, minval=-noise, maxval=noise)
        data.qpos[self._ball_root_position_ids] = ball_pose + pose_noise
        data.qvel[self._ball_root_velocity_ids] = 0.0
        data.qacc_warmstart[self._ball_root_velocity_ids] = 0.0
        self._ball_reached_target_ticks = 0

    def _generate_ball_xy(self, agent_xy, key):
        radius = self._spawn_radius
        ball_xy = agent_xy
        while jp.linalg.norm(ball_xy - agent_xy) < 2.0:
            key, sample_key = jax.random.split(key)
            ball_xy = jax.random.uniform(sample_key, (2,), minval=-radius, maxval=radius)
        return ball_xy

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model
