from typing import Any, Optional, Union
from mujoco_playground._src import mjx_env
from mujoco_playground import locomotion
from jax import numpy as jp
import jax
import mujoco
from mujoco import mjx
from ml_collections import config_dict
from mujoco_playground._src import gait

def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        # Sim options are set from options.json
        naconmax=40000,
        njmax=200,
        seed=14,
    )

class FetchHumanoid(mjx_env.MjxEnv):
    """Environment to train the humanoid to fetch ball"""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        config_overrides = None
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/fetch_humanoid/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._agent_healthy_angle  = 0.34
        self._agent_healthy_height = 1.0
        self._agent_site_id        = self._mj_model.site("humanoid").id
        self._ball_site_id         = self._mj_model.site("ball").id
        self._target_site_id       = self._mj_model.site("target").id
        self._start_pose           = self._mj_model.keyframe("home").qpos
        self._arena_size           = self._mj_model.geom("wall_px").size[1] - 2  # 15
        self._ball_to_target_threshold = self._mj_model.site("target_threshold").size[0]
        self._max_foot_height = 0.2

        # Reward weights
        self._agent_healthy_reward_weight    = 5.0
        self._agent_ctrl_cost_weight         = -0.1
        self._agent_velocity_reward_weight   = 1.00
        self._ball_velocity_reward_weight    = 2.5
        self._ball_near_target_reward_weight = 5
        self._agent_phase_reward_weight      = 3.0

        humanoid_joint_names = []

        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "humanoid" in joint_name and "root" not in joint_name:
                humanoid_joint_names.append(joint_name)

        self._humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_root_position_ids  = mjx_env.get_qpos_ids(self._mj_model, ["humanoid_root"])
        self._ball_root_position_ids      = mjx_env.get_qpos_ids(self._mj_model, ["ball_root"])

        self._humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_root_velocity_ids  = mjx_env.get_qvel_ids(self._mj_model, ["humanoid_root"])
        self._ball_root_velocity_ids      = mjx_env.get_qvel_ids(self._mj_model, ["ball_root"])

        # Get the feet site id's
        self._feet_site_id = jp.array([
            self._mj_model.site("humanoid_left_foot").id,
            self._mj_model.site("humanoid_right_foot").id
        ])

    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2, rng3, rng4, rng5, rng6 = jax.random.split(rng, 7)

        padding = 2
        spawn_radius = self._arena_size - padding

        # Generate random root position for humanoid
        humanoid_root_z      = self._start_pose[self._humanoid_root_position_ids][2]
        humanoid_root_xy     = jax.random.uniform(rng1, (2,), minval=-spawn_radius, maxval=spawn_radius)
        azimuth              = jax.random.uniform(rng2, (1,), minval=0, maxval=2 * jp.pi)[0]
        humanoid_orientation = jp.array([jp.cos(azimuth / 2), 0, 0, jp.sin(azimuth / 2)])
        humanoid_root_position = jp.concatenate([
            humanoid_root_xy,
            jp.array([humanoid_root_z]),
            humanoid_orientation
        ])

        # humanoid_joint_noise
        humanoid_joint_positions = self._start_pose[self._humanoid_joint_position_ids]
        joint_noise = jax.random.uniform(rng6, humanoid_joint_positions.shape, minval=-0.01, maxval=0.01)
        humanoid_joint_positions += joint_noise
        humanoid_qpos = jp.concatenate([humanoid_root_position, humanoid_joint_positions])

        # Generate random root position for ball
        ball_root_z           = 1.0
        ball_root_xy          = self._generate_ball_xy(humanoid_qpos, spawn_radius, rng3)
        ball_orientation      = jp.array([1.0, 0.0, 0.0, 0.0])
        ball_root_position    = jp.concatenate([
            ball_root_xy,
            jp.array([ball_root_z]),
            ball_orientation,
        ])
        ball_qpos = ball_root_position

        # Calculate velocites for both the agent and the ball
        humanoid_qvel = jp.zeros_like(jp.concatenate([self._humanoid_joint_velocity_ids, self._humanoid_root_velocity_ids]), dtype=float)
        # ball_qvel     = jp.zeros(self._ball_root_velocity_ids, dtype=float)
        ball_qvel = jax.random.uniform(rng5, (6,), minval=-2, maxval=2)

        qpos = jp.concatenate([humanoid_qpos, ball_qpos])
        qvel = jp.concatenate([humanoid_qvel, ball_qvel])

        data = mjx_env.make_data(
            self.mj_model,
            qpos     = qpos,
            qvel     = qvel,
            impl     = self.mjx_model.impl.value,
            njmax    = self._config.njmax,
            naconmax = self._config.naconmax,
        )
        data = mjx.forward(self.mjx_model, data)

        # Sample a gait frequency
        gait_freq = jax.random.uniform(rng4, (1,), minval=1.25, maxval=1.5)
        phase_dt  = 2 * jp.pi * self.dt * gait_freq
        phase     = jp.array([0, jp.pi])

        reward, done, zero = jp.zeros(3)
        info    = {
            "rng"     : rng,
            "phase_dt": phase_dt,
            "phase"   : phase,
        }
        metrics = {
            "rewards": {
                "ctrl_cost"               : zero,
                "alive_reward"            : zero,
                "gait_reward"             : zero,
                "ball_to_target_reward"   : zero,
                "ball_at_target_reward"   : zero,
                "agent_to_ball_reward" : zero,
            },
            "task_metrics": {
                "task_completed" : zero
            }
        }

        obs = self._calculate_obs(data, info)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        data   = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)
        done   = self._calculate_done(data)
        reward, metrics = self._calculate_reward(data, action, state.info)

        # Advance the clock
        phase_tp1 = state.info["phase"] + state.info["phase_dt"]
        info = {**state.info, "phase": jp.fmod(phase_tp1 + jp.pi, 2 * jp.pi) - jp.pi}
        obs  = self._calculate_obs(data, info)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def _calculate_done(self, data: mjx.Data) -> jax.Array:
        # Terminate is humanoid is in an unhealthy position
        torso_angle     = jp.ravel(data.site_xmat[self._agent_site_id])[8]
        torso_height    = data.site_xpos[self._agent_site_id][2]
        healthy_upright = torso_angle > self._agent_healthy_angle
        healthy_height  = torso_height > self._agent_healthy_height
        healthy         = jp.logical_and(healthy_upright, healthy_height)
        not_healthy     = jp.logical_not(healthy)

        # Terminate if agent is out of bounds
        torso_pose = data.site_xpos[self._agent_site_id]
        out_of_bounds_x = jp.abs(torso_pose[0]) > (self._arena_size + 2)
        out_of_bounds_y = jp.abs(torso_pose[1]) > (self._arena_size + 2)
        out_of_bounds   = jp.logical_or(out_of_bounds_x, out_of_bounds_y)
        reset_condition = jp.logical_or(not_healthy, out_of_bounds)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data, action, info) -> tuple[jax.Array, dict]:
        # Calculate the velocity of the agent towards the ball 
        agent_to_ball_direction = data.site_xpos[self._ball_site_id] - data.site_xpos[self._agent_site_id]
        agent_to_ball_direction = agent_to_ball_direction[:2]
        agent_to_ball_direction = agent_to_ball_direction / (jp.linalg.norm(agent_to_ball_direction) + 1e-8)
        agent_global_velocity   = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")[:2]
        agent_velocity_to_ball  = jp.dot(agent_global_velocity, agent_to_ball_direction)

        # Calculate the velocity of ball towards the goal
        ball_to_target_direction = data.site_xpos[self._target_site_id] - data.site_xpos[self._ball_site_id]
        ball_to_target_direction = ball_to_target_direction[:2]
        ball_to_target_direction = ball_to_target_direction / (jp.linalg.norm(ball_to_target_direction) + 1e-8)
        ball_global_velocity     = mjx_env.get_sensor_data(self._mj_model, data, "ball_global_linear_velocity")[:2]
        ball_velocity_to_target  = jp.dot(ball_global_velocity, ball_to_target_direction)

        # Phase/Gait reward
        foot_pos     = data.site_xpos[self._feet_site_id]
        feet_height  = foot_pos[..., -1]
        desired_feet_height = gait.get_rz(info["phase"], swing_height=self._max_foot_height)
        error        = jp.sum(jp.square(feet_height - desired_feet_height))
        gait_reward  = jp.exp(-error / 0.01)

        # Calculate when the ball is at the target
        ball_pos = data.site_xpos[self._ball_site_id]
        ball_reached_target = jp.linalg.norm(ball_pos[:2]) < 0.5

        # Task rewards
        ball_at_target_reward = jp.where(ball_reached_target, 5.0,0.0)
        ball_velocity_reward  = ball_velocity_to_target * self._ball_velocity_reward_weight

        # Locomotion rewards
        agent_velocity_reward = agent_velocity_to_ball * self._agent_velocity_reward_weight
        ball_velocity_reward  = ball_velocity_to_target * self._ball_velocity_reward_weight
        ctrl_cost             = self._agent_ctrl_cost_weight * jp.sum(jp.square(action))
        alive_reward          = self._agent_healthy_reward_weight
        gait_reward           = gait_reward * self._agent_phase_reward_weight

        locomotion_reward = agent_velocity_reward + alive_reward + ctrl_cost + gait_reward
        task_reward = ball_velocity_reward + ball_at_target_reward
        total_reward = (locomotion_reward + task_reward) * self.dt

        metrics = {
            "rewards": {
                "agent_to_ball_reward": agent_velocity_reward,
                "ctrl_cost": ctrl_cost,
                "alive_reward": alive_reward,
                "gait_reward": gait_reward,
                "ball_to_target_reward": ball_velocity_reward,
                "ball_at_target_reward": ball_at_target_reward
            },
            "task_metrics": {
                "task_completed" : jp.where(ball_reached_target, 1.0, 0.0)
            }

        }
        return total_reward, metrics

    def _calculate_obs(self, data: mjx.Data, info) -> dict[str,jp.ndarray]:
        local_linear_velocity    = mjx_env.get_sensor_data(self._mj_model, data, "local_linear_velocity")
        base_angular_velocity    = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity        = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions          = data.qpos[self._humanoid_joint_position_ids]
        joint_velocities         = data.qvel[self._humanoid_joint_velocity_ids]
        target_relative_position = mjx_env.get_sensor_data(self._mj_model, data, "target_relative_position")
        ball_relative_position   = mjx_env.get_sensor_data(self._mj_model, data, "ball_relative_position")
        ball_relative_linear_velocity     = mjx_env.get_sensor_data(self._mj_model, data, "ball_relative_linear_velocity")
        ball_relative_rotational_velocity = mjx_env.get_sensor_data(self._mj_model, data, "ball_relative_angular_velocity")
        phase             = info["phase"]
        phase_features    = jp.concatenate([jp.cos(phase), jp.sin(phase)])
        left_leg_contact  = mjx_env.get_sensor_data(self._mj_model, data, "humanoid_left_leg_ball_contact")
        right_leg_contact = mjx_env.get_sensor_data(self._mj_model, data, "humanoid_right_leg_ball_contact")

        actor_obs = jp.concatenate([
            local_linear_velocity,             # 3
            base_angular_velocity,             # 3
            projected_gravity,                 # 3
            joint_positions,                   # 21
            joint_velocities,                  # 21
            ball_relative_position,            # 3
            ball_relative_linear_velocity,     # 3
            ball_relative_rotational_velocity,
            target_relative_position,          # 3
            phase_features,                    # 4
            left_leg_contact > 0,              # 1
            right_leg_contact > 0              # 1
        ])

        critic_obs = jp.concatenate([
            actor_obs,            # 69
        ])

        return {
            "actor": actor_obs,  # 69
            "critic": critic_obs # 69
        }

    def _generate_ball_xy(self, agent_qpos, spawn_radius, rng, min_dist=2.0):
        agent_xy = agent_qpos[:2]

        def cond_func(state):
            ball_xy, _ = state
            return jp.linalg.norm(ball_xy - agent_xy) < min_dist

        # Sample a potential xy position for the ball
        def body_func(state):
            _, key = state
            key, subkey = jax.random.split(key)
            ball_xy = jax.random.uniform(
                subkey,
                (2,),
                minval=-spawn_radius,
                maxval=spawn_radius,
            )
            return ball_xy, key

        init_ball_xy = agent_xy
        ball_xy, rng = jax.lax.while_loop(cond_func, body_func, (init_ball_xy, rng))
        return ball_xy 

    def _reward_feet_phase(
        self,
        data: mjx.Data,
        phase: jax.Array,
    ) -> jax.Array:
        # Reward for tracking the desired foot height.
        foot_pos    = data.site_xpos[self._feet_site_id]
        feet_height = foot_pos[..., -1]
        desired_feet_height = gait.get_rz(phase, swing_height=self._max_foot_height)
        error       = jp.sum(jp.square(feet_height - desired_feet_height))
        reward      = jp.exp(-error / 0.01)
        return reward

    @property
    def observation_size(self) -> mjx_env.ObservationSize:
        return {
            "actor"  : 69,
            "critic" : 69,
        }

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self._mjx_model.nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

locomotion.register_environment('fetch_humanoid', FetchHumanoid, default_config)
