from typing import Any, Dict, Optional, Union
from mujoco_playground._src import mjx_env
from mujoco_playground import locomotion
from jax import numpy as jp
import jax
import mujoco
from mujoco import mjx
from ml_collections import config_dict

def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        # Sim options are set from options.json
        naconmax=80000,
        njmax=200,
        seed=0,
    )

class LongJumpHumanoid(mjx_env.MjxEnv):
    """ Environment to train the humanoid to long jump"""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        config_overrides = None,
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/longjump_humanoid/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._jumpline_pose           = self._mj_model.geom("jump_line").pos
        self._humanoid_site_id        = self._mj_model.site("humanoid").id
        self._humanoid_healthy_height = 1.0
        self._humanoid_start_pose     = self._mj_model.qpos0

        # Reward weights
        self._velocity_reward_weight          = 0.10
        self._jump_height_reward_weight       = 0.5
        self._jump_distance_reward_weight     = 9.0
        self._final_jump_length_reward_weight = 30.0

        humanoid_body_ids    = []
        humanoid_joint_names = []

        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "humanoid" in joint_name and "root" not in joint_name:
                humanoid_joint_names.append(joint_name)

        for body_id in range(self._mj_model.nbody):
            body_name = self._mj_model.body(body_id).name
            if "humanoid" in body_name:
                humanoid_body_ids.append(body_id)

        self._humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_body_ids           = jp.array(humanoid_body_ids)

    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2 = jax.random.split(rng, 3)

        qpos = self._mj_model.qpos0 + jax.random.uniform(rng1, (self._mj_model.nq,), minval=0.01, maxval=0.01)
        qvel = jax.random.uniform(rng2, (self._mj_model.nv,), minval=0.01, maxval=0.01)

        data = mjx_env.make_data(
            self.mj_model,
            qpos     = qpos,
            qvel     = qvel,
            impl     = self.mjx_model.impl.value,
            njmax    = self._config.njmax,
            naconmax = self._config.naconmax,
        )
        data = mjx.forward(self.mjx_model, data)

        reward, done, zero = jp.zeros(3)
        obs     = self._calculate_obs(data)
        info    = {"rng": rng}
        metrics = {
            "rewards": {
                "velocity_reward"          : zero,
                "jump_height_reward"       : zero,
                "jump_distance_reward"     : zero,
                "final_jump_length_reward" : zero,
            },
            "task_metrics": {
                "final_jump_length": zero,
            },
        }
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        data   = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)
        obs    = self._calculate_obs(data)
        done   = self._calculate_done(data)
        rewards, metrics = self._calculate_reward(data)
        return mjx_env.State(data, obs, rewards, done, metrics, state.info)

    def _calculate_done(self, data: mjx.Data) -> jax.Array:
        agent_pose = data.site_xpos[self._humanoid_site_id]

        # Check the floor and sand contact sensors (will return the pose of the contact or [0,0,0] if none detected)
        floor_contact = mjx_env.get_sensor_data(self._mj_model, data, "floor_humanoid_contact")
        sand_contact  = mjx_env.get_sensor_data(self._mj_model, data, "sand_humanoid_contact")

        floor_contact_past_jumpline = floor_contact[0] > self._jumpline_pose[0]
        sand_contact_past_jumpline  = sand_contact[0] > self._jumpline_pose[0]
        landed_over_jumpline = jp.logical_or(floor_contact_past_jumpline, sand_contact_past_jumpline)

        # Terminate if agent's height falls below threshold before jumping
        fallen = agent_pose[2] < self._humanoid_healthy_height
        fallen_before_jumpline = jp.logical_and(fallen, agent_pose[0] < self._jumpline_pose[0])

        reset_condition = jp.logical_or(fallen_before_jumpline, landed_over_jumpline)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data) -> jax.Array:
        agent_pose = data.site_xpos[self._humanoid_site_id]

        # Jump height reward, measured when past the jump line
        past_jumpline = agent_pose[0] > self._jumpline_pose[0]
        humanoid_height = agent_pose[2] - self._humanoid_start_pose[2]

        # humanoid_height = agent_pose[2]
        jump_height   = jp.where(past_jumpline, humanoid_height, 0.0)
        jump_height_reward = jump_height * self._jump_height_reward_weight

        # Check the floor and sand contact sensors (will return the pose of the contact or [0,0,0] if none detected)
        floor_contact = mjx_env.get_sensor_data(self._mj_model, data, "floor_humanoid_contact")
        sand_contact  = mjx_env.get_sensor_data(self._mj_model, data, "sand_humanoid_contact")

        # Measure the jump distance over time and give a reward
        jump_distance = agent_pose[0] - self._jumpline_pose[0]
        jump_distance = jp.where(past_jumpline, jump_distance, 0.0)
        jump_distance_reward = jump_distance * self._jump_distance_reward_weight

        # Measure the final jump distance on first contact
        final_jump_distance = jp.maximum(sand_contact[0], floor_contact[0]) - self._jumpline_pose[0]
        final_jump_distance = jp.maximum(final_jump_distance,0.0)
        final_jump_length_reward = final_jump_distance * self._final_jump_length_reward_weight

        # Reward a fast run up
        velocity = mjx_env.get_sensor_data(self._mj_model, data, "humanoid_global_linvel")
        velocity_reward = velocity[0] * self._velocity_reward_weight

        total_rewards = (
            + velocity_reward
            + jump_height_reward
            + jump_distance_reward
            + final_jump_length_reward
        ) * self.dt

        metrics = {
            "rewards": {
                "velocity_reward"          : velocity_reward * self.dt,
                "jump_height_reward"       : jump_height_reward * self.dt,
                "jump_distance_reward"     : jump_distance_reward * self.dt,
                "final_jump_length_reward" : final_jump_length_reward * self.dt,
            },
            "task_metrics": {
                "final_jump_length": final_jump_distance,
            },
        }

        return total_rewards, metrics

    def _calculate_obs(self, data: mjx.Data) -> dict[str, jp.ndarray]:
        local_linear_velocity  = mjx_env.get_sensor_data(self._mj_model, data, "local_linear_velocity")
        local_angular_velocity = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity      = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions        = data.qpos[self._humanoid_joint_position_ids]
        joint_velocities       = data.qvel[self._humanoid_joint_velocity_ids]

        agent_body_inertia     = data.cinert[self._humanoid_body_ids].ravel()
        agent_body_velocities  = data.cvel[self._humanoid_body_ids].ravel()
        agent_pos  = data.site_xpos[self._humanoid_site_id]
        distance_to_jumpline = jp.array([self._jumpline_pose[0] - agent_pos[0]])

        foot_contacts = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_left_foot_floor_contact"),
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_right_foot_floor_contact"),
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_left_foot_sand_contact"),
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_right_foot_sand_contact"),
        ]) > 0

        actor_obs = jp.concatenate([
            local_linear_velocity,    # 3
            local_angular_velocity,   # 3
            projected_gravity,        # 3
            joint_positions,          # 21
            joint_velocities,         # 21
            distance_to_jumpline,     # 1
            foot_contacts,            # 4
        ])
        critic_obs = jp.concatenate([
            actor_obs,                # 56
            agent_body_inertia,       # 160
            agent_body_velocities,    # 96
            # agent_actuator_forces,    # 27
        ])

        return  {
            "actor"  : actor_obs,
            "critic" : critic_obs
        }

    @property
    def observation_size(self) -> mjx_env.ObservationSize:
        return {
            "actor"  : 56,
            "critic" : 312,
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

locomotion.register_environment('longjump_humanoid', LongJumpHumanoid, default_config)
