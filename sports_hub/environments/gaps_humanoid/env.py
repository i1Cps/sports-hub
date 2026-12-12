from typing import Any, Optional, Union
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
        naconmax=40000,
        njmax=200,
        seed=0,
    )

class GapsHumanoid(mjx_env.MjxEnv):
    """ Environment to train the humanoid to traverse a platform of gaps"""

    def __init__(
        self, 
        config: config_dict.ConfigDict,
        config_overrides = None,
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/gaps_humanoid/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._reset_noise_scale       = 0.01
        self._humanoid_healthy_height = 1.0
        self._humanoid_healthy_angle  = 0.0
        self._humanoid_site_id        = self._mj_model.site("humanoid").id
        self._last_platform_pos    = jp.array([50,0,0])

        # Reward weights
        self._velocity_reward_weight = 2.50
        self._healthy_reward_weight  = 2
        self._ctrl_cost_weight       = -0.1

        humanoid_joint_names       = []
        humanoid_body_ids          = []
        humanoid_qfrc_actuator_ids = []
        humanoid_rangefinder_names = []

        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "humanoid" in joint_name and "root" not in joint_name:
                humanoid_joint_names.append(joint_name)

        for body_id in range(self._mj_model.nbody):
            if self._mj_model.body(body_id).name.startswith("humanoid"):
                humanoid_body_ids.append(body_id)

        for sensor_id in range(self._mj_model.nsensor):
            name = self._mj_model.sensor(sensor_id).name
            if name.startswith("humanoid_ray_"):
                humanoid_rangefinder_names.append(name)

        self._humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_body_ids           = jp.array(humanoid_body_ids)
        self._humanoid_rangefinder_names  = humanoid_rangefinder_names
        self._humanoid_root_qpos_id       = self._mj_model.joint("humanoid_root").qposadr[0]

        for dof_id in range(self._mj_model.nv):
            if dof_id in self._humanoid_joint_velocity_ids:
                humanoid_qfrc_actuator_ids.append(dof_id)
        self._humanoid_qfrc_actuator_ids = jp.array(humanoid_qfrc_actuator_ids)

    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2, rng3 = jax.random.split(rng, 4)

        # Create initial joint position and velocities with added noise
        low, hi    = -self._reset_noise_scale, self._reset_noise_scale
        qpos       = self._mj_model.qpos0 + jax.random.uniform(rng1, (self._mj_model.nq,), minval=low, maxval=hi)
        humanoid_y = jax.random.uniform(rng2, (), minval=-3,maxval=3)
        qpos       = qpos.at[self._humanoid_root_qpos_id + 1].set(humanoid_y)
        qvel       = jax.random.uniform(rng3, (self._mj_model.nv,), minval=low, maxval=hi)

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
                "velocity_reward" : zero,
                "alive_reward"    : zero,
                "ctrl_cost"       : zero,
            },
            "task_metrics": {
                "forward_velocity": zero,
                "task_completed": zero
            },
        }
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        data   = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)
        obs    = self._calculate_obs(data)
        done   = self._calculate_done(data)
        total_reward, metrics = self._calculate_reward(data, action)
        return mjx_env.State(data, obs, total_reward, done, metrics, state.info)

    def _calculate_done(self, data: mjx.Data) -> jax.Array:
        torso_height    = data.site_xpos[self._humanoid_site_id][2]
        torso_up_z      = data.site_xmat[self._humanoid_site_id].ravel()[8]
        healthy_height  = torso_height >= self._humanoid_healthy_height
        healthy_upright = torso_up_z  >= self._humanoid_healthy_angle
        healthy         = jp.logical_and(healthy_height, healthy_upright)
        reset_condition = jp.logical_not(healthy)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data, action) -> tuple[jax.Array, dict]:
        forward_velocity = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")[0]
        velocity_reward  = forward_velocity * self._velocity_reward_weight
        ctrl_cost        = self._ctrl_cost_weight * jp.sum(jp.square(action))
        alive_reward     = self._healthy_reward_weight
        total_reward     = (velocity_reward + ctrl_cost + alive_reward) * self.dt
        task_completed   = data.site_xpos[self._humanoid_site_id, 0] > self._last_platform_pos[0]

        metrics = {
            "rewards": {
                "velocity_reward" : velocity_reward * self.dt,
                "alive_reward"    : alive_reward * self.dt,
                "ctrl_cost"       : ctrl_cost * self.dt,
            },
            "task_metrics": {
                "forward_velocity": forward_velocity,
                "task_completed"  : jp.where(task_completed, 1.0, 0.0)
            }
        }
        return total_reward, metrics

    def _calculate_obs(self, data: mjx.Data) -> dict[str,jp.ndarray]:
        global_linear_vel = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")
        base_angular_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions   = data.qpos[self._humanoid_joint_position_ids]
        joint_velocities  = data.qvel[self._humanoid_joint_velocity_ids]
        body_inertia      = data.cinert[self._humanoid_body_ids].ravel()
        body_velocities   = data.cvel[self._humanoid_body_ids].ravel()
        actuator_forces   = data.qfrc_actuator[self._humanoid_qfrc_actuator_ids]
        ray_readings = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, name)
            for name in self._humanoid_rangefinder_names
            if name.startswith("humanoid_ray")
        ])
        ranges = jp.where(ray_readings == -1.0, 1.0, jp.tanh(ray_readings))


        actor_obs = jp.concatenate(
            [
                global_linear_vel,  # 3
                base_angular_vel,   # 3
                projected_gravity,  # 3
                joint_positions,    # 21
                joint_velocities,   # 21
                ranges,             # 20
            ]
        )
        height        = data.site_xpos[self._humanoid_site_id, 2]
        foot_contacts = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_left_foot_platform_contact"),
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_right_foot_platform_contact"),
        ]) > 0

        critic_obs = jp.concatenate([
            actor_obs,          # 71
            body_inertia,       # 160
            body_velocities,    # 96
            actuator_forces,    # 21
            foot_contacts,      # 2
            jp.array([height]), # 1
        ])

        return {
            "actor"  : actor_obs,
            "critic" : critic_obs,
        }

    @property
    def observation_size(self) -> mjx_env.ObservationSize:
        return {
            "actor"  : 71,
            "critic" : 351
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

locomotion.register_environment('gaps_humanoid', GapsHumanoid, default_config)
