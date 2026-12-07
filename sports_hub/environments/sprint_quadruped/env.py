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
        naconmax=40000,
        njmax=200,
        seed=0,
    )

class SprintQuadruped(mjx_env.MjxEnv):
    """ Environment to train the quadruped to sprint"""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        config_overrides = None
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/sprint_quadruped/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._reset_noise_scale   = 0.1
        self._agent_healthy_angle = 0.8
        self._agent_site_id       = self._mj_model.site("quadruped").id
        self._start_pose          = self._mj_model.keyframe("init").qpos

        # Reward weights
        self._velocity_reward_weight = 2.50
        self._healthy_reward_weight  = 1
        self._ctrl_cost_weight       = -0.5
        self._lane_cost_weight       = -3.0

        quadruped_joint_names = []
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "quadruped" in joint_name and "root" not in joint_name:
                quadruped_joint_names.append(joint_name)

        print(quadruped_joint_names)

        self._quadruped_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, quadruped_joint_names)
        self._quadruped_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, quadruped_joint_names)
        jax.debug.print("yooo {}",self._quadruped_joint_position_ids)

    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, qpos_key, qvel_key = jax.random.split(rng, 3)
        # Create initial joint position and velocities with added noise

        low, high = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self._start_pose + jax.random.uniform(qpos_key, (self._mj_model.nq,), minval=low, maxval=high)
        qvel = jax.random.uniform(qvel_key, (self._mj_model.nv,), minval=low, maxval=high)

        # root_quat = qpos[3:7]
        # qpos = qpos.at[3:7].set(root_quat / jp.linalg.norm(root_quat))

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
                "lane_cost"       : zero,
            },
            "task_metrics": {
                "forward_velocity": zero
            },
        }
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        ctrl_range = self._mj_model.actuator_ctrlrange
        controls   = action * jp.where(action >= 0.0, ctrl_range[:, 1], -ctrl_range[:, 0])

        data = mjx_env.step(self.mjx_model, state.data, controls, self.n_substeps)
        obs  = self._calculate_obs(data)
        done = self._calculate_done(data)
        reward, metrics = self._calculate_reward(data, action)
        return mjx_env.State(data, obs, reward, done, metrics, state.info)

    def _calculate_done(self, data: mjx.Data) -> jax.Array:
        # Terminate if the angle of the quadruped is too far relative to the z-axis
        torso_angle     = jp.ravel(data.site_xmat[self._agent_site_id])[8]
        healthy         = torso_angle > self._agent_healthy_angle
        reset_condition = jp.logical_not(healthy)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data, action) -> tuple[jax.Array, dict]:
        forward_velocity = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")[0]
        velocity_reward  = forward_velocity * self._velocity_reward_weight
        ctrl_cost        = self._ctrl_cost_weight * jp.sum(jp.square(action))
        alive_reward     = self._healthy_reward_weight
        lane_offset      = data.site_xpos[self._agent_site_id, 1]
        lane_cost        = self._lane_cost_weight * (lane_offset / 1.0) ** 4
        total_reward     = (velocity_reward + ctrl_cost + alive_reward + lane_cost) * self.dt

        metrics = {
            "rewards": {
                "velocity_reward" : velocity_reward * self.dt,
                "alive_reward"    : alive_reward* self.dt,
                "ctrl_cost"       : ctrl_cost * self.dt,
                "lane_cost"       : lane_cost * self.dt,
            },
            "task_metrics": {
                "forward_velocity": forward_velocity,
            }
        }
        return total_reward, metrics

    def _calculate_obs(self, data: mjx.Data) -> dict[str, jp.ndarray]:
        local_linear_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_linear_velocity")
        base_angular_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions   = data.qpos[self._quadruped_joint_position_ids]
        joint_velocities  = data.qvel[self._quadruped_joint_velocity_ids]
        lane_offset       = data.site_xpos[self._agent_site_id, 1]
        lane_position     = jp.clip(lane_offset, -1.0, 1.0)

        actor_obs = jp.concatenate([
            local_linear_vel,          # 3
            base_angular_vel,          # 3
            projected_gravity,         # 3
            joint_positions,           # 16
            joint_velocities,          # 16
            jp.array([lane_position]), # 1
        ])

        critic_obs = actor_obs
        return {
            "actor"  : actor_obs,
            "critic" : critic_obs,
        }

    @property
    def observation_size(self) -> mjx_env.ObservationSize:
        return {
            "actor"  : 42,
            "critic" : 42,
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

locomotion.register_environment('sprint_quadruped', SprintQuadruped, default_config)

