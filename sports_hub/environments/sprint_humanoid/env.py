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
        naconmax=50000,
        njmax=200,
        seed=0,
    )

class SprintHumanoid(mjx_env.MjxEnv):
    """ Environment to train the Humanoid to sprint"""

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/sprint_humanoid/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._reset_noise_scale    = 0.01
        self._agent_healthy_height = 0.80
        self._agent_site_index     = self._mj_model.site("humanoid").id
        self._root_body_index      = self._mj_model.body("humanoid").id
        self._start_pose           = jp.asarray(self._mj_model.qpos0)

        # Reward weights
        self._agent_velocity_reward_weight = 1.5
        self._agent_healthy_reward_weight  = 1
        self._agent_ctrl_cost_weight       = -0.01
        self._agent_lane_cost_weight       = -5.00

        agent_qpos_ids = []
        agent_qvel_ids = []

        curr_qpos_idx = 0
        curr_qvel_idx = 0

        # Loop through each joint in the world model
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name

            # Check if joint is a root joint
            if "root" in joint_name:
                if "humanoid" in joint_name:
                    agent_qpos_ids.extend(range(curr_qpos_idx, curr_qpos_idx + 7))
                    agent_qvel_ids.extend(range(curr_qvel_idx, curr_qvel_idx + 6))

                # Increment the index counters (7DOF, 3 positional, 4 rotational)
                curr_qpos_idx += 7
                curr_qvel_idx += 6

            # Include only joints starting with the agent prefix
            else:
                if "humanoid" in joint_name:
                    agent_qpos_ids.append(curr_qpos_idx)
                    agent_qvel_ids.append(curr_qvel_idx)
                curr_qpos_idx += 1
                curr_qvel_idx += 1

        # Convert the lists to JAX arrays
        self._agent_qpos_ids = jp.array(agent_qpos_ids)
        self._agent_qvel_ids = jp.array(agent_qvel_ids)

    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # Create initial joint position and velocities with added noise
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self._start_pose + jax.random.uniform(rng1, (self._mj_model.nq,), minval=low, maxval=hi)
        qvel = jax.random.uniform(rng2, (self._mj_model.nv,), minval=low, maxval=hi)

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
            "step_metrics": {"forward_velocity": zero},
        }
        return mjx_env.State(data, obs, reward, done, metrics, info)


    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        data     = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)
        obs      = self._calculate_obs(data)
        done     = self._calculate_done(data)
        forward_velocity = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")[0]
        reward, rewards  = self._calculate_reward(data, action, forward_velocity)
        metrics = {
            "rewards": rewards,
            "step_metrics": {"forward_velocity": forward_velocity},
        }
        return mjx_env.State(data, obs, reward, done, metrics, state.info)

    def _calculate_done(self, data: mjx.Data) -> jax.Array:
        torso_height    = data.site_xpos[self._agent_site_index, 2]
        root_up_z       = data.xmat[self._root_body_index].ravel()[8] # Root +Z projected onto world +Z
        healthy         = torso_height > self._agent_healthy_height
        upright         = root_up_z >= 0.7
        reset_condition = jp.logical_not(healthy & upright)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data, action, forward_velocity) -> tuple[jax.Array, dict]:
        velocity_reward  = forward_velocity * self._agent_velocity_reward_weight
        lane_offset      = data.site_xpos[self._agent_site_index, 1]
        ctrl_cost        = self._agent_ctrl_cost_weight * jp.sum(jp.square(action))
        alive_reward     = self._agent_healthy_reward_weight
        lane_cost        = self._agent_lane_cost_weight * (lane_offset / 0.5) ** 4
        total_reward     = (velocity_reward + ctrl_cost + alive_reward + lane_cost) * self.dt
        rewards = {
            "velocity_reward" : velocity_reward * self.dt,
            "alive_reward"    : alive_reward * self.dt,
            "ctrl_cost"       : ctrl_cost * self.dt,
            "lane_cost"       : lane_cost * self.dt,
        }
        return total_reward, rewards

    def _calculate_obs(self, data: mjx.Data) -> dict[str, jp.ndarray]:
        local_linear_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_linear_velocity")
        base_angular_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions   = data.qpos[self._agent_qpos_ids[7:]]
        joint_velocities  = data.qvel[self._agent_qvel_ids[6:]]
        lane_offset       = data.site_xpos[self._agent_site_index, 1]
        lane_position     = jp.clip(lane_offset, -0.5, 0.5) # Lanes are 1m wide

        actor_obs = jp.concatenate([
            local_linear_vel,          # 3
            base_angular_vel,          # 3
            projected_gravity,         # 3
            joint_positions,           # 21
            joint_velocities,          # 21
            jp.array([lane_position]), # 1
        ])

        height          = data.qpos[self._agent_qpos_ids[2]]
        foot_contacts   = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_left_foot_track_contact"),
            mjx_env.get_sensor_data(self._mj_model, data, "humanoid_right_foot_track_contact"),
        ]) > 0

        critic_obs = jp.concatenate([
            actor_obs,          # 52
            jp.array([height]), # 1
            foot_contacts,      # 2
        ])
        return {
            "actor" : actor_obs,
            "critic": critic_obs,
        }

    @property
    def observation_size(self) -> dict[str, int]:
        return {
            "actor"  : 52,
            "critic" : 55,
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

locomotion.register_environment('sprint_humanoid', SprintHumanoid, default_config)
