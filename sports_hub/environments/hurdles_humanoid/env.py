from typing import Any, Optional, Union
from mujoco_playground._src import mjx_env
from mujoco_playground import locomotion
from jax import Array, numpy as jp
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

class HurdlesHumanoid(mjx_env.MjxEnv):
    """ Environment to train the humanoid to hurdle"""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        config_overrides = None
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/hurdles_humanoid/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._reset_noise_scale       = 0.01
        self._last_hurdle_pos         = jp.array([50,0,0])
        self._humanoid_site_id        = self._mj_model.site("humanoid").id
        self._humanoid_healthy_height = 1.0

        # Reward weights
        self._velocity_reward_weight = 2.50
        self._healthy_reward_weight  = 4
        self._collision_cost_weight  = -5.0
        self._ctrl_cost_weight       = -0.1

        humanoid_joint_names       = []
        humanoid_body_ids = []
        humanoid_rangefinder_ids  = []
        humanoid_rangefinder_names = []

        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "humanoid" in joint_name and "root" not in joint_name:
                humanoid_joint_names.append(joint_name)

        for sensor_id in range(self._mj_model.nsensor):
            name = self._mj_model.sensor(sensor_id).name
            if name.startswith("humanoid_ray_"):
                humanoid_rangefinder_names.append(name)

        for body_id in range(self._mj_model.nbody):
            body_name = self._mj_model.body(body_id).name
            if "humanoid" in body_name:
                humanoid_body_ids.append(body_id)

        self._humanoid_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, humanoid_joint_names)
        self._humanoid_root_pos_ids       = mjx_env.get_qpos_ids(self._mj_model, ["humanoid_root"])
        self._humanoid_root_vel_ids       = mjx_env.get_qvel_ids(self._mj_model, ["humanoid_root"])
        self._humanoid_body_ids           = jp.array(humanoid_body_ids)
        self._humanoid_rangefinder_ids    = jp.array(humanoid_rangefinder_ids)
        self._humanoid_rangefinder_names  = humanoid_rangefinder_names

        self._humanoid_qfrc_actuator_ids = jp.concatenate([
            self._humanoid_root_vel_ids,        # 6 floating-base DOFs
            self._humanoid_joint_velocity_ids,  # 21 hinge DOFs
        ])

    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # Create initial joint position and velocities with added noise
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos    = self._mj_model.qpos0 + jax.random.uniform(rng1, (self._mj_model.nq,), minval=low, maxval=hi)
        qvel    = jax.random.uniform(rng2, (self._mj_model.nv,), minval=low, maxval=hi)

        data = mjx_env.make_data(
            self.mj_model,
            qpos    = qpos,
            qvel    = qvel,
            impl    = self.mjx_model.impl.value,
            njmax   = self._config.njmax,
            naconmax = self._config.naconmax,
        )
        data = mjx.forward(self.mjx_model, data)

        reward, done, zero = jp.zeros(3)
        obs     = self._calculate_obs(data)
        info    = {"rng": rng}
        metrics = {
            "rewards": {
                "velocity_reward" : zero,
                "healthy_reward"  : zero,
                "collision_cost"  : zero,
                "ctrl_cost"       : zero,
            },
            "task_metrics": {
                "forward_velocity": zero,
                "task_completed"  : zero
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
        healthy_height  = torso_height >= self._humanoid_healthy_height - 0.2
        reset_condition = jp.logical_not(healthy_height)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data, action) -> tuple[jax.Array, dict]:
        forward_velocity = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")[0]
        velocity_reward  = forward_velocity * self._velocity_reward_weight
        ctrl_cost        = self._ctrl_cost_weight * jp.sum(jp.square(action))
        healthy          = data.site_xpos[self._humanoid_site_id, 2] > self._humanoid_healthy_height
        healthy_reward   = jp.where(
            healthy,
            self._healthy_reward_weight,
            -self._healthy_reward_weight,
        )

        # Check if humanoid has made contact with a hurdle
        hurdle_contact = mjx_env.get_sensor_data(self._mj_model, data, "humanoid_hurdle_contact")
        collision_cost = jp.where(hurdle_contact[0], self._collision_cost_weight, 0.0)

        total_reward = (velocity_reward + ctrl_cost + healthy_reward + collision_cost) * self.dt
        task_completed = data.qpos[self._humanoid_root_pos_ids[0]] > self._last_hurdle_pos[0] + 1

        metrics = {
            "rewards": {
                "velocity_reward" : velocity_reward * self.dt,
                "healthy_reward"  : healthy_reward * self.dt,
                "ctrl_cost"       : ctrl_cost * self.dt,
                "collision_cost"  : collision_cost * self.dt
            },
            "task_metrics": {
                "forward_velocity": forward_velocity,
                "task_completed"  : jp.where(task_completed, 1.0, 0.0)
            }
        }
        return total_reward, metrics

    def _calculate_obs(self, data: mjx.Data) -> dict[str, jp.ndarray]:
        global_linear_vel = mjx_env.get_sensor_data(self._mj_model, data, "global_linear_velocity")
        base_angular_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions   = data.qpos[self._humanoid_joint_position_ids]
        joint_velocities  = data.qvel[self._humanoid_joint_velocity_ids]
        ray_readings = jp.concatenate([
            mjx_env.get_sensor_data(self._mj_model, data, name)
            for name in self._humanoid_rangefinder_names
            if name.startswith("humanoid_ray")
        ])
        ranges = jp.where(ray_readings == -1.0, 1.0, jp.minimum(ray_readings / 5.0, 1.0))

        actor_obs = jp.concatenate([
            global_linear_vel, # 3
            base_angular_vel,  # 3
            projected_gravity, # 3
            joint_positions,   # 21
            joint_velocities,  # 21
            ranges,            # 30
        ])

        root_pose             = data.qpos[self._humanoid_root_pos_ids][2:]
        root_angular_velocity = data.qvel[self._humanoid_root_vel_ids][3:]
        body_inertia          = data.cinert[self._humanoid_body_ids].ravel()
        body_velocities       = data.cvel[self._humanoid_body_ids].ravel()
        actuator_forces       = data.qfrc_actuator[self._humanoid_qfrc_actuator_ids]
        external_body_forces  = jp.clip(data.cfrc_ext[self._humanoid_body_ids].ravel(), -1.0, 1.0)

        critic_obs = jp.concatenate([
            actor_obs,             # 81
            root_pose,             # 5
            root_angular_velocity, # 3
            body_inertia,          # 160
            body_velocities,       # 96
            actuator_forces,       # 27
            external_body_forces,  # 96
        ])

        return {
            "actor"  : actor_obs,
            "critic" : critic_obs,
        }

    @property
    def observation_size(self) -> mjx_env.ObservationSize:
        return {
            "actor"  : 81,
            "critic" : 468,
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

locomotion.register_environment('hurdles_humanoid', HurdlesHumanoid, default_config)
