from pathlib import Path

import mujoco
from jax import numpy as jp
from mujoco import mjx
from mujoco_playground._src import mjx_env
import jax
from typing import Tuple
from sports_hub.ppo.inference import load_actor
from sports_hub.ppo.normalise import normalise_obs

# Environment to help the inference engine construct observation and evaluate the state for a control policy
class SprintHumanoid_Play:
    def __init__(self):
        self._xml_path  = "sports_hub/environments/sprint_humanoid/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self.sim_dt     = 0.005
        self.ctrl_dt    = 0.02
        self._mj_model.opt.timestep = self.sim_dt
        self.skipped_frames = self.ctrl_dt / self.sim_dt

        # prepare the trained policy for inference
        checkpoint_path = Path(__file__).resolve().parents[2] / "models" / "sprint_humanoid" / "model"
        self.actor, self.actor_params, self.normaliser_params = load_actor(checkpoint_path, self._mj_model.nu)

        # Environment constants
        self._reset_noise_scale    = 0.01
        self._agent_healthy_height = 0.3
        self._agent_site_id        = self._mj_model.site("humanoid").id
        self._start_pose           = jp.asarray(self._mj_model.qpos0)
        finish_line                = self._mj_model.geom("finish_line")
        self._finish_reset_x       = finish_line.pos[0] + finish_line.size[0] + 1.0

        agent_qpos_ids = []
        agent_qvel_ids = []

        curr_qpos_id = 0
        curr_qvel_id = 0

        # Loop through each joint in the world model
        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name

            # Check if joint is a root joint
            if "root" in joint_name:
                if "humanoid" in joint_name:
                    agent_qpos_ids.extend(range(curr_qpos_id, curr_qpos_id + 7))
                    agent_qvel_ids.extend(range(curr_qvel_id, curr_qvel_id + 6))

                # Increment the id counters (7DOF, 3 positional, 4 rotational)
                curr_qpos_id += 7
                curr_qvel_id += 6

            # Include only joints starting with the agent prefix
            else:
                if "humanoid" in joint_name:
                    agent_qpos_ids.append(curr_qpos_id)
                    agent_qvel_ids.append(curr_qvel_id)
                curr_qpos_id += 1
                curr_qvel_id += 1

        # Pre compute the indices of all joints before training
        self._agent_qpos_ids = jp.array(agent_qpos_ids)
        self._agent_qvel_ids = jp.array(agent_qvel_ids)
        self._unhealthy_ticks = jp.array(1)

    # Resets the environment to an initial state.
    def reset(self, data: mujoco.MjData, rng: jax.Array) -> Tuple[mujoco.MjData, jax.Array]:
        rng, rng1, rng2 = jax.random.split(rng, 3)

        # Reset agent joint position
        low, hi = -self._reset_noise_scale, self._reset_noise_scale
        qpos = self._start_pose + jax.random.uniform(rng1, (self._mj_model.nq,), minval=low, maxval=hi)
        qvel = jax.random.uniform(rng2, (self._mj_model.nv,), minval=low, maxval=hi)

        data.qpos[self._agent_qpos_ids] = qpos
        data.qvel[self._agent_qvel_ids] = qvel
        data.ctrl[:] = 0.0
        data.qacc_warmstart[self._agent_qvel_ids] = 0.0
        data.qfrc_actuator[self._agent_qvel_ids] = 0.0
        return data, rng

    def step(self, model, data:mujoco.MjData, rng):
        next_rng, rng = jax.random.split(rng, 2)

        mjx_data = mjx.put_data(model, data, impl="jax")
        done     = self.calculate_termination(mjx_data)
        obs      = self.calculate_obs(mjx_data)

        normalised_obs = normalise_obs(obs,self.normaliser_params)
        actions = self.actor.apply(self.actor_params, normalised_obs)
        actions = self.preprocess_actions(actions)
        data.ctrl = actions

        # Step the environment 
        for frame in range(int(self.skipped_frames)):
            mujoco.mj_step(model, data)

        if done:
            data, rng = self.reset(data, rng)

        return model, data, next_rng 

    def preprocess_actions(self, actions) -> jp.ndarray:
        return jp.tanh(actions)

    def calculate_termination(self, data: mjx.Data):
        # Reset the agent if the height of it's torso is to low over a period of time (ticks)
        torso_height   = data.site_xpos[self._agent_site_id][2]
        healthy_height = torso_height > self._agent_healthy_height
        unhealthy      = jp.logical_not(healthy_height)

        # Use a tick system to keep track of how long the agent has been in an unhealthy state for
        new_unhealthy_ticks   = jp.where(unhealthy, self._unhealthy_ticks + 1, self._unhealthy_ticks)
        self._unhealthy_ticks = new_unhealthy_ticks

        torso_distance  = data.site_xpos[self._agent_site_id][0]
        finished_sprint = torso_distance > self._finish_reset_x

        reset_due_to_unhealthy = self._unhealthy_ticks > 80
        self._unhealthy_ticks  = jp.where(reset_due_to_unhealthy, 1, self._unhealthy_ticks)
        return finished_sprint or reset_due_to_unhealthy

    def calculate_obs(self, data: mjx.Data) -> jp.ndarray:
        local_linear_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_linear_velocity")
        base_angular_vel  = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions   = data.qpos[self._agent_qpos_ids[7:]]
        joint_velocities  = data.qvel[self._agent_qvel_ids[6:]]
        lane_offset       = data.site_xpos[self._agent_site_id, 1]
        lane_position     = jp.clip(lane_offset, -0.5, 0.5)

        return jp.concatenate([
            local_linear_vel,          # 3
            base_angular_vel,          # 3
            projected_gravity,         # 3
            joint_positions,           # 21
            joint_velocities,          # 21
            jp.array([lane_position]), # 1
        ])

    @property
    def mj_model(self):
        return self._mj_model
