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
        naconmax=100000,
        njmax=200,
        seed=14,
    )

class FetchQuadruped(mjx_env.MjxEnv):
    """Environment to train the quadruped to fetch ball"""

    def __init__(
        self,
        config: config_dict.ConfigDict,
        config_overrides = None
    ):

        super().__init__(config, config_overrides)
        self._xml_path  = "sports_hub/environments/fetch_quadruped/model.xml"
        self._mj_model  = mujoco.MjModel.from_xml_path(self._xml_path)
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)

        # Environment constants
        self._quadruped_site_id = self._mj_model.site("quadruped").id
        self._ball_site_id      = self._mj_model.site("ball").id
        self._target_site_id    = self._mj_model.site("target").id
        self._target_radius     = self._mj_model.site("target_threshold").size[0]
        self._start_pose        = self._mj_model.keyframe("init").qpos
        self._arena_size        = self._mj_model.geom("wall_px").size[1] - 2  # 15
        self._quadruped_healthy_angle = 0.34

        # Reward weights
        self._quadruped_healthy_reward_weight  = 1.0
        self._quadruped_ctrl_cost_weight       = -0.5
        self._quadruped_velocity_reward_weight = 1.25
        # Without this cost, the quadruped will kill itself if it power kicks the ball past the target
        self._quadruped_termination_cost_weight = -100.0
        self._ball_velocity_reward_weight      = 2.5

        quadruped_joint_names = []

        for joint_id in range(self._mj_model.njnt):
            joint_name = self._mj_model.joint(joint_id).name
            if "quadruped" in joint_name and "root" not in joint_name:
                quadruped_joint_names.append(joint_name)

        self._quadruped_joint_position_ids = mjx_env.get_qpos_ids(self._mj_model, quadruped_joint_names)
        self._quadruped_root_position_ids  = mjx_env.get_qpos_ids(self._mj_model, ["quadruped_root"])
        self._ball_root_position_ids       = mjx_env.get_qpos_ids(self._mj_model, ["ball_root"])

        self._quadruped_joint_velocity_ids = mjx_env.get_qvel_ids(self._mj_model, quadruped_joint_names)
        self._quadruped_root_velocity_ids  = mjx_env.get_qvel_ids(self._mj_model, ["quadruped_root"])
        self._ball_root_velocity_ids       = mjx_env.get_qvel_ids(self._mj_model, ["ball_root"])


    # Resets the environment to an initial state.
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, rng1, rng2, rng3, rng4, rng5, rng6 = jax.random.split(rng, 7)

        padding = 2
        spawn_radius = self._arena_size - padding

        # Generate random pose for quadruped
        quadruped_root_z      = self._start_pose[self._quadruped_root_position_ids][2]
        quadruped_root_xy     = jax.random.uniform(rng1, (2,), minval=-spawn_radius, maxval=spawn_radius)
        azimuth              = jax.random.uniform(rng2, (1,), minval=0, maxval=2 * jp.pi)[0]
        quadruped_orientation = jp.array([jp.cos(azimuth / 2), 0, 0, jp.sin(azimuth / 2)])
        quadruped_root_position = jp.concatenate([
            quadruped_root_xy,
            jp.array([quadruped_root_z]),
            quadruped_orientation
        ])

        # quadruped_joint_noise
        quadruped_joint_positions = self._start_pose[self._quadruped_joint_position_ids]
        joint_noise = jax.random.uniform(rng3, quadruped_joint_positions.shape, minval=-0.1, maxval=0.1)
        quadruped_joint_positions += joint_noise
        quadruped_qpos = jp.concatenate([quadruped_root_position, quadruped_joint_positions])

        # Generate random root position for ball
        ball_root_z           = 1.0
        ball_root_xy          = self._generate_ball_xy(quadruped_qpos, spawn_radius, rng4)
        ball_orientation      = jp.array([1.0, 0.0, 0.0, 0.0])
        ball_root_position    = jp.concatenate([
            ball_root_xy,
            jp.array([ball_root_z]),
            ball_orientation,
        ])
        ball_qpos = ball_root_position

        # Calculate velocites for both the agent and the ball
        quadruped_qvel = jp.zeros(self._quadruped_root_velocity_ids.size + self._quadruped_joint_velocity_ids.size)
        # quadruped_qvel_shape = (self._quadruped_root_velocity_ids.size + self._quadruped_joint_velocity_ids.size)
        # quadruped_qvel = jax.random.uniform(rng5, quadruped_qvel_shape, minval=-0.1, maxval=0.1)

        ball_qvel = jax.random.uniform(rng6, (6,), minval=-1, maxval=1)

        qpos = jp.concatenate([quadruped_qpos, ball_qpos])
        qvel = jp.concatenate([quadruped_qvel, ball_qvel])

        data = mjx_env.make_data(
            self.mj_model,
            qpos     = qpos,
            qvel     = qvel,
            impl     = self.mjx_model.impl.value,
            naconmax = self._config.naconmax,
            njmax    = self._config.njmax,
        )
        data = mjx.forward(self.mjx_model, data)

        reward, done, zero = jp.zeros(3)
        obs     = self._calculate_obs(data)
        info    = {"rng": rng}
        metrics = {
            "rewards": {
                "ctrl_cost"             : zero,
                "alive_reward"          : zero,
                "agent_terminated"      : zero,
                "agent_to_ball_reward"  : zero,
                "ball_to_target_reward" : zero,
                "ball_at_target_reward" : zero,
            },
            "task_metrics": {
                "task_completed" : zero
            }
        }
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        ctrl_range = self._mj_model.actuator_ctrlrange
        controls   = action * jp.where(action >= 0.0, ctrl_range[:, 1], -ctrl_range[:, 0])
        data       = mjx_env.step(self.mjx_model, state.data, controls, self.n_substeps)
        obs        = self._calculate_obs(data)
        done       = self._calculate_done(data)
        reward, metrics = self._calculate_reward(data, action, done)
        return mjx_env.State(data, obs, reward, done, metrics, state.info)

    def _calculate_done(self, data: mjx.Data) -> jax.Array:
        # Terminate if the angle of the quadruped is too large relative to the z-axis
        torso_angle = jp.ravel(data.site_xmat[self._quadruped_site_id])[8]
        healthy     = torso_angle > self._quadruped_healthy_angle

        # Terminate if quadruped is out of bounds
        torso_pose = data.site_xpos[self._quadruped_site_id]
        out_of_bounds_x = jp.abs(torso_pose[0]) > (self._arena_size + 2)
        out_of_bounds_y = jp.abs(torso_pose[1]) > (self._arena_size + 2)
        out_of_bounds   = jp.logical_or(out_of_bounds_x, out_of_bounds_y)

        reset_condition = jp.logical_not(healthy)
        reset_condition = jp.logical_or(reset_condition, out_of_bounds)
        return jp.where(reset_condition, 1.0, 0.0)

    def _calculate_reward(self, data: mjx.Data, action: jax.Array, done) -> tuple[jax.Array, dict]:
        # Calculate the velocity of the quadruped towards the ball
        quadruped_to_ball_direction = data.site_xpos[self._ball_site_id] - data.site_xpos[self._quadruped_site_id]
        quadruped_to_ball_direction = quadruped_to_ball_direction[:2]
        quadruped_to_ball_direction = quadruped_to_ball_direction / (jp.linalg.norm(quadruped_to_ball_direction) + 1e-8)
        quadruped_global_velocity   = mjx_env.get_sensor_data(self._mj_model, data, "quadruped_global_linvel")[:2]
        quadruped_velocity_to_ball  = jp.dot(quadruped_global_velocity, quadruped_to_ball_direction)

        # Calculate the velocity of ball towards the goal
        ball_to_target_direction = data.site_xpos[self._target_site_id] - data.site_xpos[self._ball_site_id]
        ball_to_target_direction = ball_to_target_direction[:2]
        ball_to_target_direction = ball_to_target_direction / (jp.linalg.norm(ball_to_target_direction) + 1e-8)
        ball_global_velocity     = mjx_env.get_sensor_data(self._mj_model, data, "ball_global_linvel")[:2]
        ball_velocity_to_target  = jp.dot(ball_global_velocity, ball_to_target_direction)

        # Calculate when the ball is at the target
        target_xy = data.site_xpos[self._target_site_id, :2]
        ball_xy   = data.site_xpos[self._ball_site_id, :2]
        ball_reached_target = jp.linalg.norm(target_xy - ball_xy) < self._target_radius

        ball_velocity_reward = ball_velocity_to_target * self._ball_velocity_reward_weight

        # Locomotion rewards
        quadruped_velocity_reward = quadruped_velocity_to_ball * self._quadruped_velocity_reward_weight
        ctrl_cost             = self._quadruped_ctrl_cost_weight * jp.sum(jp.square(action))
        alive_reward          = self._quadruped_healthy_reward_weight
        ball_at_target_reward = jp.where(ball_reached_target, 5.0, 0.0)
        
        quadruped_dead = jp.where(done, 1.0, 0.0)
        quadruped_terminated_cost = quadruped_dead * self._quadruped_termination_cost_weight

        locomotion_reward = quadruped_velocity_reward + alive_reward + ctrl_cost + quadruped_terminated_cost
        task_reward = ball_velocity_reward + ball_at_target_reward
        total_reward = (locomotion_reward + task_reward) * self.dt

        metrics = {
            "rewards": {
                "ball_to_target_reward": ball_velocity_reward,
                "ball_at_target_reward": ball_at_target_reward,
                "agent_to_ball_reward" : quadruped_velocity_reward,
                "agent_terminated"     : quadruped_terminated_cost,
                "alive_reward"         : alive_reward,
                "ctrl_cost"            : ctrl_cost,
            },
            "task_metrics": {
                "task_completed" : jp.where(ball_reached_target, 1.0, 0.0)
            }

        }
        return total_reward, metrics

    def _calculate_obs(self, data: mjx.Data) -> dict[str, jp.ndarray]:
        local_linear_velocity    = mjx_env.get_sensor_data(self._mj_model, data, "local_linear_velocity")
        base_angular_velocity    = mjx_env.get_sensor_data(self._mj_model, data, "local_angular_velocity")
        projected_gravity        = -mjx_env.get_sensor_data(self._mj_model, data, "world_up_local")
        joint_positions          = data.qpos[self._quadruped_joint_position_ids]
        joint_velocities         = data.qvel[self._quadruped_joint_velocity_ids]

        target_relative_position = mjx_env.get_sensor_data(self._mj_model, data, "target_relative_position")
        ball_relative_position   = mjx_env.get_sensor_data(self._mj_model, data, "ball_relative_position")
        ball_relative_linear_velocity     = mjx_env.get_sensor_data(self._mj_model, data, "ball_relative_linear_velocity")
        ball_relative_rotational_velocity = mjx_env.get_sensor_data(self._mj_model, data, "ball_relative_angular_velocity")

        front_left_foot_contact  = mjx_env.get_sensor_data(self._mj_model, data, "quadruped_front_left_foot_ball_contact")
        front_right_foot_contact = mjx_env.get_sensor_data(self._mj_model, data, "quadruped_front_right_foot_ball_contact")
        back_left_foot_contact   = mjx_env.get_sensor_data(self._mj_model, data, "quadruped_back_left_foot_ball_contact")
        back_right_foot_contact  = mjx_env.get_sensor_data(self._mj_model, data, "quadruped_back_right_foot_ball_contact")

        actor_obs = jp.concatenate([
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
        critic_obs = actor_obs
        return {
            "actor"  : actor_obs,
            "critic" : critic_obs,
        }

    def _generate_ball_xy(self, quadruped_qpos, spawn_radius, rng, min_dist=2.0):
        quadruped_xy = quadruped_qpos[:2]

        def cond_func(state):
            ball_xy, _ = state
            return jp.linalg.norm(ball_xy - quadruped_xy) < min_dist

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

        init_ball_xy = quadruped_xy
        ball_xy, _ = jax.lax.while_loop(cond_func, body_func, (init_ball_xy, rng))
        return ball_xy

    @property
    def observation_size(self) -> mjx_env.ObservationSize:
        return {
            "actor"  : 57,
            "critic" : 57,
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

locomotion.register_environment('fetch_quadruped', FetchQuadruped, default_config)
