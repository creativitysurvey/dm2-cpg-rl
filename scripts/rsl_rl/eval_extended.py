"""Extended zero-retraining evaluation for coupling override & dynamic fault injection."""

import argparse
from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Extended evaluation with coupling override and fault injection.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--eval_name", type=str, required=True)
parser.add_argument("--save_eval_logs", action="store_true", default=False)
parser.add_argument("--eval_seed", type=int, default=None)
parser.add_argument("--coupling_override", type=float, default=None, help="Override CPG coupling strength K.")
parser.add_argument(
    "--fault_mode",
    type=str,
    default="none",
    choices=["none", "sensor_noise", "sensor_blackout", "torque_loss", "lock_knee", "push_lat"],
)
parser.add_argument("--fault_step", type=int, default=500, help="Policy step to trigger fault (500 = 5.0s at 100Hz).")
parser.add_argument("--noise_std", type=float, default=0.5, help="Gaussian noise std for FR sensor_noise fault.")
parser.add_argument("--torque_scale", type=float, default=0.5, help="Scale factor for FR torque_loss fault.")
parser.add_argument("--push_vel", type=float, default=1.0, help="Body-frame lateral velocity impulse (m/s).")
parser.add_argument("--fault_seed", type=int, default=2026)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import cpg.tasks  # noqa: F401


def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v [N,3] by quaternion q [N,4] in (w,x,y,z) convention."""
    w = q[:, 0:1]
    u = q[:, 1:4]
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def _scale_fr_actuator(robot, fr_ids: list[int], scale: float):
    """Apply actuator torque/stiffness degradation to FR leg across implicit/explicit actuators."""
    act = robot.actuators["base_legs"]
    for attr in ("stiffness", "damping", "effort_limit", "effort_limit_sim"):
        if hasattr(act, attr):
            val = getattr(act, attr)
            if isinstance(val, torch.Tensor):
                val = val.clone()
                if val.ndim == 2:
                    val[:, fr_ids] *= scale
                elif val.ndim == 1:
                    val[fr_ids] *= scale
                setattr(act, attr, val)
    # Sync to PhysX sim for implicit actuators
    try:
        if hasattr(act, "stiffness") and isinstance(act.stiffness, torch.Tensor):
            robot.write_joint_stiffness_to_sim(act.stiffness)
        if hasattr(act, "damping") and isinstance(act.damping, torch.Tensor):
            robot.write_joint_damping_to_sim(act.damping)
        if hasattr(act, "effort_limit") and isinstance(act.effort_limit, torch.Tensor):
            robot.write_joint_effort_limit_to_sim(act.effort_limit)
    except Exception as exc:
        print(f"[WARN] Sim actuator sync skipped ({exc}); using explicit actuator scaling.")


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )

    if args_cli.coupling_override is not None:
        env_cfg.cpg_config.coupling_strength = float(args_cli.coupling_override)
        print(f"[INFO] Overriding CPG coupling_strength -> {env_cfg.cpg_config.coupling_strength}")

    if args_cli.eval_seed is not None:
        env_cfg.seed = args_cli.eval_seed
        terrain_generator = getattr(env_cfg.terrain, "terrain_generator", None)
        if terrain_generator is not None:
            terrain_generator.seed = args_cli.eval_seed

    if args_cli.save_eval_logs:
        env_cfg.save_eval_logs = True

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))

    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)

    if args_cli.coupling_override is not None and hasattr(env.unwrapped, "cpg"):
        env.unwrapped.cpg.cfg.coupling_strength = float(args_cli.coupling_override)
        print(f"[INFO] Verified runtime CPG coupling_strength = {env.unwrapped.cpg.cfg.coupling_strength}")

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO] Loading checkpoint: {resume_path} | fault_mode={args_cli.fault_mode}")
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    robot = env.unwrapped._robot
    joint_names = list(robot.joint_names)
    fr_ids = [i for i, n in enumerate(joint_names) if "FR" in n]
    fr_calf_ids = [i for i, n in enumerate(joint_names) if "FR" in n and "calf" in n]
    fr_calf_id = fr_calf_ids[0] if fr_calf_ids else fr_ids[-1]
    print(f"[INFO] Joint names: {joint_names} | FR ids: {fr_ids} | FR calf id: {fr_calf_id}")

    lock_state = {"active": False, "locked_q": None}
    if args_cli.fault_mode == "lock_knee":
        orig_set_target = robot.set_joint_position_target

        def locked_set_target(target, joint_ids=None, env_ids=None):
            if lock_state["active"] and lock_state["locked_q"] is not None:
                target = target.clone()
                if joint_ids is None:
                    if env_ids is None:
                        target[:, fr_calf_id] = lock_state["locked_q"]
                    else:
                        target[:, fr_calf_id] = lock_state["locked_q"][env_ids]
                elif isinstance(joint_ids, (list, tuple)) and fr_calf_id in joint_ids:
                    local_pos = list(joint_ids).index(fr_calf_id)
                    target[:, local_pos] = (
                        lock_state["locked_q"] if env_ids is None else lock_state["locked_q"][env_ids]
                    )
            return orig_set_target(target, joint_ids=joint_ids, env_ids=env_ids)

        robot.set_joint_position_target = locked_set_target

    obs, _ = env.get_observations()
    obs_dim = obs.shape[-1]
    if obs_dim == 80:
        fr_enc_idx = [7, 11, 15, 19, 23, 27]
        fr_blackout_idx = [7, 11, 15, 19, 23, 27, 31]
    elif obs_dim == 124:
        # Leg 1 (FR) occupies slice [31:62]; local joint pos=[9:12], vel=[12:15], contact=[15]
        fr_enc_idx = [40, 41, 42, 43, 44, 45]
        fr_blackout_idx = [40, 41, 42, 43, 44, 45, 46]
    else:
        raise ValueError(f"Unexpected observation dimension: {obs_dim}")

    noise_gen = torch.Generator(device=obs.device)
    noise_gen.manual_seed(args_cli.fault_seed)

    done_once = torch.zeros(env_cfg.scene.num_envs, dtype=torch.bool, device=args_cli.device)
    step = 0

    while not torch.all(done_once):
        if step == args_cli.fault_step and args_cli.fault_mode != "none":
            print(f"[INFO] Triggering fault '{args_cli.fault_mode}' at step {step} (t={step * env.unwrapped.step_dt:.2f}s)")
            if args_cli.fault_mode == "torque_loss":
                _scale_fr_actuator(robot, fr_ids, args_cli.torque_scale)
            elif args_cli.fault_mode == "lock_knee":
                lock_state["locked_q"] = robot.data.joint_pos[:, fr_calf_id].clone()
                lock_state["active"] = True
            elif args_cli.fault_mode == "push_lat":
                with torch.inference_mode():
                    root_vel_cur = robot.data.root_vel_w
                    delta_v_b = torch.zeros((env_cfg.scene.num_envs, 3), device=root_vel_cur.device, dtype=root_vel_cur.dtype)
                    delta_v_b[:, 1] = args_cli.push_vel
                    delta_v_w = _quat_rotate_wxyz(robot.data.root_quat_w, delta_v_b)
                    new_root_vel = torch.cat((root_vel_cur[:, 0:3] + delta_v_w, root_vel_cur[:, 3:]), dim=-1)
                    robot.write_root_velocity_to_sim(new_root_vel)

        with torch.inference_mode():
            obs_in = obs
            if step >= args_cli.fault_step:
                if args_cli.fault_mode == "sensor_noise":
                    obs_in = obs.clone()
                    noise = torch.randn(
                        (obs.shape[0], len(fr_enc_idx)),
                        generator=noise_gen,
                        device=obs.device,
                        dtype=obs.dtype,
                    ) * args_cli.noise_std
                    obs_in[:, fr_enc_idx] += noise
                elif args_cli.fault_mode == "sensor_blackout":
                    obs_in = obs.clone()
                    obs_in[:, fr_blackout_idx] = 0.0

            actions = policy(obs_in)
            obs, _, dones, _ = env.step(actions)

        done_once = torch.logical_or(done_once, dones.bool())
        step += 1

    env.unwrapped.save_eval_logs(os.path.join(log_dir, f"eval_logs/{args_cli.eval_name}"))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
