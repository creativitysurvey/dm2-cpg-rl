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
parser.add_argument("--coupling_override", type=float, default=None)
parser.add_argument(
    "--fault_mode", type=str, default="none",
    choices=["none", "sensor_noise", "sensor_blackout", "sensor_bias", "torque_loss", "lock_knee", "push_lat"],
)
parser.add_argument("--fault_leg", type=str, default="FR", choices=["FL", "FR", "RL", "RR"])
parser.add_argument("--fault_step", type=int, default=500)
parser.add_argument("--noise_std", type=float, default=0.5)
parser.add_argument("--bias_val", type=float, default=3.0)
parser.add_argument("--torque_scale", type=float, default=0.5)
parser.add_argument("--push_vel", type=float, default=1.0)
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

LEG_TO_IDX = {"FL": 0, "FR": 1, "RL": 2, "RR": 3}

def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = q[:, 0:1], q[:, 1:4]
    t = 2.0 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)

def _scale_leg_actuator(robot, leg_tag: str, leg_joint_ids: list[int], scale: float):
    act = robot.actuators["base_legs"]
    act_names = list(getattr(act, "joint_names", []))
    act_ids = [i for i, n in enumerate(act_names) if n.startswith(f"{leg_tag}_")] if act_names else leg_joint_ids
    is_implicit = bool(getattr(act, "is_implicit_model", False))
    for attr in ("stiffness", "damping", "effort_limit", "effort_limit_sim", "saturation_effort"):
        if hasattr(act, attr):
            val = getattr(act, attr)
            if isinstance(val, torch.Tensor):
                val = val.clone()
                if val.ndim == 2:
                    val[:, act_ids] *= scale
                elif val.ndim == 1:
                    val[act_ids] *= scale
                setattr(act, attr, val)
    if is_implicit:
        if hasattr(act, "stiffness") and isinstance(act.stiffness, torch.Tensor):
            robot.write_joint_stiffness_to_sim(act.stiffness, joint_ids=act.joint_indices)
        if hasattr(act, "damping") and isinstance(act.damping, torch.Tensor):
            robot.write_joint_damping_to_sim(act.damping, joint_ids=act.joint_indices)
        if hasattr(act, "effort_limit_sim") and isinstance(act.effort_limit_sim, torch.Tensor):
            robot.write_joint_effort_limit_to_sim(act.effort_limit_sim, joint_ids=act.joint_indices)
    print(f"[INFO] Scaled actuator ({type(act).__name__}, implicit={is_implicit}) leg={leg_tag} act_ids={act_ids} by {scale:.2f}")

def _get_leg_obs_indices(obs_dim: int, leg_name: str):
    leg_idx = LEG_TO_IDX[leg_name]
    if obs_dim == 80:
        enc_idx = [6 + leg_idx, 10 + leg_idx, 14 + leg_idx, 18 + leg_idx, 22 + leg_idx, 26 + leg_idx]
        return enc_idx, enc_idx + [30 + leg_idx]
    elif obs_dim == 124:
        base = leg_idx * 31
        enc_idx = [base + 9, base + 10, base + 11, base + 12, base + 13, base + 14]
        return enc_idx, enc_idx + [base + 15]
    raise ValueError(f"Unexpected observation dimension: {obs_dim}")

def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    if args_cli.coupling_override is not None:
        env_cfg.cpg_config.coupling_strength = float(args_cli.coupling_override)
    if args_cli.eval_seed is not None:
        env_cfg.seed = args_cli.eval_seed
        tg = getattr(env_cfg.terrain, "terrain_generator", None)
        if tg is not None:
            tg.seed = args_cli.eval_seed
    if args_cli.save_eval_logs:
        env_cfg.save_eval_logs = True

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    resume_path = (
        retrieve_file_path(args_cli.checkpoint)
        if args_cli.checkpoint
        else get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    )
    log_dir = os.path.dirname(resume_path)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if args_cli.coupling_override is not None and hasattr(env.unwrapped, "cpg"):
        env.unwrapped.cpg.cfg.coupling_strength = float(args_cli.coupling_override)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    leg_tag = args_cli.fault_leg
    print(f"[INFO] Loading checkpoint: {resume_path} | fault_mode={args_cli.fault_mode} | fault_leg={leg_tag}")
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    robot = env.unwrapped._robot
    joint_names = list(robot.joint_names)
    leg_ids = [i for i, n in enumerate(joint_names) if n.startswith(f"{leg_tag}_")]
    calf_ids = [i for i, n in enumerate(joint_names) if n.startswith(f"{leg_tag}_") and "calf" in n]
    target_calf_id = calf_ids[0] if calf_ids else leg_ids[-1]
    print(f"[INFO] Target leg={leg_tag} | leg_ids={leg_ids} | calf_id={target_calf_id}")

    lock_state = {"active": False, "locked_q": None}
    if args_cli.fault_mode == "lock_knee":
        orig_set_target = robot.set_joint_position_target
        def locked_set_target(target, joint_ids=None, env_ids=None):
            if lock_state["active"] and lock_state["locked_q"] is not None:
                target = target.clone()
                if joint_ids is None:
                    target[:, target_calf_id] = lock_state["locked_q"] if env_ids is None else lock_state["locked_q"][env_ids]
                elif isinstance(joint_ids, (list, tuple)) and target_calf_id in joint_ids:
                    pos = list(joint_ids).index(target_calf_id)
                    target[:, pos] = lock_state["locked_q"] if env_ids is None else lock_state["locked_q"][env_ids]
            return orig_set_target(target, joint_ids=joint_ids, env_ids=env_ids)
        robot.set_joint_position_target = locked_set_target

    obs, _ = env.get_observations()
    leg_enc_idx, leg_blackout_idx = _get_leg_obs_indices(obs.shape[-1], leg_tag)
    noise_gen = torch.Generator(device=obs.device)
    noise_gen.manual_seed(args_cli.fault_seed)
    done_once = torch.zeros(env_cfg.scene.num_envs, dtype=torch.bool, device=args_cli.device)
    step = 0

    while not torch.all(done_once):
        if step == args_cli.fault_step and args_cli.fault_mode != "none":
            print(f"[INFO] Triggering fault '{args_cli.fault_mode}' on {leg_tag} at step {step} (t={step * env.unwrapped.step_dt:.2f}s)")
            if args_cli.fault_mode == "torque_loss":
                _scale_leg_actuator(robot, leg_tag, leg_ids, args_cli.torque_scale)
            elif args_cli.fault_mode == "lock_knee":
                lock_state["locked_q"] = robot.data.joint_pos[:, target_calf_id].clone()
                lock_state["active"] = True
            elif args_cli.fault_mode == "push_lat":
                with torch.inference_mode():
                    rv = robot.data.root_vel_w
                    dv_b = torch.zeros((env_cfg.scene.num_envs, 3), device=rv.device, dtype=rv.dtype)
                    dv_b[:, 1] = args_cli.push_vel
                    dv_w = _quat_rotate_wxyz(robot.data.root_quat_w, dv_b)
                    robot.write_root_velocity_to_sim(torch.cat((rv[:, 0:3] + dv_w, rv[:, 3:]), dim=-1))

        with torch.inference_mode():
            obs_in = obs
            if step >= args_cli.fault_step:
                if args_cli.fault_mode == "sensor_noise":
                    obs_in = obs.clone()
                    obs_in[:, leg_enc_idx] += torch.randn((obs.shape[0], len(leg_enc_idx)), generator=noise_gen, device=obs.device, dtype=obs.dtype) * args_cli.noise_std
                elif args_cli.fault_mode == "sensor_blackout":
                    obs_in = obs.clone()
                    obs_in[:, leg_blackout_idx] = 0.0
                elif args_cli.fault_mode == "sensor_bias":
                    obs_in = obs.clone()
                    obs_in[:, leg_enc_idx] += args_cli.bias_val
            actions = policy(obs_in)
            obs, _, dones, _ = env.step(actions)
        done_once = torch.logical_or(done_once, dones.bool())
        step += 1

    env.unwrapped.save_eval_logs(os.path.join(log_dir, f"eval_logs/{args_cli.eval_name}"))
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
