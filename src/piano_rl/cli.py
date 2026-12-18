import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

from piano_rl.env import PianoEnv
from piano_rl.replay import write_replay
from piano_rl.score import load_score


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rollout(env, seed, model=None, capture=False):
    observation, _ = env.reset(seed=seed)
    frames = [env.frame()] if capture else []
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.zeros(36, dtype=np.float32) if model is None else model.predict(observation, deterministic=True)[0]
        observation, _, terminated, truncated, info = env.step(action)
        if capture:
            frames.append(env.frame())
    result = {**info["metrics"], "episode_return": info["episode_return"], "failure": info["failure"]}
    return result, frames


def aggregate(results):
    summary = {}
    for key in results[0]:
        if key == "failure":
            summary["failure_rate"] = sum(result[key] is not None for result in results) / len(results)
        else:
            values = [result[key] for result in results if result[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
    return summary


def evaluate(args, model=None):
    args.output.mkdir(parents=True, exist_ok=True)
    score = load_score(args.score) if args.score else None
    report = {"seed": args.seed, "episodes": args.episodes, "randomize": args.randomize, "stage": args.stage}
    methods = [("reference", None)]
    if model is not None:
        methods.append(("policy", model))
    for label, policy in methods:
        env = PianoEnv(score=score, stage=args.stage, randomize=args.randomize)
        results = []
        try:
            for index in range(args.episodes):
                result, frames = rollout(env, args.seed + index, policy, capture=index == 0)
                results.append(result)
                if index == 0:
                    write_replay(args.output / label, frames, env, "参考控制（零残差，非学习策略）" if policy is None else "PPO 策略（参考动作 + 学习残差）")
        finally:
            env.close()
        report[label] = {"mean": aggregate(results), "episodes": results}
    save_json(args.output / "evaluation.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def train(args):
    import mujoco
    import stable_baselines3
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env

    from piano_rl.policy import policy_kwargs

    if args.rollout_steps * args.envs < args.batch_size or (args.rollout_steps * args.envs) % args.batch_size:
        raise ValueError("rollout_steps × envs must be divisible by batch_size and at least batch_size")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    score = load_score(args.score) if args.score else None
    env = make_vec_env(
        lambda: PianoEnv(score=score, stage=args.stage, randomize=True),
        n_envs=args.envs, seed=args.seed, monitor_dir=str(args.output / "monitor"),
    )
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device="cpu")
            model.set_random_seed(args.seed)
        else:
            model = PPO(
                "MultiInputPolicy", env, policy_kwargs=policy_kwargs(),
                n_steps=args.rollout_steps, batch_size=args.batch_size,
                n_epochs=args.epochs, learning_rate=1e-4, gamma=0.99, gae_lambda=0.95,
                ent_coef=0.0, target_kl=0.03, seed=args.seed, device="cpu", verbose=1,
            )
        model.learn(
            total_timesteps=args.timesteps, reset_num_timesteps=not bool(args.resume),
            callback=CheckpointCallback(save_freq=max(10000 // args.envs, 1), save_path=str(args.output / "checkpoints")),
        )
        model.save(args.output / "model.zip")
        save_json(args.output / "config.json", {
            "stage": args.stage, "seed": args.seed, "requested_timesteps": args.timesteps,
            "total_timesteps": model.num_timesteps, "control_hz": 50, "action_dimensions": 36,
            "randomize": True, "python": platform.python_version(),
            "torch": torch.__version__, "mujoco": mujoco.__version__, "stable_baselines3": stable_baselines3.__version__,
            "resume": str(args.resume) if args.resume else None,
            "rollout_steps": model.n_steps, "batch_size": model.batch_size, "epochs": model.n_epochs,
            "envs": args.envs, "threads": args.threads,
        })
        if score:
            save_json(args.output / "score.json", {"notes": [asdict(note) for note in score.notes]})
    finally:
        env.close()
    eval_args = argparse.Namespace(
        output=args.output / "evaluation", score=args.score, stage=args.stage,
        seed=args.seed + 10000, episodes=3, randomize=True,
    )
    evaluate(eval_args, model)
    print(f"Saved policy: {args.output / 'model.zip'}")


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description="双臂双手钢琴残差强化学习（MuJoCo 仿真）")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("demo", "train", "evaluate"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--score", type=Path, help="JSON 或 MIDI 曲谱；省略时生成练习")
        subparser.add_argument("--stage", choices=["single", "melody", "chords", "mixed"], default="mixed")
        subparser.add_argument("--seed", type=int, default=7)
        subparser.add_argument("--output", type=Path, default=Path("runs") / command)
        if command == "train":
            subparser.add_argument("--timesteps", type=positive_integer, default=100000)
            subparser.add_argument("--envs", type=positive_integer, default=2)
            subparser.add_argument("--rollout-steps", type=positive_integer, default=256)
            subparser.add_argument("--batch-size", type=positive_integer, default=64)
            subparser.add_argument("--epochs", type=positive_integer, default=5)
            subparser.add_argument("--threads", type=positive_integer, default=1)
            subparser.add_argument("--resume", type=Path)
        else:
            subparser.add_argument("--episodes", type=positive_integer, default=1 if command == "demo" else 5)
            subparser.add_argument("--randomize", action="store_true")
            if command == "evaluate":
                subparser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            if args.rollout_steps < 2 or args.batch_size < 2:
                raise ValueError("PPO rollout_steps and batch_size must be at least 2")
            train(args)
        elif args.command == "evaluate":
            import torch
            from stable_baselines3 import PPO

            torch.set_num_threads(1)
            model = PPO.load(args.model, device="cpu")
            evaluate(args, model)
        else:
            evaluate(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")
