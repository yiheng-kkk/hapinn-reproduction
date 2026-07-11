from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from hapinn.config import apply_defaults, apply_overrides, dump_config, load_config
from hapinn.samplers import build_sampler
from hapinn.utils import resolve_device, save_json, set_seed, to_tensor
from hapinn.workflow import (
    build_problem_and_system,
    combine_weighted_loss,
    compute_loss_terms,
    create_run_dir,
    evaluate_system,
    prepare_static_training_data,
    save_checkpoint_bundle,
    save_predictions,
)

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a HA-PINN reproduction run.")
    parser.add_argument("--config", required=True, help="Path to the YAML config.")
    parser.add_argument("--set", action="append", default=[], help="Override config entries with dotted.key=value.")
    return parser.parse_args()


def record_history(
    history: dict[str, list],
    step: int,
    total_loss: torch.Tensor,
    scalar_terms: dict[str, float],
    problem,
    system,
    config: dict,
    device,
    track_eval_error: bool,
) -> None:
    """Append scalar training diagnostics to the serialized history payload."""
    history["steps"].append(step)
    history["total_loss"].append(float(total_loss.detach().cpu().item()))
    history["residual"].append(scalar_terms.get("residual", 0.0))
    history["boundary"].append(scalar_terms.get("boundary", 0.0))
    history["initial"].append(scalar_terms.get("initial", 0.0))
    history["observation"].append(scalar_terms.get("observation", 0.0))
    if track_eval_error:
        evaluation = evaluate_system(problem, system, config, device)
        history["eval_solution_l2"].append(float(evaluation["metrics"]["solution_l2_relative_error"]))
        history["eval_fields"].append(
            {
                key: float(value)
                for key, value in evaluation["metrics"].items()
                if key.endswith("_l2_relative_error") and key != "solution_l2_relative_error"
            }
        )
    else:
        history["eval_solution_l2"].append(None)
        history["eval_fields"].append({})


def handle_resample_event(
    history: dict[str, list],
    resample_snapshots: dict[str, object],
    step: int,
    residual_points: np.ndarray,
    event,
    snapshot_steps: set[int],
) -> None:
    """Persist sampler decisions and optional point-cloud snapshots for plotting."""
    if event.strategy == "none":
        return
    history["resampling"].append(
        {
            "step": step,
            "strategy": event.strategy,
            "details": {k: v for k, v in event.details.items() if k not in {"candidate_points", "top_points"}},
        }
    )
    if step in snapshot_steps:
        resample_snapshots[f"step_{step}_current"] = residual_points.astype("float32")
        if "top_points" in event.details:
            resample_snapshots[f"step_{step}_top"] = event.details["top_points"].astype("float32")
        if "candidate_points" in event.details:
            resample_snapshots[f"step_{step}_candidate"] = event.details["candidate_points"].astype("float32")


def main() -> None:
    args = parse_args()
    config = apply_defaults(apply_overrides(load_config(args.config), args.set))

    # High-level boot order:
    # 1) load YAML + CLI overrides
    # 2) build problem + model
    # 3) create sampler from config["sampler"]
    # 4) train while the sampler periodically refreshes residual points
    set_seed(int(config["train"]["seed"]))
    device = resolve_device(config["train"].get("device", "auto"))
    problem, system = build_problem_and_system(config, device)
    run_dir = create_run_dir(config)
    dump_config(config, run_dir / "config.yaml")

    optimizer = torch.optim.Adam(system.parameters(), lr=float(config["train"]["lr"]))
    static_data = prepare_static_training_data(problem, config, device, int(config["train"]["seed"]))
    sampler = build_sampler(
        problem=problem,
        sampler_config=config["sampler"],
        num_points=int(config["problem"]["num_residual"]),
        seed=int(config["train"]["seed"]),
        device=device,
    )

    history: dict[str, list] = {
        "steps": [],
        "total_loss": [],
        "residual": [],
        "boundary": [],
        "initial": [],
        "observation": [],
        "eval_solution_l2": [],
        "eval_fields": [],
        "resampling": [],
    }
    resample_snapshots: dict[str, object] = {}

    weights = config["train"]["weights"]
    adam_steps = int(config["train"]["steps"])
    lbfgs_steps = int(config["train"].get("lbfgs_steps", 0))
    log_every = int(config["train"].get("log_every", 500))
    save_every = int(config["train"].get("save_every", adam_steps))
    track_eval_error = bool(config["train"].get("track_eval_error", False))
    snapshot_steps = {int(step) for step in config["train"].get("resample_snapshot_steps", [])}
    resume_checkpoint = config["train"].get("resume_checkpoint")
    start_step = 0
    previous_wall_time = 0.0

    if resume_checkpoint:
        checkpoint_path = Path(str(resume_checkpoint))
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        system.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("sampler_state"):
            sampler.load_state_dict(checkpoint["sampler_state"])
        residual_points = np.asarray(checkpoint.get("residual_points", sampler.initial_points()), dtype=np.float32)
        loaded_history = checkpoint.get("history", {})
        for key in history:
            if key in loaded_history:
                history[key] = loaded_history[key]
        start_step = int(checkpoint.get("step", 0))
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            previous_metrics = json.loads(metrics_path.read_text())
            previous_wall_time = float(previous_metrics.get("wall_time_sec", 0.0))
        print(f"Resuming from checkpoint {checkpoint_path} at step {start_step}.")
    else:
        residual_points = sampler.initial_points()

    start_time = time.perf_counter()

    for step in range(start_step + 1, adam_steps + 1):
        system.train()
        optimizer.zero_grad(set_to_none=True)

        residual_tensor = to_tensor(residual_points, device=device, requires_grad=True)
        terms = compute_loss_terms(problem, system, residual_tensor, static_data)
        total_loss, scalar_terms = combine_weighted_loss(terms, weights)
        total_loss.backward()
        optimizer.step()

        if step % log_every == 0 or step == 1 or step == adam_steps:
            record_history(history, step, total_loss, scalar_terms, problem, system, config, device, track_eval_error)
            print(
                f"[step {step:06d}] total={history['total_loss'][-1]:.6e} "
                f"res={history['residual'][-1]:.6e} "
                f"bnd={history['boundary'][-1]:.6e} "
                f"init={history['initial'][-1]:.6e} "
                f"obs={history['observation'][-1]:.6e}"
                + (
                    f" eval_u={history['eval_solution_l2'][-1]:.6e}"
                    if history["eval_solution_l2"][-1] is not None
                    else ""
                )
            )

        # The sampler owns the residual collocation cloud. Adding a new sampling
        # method usually means implementing maybe_resample() in hapinn.samplers.
        residual_points, event = sampler.maybe_resample(step, residual_points, system)
        handle_resample_event(history, resample_snapshots, step, residual_points, event, snapshot_steps)

        if step % save_every == 0 or step == adam_steps:
            save_checkpoint_bundle(run_dir, system, optimizer, sampler, residual_points, config, history, step)

    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            system.parameters(),
            lr=float(config["train"].get("lbfgs_lr", 1.0)),
            max_iter=1,
            max_eval=int(config["train"].get("lbfgs_max_eval", 25)),
            history_size=int(config["train"].get("lbfgs_history_size", 50)),
            line_search_fn="strong_wolfe",
        )
        lbfgs_start = max(1, start_step - adam_steps + 1) if start_step > adam_steps else 1
        if resume_checkpoint and start_step > adam_steps and "optimizer_state" in checkpoint:
            lbfgs.load_state_dict(checkpoint["optimizer_state"])
        for lbfgs_step in range(lbfgs_start, lbfgs_steps + 1):
            current_step = adam_steps + lbfgs_step
            system.train()

            latest_terms: dict[str, float] = {}
            latest_loss: torch.Tensor | None = None

            def closure() -> torch.Tensor:
                nonlocal latest_terms, latest_loss
                lbfgs.zero_grad(set_to_none=True)
                residual_tensor = to_tensor(residual_points, device=device, requires_grad=True)
                terms = compute_loss_terms(problem, system, residual_tensor, static_data)
                total_loss, scalar_terms = combine_weighted_loss(terms, weights)
                total_loss.backward()
                latest_terms = scalar_terms
                latest_loss = total_loss.detach()
                return total_loss

            lbfgs.step(closure)
            if latest_loss is None:
                raise RuntimeError("L-BFGS closure did not run.")

            if lbfgs_step % log_every == 0 or lbfgs_step == 1 or lbfgs_step == lbfgs_steps:
                record_history(history, current_step, latest_loss, latest_terms, problem, system, config, device, track_eval_error)
                print(
                    f"[lbfgs {current_step:06d}] total={history['total_loss'][-1]:.6e} "
                    f"res={history['residual'][-1]:.6e} "
                    f"bnd={history['boundary'][-1]:.6e} "
                    f"init={history['initial'][-1]:.6e} "
                    f"obs={history['observation'][-1]:.6e}"
                    + (
                        f" eval_u={history['eval_solution_l2'][-1]:.6e}"
                        if history["eval_solution_l2"][-1] is not None
                        else ""
                    )
                )

            if lbfgs_step % save_every == 0 or lbfgs_step == lbfgs_steps:
                save_checkpoint_bundle(run_dir, system, lbfgs, sampler, residual_points, config, history, current_step)

            # Keep sampler behavior consistent across Adam and optional L-BFGS phases.
            residual_points, event = sampler.maybe_resample(current_step, residual_points, system)
            handle_resample_event(history, resample_snapshots, current_step, residual_points, event, snapshot_steps)

    evaluation = evaluate_system(problem, system, config, device)
    metrics = {
        **evaluation["metrics"],
        "device": str(device),
        "num_steps": adam_steps + lbfgs_steps,
        "run_dir": str(run_dir),
        "wall_time_sec": float(previous_wall_time + (time.perf_counter() - start_time)),
    }
    save_predictions(run_dir, evaluation)
    if resample_snapshots:
        np.savez(run_dir / "resample_snapshots.npz", **resample_snapshots)
    save_json(run_dir / "metrics.json", metrics)
    save_json(run_dir / "train_history.json", history)

    print(f"Finished training. Metrics saved to {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
