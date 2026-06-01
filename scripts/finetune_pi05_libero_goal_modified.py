#!/usr/bin/env python3
"""
One-click finetuning script for LIBERO Goal dataset.

What this script does:
1) Convert TFDS dataset `libero_goal_no_noops` to LeRobot format.
2) Finetune from a local pretrained checkpoint (`pi05_libero`).
3) Expose a sibling alias path named `pi05_libero_goal_modified`.
"""

import dataclasses
import importlib.util
import pathlib
import shutil
import sys
import os
from typing import Optional

import tyro

import openpi.training.config as _config
from openpi.training import weight_loaders as _weight_loaders


@dataclasses.dataclass
class Args:
    # Raw TFDS parent dir, e.g. /data2/.../datasets
    raw_data_dir: str = "/data2/mxzhang/workspace/workspace2/datasets"
    raw_dataset_name: str = "libero_goal_no_noops"

    # Where LeRobot datasets are stored locally
    lerobot_home: str = "./openpi-assets/lerobot"
    # Local LeRobot repo id for converted dataset
    lerobot_repo_id: str = "mxzhang/libero_goal_modified"
    # Optional absolute dataset path. If provided, it overrides lerobot_home/repo_id resolution.
    # Example: /data/datasets/lerobot/mxzhang/libero_all
    lerobot_dataset_path: Optional[str] = None
    rebuild_lerobot_dataset: bool = False

    # Finetuning source checkpoint (must contain params/ and assets/)
    pretrained_checkpoint_dir: str = "./openpi-assets/checkpoints/pi05_libero"
    # Training config baseline
    base_config_name: str = "pi05_libero"
    # Experiment name under checkpoints/<base_config_name>/
    exp_name: str = "pi05_libero_goal_modified"

    # Output roots
    checkpoint_base_dir: str = "./openpi-assets/checkpoints"
    assets_base_dir: str = "./openpi-assets/assets"
    # Create this alias next to pi05_libero, pointing to the run dir
    sibling_alias_name: str = "pi05_libero_goal_modified"

    # Training runtime options
    overwrite: bool = True
    wandb_enabled: bool = True
    batch_size: int = 16
    fsdp_devices: int = 1
    disable_ema: bool = True
    num_workers: int = 0
    # Optional override for total train steps (e.g. 50000 for full-dataset training).
    num_train_steps: Optional[int] = None
    xla_mem_fraction: float = 0.9
    cuda_visible_devices: Optional[str] = None
    skip_data_conversion: bool = True


def _resolve_lerobot_location(args: Args) -> tuple[pathlib.Path, str]:
    lerobot_home = pathlib.Path(args.lerobot_home).resolve()
    lerobot_repo_id = args.lerobot_repo_id
    if args.lerobot_dataset_path is None:
        return lerobot_home, lerobot_repo_id

    dataset_path = pathlib.Path(args.lerobot_dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Provided lerobot_dataset_path does not exist: {dataset_path}")

    try:
        lerobot_repo_id = str(dataset_path.relative_to(lerobot_home))
        if not lerobot_repo_id or lerobot_repo_id == ".":
            raise ValueError(
                f"Invalid lerobot_dataset_path={dataset_path}. It cannot be the same path as lerobot_home={lerobot_home}."
            )
    except ValueError:
        # Fallback: infer [home]/[org]/[dataset] from the last two path parts.
        if len(dataset_path.parts) < 2:
            raise ValueError(f"Cannot infer repo_id from dataset path: {dataset_path}")
        lerobot_home = dataset_path.parent.parent
        lerobot_repo_id = f"{dataset_path.parent.name}/{dataset_path.name}"

    return lerobot_home, lerobot_repo_id


def _lerobot_dataset_path(args: Args) -> pathlib.Path:
    lerobot_home, lerobot_repo_id = _resolve_lerobot_location(args)
    return lerobot_home / lerobot_repo_id


def _is_lerobot_dataset_complete(args: Args) -> bool:
    dataset_path = _lerobot_dataset_path(args)
    tasks_file = dataset_path / "meta" / "tasks.jsonl"
    info_file = dataset_path / "meta" / "info.json"
    if not tasks_file.exists() or not info_file.exists():
        return False
    import json

    info = json.loads(info_file.read_text())
    return info.get("total_episodes", 0) > 0


def _convert_libero_goal_to_lerobot(args: Args) -> None:
    lerobot_home, lerobot_repo_id = _resolve_lerobot_location(args)
    # Set before importing lerobot dataset modules.
    os.environ["HF_LEROBOT_HOME"] = str(lerobot_home)

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    import tensorflow_datasets as tfds

    output_path = HF_LEROBOT_HOME / lerobot_repo_id
    tasks_file = output_path / "meta" / "tasks.jsonl"
    has_complete_metadata = output_path.exists() and tasks_file.exists()
    if output_path.exists():
        if args.rebuild_lerobot_dataset or not has_complete_metadata:
            reason = "forced rebuild" if args.rebuild_lerobot_dataset else "incomplete metadata"
            print(f"Removing existing LeRobot dataset ({reason}): {output_path}")
            shutil.rmtree(output_path)
        else:
            print(f"LeRobot dataset already exists, skip conversion: {output_path}")
            return

    print(f"Converting TFDS '{args.raw_dataset_name}' from {args.raw_data_dir} -> {output_path}")
    dataset = LeRobotDataset.create(
        repo_id=lerobot_repo_id,
        robot_type="panda",
        fps=10,
        features={
            "image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    raw_dataset = tfds.load(args.raw_dataset_name, data_dir=args.raw_data_dir, split="train")
    num_eps = 0
    for episode in raw_dataset:
        for step in episode["steps"].as_numpy_iterator():
            dataset.add_frame(
                {
                    "image": step["observation"]["image"],
                    "wrist_image": step["observation"]["wrist_image"],
                    "state": step["observation"]["state"],
                    "actions": step["action"],
                    "task": step["language_instruction"].decode(),
                }
            )
        dataset.save_episode()
        num_eps += 1

    print(f"LeRobot conversion finished. Episodes: {num_eps}")


def _build_train_config(args: Args) -> _config.TrainConfig:
    _, lerobot_repo_id = _resolve_lerobot_location(args)
    pretrained_ckpt = pathlib.Path(args.pretrained_checkpoint_dir).resolve()
    if not (pretrained_ckpt / "params").exists():
        raise FileNotFoundError(f"Missing params dir: {pretrained_ckpt / 'params'}")
    if not (pretrained_ckpt / "assets").exists():
        raise FileNotFoundError(f"Missing assets dir: {pretrained_ckpt / 'assets'}")

    config = _config.get_config(args.base_config_name)

    # Reuse normalization stats from the source pi05_libero assets.
    data_factory = dataclasses.replace(
        config.data,
        repo_id=lerobot_repo_id,
        assets=dataclasses.replace(
            config.data.assets,
            assets_dir=str((pretrained_ckpt / "assets").resolve()),
            asset_id="physical-intelligence/libero",
        ),
    )

    config = dataclasses.replace(
        config,
        exp_name=args.exp_name,
        checkpoint_base_dir=str(pathlib.Path(args.checkpoint_base_dir).resolve()),
        assets_base_dir=str(pathlib.Path(args.assets_base_dir).resolve()),
        data=data_factory,
        weight_loader=_weight_loaders.CheckpointWeightLoader(str((pretrained_ckpt / "params").resolve())),
        overwrite=args.overwrite,
        wandb_enabled=args.wandb_enabled,
        batch_size=args.batch_size,
        fsdp_devices=args.fsdp_devices,
        ema_decay=None if args.disable_ema else config.ema_decay,
        num_workers=args.num_workers,
        num_train_steps=args.num_train_steps if args.num_train_steps is not None else config.num_train_steps,
    )
    # Ensure batch size is divisible by visible device count.
    # For CUDA_VISIBLE_DEVICES=3,4,5, default pi05_libero batch_size=256 would fail.
    if args.cuda_visible_devices:
        num_devices = len([d for d in args.cuda_visible_devices.split(",") if d.strip()])
        if num_devices > 0 and config.batch_size % num_devices != 0:
            new_batch_size = (config.batch_size // num_devices) * num_devices
            if new_batch_size <= 0:
                raise ValueError(
                    f"Invalid derived batch size {new_batch_size} for num_devices={num_devices}. "
                    "Please increase batch size or reduce number of devices."
                )
            print(
                f"Adjusting batch_size from {config.batch_size} to {new_batch_size} "
                f"to be divisible by num_devices={num_devices}."
            )
            config = dataclasses.replace(config, batch_size=new_batch_size)
    return config


def _create_sibling_alias(args: Args) -> pathlib.Path:
    ckpt_root = pathlib.Path(args.checkpoint_base_dir).resolve()
    run_dir = ckpt_root / args.base_config_name / args.exp_name
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    alias_path = ckpt_root / args.sibling_alias_name
    if alias_path.exists() or alias_path.is_symlink():
        if alias_path.is_dir() and not alias_path.is_symlink():
            shutil.rmtree(alias_path)
        else:
            alias_path.unlink()
    alias_path.symlink_to(run_dir, target_is_directory=True)
    return alias_path


def main(args: Args) -> None:
    lerobot_home, lerobot_repo_id = _resolve_lerobot_location(args)
    # Must be set before importing train/data loader modules,
    # otherwise lerobot constants may lock to default cache path.
    os.environ["HF_LEROBOT_HOME"] = str(lerobot_home)

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    train_py = repo_root / "scripts" / "train.py"
    if not train_py.exists():
        raise FileNotFoundError(f"Could not find training entry script: {train_py}")
    spec = importlib.util.spec_from_file_location("openpi_train_script", str(train_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from: {train_py}")
    train_script = importlib.util.module_from_spec(spec)
    sys.modules["openpi_train_script"] = train_script
    spec.loader.exec_module(train_script)

    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.xla_mem_fraction)

    if args.skip_data_conversion:
        if not _is_lerobot_dataset_complete(args):
            dataset_path = _lerobot_dataset_path(args)
            raise FileNotFoundError(
                f"LeRobot dataset is incomplete: {dataset_path}\n"
                "Missing meta/tasks.jsonl or total_episodes=0.\n"
                "Re-run with --args.no-skip-data-conversion to convert from local TFDS data."
            )
        import json

        info = json.loads((_lerobot_dataset_path(args) / "meta" / "info.json").read_text())
        print(
            f"Using pre-converted LeRobot dataset: {_lerobot_dataset_path(args)} "
            f"(episodes={info.get('total_episodes', 0)}, frames={info.get('total_frames', 0)})"
        )
    else:
        print(f"Converting into repo_id={lerobot_repo_id} under HF_LEROBOT_HOME={lerobot_home}")
        _convert_libero_goal_to_lerobot(args)

    train_config = _build_train_config(args)
    print(
        "Starting finetune with "
        f"exp_name={train_config.exp_name}, repo_id={lerobot_repo_id}, num_train_steps={train_config.num_train_steps}"
    )
    train_script.main(train_config)

    alias = _create_sibling_alias(args)
    print("Finetune finished.")
    print(f"Run dir: {(pathlib.Path(args.checkpoint_base_dir).resolve() / args.base_config_name / args.exp_name)}")
    print(f"Sibling alias: {alias}")


if __name__ == "__main__":
    tyro.cli(main)
