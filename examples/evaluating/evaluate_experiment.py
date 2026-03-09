
import os
import sys
import pickle
import shutil
import pathlib
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch

# ==========================================
# 添加这部分代码来修复 Windows 上的路径报错
# ==========================================
temp = pathlib.PosixPath
pathlib.PosixPath = pathlib.WindowsPath
# ==========================================

from benchmarl.experiment import Experiment
from evaluation_callback import EvaluationCSVCallback
from examples.running.run_experiment import MyCallbackA, LRSchedulerCallback, SaveBestModelCallback

# Add project root path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))


def fix_config_for_evaluation(config_path: Path, num_episodes: int = 100):
    """Fix config.pkl for evaluation"""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Backup original config
    backup_path = config_path.with_suffix('.pkl.backup')
    if not backup_path.exists():
        shutil.copy(config_path, backup_path)

    # Read config
    configs = []
    with open(config_path, 'rb') as f:
        for i in range(8):
            try:
                config = pickle.load(f)
                configs.append(config)
            except EOFError:
                configs.append(None)

    # Modify task config for evaluation mode
    if configs[1] is not None:
        task_config = configs[1]
        if isinstance(task_config, dict):
            task_config['evaluation_mode'] = True
            configs[1] = task_config
        print(f"[Config] Set evaluation_mode=True in task config")

    # Modify experiment config
    if len(configs) > 5 and configs[5] is not None:
        experiment_config = configs[5]
        experiment_config.loggers = []
        experiment_config.parallel_collection = False
        experiment_config.create_json = False
        experiment_config.render = False
        experiment_config.evaluation = True
        experiment_config.evaluation_episodes = num_episodes
        experiment_config.evaluation_deterministic_actions = False
        configs[5] = experiment_config
        print(f"[Config] Set experiment evaluation parameters")

    # Clear callbacks
    configs[7] = []
    print(f"[Config] Cleared existing callbacks")

    # Rewrite config
    with open(config_path, 'wb') as f:
        for config in configs:
            pickle.dump(config, f)

    print(f"[Config] Config fixed for evaluation with {num_episodes} episodes in EVALUATION MODE")


def evaluate_model(
        model_path: str,
        checkpoint_file: str = None,
        num_episodes: int = 100,
        result_dir: str = None,
        record_level: str = "step",
        save_interval: int = 1,
        include_tensor_data: bool = True,
        skip_first_episode: bool = True,
        debug: bool = False
):
    """
    Evaluate trained model

    Args:
        model_path: Model directory path
        checkpoint_file: Checkpoint filename
        num_episodes: Number of evaluation episodes
        result_dir: Results save directory
        record_level: Recording level ("step" or "episode")
        save_interval: Interval for step-level recording
        include_tensor_data: Whether to save detailed tensor data
        skip_first_episode: Whether to skip the first episode (warm-up)
        debug: Enable debug output

    Returns:
        Evaluation results dictionary
    """

    print(f"\n{'=' * 60}")
    print(f"Starting Model Evaluation")
    print(f"{'=' * 60}")

    # Build full path
    if checkpoint_file:
        restore_file = os.path.join(model_path, "checkpoints", checkpoint_file)
    else:
        # Find latest checkpoint
        checkpoint_dir = Path(model_path) / "checkpoints"
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("checkpoint_*.pt"))
            if checkpoints:
                # Sort by step number in filename
                checkpoints.sort(key=lambda x: int(x.stem.split('_')[1]))
                restore_file = str(checkpoints[-1])
                print(f"[Eval] Found latest checkpoint: {checkpoints[-1].name}")
            else:
                restore_file = model_path
                print(f"[Eval] No checkpoints found, using model directory")
        else:
            restore_file = model_path
            print(f"[Eval] Checkpoint directory not found, using model directory")

    print(f"[Eval] Loading model from: {restore_file}")

    # Fix config file
    if Path(restore_file).is_file():
        config_path = Path(restore_file).parent.parent / "config.pkl"
    else:
        config_path = Path(restore_file) / "config.pkl"

    fix_config_for_evaluation(config_path, num_episodes)

    # Reload experiment from file
    from benchmarl.hydra_config import reload_experiment_from_file
    experiment = reload_experiment_from_file(str(restore_file))

    # Create evaluation callback
    if result_dir is None:
        result_dir = Path(__file__).parent.parent.parent / "results" / "evaluation_data"

    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Eval] Results will be saved to: {result_dir}")

    eval_callback = EvaluationCSVCallback(
        save_dir=str(result_dir),
        record_level=record_level,
        save_interval=save_interval,
        max_episodes_per_eval=num_episodes,
        include_tensor_data=include_tensor_data,
        skip_first_episode=skip_first_episode,
        debug=debug,
        save_training_data=False  # Evaluation mode, not training
    )
    experiment.callbacks = [eval_callback]

    print(f"\n[Eval] Configuration:")
    print(f"  - Number of episodes: {num_episodes}")
    print(f"  - Record level: {record_level}")
    print(f"  - Save interval: {save_interval}")
    print(f"  - Include tensor data: {include_tensor_data}")
    print(f"  - Skip first episode: {skip_first_episode}")
    print(f"  - Debug mode: {debug}")

    print(f"\n[Eval] Starting evaluation...")

    # Execute evaluation
    experiment.evaluate()

    # Get summary statistics
    summary = eval_callback.get_summary_statistics()

    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)
    if summary:
        print(f"Total episodes evaluated: {summary.get('total_episodes', 0)}")
        if 'metrics' in summary:
            print(f"\nKey Metrics Summary:")
            for metric_name, metric_data in summary['metrics'].items():
                print(f"  {metric_name}:")
                print(f"    Mean: {metric_data['overall_mean']:.4f} (±{metric_data['overall_std']:.4f})")
                print(f"    Range: [{metric_data['overall_min']:.4f}, {metric_data['overall_max']:.4f}]")

        if 'detailed_data' in summary:
            print(f"\nDetailed Data Records:")
            for key, value in summary['detailed_data'].items():
                print(f"  {key}: {value}")

    print(f"\n[Eval] All results saved to: {result_dir}")
    print(f"{'=' * 60}\n")

    return summary


if __name__ == "__main__":
    # Set model path
    model_path = r"D:\paper\xiaolunwen_2\model_2\mappo_ew_task_v4_mlp__7d8cc6b1_25_11_17-12_40_25"

    # Execute evaluation
    summary = evaluate_model(
        model_path=model_path,
        checkpoint_file=None,  # Use latest checkpoint
        num_episodes=10,  # Evaluate 10 episodes
        record_level="step",  # Record step-level data
        save_interval=1,  # Record every step
        include_tensor_data=True,  # Save all detailed tensor data
        skip_first_episode=False,  # Skip first episode (warm-up)
        debug=False  # Set to True for detailed debug output
    )

    # Print final summary
    if summary:
        print("\nFinal Summary:")
        print(f"  Total evaluations: {summary.get('total_evaluations', 0)}")
        print(f"  Total episodes: {summary.get('total_episodes', 0)}")
        print(f"  Episodes skipped: {summary.get('episodes_skipped', 0)}")