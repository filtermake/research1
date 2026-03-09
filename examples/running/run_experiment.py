import os
from typing import List

from benchmarl.experiment.callback import Callback
from benchmarl.algorithms import MappoConfig, MaddpgConfig, IppoConfig, QmixConfig, MasacConfig, IddpgConfig
from benchmarl.environments import ElectronicWarfareTaskV4
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from benchmarl.eval_results import load_and_merge_json_dicts, Plotting

import time
import traceback
from tensordict import TensorDictBase
import torch


os.environ["WAANDB_API_KEY"] = 'b136bca64e005acba96d588a42ac398822795098'
os.environ["WANDB_MODE"] = "offline"

import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，避免GUI问题
import matplotlib.pyplot as plt

class SaveBestModelCallback(Callback):
    def __init__(self, file_name="best_checkpoint.pt"):
        """
        保存评估奖励最高的完整模型检查点。

        Args:
            file_name (str): 保存的文件名，默认 'best_checkpoint.pt'
        """
        super().__init__()
        self.best_reward = float('-inf')
        self.file_name = file_name
        self.experiment = None

    def on_train_start(self, experiment):
        """获取 experiment 对象"""
        self.experiment = experiment

    def on_evaluation_end(self, rollouts: List[TensorDictBase]):
        """
        在每次评估结束时触发。
        修复：rollouts 是一个 TensorDict 的列表，需要遍历处理。
        """
        if not rollouts:
            return

        total_return = 0.0
        count = 0

        # 遍历列表中的每一个 rollout (通常对应并行的评估环境数据)
        for rollout in rollouts:
            # 获取奖励: ("next", "reward")
            # 形状通常为: [n_envs, n_steps, n_agents] 或 [n_envs, n_steps, 1]
            rewards = rollout.get(("next", "reward"))

            if rewards is None:
                continue

            # 1. 计算每个回合的总回报 (Return)
            # sum(dim=1) 表示在时间维度上求和
            episode_returns = rewards.sum(dim=1)

            # 2. 计算当前这批数据的平均分
            # mean() 会对 环境维度(dim=0) 和 智能体维度(dim=2,如果有) 求平均
            batch_mean_reward = episode_returns.mean().item()

            total_return += batch_mean_reward
            count += 1

        if count == 0:
            return

        # 计算所有评估数据的总平均分
        current_mean_reward = total_return / count

        # 比较并保存
        if current_mean_reward > self.best_reward:
            print(f"\n🏆 [BestModel] 新纪录! 奖励: {self.best_reward:.2f} -> {current_mean_reward:.2f}")
            self.best_reward = current_mean_reward
            self._save_model()
        else:
            print(f"   [BestModel] 当前奖励: {current_mean_reward:.2f} (最高: {self.best_reward:.2f})")

    def _save_model(self):
        if not self.experiment:
            return

        # 确定保存路径
        save_dir = self.experiment.folder_name
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        file_path = os.path.join(save_dir, self.file_name)

        try:
            # 保存完整检查点 (Full Checkpoint)
            state = self.experiment.state_dict()
            torch.save(state, file_path)

            print(f"💾 [BestModel] 完整检查点已保存至: {file_path}")

        except Exception as e:
            print(f"❌ [BestModel] 保存失败: {e}")

class LRSchedulerCallback(Callback):
    def __init__(self, total_iters, start_factor=1.0, end_factor=0.01, method="linear"):
        """
        初始化学习率调度器回调。

        Args:
            total_iters (int): 总的调度步数
            start_factor (float): 初始学习率乘数 (用于 linear 模式)
            end_factor (float): 结束时的学习率乘数 (用于 linear/cosine 模式)
            method (str): 'linear', 'cosine' 或 'multistage' (分阶段)
        """
        super().__init__()
        self.total_iters = total_iters
        self.start_factor = start_factor
        self.end_factor = end_factor
        self.method = method
        self.schedulers = []

    def on_train_start(self, experiment):
        """在训练开始时被调用，用于绑定优化器"""
        if not hasattr(experiment, "optimizers") or not experiment.optimizers:
            print("⚠️ Warning: LRSchedulerCallback 未找到优化器，学习率衰减将不生效。")
            return

        print(f"\n=== 初始化学习率调度器 ({self.method}) ===")
        print(f"总调度步数: {self.total_iters}")

        for name, optimizer in experiment.optimizers.items():
            # 获取优化器的初始学习率 (Base LR)
            # 假设所有参数组的初始LR相同，取第一个
            base_lr = optimizer.param_groups[0]['lr']

            if self.method == "linear":
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=self.start_factor,
                    end_factor=self.end_factor,
                    total_iters=self.total_iters
                )
            elif self.method == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=self.total_iters,
                    eta_min=base_lr * self.end_factor
                )
            elif self.method == "multistage":
                # === 分阶段学习率逻辑 ===
                # 定义 Lambda 函数：输入 current_step，返回 lr_factor
                # 实际 LR = base_lr * lr_factor
                # 因此 lr_factor = target_lr / base_lr

                def lr_lambda(current_step):
                    # 计算当前进度 (0.0 ~ 1.0)
                    progress = current_step / self.total_iters

                    if progress < 0.10:
                        target_lr = 0.000015
                    elif progress < 0.30:
                        target_lr = 0.000006
                    elif progress < 0.70: # 70% ~ 100%
                        target_lr = 0.000003
                    else:
                        target_lr = 0.000001

                    # 防止除以0（虽然base_lr不应该为0）
                    return target_lr / base_lr if base_lr > 0 else 0.0

                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lr_lambda=lr_lambda
                )
                print(f"   -> 配置分阶段策略: <30%: 1.5e-5 | 30-70%: 0.5e-5 | >70%: 1e-6")

            else:
                raise ValueError(f"Unsupported scheduler method: {self.method}")

            self.schedulers.append(scheduler)
            print(f"✅ 已为组 '{name}' 绑定调度器 (Base LR: {base_lr:.8f})")

    def on_train_step_end(self, batch):
        """在每个训练循环(采集+更新)结束后调用"""
        for scheduler in self.schedulers:
            scheduler.step()

        # 打印当前学习率以便调试
        if self.schedulers:
            # 获取第一个参数组的当前学习率
            current_lr = self.schedulers[0].get_last_lr()[0]
            # 为了避免日志刷屏，可以只在特定步数打印，或者简单地每一步都打印(取决于训练速度)
            # print(f"Step LR: {current_lr:.8f}")

def create_custom_experiment_config():
    """创建自定义的实验配置"""

    # 获取当前脚本目录
    basedir = os.path.dirname(os.path.abspath(__file__))
    save_folder = os.path.join(os.path.dirname(os.path.dirname(basedir)), "models")

    # 自定义实验参数
    custom_config = ExperimentConfig(
        # 设备配置
        sampling_device="cuda",
        train_device="cuda",
        buffer_device="cuda",

        # 策略和动作配置
        share_policy_params=True,
        prefer_continuous_actions=True,
        collect_with_grad=False,
        parallel_collection=False,

        # 学习参数
        gamma=0.99,  # 折扣因子
        lr=0.00002,  # 学习率
        adam_eps=0.000001,
        clip_grad_norm=True,
        clip_grad_val=10,

        # 目标网络更新
        soft_target_update=True,
        polyak_tau=0.005,
        hard_target_update_frequency=10,

        # 探索策略
        exploration_eps_init=0.8,
        exploration_eps_end=0.001,
        exploration_anneal_frames=None,

        # 训练控制
        max_n_iters=None,
        max_n_frames=900_000,  # 训练帧数

        # On-policy算法参数
        on_policy_collected_frames_per_batch=3000,  # 批量大小
        on_policy_n_envs_per_worker=10,  # 环境数量
        on_policy_n_minibatch_iters=6,  # minibatch迭代次数
        on_policy_minibatch_size=600,

        # Off-policy算法参数
        off_policy_collected_frames_per_batch=3000,  # 批量大小
        off_policy_n_envs_per_worker=10,  # 环境数量
        off_policy_n_optimizer_steps=1000,  # 优化步数
        off_policy_train_batch_size=4096,  # 训练批量大小
        off_policy_memory_size=300_000,  # 重放缓冲区大小
        off_policy_init_random_frames=15_000,
        off_policy_use_prioritized_replay_buffer=False,
        off_policy_prb_alpha=0.6,
        off_policy_prb_beta=0.4,

        # 评估配置
        evaluation=True,
        render=False,
        evaluation_interval=9_000,  # 评估间隔
        evaluation_episodes=10,  # 评估episode数量
        evaluation_deterministic_actions=True,
        evaluation_static=False,

        # 日志配置
        loggers=["csv", "wandb"],
        project_name="ElectronicWarfare_MARL",  # 自定义项目名称
        wandb_extra_kwargs={
          "entity": "liujinjie13132882161-heu",  # 替换为你的团队名
          "tags": ["electronic_warfare", "star_topology", "partial_observable"],
          "notes": "10 agents with 2 command and 8 normal platforms"
        },
        create_json=True,

        # 保存和恢复配置
        save_folder=save_folder,
        restore_file=None,
        restore_map_location=None,
        checkpoint_interval=900_000,  # 设置检查点间隔
        checkpoint_at_end=True,
        keep_checkpoints_num=5,  # 增加保留的检查点数量
    )

    return custom_config

if __name__ == "__main__":
    # Load experiment configuration
    experiment_config = create_custom_experiment_config()

    # Load task
    task = ElectronicWarfareTaskV4.EW_TASK_V4.get_from_yaml()
    task.config['evaluation_mode'] = False

    # Load algorithm configuration
    algorithm_config = MasacConfig.get_from_yaml()

    # 2.
    actor_model_config = MlpConfig.get_from_yaml()
    actor_model_config.num_cells = [256,256]

    # 3.
    critic_model_config = MlpConfig.get_from_yaml()
    critic_model_config.num_cells = [384,256,128]

    # Create experiment
    experiment = Experiment(
        task=task,
        algorithm_config=algorithm_config,
        model_config=actor_model_config,
        critic_model_config=critic_model_config,
        seed=0,
        callbacks=[],
        config=experiment_config,
    )

    # Run training
    experiment.run()
