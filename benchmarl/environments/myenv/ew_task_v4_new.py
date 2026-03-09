"""
基于星型拓扑的多智能体电磁对抗任务 - v4版本（敌方离散档位贪婪策略）【时序修正版 v2】
严格按照md文档实现
核心特性:
1. 通信频率自动调谐机制
2. 智能化干扰策略(针对星型拓扑)
3. 简化的被动侦察模型(SINR驱动)
4. 完整的观测空间归一化
5. 可变通信功率控制
6. 电磁优势度评价指标
7. 敌方基于效用函数的贪婪策略

【v4修正版v2更新内容】:
=== 时序修正 ===
- 修正执行顺序：先侦察→后干扰（确保干扰决策基于最新信念）
- 解耦运动决策和干扰决策：移除运动效用函数中的干扰项
- 干扰权重设为0，运动决策专注于通信、隐蔽、侦察三要素
- 干扰目标选择独立进行，基于最新的侦察信念

=== 稳定性优化 ===
- 敌方决策频率：每5步决策一次（降低80%计算量，减少策略循环）
- 物理运动：每步都按当前速度/方向继续运动，保持连续性
- 决策分层：决策层5步更新，执行层每步运动

=== 奖励工程 ===
- 干扰奖励重设计：平衡型多维度奖励（选择0.15+目标0.15~0.25+接近0~0.25+效果0~0.35）
- 鼓励主动对抗：即使未成功干扰也有基础奖励，避免消极避战
- 目标价值区分：干扰指挥平台（0.25）> 作战平台（0.15）
- 距离优化：使用高斯函数，最优距离4km
- 权重调整：干扰权重0.5→0.6，侦察权重0.3→0.4，连接权重0.2→0.5
"""

import random
import torch
from pettingzoo import ParallelEnv
import copy
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from gymnasium import spaces
from torchrl.data import CompositeSpec, Composite, UnboundedContinuousTensorSpec
from torchrl.envs import EnvBase, PettingZooWrapper
from benchmarl.environments.common import Task, TaskClass
from benchmarl.utils import DEVICE_TYPING

EPS = 1e-9

class ElectronicWarfareEnvV4(ParallelEnv):
    """
    电磁对抗环境 - v4版本（敌方贪婪策略）
    6v6配置 (1指挥+5作战 vs 1指挥+5作战)
    地图尺寸: 8km x 8km
    """

    metadata = {"render_modes": ["human"], "name": "electronic_warfare_v4"}

    def __init__(self, render_mode=None, evaluation_mode=False):
        super().__init__()

        self.evaluation_mode = evaluation_mode

        # ========== 基础配置 ==========
        self.N = 6  # 我方智能体总数
        self.M = 6  # 敌方设备总数
        self.num_command = 1
        self.num_normal = 5

        # 敌方角色分组
        self.enemy_roles = {
            'command': [0],
            'normal': list(range(1, self.M))
        }

        # 时间参数
        self.dt = 0.5  # 秒
        self.max_steps = 300
        self.current_step = 0

        # 物理常数
        self.c = 3e8  # 光速
        self.thermal_noise_density = -174  # dBm/Hz
        self.noise_figure = 5  # dB

        # 地图边界 - 8km x 8km
        self.map_bounds = {
            'x': [0, 8000],
            'y': [0, 8000],
        }

        # AOI区域中心
        self.aoi_center = np.array([4000, 4000])

        # 创建智能体
        self.possible_agents = []
        for i in range(self.N):
            if i < self.num_command:
                self.possible_agents.append(f"command_{i}")
            else:
                self.possible_agents.append(f"normal_{i - self.num_command}")

        self.agent_name_mapping = dict(zip(self.possible_agents, range(self.N)))
        self.agents = self.possible_agents[:]

        # 标记指挥平台和普通平台
        self.command_agents = [agent for agent in self.possible_agents if agent.startswith("command_")]
        self.normal_agents = [agent for agent in self.possible_agents if agent.startswith("normal_")]

        # 初始化所有参数
        self._init_all_parameters()

        # 初始化通信网络和信念系统
        self.comm_network = {}
        self.enemy_comm_network = {}
        self.beliefs = {}
        self.enemy_beliefs = {}

        # 存储原始侦察结果(用于metrics)
        self.raw_friendly_detections = {}
        self.raw_enemy_detections = {}

        # 初始化胜利条件相关
        self.omega_em_history = []

        self.render_mode = render_mode

    def _init_all_parameters(self):
        """初始化所有系统参数"""
        self._init_platform_params()
        self._init_enemy_params()
        self._init_comm_params()
        self._init_recon_params()
        self._init_jam_params()
        self._init_safety_params()
        self._init_reward_params()

    def _init_platform_params(self):
        """初始化平台参数 - 按照md文档v4"""
        # 指挥平台参数
        self.command_params = {
            'comm_power_range': [0, 0.2],  # W (可变功率)
            'comm_freq_range': [1.0e9, 1.6e9],  # Hz
            'comm_bandwidth': 50e6,  # 50 MHz
            'comm_range': 15000,  # m
            'tx_gain': 0,  # dBi
            'rx_gain': 0,  # dBi
            'max_speed': 150,  # m/s
            'min_speed': 30,  # m/s
        }

        # 作战平台参数
        self.normal_params = {
            'comm_power_range': [0, 0.1],  # W (可变功率)
            'comm_freq_range': [1.0e9, 1.6e9],  # Hz
            'comm_bandwidth': 10e6,  # 10 MHz
            'recon_freq_range': [1.0e9, 1.6e9],  # Hz
            'recon_bandwidth': 100e6,  # 100 MHz
            'jam_power': 1,  # W (固定)
            'jam_freq_range': [1.0e9, 1.6e9],  # Hz
            'jam_bandwidth': 80e6,  # 80 MHz
            'tx_gain': 0,  # dBi
            'rx_gain': 0,  # dBi
            'recon_rx_gain': 8,  # dBi
            'jam_tx_gain': 0,  # dBi
            'max_speed': 180,  # m/s
            'min_speed': 20,  # m/s
            'comm_range': 15000,  # m
        }

    def _init_enemy_params(self):
        """初始化敌方参数 - 对称配置"""
        # 敌方指挥平台
        self.enemy_command_params = {
            'comm_power_range': [0, 0.2],  # W
            'comm_bandwidth': 50e6,  # 50 MHz
            'comm_range': 15000,  # m
            'comm_freq_range': [1.0e9, 1.6e9],  # Hz
            'tx_gain': 0,  # dBi
            'rx_gain': 0,  # dBi
            'max_speed': 150,  # m/s
            'min_speed': 30,  # m/s
        }

        # 敌方作战平台
        self.enemy_normal_params = {
            'comm_power_range': [0, 0.1],  # W
            'comm_bandwidth': 10e6,  # 10 MHz
            'jam_power': 1,  # W
            'jam_bandwidth': 80e6,  # 80 MHz
            'recon_bandwidth': 100e6,  # 100 MHz
            'comm_freq_range': [1.0e9, 1.6e9],  # Hz
            'jam_freq_range': [1.0e9, 1.6e9],  # Hz
            'recon_freq_range': [1.0e9, 1.6e9],  # Hz
            'tx_gain': 0,  # dBi
            'rx_gain': 0,  # dBi
            'recon_rx_gain': 8,  # dBi
            'jam_tx_gain': 0,  # dBi
            'max_speed': 180,  # m/s
            'min_speed': 20,  # m/s
            'comm_range': 15000,  # m
        }

        # 敌方贪婪策略参数
        self.enemy_greedy_params = {
            'motion_comm_weight': 0.35,  # 运动选择（作战）：通信效用权重（提高）
            'motion_stealth_weight': 0.25,  # 运动选择（作战）：隐蔽效用权重（提高）
            'motion_recon_weight': 0.40,  # 运动选择（作战）：侦察效用权重（提高）
            'motion_jam_weight': 0.0,  # 运动选择（作战）：干扰效用权重（移除，干扰决策独立进行）
            'cmd_motion_comm_weight': 0.6,  # 运动选择（指挥）：通信效用权重
            'cmd_motion_stealth_weight': 0.4,  # 运动选择（指挥）：隐蔽效用权重
        }

        # 敌方决策频率控制
        self.enemy_decision_freq = 3  # 每3步决策一次
        self.enemy_last_decision_step = {i: -999 for i in range(self.M)}  # 记录每个敌方平台上次决策的步数

    def _init_comm_params(self):
        """初始化通信参数"""
        self.sinr_min = 3  # dB
        self.sinr_max = 20  # dB
        self.sinr_mid = (self.sinr_min + self.sinr_max) / 2  # 11.5 dB
        self.k = 4 / (self.sinr_max - self.sinr_min)  # ≈ 0.235
        self.protocol_efficiency = 0.95
        self.star_topo_gain = 2  # dB

    def _init_recon_params(self):
        """初始化侦察参数"""
        # 接收机状态门限
        self.receiver_linear_limit = -30  # dBm
        self.receiver_saturate_limit = -10  # dBm
        self.receiver_compress_alpha = 0.3

        # 通信信号检测参数
        self.sinr_min_comm_detect = -5  # dB
        self.sinr_max_comm_detect = 15  # dB

        # 检测阈值
        self.detect_threshold = 0.2

        # 观测不确定度基础参数
        self.obs_uncertainty_base = {
            'position': 50,  # 米
            'velocity': 5,  # 米/秒
            'heading': 0.1,  # rad
            'frequency': 15e6,  # Hz
            'power': 0.03  # W
        }

        # 传输噪声基础系数
        self.transmission_noise_base = {
            'position': 20,  # 米
            'velocity': 2,  # 米/秒
            'heading': 0.05,  # rad
            'frequency': 5e6,  # Hz
            'power': 0.01  # W
        }

    def _init_jam_params(self):
        """初始化干扰参数"""
        # 干扰目标选择权重
        self.jam_target_weights = {
            'type_priority': 0.7,
            'distance_factor': 0.3,
        }

        # 类型优先级
        self.target_type_priority = {
            'command': 1.0,
            'normal': 0.8,
        }

    def _init_safety_params(self):
        """初始化安全参数"""
        self.safety_params = {
            'd_safe': 350,  # 安全距离 m
            'collision_penalty_coef': 15,
        }

    def _init_reward_params(self):
        """初始化奖励参数"""
        self.reward_weights = {
            'global': 0.6,
            'local': 0.4,
            'global_coef': 2.0,
            'conflict_penalty': 1.0,
        }

        # 电磁优势度参数
        self.em_advantage_weights = {
            'w_comm': 0.6,  # 通信势能权重
            'w_stealth': 0.4,  # 隐蔽势能权重
        }

        # 指挥平台局部奖励权重
        self.cmd_reward_weights = {
            'connectivity': 1.0,
            'collision': 1.0,
        }

        # 作战平台局部奖励权重
        self.normal_reward_weights = {
            'jamming': 0.6,  # 0.5 → 0.6（提高干扰重要性，鼓励主动对抗）
            'reconnaissance': 0.4,  # 0.3 → 0.4（保持侦察积极性）
            'recon_count': 0.5,
            'recon_new': 0.5,
            'connectivity': 0.5,  # 0.2 → 0.5（提高通信连接重要性）
            'collision': 1.0,
        }

        # 频谱冲突权重
        self.spectrum_conflict_weight = 0.5

    def observation_space(self, agent):
        """定义观测空间 - 归一化版本"""
        is_command = agent in self.command_agents

        if is_command:
            # 指挥平台: 98维
            total_dim = 98
        else:
            # 作战平台: 100维
            total_dim = 100

        return spaces.Box(
            low=0.0,
            high=1.0,
            shape=(total_dim,),
            dtype=np.float32
        )

    def action_space(self, agent):
        """定义动作空间"""
        is_command = agent in self.command_agents

        if is_command:
            # 指挥平台: 4维 [Δv, Δθ, Δf_center^comm, P^comm]
            return spaces.Box(
                low=np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32
            )
        else:
            # 作战平台: 5维 [Δv, Δθ, Δf_center^comm, P^comm, Δf_center^recon]
            # 注意:第6维(Δf_center^jam)由策略自动设置,不使用动作值
            return spaces.Box(
                low=np.array([-1.0, -1.0, -1.0, 0.0, -1.0, ], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, ], dtype=np.float32),
                dtype=np.float32
            )

    def reset(self, seed=None, options=None):
        """重置环境"""
        if seed is not None:
            np.random.seed(seed)

        self.current_step = 0
        self.agents = self.possible_agents[:]

        # 初始化我方平台状态
        self.agent_states = {}
        for i, agent in enumerate(self.agents):
            if agent in self.command_agents:
                self.agent_states[agent] = self._init_command_state(i)
            else:
                self.agent_states[agent] = self._init_normal_state(i - self.num_command)

        # 初始化敌方状态
        self.enemy_states = self._init_enemy_states()

        # 重置敌方决策步数记录
        self.enemy_last_decision_step = {i: -999 for i in range(self.M)}

        # 初始化信念状态
        self._init_beliefs()

        # 初始化通信网络
        self._update_comm_network()
        self._update_enemy_comm_network()

        # 初始化电磁优势度历史
        self.omega_em_history = []

        # 执行初始侦察和信念更新
        friendly_detections = self._perform_reconnaissance()
        enemy_detections = self._enemy_reconnaissance()

        # 保存原始侦察结果
        self.raw_friendly_detections = friendly_detections
        self.raw_enemy_detections = enemy_detections

        self._update_beliefs(friendly_detections)
        self._update_enemy_beliefs(enemy_detections)

        # 计算初始电磁优势度
        omega_em = self._compute_electromagnetic_advantage()
        self.omega_em_history.append(omega_em)

        # 获取初始观测
        observations = self._get_all_observations()

        # 创建info字典
        infos = self._create_info_dict()

        return observations, infos

    def _init_command_state(self, cmd_idx):
        """初始化指挥平台状态 - 左下角部署"""
        # 左下角区域 (1000, 1000) ± 500
        base_position = np.array([1000, 1000], dtype=np.float32)
        position = base_position + np.random.uniform(-500, 500, 2)

        # 朝向地图中心即右上
        direction_to_center = self.aoi_center - position
        direction_to_center = direction_to_center / np.linalg.norm(direction_to_center)

        initial_speed = self.command_params['min_speed'] + np.random.random() * 30
        initial_velocity = initial_speed * direction_to_center

        # 频率初始化
        comm_range = self.command_params['comm_freq_range']
        bandwidth = self.command_params['comm_bandwidth']
        f_center = np.random.uniform(comm_range[0] + bandwidth / 2, comm_range[1] - bandwidth / 2)

        return {
            'type': 'command',
            'position': position,
            'velocity': initial_velocity.astype(np.float32),
            'speed': initial_speed,
            'heading': np.arctan2(direction_to_center[1], direction_to_center[0]),
            'comm_freq_center': f_center,
            'comm_freq_low': f_center - bandwidth / 2,
            'comm_freq_high': f_center + bandwidth / 2,
            'comm_power': sum(self.command_params['comm_power_range'])/len(self.command_params['comm_power_range']),  # 初始功率0.05W
            'tx_gain': self.command_params['tx_gain'],
            'rx_gain': self.command_params['rx_gain'],
            'comm_range': self.command_params['comm_range'],
            'comm_power_range': self.command_params['comm_power_range'],
        }

    def _init_normal_state(self, normal_idx):
        """初始化作战平台状态 - 左下角圆形分散部署"""
        # 左下角区域圆形分散
        angle = 2 * np.pi * normal_idx / self.num_normal
        radius = 800 + np.random.uniform(-200, 200)
        base_x, base_y = 1000, 1000
        position = np.array([
            base_x + radius * np.cos(angle),
            base_y + radius * np.sin(angle)
        ], dtype=np.float32)

        # 朝向地图中心即右上
        direction_to_center = self.aoi_center - position
        direction_to_center = direction_to_center / np.linalg.norm(direction_to_center)

        initial_speed = self.normal_params['min_speed'] + np.random.random() * 50
        initial_velocity = initial_speed * direction_to_center

        # 频率初始化
        comm_range = self.normal_params['comm_freq_range']
        comm_bandwidth = self.normal_params['comm_bandwidth']
        f_comm = np.random.uniform(comm_range[0] + comm_bandwidth / 2, comm_range[1] - comm_bandwidth / 2)

        recon_range = self.normal_params['recon_freq_range']
        recon_bandwidth = self.normal_params['recon_bandwidth']
        f_recon = np.random.uniform(recon_range[0] + recon_bandwidth / 2, recon_range[1] - recon_bandwidth / 2)

        jam_range = self.normal_params['jam_freq_range']
        jam_bandwidth = self.normal_params['jam_bandwidth']
        f_jam = np.random.uniform(jam_range[0] + jam_bandwidth / 2, jam_range[1] - jam_bandwidth / 2)

        return {
            'type': 'normal',
            'position': position,
            'velocity': initial_velocity.astype(np.float32),
            'speed': initial_speed,
            'heading': np.arctan2(direction_to_center[1], direction_to_center[0]),
            'comm_freq_center': f_comm,
            'comm_freq_low': f_comm - comm_bandwidth / 2,
            'comm_freq_high': f_comm + comm_bandwidth / 2,
            'recon_freq_center': f_recon,
            'recon_freq_low': f_recon - recon_bandwidth / 2,
            'recon_freq_high': f_recon + recon_bandwidth / 2,
            'jam_freq_center': f_jam,
            'jam_freq_low': f_jam - jam_bandwidth / 2,
            'jam_freq_high': f_jam + jam_bandwidth / 2,
            'comm_power': sum(self.command_params['comm_power_range'])/len(self.command_params['comm_power_range']),  # 初始功率0.015W
            'comm_power_range': self.normal_params['comm_power_range'],
            'jam_power': self.normal_params['jam_power'],
            'tx_gain': self.normal_params['tx_gain'],
            'rx_gain': self.normal_params['rx_gain'],
            'recon_rx_gain': self.normal_params['recon_rx_gain'],
            'jam_tx_gain': self.normal_params['jam_tx_gain'],
            'comm_range': self.normal_params['comm_range'],
            'jam_target': 0
        }

    def _init_enemy_states(self):
        """初始化敌方状态 - 右上角部署,确保初始间隔>=150米"""
        enemy_states = []
        enemy_base = np.array([7000, 7000])
        min_distance = 150

        occupied_positions = []

        def is_valid_position(new_pos, occupied, min_dist):
            for pos in occupied:
                if np.linalg.norm(new_pos - pos) < min_dist:
                    return False
            return True

        for i in range(self.M):
            max_attempts = 100
            valid_position_found = False

            if i in self.enemy_roles['command']:
                # 敌方指挥平台
                for attempt in range(max_attempts):
                    position = enemy_base + np.random.uniform(-500, 500, 2)
                    position = position.astype(np.float32)

                    if is_valid_position(position, occupied_positions, min_distance):
                        valid_position_found = True
                        occupied_positions.append(position)
                        break

                if not valid_position_found:
                    position = enemy_base + np.random.uniform(-500, 500, 2)
                    position = position.astype(np.float32)
                    occupied_positions.append(position)

                # 朝向地图中心即左下
                direction_to_center = self.aoi_center - position
                direction_to_center = direction_to_center / np.linalg.norm(direction_to_center)
                initial_speed = self.enemy_command_params['min_speed'] + np.random.random() * 30
                initial_velocity = initial_speed * direction_to_center

                # 频率初始化
                comm_range = self.enemy_command_params['comm_freq_range']
                bandwidth = self.enemy_command_params['comm_bandwidth']
                f_center = np.random.uniform(comm_range[0] + bandwidth / 2, comm_range[1] - bandwidth / 2)

                state = {
                    'role': 'command',
                    'position': position,
                    'velocity': initial_velocity.astype(np.float32),
                    'speed': initial_speed,
                    'heading': np.arctan2(direction_to_center[1], direction_to_center[0]),
                    'comm_freq_center': f_center,
                    'comm_freq_low': f_center - bandwidth / 2,
                    'comm_freq_high': f_center + bandwidth / 2,
                    'comm_power': sum(self.enemy_command_params['comm_power_range'])/len(self.enemy_command_params['comm_power_range']),
                    'comm_power_range': self.normal_params['comm_power_range'],
                    'tx_gain': self.enemy_command_params['tx_gain'],
                    'rx_gain': self.enemy_command_params['rx_gain'],
                    'comm_range': self.enemy_command_params['comm_range'],
                }
            else:
                # 敌方作战平台
                normal_idx = i - self.num_command
                base_angle = 2 * np.pi * normal_idx / len(self.enemy_roles['normal'])
                base_radius = 800

                for attempt in range(max_attempts):
                    angle_offset = np.random.uniform(-0.3, 0.3)
                    radius_offset = np.random.uniform(-200, 200)

                    angle = base_angle + angle_offset
                    radius = base_radius + radius_offset

                    position = enemy_base + np.array([
                        radius * np.cos(angle),
                        radius * np.sin(angle)
                    ])
                    position = position.astype(np.float32)

                    if is_valid_position(position, occupied_positions, min_distance):
                        valid_position_found = True
                        occupied_positions.append(position)
                        break

                if not valid_position_found:
                    angle = base_angle
                    radius = base_radius + (attempt * 50)
                    position = enemy_base + np.array([
                        radius * np.cos(angle),
                        radius * np.sin(angle)
                    ])
                    position = position.astype(np.float32)
                    occupied_positions.append(position)

                # 朝向地图中心即左下
                direction_to_center = self.aoi_center - position
                direction_to_center = direction_to_center / np.linalg.norm(direction_to_center)
                initial_speed = self.enemy_normal_params['min_speed'] + np.random.random() * 50
                initial_velocity = initial_speed * direction_to_center

                # 频率初始化
                comm_range = self.enemy_normal_params['comm_freq_range']
                comm_bandwidth = self.enemy_normal_params['comm_bandwidth']
                f_comm = np.random.uniform(comm_range[0] + comm_bandwidth / 2, comm_range[1] - comm_bandwidth / 2)

                recon_range = self.enemy_normal_params['recon_freq_range']
                recon_bandwidth = self.enemy_normal_params['recon_bandwidth']
                f_recon = np.random.uniform(recon_range[0] + recon_bandwidth / 2, recon_range[1] - recon_bandwidth / 2)

                jam_range = self.enemy_normal_params['jam_freq_range']
                jam_bandwidth = self.enemy_normal_params['jam_bandwidth']
                f_jam = np.random.uniform(jam_range[0] + jam_bandwidth / 2, jam_range[1] - jam_bandwidth / 2)

                state = {
                    'role': 'normal',
                    'position': position,
                    'velocity': initial_velocity.astype(np.float32),
                    'speed': initial_speed,
                    'heading': np.arctan2(direction_to_center[1], direction_to_center[0]),
                    'comm_freq_center': f_comm,
                    'comm_freq_low': f_comm - comm_bandwidth / 2,
                    'comm_freq_high': f_comm + comm_bandwidth / 2,
                    'recon_freq_center': f_recon,
                    'recon_freq_low': f_recon - recon_bandwidth / 2,
                    'recon_freq_high': f_recon + recon_bandwidth / 2,
                    'jam_freq_center': f_jam,
                    'jam_freq_low': f_jam - jam_bandwidth / 2,
                    'jam_freq_high': f_jam + jam_bandwidth / 2,
                    'comm_power': sum(self.enemy_command_params['comm_power_range'])/len(self.enemy_command_params['comm_power_range']),
                    'comm_power_range': self.normal_params['comm_power_range'],
                    'jam_power': self.enemy_normal_params['jam_power'],
                    'tx_gain': self.enemy_normal_params['tx_gain'],
                    'rx_gain': self.enemy_normal_params['rx_gain'],
                    'recon_rx_gain': self.enemy_normal_params['recon_rx_gain'],
                    'jam_tx_gain': self.enemy_normal_params['jam_tx_gain'],
                    'comm_range': self.enemy_normal_params['comm_range'],
                    'jam_target': 0,
                }

            enemy_states.append(state)

        return enemy_states

    def _init_beliefs(self):
        """初始化信念状态 - 简化版本"""
        # 我方信念初始化
        self.beliefs = {}
        for agent in self.agents:
            self.beliefs[agent] = {
                'enemy': [],
                'friendly': []
            }

            # 对敌方的信念
            for i in range(self.M):
                self.beliefs[agent]['enemy'].append({
                    'state': {
                        'position': np.zeros(2, dtype=np.float32),
                        'speed': 0.0,
                        'heading': 0.0,
                        'comm_freq_center': 0.0,
                        'comm_power': 0.0,
                        'jam_freq_center': 0.0,
                    },
                    'detected': False
                })

            # 对友方的信念
            for other_agent in self.agents:
                if other_agent != agent:
                    self.beliefs[agent]['friendly'].append({
                        'agent_id': other_agent,
                        'state': {
                            'position': np.zeros(2, dtype=np.float32),
                            'speed': 0.0,
                            'heading': 0.0,
                            'comm_freq_center': 0.0,
                            'comm_power': 0.0,
                            'recon_freq_center': 0.0,
                            'jam_freq_center': 0.0,
                        },
                        'detected': False
                    })

        # 敌方信念初始化
        self.enemy_beliefs = {}
        for i in range(self.M):
            self.enemy_beliefs[i] = {
                'enemy': [],  # 对我方的信念
                'friendly': []
            }

            # 对我方的信念
            for j in range(self.N):
                self.enemy_beliefs[i]['enemy'].append({
                    'state': {
                        'position': np.zeros(2, dtype=np.float32),
                        'speed': 0.0,
                        'heading': 0.0,
                        'comm_freq_center': 0.0,
                        'comm_power': 0.0,
                        'jam_freq_center': 0.0,
                    },
                    'detected': False
                })

            # 对其他敌方的信念
            for j in range(self.M):
                if i != j:
                    self.enemy_beliefs[i]['friendly'].append({
                        'enemy_id': j,
                        'state': {
                            'position': np.zeros(2, dtype=np.float32),
                            'speed': 0.0,
                            'heading': 0.0,
                            'comm_freq_center': 0.0,
                            'comm_power': 0.0,
                            'recon_freq_center': 0.0,
                            'jam_freq_center': 0.0,
                            'jam_target': 0
                        },
                        'detected': False
                    })

    def step(self, actions):
        """执行一步仿真 - 修正执行顺序：先侦察后干扰"""
        self.current_step += 1

        # 1. 执行移动动作
        for agent, action in actions.items():
            self._execute_movement(agent, action)

        # 2. 执行频率和功率动作(不包括干扰目标选择)
        for agent, action in actions.items():
            self._execute_frequency_and_power(agent, action)

        # 3. 敌方运动决策(不包含干扰效用，干扰权重已设为0)
        self._update_enemy_remaining()

        # 4. 执行侦察和信念更新
        friendly_detections = self._perform_reconnaissance()
        enemy_detections = self._enemy_reconnaissance()

        # 保存原始侦察结果
        self.raw_friendly_detections = friendly_detections
        self.raw_enemy_detections = enemy_detections

        self._update_beliefs(friendly_detections)
        self._update_enemy_beliefs(enemy_detections)

        # 5. 选择干扰目标和频率(基于最新侦察信念)
        for agent in self.agents:
            state = self.agent_states[agent]
            if state['type'] == 'normal':
                state['jam_target'] = self._auto_select_jam_target(agent)

        self._update_enemy_jamming()

        # 6. 更新通信网络(考虑干扰效果)
        self._update_comm_network()
        self._update_enemy_comm_network()

        # 7. 计算电磁优势度
        omega_em = self._compute_electromagnetic_advantage()
        self.omega_em_history.append(omega_em)

        # 8. 计算频谱冲突率
        spectrum_conflict_rate = self._compute_spectrum_conflict_rate()

        # 9. 计算奖励
        rewards = self._compute_rewards(omega_em, spectrum_conflict_rate)

        # 10. 获取观测
        observations = self._get_all_observations()

        # 11. 构建info字典
        infos = self._create_info_dict()

        # 12. 检查终止条件
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: False for agent in self.agents}
        if self.current_step >= self.max_steps:
            terminations = {agent: True for agent in self.agents}
            truncations = {agent: True for agent in self.agents}
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _execute_movement(self, agent, action):
        """执行移动动作"""
        state = self.agent_states[agent]

        if state['type'] == 'command':
            # 指挥平台: action = [Δv, Δθ, Δf_center^comm, P^comm]
            delta_v_norm = action[0]  # [-1, 1]
            delta_theta_norm = action[1]  # [-1, 1]
        else:
            # 作战平台: action = [Δv, Δθ, Δf_center^comm, P^comm, Δf_recon, Δf_jam]
            delta_v_norm = action[0]
            delta_theta_norm = action[1]

        # 速度调整
        if state['type'] == 'command':
            v_range = self.command_params['max_speed'] - self.command_params['min_speed']
            new_speed = self.command_params['min_speed'] + (delta_v_norm + 1) * v_range / 2
            new_speed = np.clip(new_speed, self.command_params['min_speed'], self.command_params['max_speed'])
        else:
            v_range = self.normal_params['max_speed'] - self.normal_params['min_speed']
            new_speed = self.normal_params['min_speed'] + (delta_v_norm + 1) * v_range / 2
            new_speed = np.clip(new_speed, self.normal_params['min_speed'], self.normal_params['max_speed'])

        # 航向角调整
        delta_theta = delta_theta_norm * (np.pi / 6)  # [-π/6, π/6]
        new_heading = state['heading'] + delta_theta

        # 更新速度和位置
        state['speed'] = new_speed
        state['heading'] = new_heading
        state['velocity'] = new_speed * np.array([np.cos(new_heading), np.sin(new_heading)])

        new_position = state['position'] + state['velocity'] * self.dt
        state['position'] = self._handle_boundaries(new_position, state['velocity'])

    def _execute_frequency_and_power(self, agent, action):
        """执行频率和功率动作(不包括干扰目标选择)"""
        state = self.agent_states[agent]

        if state['type'] == 'command':
            # 指挥平台: [Δv, Δθ, Δf_center^comm, P^comm]
            delta_freq_norm = action[2]  # [-1, 1]
            comm_power = action[3]*(state['comm_power_range'][1])  # [0, 1]

            # 通信频率调整
            delta_freq = delta_freq_norm * 100e6  # ±100 MHz
            new_freq_center = state['comm_freq_center'] + delta_freq
            bandwidth = self.command_params['comm_bandwidth']
            freq_range = self.command_params['comm_freq_range']
            new_freq_center = np.clip(new_freq_center,
                                      freq_range[0] + bandwidth / 2,
                                      freq_range[1] - bandwidth / 2)

            state['comm_freq_center'] = new_freq_center
            state['comm_freq_low'] = new_freq_center - bandwidth / 2
            state['comm_freq_high'] = new_freq_center + bandwidth / 2

            # 通信功率
            state['comm_power'] = np.clip(comm_power, EPS, 1.0)

        else:
            # 作战平台: [Δv, Δθ, Δf_center^comm, P^comm, Δf_recon, Δf_jam]
            delta_comm_norm = action[2]
            comm_power = action[3]*state['comm_power_range'][1]
            delta_recon_norm = action[4]
            # action[5] 是 Δf_jam,但由策略自动设置,不使用

            # 通信频率
            delta_comm = delta_comm_norm * 100e6
            new_comm_center = state['comm_freq_center'] + delta_comm
            comm_bandwidth = self.normal_params['comm_bandwidth']
            comm_range = self.normal_params['comm_freq_range']
            new_comm_center = np.clip(new_comm_center,
                                      comm_range[0] + comm_bandwidth / 2,
                                      comm_range[1] - comm_bandwidth / 2)

            state['comm_freq_center'] = new_comm_center
            state['comm_freq_low'] = new_comm_center - comm_bandwidth / 2
            state['comm_freq_high'] = new_comm_center + comm_bandwidth / 2

            # 通信功率
            state['comm_power'] = np.clip(comm_power, EPS, 1.0)

            # 侦察频率
            delta_recon = delta_recon_norm * 300e6
            new_recon_center = state['recon_freq_center'] + delta_recon
            recon_bandwidth = self.normal_params['recon_bandwidth']
            recon_range = self.normal_params['recon_freq_range']
            new_recon_center = np.clip(new_recon_center,
                                       recon_range[0] + recon_bandwidth / 2,
                                       recon_range[1] - recon_bandwidth / 2)

            state['recon_freq_center'] = new_recon_center
            state['recon_freq_low'] = new_recon_center - recon_bandwidth / 2
            state['recon_freq_high'] = new_recon_center + recon_bandwidth / 2

            # 干扰频率将在侦察后基于信念设置
            # 此时不设置 jam_target

    def _auto_select_jam_target(self, agent):
        """自动选择干扰目标 - 距离最近的已检测敌方平台"""
        state = self.agent_states[agent]

        if state['type'] != 'normal':
            return 0

        # 获取所有已检测到的敌方平台
        detected_enemies = []
        for i, enemy_belief in enumerate(self.beliefs[agent]['enemy']):
            if enemy_belief['detected']:
                enemy_pos = enemy_belief['state']['position']
                distance = np.linalg.norm(enemy_pos - state['position'])
                detected_enemies.append({
                    'id': i + 1,
                    'distance': distance,
                    'type': 'command' if i in self.enemy_roles['command'] else 'normal'
                })

        if not detected_enemies:
            return 0

        # 选择距离最近的敌方平台
        closest_enemy = min(detected_enemies, key=lambda x: x['distance'])
        target_idx = closest_enemy['id'] - 1

        # 根据观测信念智能选择干扰频率
        self._select_jam_frequency(agent, target_idx)

        return closest_enemy['id']

    def _select_jam_frequency(self, agent, target_idx):
        """智能选择干扰频率 - 按照md文档v4第六章"""
        state = self.agent_states[agent]

        # 收集已观测到的敌方平台类型
        detected_command = []
        detected_normal = []

        for i, enemy_belief in enumerate(self.beliefs[agent]['enemy']):
            if enemy_belief['detected']:
                if i in self.enemy_roles['command']:
                    detected_command.append(i)
                else:
                    detected_normal.append(i)

        has_command = len(detected_command) > 0
        has_normal = len(detected_normal) > 0

        jam_bandwidth = self.normal_params['jam_bandwidth']
        jam_range = self.normal_params['jam_freq_range']

        if has_command and has_normal:
            # 情况A:同时观测到指挥+作战
            if target_idx in self.enemy_roles['command']:
                # 子情况A1:干扰指挥平台,使用任一作战平台的通信频率
                selected_normal = np.random.choice(detected_normal)
                target_freq = self.beliefs[agent]['enemy'][selected_normal]['state']['comm_freq_center']
            else:
                # 子情况A2:干扰作战平台,使用指挥平台的通信频率
                cmd_idx = detected_command[0]
                target_freq = self.beliefs[agent]['enemy'][cmd_idx]['state']['comm_freq_center']

        elif has_command and not has_normal:
            # 情况B:仅观测到指挥平台
            # 随机选择频率
            target_freq = np.random.uniform(jam_range[0] + jam_bandwidth / 2,
                                            jam_range[1] - jam_bandwidth / 2)

        elif not has_command and has_normal:
            # 情况C:仅观测到作战平台
            # 随机选择频率
            target_freq = np.random.uniform(jam_range[0] + jam_bandwidth / 2,
                                            jam_range[1] - jam_bandwidth / 2)
        else:
            # 没有观测到任何敌方平台
            target_freq = np.random.uniform(jam_range[0] + jam_bandwidth / 2,
                                            jam_range[1] - jam_bandwidth / 2)

        # 添加小幅度抖动
        target_freq += np.random.uniform(-10e6, 10e6)

        # 确保在合法范围内
        target_freq = np.clip(target_freq,
                              jam_range[0] + jam_bandwidth / 2,
                              jam_range[1] - jam_bandwidth / 2)

        state['jam_freq_center'] = target_freq
        state['jam_freq_low'] = target_freq - jam_bandwidth / 2
        state['jam_freq_high'] = target_freq + jam_bandwidth / 2

    def _handle_boundaries(self, position, velocity):
        """处理边界反弹"""
        new_pos = position.copy()

        if new_pos[0] < self.map_bounds['x'][0]:
            new_pos[0] = self.map_bounds['x'][0]
            velocity[0] = -velocity[0] * 0.8
        elif new_pos[0] > self.map_bounds['x'][1]:
            new_pos[0] = self.map_bounds['x'][1]
            velocity[0] = -velocity[0] * 0.8

        if new_pos[1] < self.map_bounds['y'][0]:
            new_pos[1] = self.map_bounds['y'][0]
            velocity[1] = -velocity[1] * 0.8
        elif new_pos[1] > self.map_bounds['y'][1]:
            new_pos[1] = self.map_bounds['y'][1]
            velocity[1] = -velocity[1] * 0.8

        return new_pos

    # ========== 敌方贪婪策略实现 ==========

    def _update_enemy_remaining(self):
        """更新敌方速度、方向、频率、功率等（每5步决策一次，但每步都运动）"""
        for i, enemy in enumerate(self.enemy_states):
            # 检查是否需要重新决策
            steps_since_decision = self.current_step - self.enemy_last_decision_step[i]

            if steps_since_decision >= self.enemy_decision_freq:
                # 到了决策时间：执行贪婪决策
                if enemy['role'] == 'command':
                    self._greedy_enemy_commander_joint_decision(i)
                else:
                    self._greedy_enemy_joint_decision(i)

                # 更新决策时间
                self.enemy_last_decision_step[i] = self.current_step
            else:
                # 不是决策时间：保持当前策略继续运动
                self._maintain_enemy_motion(i)

    def _maintain_enemy_motion(self, enemy_idx):
        """保持敌方当前速度和方向继续运动"""
        enemy = self.enemy_states[enemy_idx]

        # 按当前速度和方向运动
        velocity = enemy['speed'] * np.array([
            np.cos(enemy['heading']),
            np.sin(enemy['heading'])
        ])
        new_position = enemy['position'] + velocity * self.dt

        # 检查运动约束
        if self._check_enemy_motion_constraints(enemy_idx, new_position, enemy['speed']):
            enemy['position'] = new_position
            enemy['velocity'] = velocity
        else:
            # 如果违反约束，尝试降低速度
            reduced_speed = enemy['speed'] * 0.5
            velocity = reduced_speed * np.array([
                np.cos(enemy['heading']),
                np.sin(enemy['heading'])
            ])
            new_position = enemy['position'] + velocity * self.dt

            if self._check_enemy_motion_constraints(enemy_idx, new_position, reduced_speed):
                enemy['position'] = new_position
                enemy['velocity'] = velocity
                enemy['speed'] = reduced_speed
            # 如果还是不行，就保持原位置不动

    def _greedy_enemy_joint_decision(self, enemy_idx, num_candidates=50):
        """敌方作战平台的三档位完全遍历贪婪决策

        离散档位规则（完全遍历所有组合）:
        - 通信频率: 当前 + [-10, 0, +10] MHz (3个档位)
        - 侦察频率: 当前 + [-100, 0, +100] MHz (3个档位)
        - 通信功率: 当前 + [-0.02, 0, +0.02] W (3个档位)
        - 速度: 当前 + [0, -20, +20] m/s (3个档位)
        - 方位角: 当前 + [0, +π/8, -π/8] rad (3个档位)

        遍历 3×3×3×3×3 = 243 种组合,使用贪婪策略选择最优

        Args:
            enemy_idx: 敌方平台索引
            num_candidates: 已废弃，保留参数以兼容接口
        """
        enemy = self.enemy_states[enemy_idx]

        # 参数范围
        freq_range = self.enemy_normal_params['comm_freq_range']
        comm_bandwidth = self.enemy_normal_params['comm_bandwidth']
        recon_range = self.enemy_normal_params['recon_freq_range']
        recon_bandwidth = self.enemy_normal_params['recon_bandwidth']

        current_v = enemy['speed']
        current_theta = enemy['heading']
        current_comm_freq = enemy['comm_freq_center']
        current_recon_freq = enemy['recon_freq_center']
        current_comm_power = enemy['comm_power']

        # 定义三档位（单位已转换）
        comm_freq_deltas = [-10e6, 0, 10e6]  # MHz
        recon_freq_deltas = [-100e6, 0, 100e6]  # MHz
        power_deltas = [-0.02, 0, 0.02]  # W
        speed_deltas = [0, -20, 20]  # m/s
        heading_deltas = [0, np.pi / 8, -np.pi / 8]  # rad

        # 遍历所有组合
        candidates = []

        for comm_delta in comm_freq_deltas:
            for recon_delta in recon_freq_deltas:
                for power_delta in power_deltas:
                    for speed_delta in speed_deltas:
                        for heading_delta in heading_deltas:
                            # 计算新的参数值
                            f_comm = current_comm_freq + comm_delta
                            f_comm = np.clip(f_comm,
                                             freq_range[0] + comm_bandwidth / 2,
                                             freq_range[1] - comm_bandwidth / 2)

                            f_recon = current_recon_freq + recon_delta
                            f_recon = np.clip(f_recon,
                                              recon_range[0] + recon_bandwidth / 2,
                                              recon_range[1] - recon_bandwidth / 2)

                            P_comm = current_comm_power + power_delta
                            P_comm = np.clip(P_comm, EPS, enemy['comm_power_range'][1])

                            v_candidate = np.clip(
                                current_v + speed_delta,
                                self.enemy_normal_params['min_speed'],
                                self.enemy_normal_params['max_speed']
                            )

                            theta_candidate = current_theta + heading_delta

                            # 计算预测位置
                            velocity = v_candidate * np.array([np.cos(theta_candidate), np.sin(theta_candidate)])
                            position = enemy['position'] + velocity * self.dt

                            # 检查运动约束
                            if not self._check_enemy_motion_constraints(enemy_idx, position, v_candidate):
                                continue

                            candidates.append({
                                'comm_freq': f_comm,
                                'comm_power': P_comm,
                                'recon_freq': f_recon,
                                'speed': v_candidate,
                                'heading': theta_candidate,
                                'position': position,
                                'velocity': velocity
                            })

        if not candidates:
            return

        # 计算每个候选解的综合效用
        utilities = []
        for cand in candidates:
            # 1. 通信效用
            U_comm = self._compute_enemy_comm_utility(
                enemy_idx, cand['position'],
                cand['comm_freq'], cand['comm_power']
            )

            # 2. 隐蔽效用
            U_stealth = self._compute_enemy_stealth_utility(
                enemy_idx, cand['position'],
                cand['comm_freq'], cand['comm_power']
            )

            # 3. 侦察效用
            U_recon = self._compute_enemy_recon_utility(
                enemy_idx, cand['position'],
                cand['recon_freq']
            )

            # 4. 干扰效用（已移除，干扰决策独立进行）
            # U_jam = 0
            # if enemy.get('jam_target', 0) > 0:
            #     U_jam = self._compute_enemy_jam_utility(
            #         enemy_idx, enemy['jam_target'] - 1,
            #         cand['position'],
            #         enemy['jam_freq_center']
            #     )

            # 加权求和得到总效用（不含干扰效用）
            U_total = (self.enemy_greedy_params['motion_comm_weight'] * U_comm +
                       self.enemy_greedy_params['motion_stealth_weight'] * U_stealth +
                       self.enemy_greedy_params['motion_recon_weight'] * U_recon)
                       # 干扰效用已移除：+ self.enemy_greedy_params['motion_jam_weight'] * U_jam

            utilities.append(U_total)

        # 选择最优候选解
        best_idx = np.argmax(utilities)
        best_cand = candidates[best_idx]

        # 更新所有状态
        # 通信频率和功率
        enemy['comm_freq_center'] = best_cand['comm_freq']
        enemy['comm_freq_low'] = best_cand['comm_freq'] - comm_bandwidth / 2
        enemy['comm_freq_high'] = best_cand['comm_freq'] + comm_bandwidth / 2
        enemy['comm_power'] = best_cand['comm_power']

        # 侦察频率
        enemy['recon_freq_center'] = best_cand['recon_freq']
        enemy['recon_freq_low'] = best_cand['recon_freq'] - recon_bandwidth / 2
        enemy['recon_freq_high'] = best_cand['recon_freq'] + recon_bandwidth / 2

        # 运动状态
        enemy['speed'] = best_cand['speed']
        enemy['heading'] = best_cand['heading']
        enemy['velocity'] = best_cand['velocity']
        enemy['position'] = best_cand['position']

    def _greedy_enemy_commander_joint_decision(self, enemy_idx, num_candidates=50):
        """敌方指挥平台的三档位完全遍历贪婪决策

        离散档位规则（完全遍历所有组合）:
        - 通信频率: 当前 + [-50, 0, +50] MHz (3个档位)
        - 通信功率: 当前 + [-0.01, 0, +0.01] W (3个档位)
        - 速度: 当前 + [0, -20, +20] m/s (3个档位)
        - 方位角: 当前 + [0, +π/8, -π/8] rad (3个档位)

        遍历 3×3×3×3 = 81 种组合,使用贪婪策略选择最优

        Args:
            enemy_idx: 敌方平台索引
            num_candidates: 已废弃，保留参数以兼容接口
        """
        enemy = self.enemy_states[enemy_idx]

        # 参数范围
        freq_range = self.enemy_command_params['comm_freq_range']
        comm_bandwidth = self.enemy_command_params['comm_bandwidth']

        current_v = enemy['speed']
        current_theta = enemy['heading']
        current_comm_freq = enemy['comm_freq_center']
        current_comm_power = enemy['comm_power']

        # 定义三档位（单位已转换）
        comm_freq_deltas = [-50e6, 0, 50e6]  # MHz
        power_deltas = [-0.02, 0, 0.02]  # W
        speed_deltas = [0, -20, 20]  # m/s
        heading_deltas = [0, np.pi / 8, -np.pi / 8]  # rad

        # 遍历所有组合
        candidates = []

        for comm_delta in comm_freq_deltas:
            for power_delta in power_deltas:
                for speed_delta in speed_deltas:
                    for heading_delta in heading_deltas:
                        # 计算新的参数值
                        f_comm = current_comm_freq + comm_delta
                        f_comm = np.clip(f_comm,
                                         freq_range[0] + comm_bandwidth / 2,
                                         freq_range[1] - comm_bandwidth / 2)

                        P_comm = current_comm_power + power_delta
                        P_comm = np.clip(P_comm, EPS, enemy['comm_power_range'][1])

                        v_candidate = np.clip(
                            current_v + speed_delta,
                            self.enemy_command_params['min_speed'],
                            self.enemy_command_params['max_speed']
                        )

                        theta_candidate = current_theta + heading_delta

                        # 计算预测位置
                        velocity = v_candidate * np.array([np.cos(theta_candidate), np.sin(theta_candidate)])
                        position = enemy['position'] + velocity * self.dt

                        # 检查运动约束
                        if not self._check_enemy_motion_constraints(enemy_idx, position, v_candidate):
                            continue

                        candidates.append({
                            'comm_freq': f_comm,
                            'comm_power': P_comm,
                            'speed': v_candidate,
                            'heading': theta_candidate,
                            'position': position,
                            'velocity': velocity
                        })

        if not candidates:
            return

        # 计算每个候选解的综合效用
        utilities = []
        for cand in candidates:
            # 1. 通信效用
            U_comm = self._compute_enemy_comm_utility(
                enemy_idx, cand['position'],
                cand['comm_freq'], cand['comm_power']
            )

            # 2. 隐蔽效用
            U_stealth = self._compute_enemy_stealth_utility(
                enemy_idx, cand['position'],
                cand['comm_freq'], cand['comm_power']
            )

            # 加权求和得到总效用（指挥平台只考虑通信和隐蔽）
            U_total = (self.enemy_greedy_params['cmd_motion_comm_weight'] * U_comm +
                       self.enemy_greedy_params['cmd_motion_stealth_weight'] * U_stealth)

            utilities.append(U_total)

        # 选择最优候选解
        best_idx = np.argmax(utilities)
        best_cand = candidates[best_idx]

        # 更新所有状态
        # 通信频率和功率
        enemy['comm_freq_center'] = best_cand['comm_freq']
        enemy['comm_freq_low'] = best_cand['comm_freq'] - comm_bandwidth / 2
        enemy['comm_freq_high'] = best_cand['comm_freq'] + comm_bandwidth / 2
        enemy['comm_power'] = best_cand['comm_power']

        # 运动状态
        enemy['speed'] = best_cand['speed']
        enemy['heading'] = best_cand['heading']
        enemy['velocity'] = best_cand['velocity']
        enemy['position'] = best_cand['position']

    def _compute_enemy_comm_utility(self, enemy_idx, position, comm_freq, comm_power):
        """计算敌方通信效用"""
        enemy = self.enemy_states[enemy_idx]

        # 找到敌方指挥平台
        cmd_idx = self.enemy_roles['command'][0]

        if enemy_idx == cmd_idx:
            # 指挥平台:计算与所有作战平台的平均通信质量
            total_quality = 0
            count = 0
            for normal_idx in self.enemy_roles['normal']:
                # 模拟链路质量(简化版,使用临时状态)
                temp_enemy = enemy.copy()
                temp_enemy['position'] = position
                temp_enemy['comm_freq_center'] = comm_freq
                temp_enemy['comm_power'] = comm_power

                quality_send, _ = self._compute_comm_link_quality_temp(
                    temp_enemy, self.enemy_states[normal_idx], True, False, True
                )
                quality_recv, _ = self._compute_comm_link_quality_temp(
                    self.enemy_states[normal_idx], temp_enemy, False, True, True
                )

                total_quality += (quality_send + quality_recv) / 2
                count += 1

            return total_quality / max(count, 1)
        else:
            # 作战平台:计算与指挥平台的双向通信质量
            temp_enemy = enemy.copy()
            temp_enemy['position'] = position
            temp_enemy['comm_freq_center'] = comm_freq
            temp_enemy['comm_power'] = comm_power

            quality_send, _ = self._compute_comm_link_quality_temp(
                temp_enemy, self.enemy_states[cmd_idx], False, True, True
            )
            quality_recv, _ = self._compute_comm_link_quality_temp(
                self.enemy_states[cmd_idx], temp_enemy, True, False, True
            )

            return (quality_send + quality_recv) / 2

    def _compute_enemy_stealth_utility(self, enemy_idx, position, comm_freq, comm_power):
        """
        计算敌方隐蔽效用(负效用) - 修正为使用真实检测模型

        此函数计算敌方在采取特定(位置, 频率, 功率)动作后,
        被其已知的我方平台(Blue)检测到的平均概率。
        概率越高, 效用越低(负值越大)。
        """
        enemy = self.enemy_states[enemy_idx]

        # 1. 为这个“假设的”敌方动作创建一个临时状态
        if enemy['role'] == 'command':
            comm_bandwidth = self.enemy_command_params['comm_bandwidth']
            tx_gain = self.enemy_command_params['tx_gain']
        else:
            comm_bandwidth = self.enemy_normal_params['comm_bandwidth']
            tx_gain = self.enemy_normal_params['tx_gain']

        hypothetical_target_state = {
            'position': position,
            'comm_freq_center': comm_freq,
            'comm_freq_low': comm_freq - comm_bandwidth / 2,
            'comm_freq_high': comm_freq + comm_bandwidth / 2,
            'comm_power': comm_power,
            'tx_gain': tx_gain
        }

        total_detect_prob = 0
        count = 0

        # 2. 遍历所有*已被该敌方观测到*的我方平台(j)
        for j, target_belief in enumerate(self.enemy_beliefs[enemy_idx]['enemy']):
            if target_belief['detected']:

                count += 1  # 计入这个已知的威胁

                agent_j_name = self.agents[j]
                detector_state = self.agent_states.get(agent_j_name)

                # 3. 检查我方平台(j)是否具备侦察能力
                if not detector_state or detector_state['type'] != 'normal':
                    total_detect_prob += 0.0  # 指挥平台无法侦察, 概率为0
                    continue

                # 4. (来自 _perform_reconnaissance) 检查我方侦察接收机状态
                receiver_state, state_factor = self._compute_receiver_state(agent_j_name, is_enemy=False)

                if state_factor == 0:
                    total_detect_prob += 0.0  # 我方接收机饱和, 概率为0
                    continue

                # 5. (来自 _compute_detection_sinr) 计算频谱重叠
                overlap = self._compute_freq_overlap(
                    detector_state['recon_freq_low'], detector_state['recon_freq_high'],
                    hypothetical_target_state['comm_freq_low'], hypothetical_target_state['comm_freq_high']
                )

                if overlap <= 0:
                    total_detect_prob += 0.0  # 不在侦察频段内, 概率为0
                    continue

                # 6. (来自 _compute_detection_sinr) 计算目标信号功率
                distance = np.linalg.norm(detector_state['position'] - hypothetical_target_state['position'])
                if distance < 1:
                    distance = 1

                freq = hypothetical_target_state['comm_freq_center']
                path_loss = self._compute_path_loss(distance, freq)

                tx_power_dbm = 10 * np.log10(max(hypothetical_target_state['comm_power'], 1e-6) * 1000)
                rx_power = tx_power_dbm + hypothetical_target_state['tx_gain'] + detector_state[
                    'recon_rx_gain'] - path_loss

                signal_power_eff = rx_power + 10 * np.log10(overlap)

                # 7. (来自 _compute_detection_sinr) 计算噪声功率
                recon_bandwidth = detector_state['recon_freq_high'] - detector_state['recon_freq_low']
                noise_dbm = self.thermal_noise_density + 10 * np.log10(recon_bandwidth) + self.noise_figure
                noise_linear = 10 ** (noise_dbm / 10)

                # 8. (来自 _compute_detection_sinr) 计算SINR
                sinr = signal_power_eff - 10 * np.log10(noise_linear)

                # 9. (来自 _perform_reconnaissance) 计算最终检测概率
                if sinr > self.sinr_min_comm_detect:
                    p_detect = state_factor * self._compute_detection_probability(sinr)
                    total_detect_prob += p_detect
                else:
                    total_detect_prob += 0.0  # SINR太低, 概率为0

        if count == 0:
            return 0.0  # 没有已知的威胁, 隐蔽效用为0

        # 返回平均被检测概率的负值 (效用)
        return - (total_detect_prob / count)

    def _compute_enemy_recon_utility(self, enemy_idx, position, recon_freq):
        """
        计算敌方侦察效用 - 修正为使用真实检测模型（基于信念）

        此函数计算敌方在采取特定(位置, 侦察频率)动作后,
        对其已知的我方平台(Blue)的平均*侦察成功概率*。
        概率越高, 效用越高。
        """
        enemy = self.enemy_states[enemy_idx]

        # 1. 检查角色
        if enemy['role'] != 'normal':
            return 0.0

        # 2. 定义“假设的”侦察参数
        recon_bandwidth = self.enemy_normal_params['recon_bandwidth']
        recon_low = recon_freq - recon_bandwidth / 2
        recon_high = recon_freq + recon_bandwidth / 2
        recon_rx_gain = enemy['recon_rx_gain']

        # --- 3. 模拟计算敌方自身的“接收机饱和度” ---
        # 敌方AI必须基于它“所知”的我方信号来估算自己是否会饱和
        total_power_linear = 0

        # 遍历所有已知的我方目标 (通信信号)
        for j, target_belief in enumerate(self.enemy_beliefs[enemy_idx]['enemy']):
            if target_belief['detected']:
                believed_state = target_belief['state']

                # 敌方需要推断我方平台的类型和带宽
                is_cmd = j < self.num_command
                comm_bandwidth_j = self.command_params['comm_bandwidth'] if is_cmd else self.normal_params[
                    'comm_bandwidth']
                tx_gain_j = self.command_params['tx_gain'] if is_cmd else self.normal_params['tx_gain']

                believed_comm_low = believed_state['comm_freq_center'] - comm_bandwidth_j / 2
                believed_comm_high = believed_state['comm_freq_center'] + comm_bandwidth_j / 2

                # 计算与假设侦察频段的重叠
                overlap = self._compute_freq_overlap(
                    recon_low, recon_high,
                    believed_comm_low, believed_comm_high
                )

                if overlap > 0:
                    # 计算从该“信念”目标接收到的功率
                    distance = np.linalg.norm(position - believed_state['position'])
                    if distance < 1: distance = 1

                    freq = believed_state['comm_freq_center']
                    path_loss = self._compute_path_loss(distance, freq)

                    tx_power_dbm = 10 * np.log10(max(believed_state['comm_power'], 1e-6) * 1000)
                    rx_power = tx_power_dbm + tx_gain_j + recon_rx_gain - path_loss

                    total_power_linear += overlap * (10 ** (rx_power / 10))

        # (敌方AI无法知道我方的干扰, 因此在估算饱和度时会忽略)
        # 注意: 如果敌方AI可以探测我方干扰, 这里也应加入我方干扰信号的估算

        # 根据估算的总功率, 计算接收机状态因子
        if total_power_linear > 0:
            total_power_dbm = 10 * np.log10(total_power_linear)
        else:
            total_power_dbm = -100

        if total_power_dbm <= self.receiver_linear_limit:
            state_factor = 1.0
        elif total_power_dbm <= self.receiver_saturate_limit:
            state_factor = np.exp(-self.receiver_compress_alpha * (total_power_dbm - self.receiver_linear_limit))
        else:
            state_factor = 0.0  # 估算饱和, 侦察效用为0

        if state_factor == 0.0:
            return 0.0

        # --- 4. 模拟计算对每个已知目标的“检测概率” ---
        total_detect_prob = 0
        count = 0

        # 再次遍历所有已知的我方目标
        for j, target_belief in enumerate(self.enemy_beliefs[enemy_idx]['enemy']):
            if target_belief['detected']:
                count += 1
                believed_state = target_belief['state']

                # 敌方推断我方平台参数
                is_cmd = j < self.num_command
                comm_bandwidth_j = self.command_params['comm_bandwidth'] if is_cmd else self.normal_params[
                    'comm_bandwidth']
                tx_gain_j = self.command_params['tx_gain'] if is_cmd else self.normal_params['tx_gain']

                believed_comm_low = believed_state['comm_freq_center'] - comm_bandwidth_j / 2
                believed_comm_high = believed_state['comm_freq_center'] + comm_bandwidth_j / 2

                # (a) 计算频谱重叠
                overlap = self._compute_freq_overlap(
                    recon_low, recon_high,
                    believed_comm_low, believed_comm_high
                )

                if overlap <= 0:
                    total_detect_prob += 0.0  # 不在侦察频段, 概率为0
                    continue

                # (b) 计算信号功率 (同上)
                distance = np.linalg.norm(position - believed_state['position'])
                if distance < 1: distance = 1

                freq = believed_state['comm_freq_center']
                path_loss = self._compute_path_loss(distance, freq)

                tx_power_dbm = 10 * np.log10(max(believed_state['comm_power'], 1e-6) * 1000)
                rx_power = tx_power_dbm + tx_gain_j + recon_rx_gain - path_loss

                signal_power_eff = rx_power + 10 * np.log10(overlap)

                # (c) 计算噪声 (环境中 _compute_detection_sinr 的逻辑)
                noise_dbm = self.thermal_noise_density + 10 * np.log10(recon_bandwidth) + self.noise_figure
                noise_linear = 10 ** (noise_dbm / 10)

                # (d) 计算SINR (此处简化为SNR, 与环境的_compute_detection_sinr一致)
                sinr = signal_power_eff - 10 * np.log10(noise_linear)

                # (e) 计算最终检测概率
                if sinr > self.sinr_min_comm_detect:
                    p_detect = state_factor * self._compute_detection_probability(sinr)
                    total_detect_prob += p_detect
                else:
                    total_detect_prob += 0.0  # SINR不足

        if count == 0:
            return 0.0  # 没有已知目标, 侦察效用为0

        # 5. 返回平均检测概率作为效用
        return total_detect_prob / count

    def _compute_enemy_jam_utility(self, enemy_idx, jam_target_idx, position, jam_freq):
        """计算敌方干扰效用"""
        enemy = self.enemy_states[enemy_idx]

        if enemy['role'] != 'normal' or jam_target_idx < 0 or jam_target_idx >= self.N:
            return 0.0

        # 计算干扰对我方目标通信的影响
        target_agent = self.agents[jam_target_idx]
        target_state = self.agent_states[target_agent]

        # 找到我方指挥平台
        cmd_agent = self.command_agents[0]
        cmd_state = self.agent_states[cmd_agent]

        # 计算干扰后的链路质量下降
        # 这里简化:基于距离和频谱重叠
        distance = np.linalg.norm(position - target_state['position'])
        distance_weight = np.exp(-distance / 3000)

        # 类型权重
        type_weight = 2.0 if target_agent in self.command_agents else 1.0

        # 频谱重叠(简化)
        jam_bandwidth = self.enemy_normal_params['jam_bandwidth']
        jam_low = jam_freq - jam_bandwidth / 2
        jam_high = jam_freq + jam_bandwidth / 2

        overlap = self._compute_freq_overlap(
            jam_low, jam_high,
            target_state['comm_freq_low'], target_state['comm_freq_high']
        )

        return overlap * distance_weight * type_weight

    def _compute_comm_link_quality_temp(self, sender_state, receiver_state,
                                       is_sender_command, is_receiver_command, is_enemy_link):
        """临时版本的链路质量计算(用于效用评估)"""
        distance = np.linalg.norm(sender_state['position'] - receiver_state['position'])
        if distance < 1:
            distance = 1

        comm_range = min(sender_state.get('comm_range', 15000),
                        receiver_state.get('comm_range', 15000))
        if distance > comm_range:
            return 0, -100

        freq = sender_state['comm_freq_center']
        path_loss = self._compute_path_loss(distance, freq)

        tx_power_dbm = 10 * np.log10(max(sender_state['comm_power'], 1e-6) * 1000)
        rx_power = tx_power_dbm + sender_state['tx_gain'] + receiver_state['rx_gain'] - path_loss

        if is_sender_command or is_receiver_command:
            rx_power += self.star_topo_gain

        bandwidth = sender_state['comm_freq_high'] - sender_state['comm_freq_low']
        noise = self.thermal_noise_density + 10 * np.log10(bandwidth) + self.noise_figure



        sinr = rx_power - noise
        quality = self._compute_link_quality_from_sinr(sinr)


        return quality, sinr

    def _check_enemy_motion_constraints(self, enemy_idx, position, speed):
        """检查敌方运动约束"""
        enemy = self.enemy_states[enemy_idx]

        # 边界约束
        if (position[0] < self.map_bounds['x'][0] or position[0] > self.map_bounds['x'][1] or
            position[1] < self.map_bounds['y'][0] or position[1] > self.map_bounds['y'][1]):
            return False

        # 碰撞避免约束
        for j, other_enemy in enumerate(self.enemy_states):
            if j != enemy_idx:
                distance = np.linalg.norm(position - other_enemy['position'])
                if distance < self.safety_params['d_safe']:
                    return False

        # 编队约束(作战平台与指挥平台距离)
        if enemy['role'] == 'normal':
            cmd_idx = self.enemy_roles['command'][0]
            cmd_pos = self.enemy_states[cmd_idx]['position']
            distance_to_cmd = np.linalg.norm(position - cmd_pos)
            if distance_to_cmd > 6000:  # 最大编队距离
                return False

        return True

    def _update_enemy_jamming(self):
        """更新敌方干扰策略(保持原有策略)"""
        for i, enemy in enumerate(self.enemy_states):
            if enemy['role'] == 'normal':
                enemy['jam_target'] = self._enemy_select_jam_target(i)

    def _enemy_select_jam_target(self, enemy_idx):
        """敌方选择干扰目标 - 距离最近的已检测我方平台"""
        enemy = self.enemy_states[enemy_idx]

        detected_targets = []
        for j, target_belief in enumerate(self.enemy_beliefs[enemy_idx]['enemy']):
            if target_belief['detected']:
                target_pos = target_belief['state']['position']
                distance = np.linalg.norm(enemy['position'] - target_pos)

                detected_targets.append({
                    'id': j + 1,
                    'distance': distance,
                    'type': 'command' if j < self.num_command else 'normal'
                })

        if not detected_targets:
            return 0

        # 选择距离最近的目标
        closest_target = min(detected_targets, key=lambda x: x['distance'])
        target_idx = closest_target['id'] - 1

        # 智能选择干扰频率（和我方策略一致）
        self._enemy_select_jam_frequency(enemy_idx, target_idx)

        return closest_target['id']

    def _enemy_select_jam_frequency(self, enemy_idx, target_idx):
        """敌方智能选择干扰频率 - 按照md文档v4第六章（和我方策略一致）"""
        enemy = self.enemy_states[enemy_idx]

        # 收集已观测到的我方平台类型
        detected_command = []
        detected_normal = []

        for j, target_belief in enumerate(self.enemy_beliefs[enemy_idx]['enemy']):
            if target_belief['detected']:
                if j < self.num_command:
                    detected_command.append(j)
                else:
                    detected_normal.append(j)

        has_command = len(detected_command) > 0
        has_normal = len(detected_normal) > 0

        jam_bandwidth = self.enemy_normal_params['jam_bandwidth']
        jam_range = self.enemy_normal_params['jam_freq_range']

        if has_command and has_normal:
            # 情况A:同时观测到指挥+作战
            if target_idx < self.num_command:
                # 子情况A1:干扰我方指挥平台,使用任一我方作战平台的通信频率
                selected_normal = np.random.choice(detected_normal)
                target_freq = self.enemy_beliefs[enemy_idx]['enemy'][selected_normal]['state']['comm_freq_center']
            else:
                # 子情况A2:干扰我方作战平台,使用我方指挥平台的通信频率
                cmd_idx = detected_command[0]
                target_freq = self.enemy_beliefs[enemy_idx]['enemy'][cmd_idx]['state']['comm_freq_center']

        elif has_command and not has_normal:
            # 情况B:仅观测到我方指挥平台
            # 随机选择频率
            target_freq = np.random.uniform(jam_range[0] + jam_bandwidth / 2,
                                            jam_range[1] - jam_bandwidth / 2)

        elif not has_command and has_normal:
            # 情况C:仅观测到我方作战平台
            # 随机选择频率
            target_freq = np.random.uniform(jam_range[0] + jam_bandwidth / 2,
                                            jam_range[1] - jam_bandwidth / 2)
        else:
            # 没有观测到任何我方平台
            target_freq = np.random.uniform(jam_range[0] + jam_bandwidth / 2,
                                            jam_range[1] - jam_bandwidth / 2)

        # 添加小幅度抖动
        target_freq += np.random.uniform(-10e6, 10e6)

        # 确保在合法范围内
        target_freq = np.clip(target_freq,
                              jam_range[0] + jam_bandwidth / 2,
                              jam_range[1] - jam_bandwidth / 2)

        enemy['jam_freq_center'] = target_freq
        enemy['jam_freq_low'] = target_freq - jam_bandwidth / 2
        enemy['jam_freq_high'] = target_freq + jam_bandwidth / 2

    # ========== 原有的通信、侦察、干扰、信念更新等方法保持不变 ==========

    def _update_comm_network(self):
        """更新我方通信网络 - 星型拓扑约束"""
        self.comm_network = {}

        for i, agent_i in enumerate(self.agents):
            self.comm_network[agent_i] = {}
            state_i = self.agent_states[agent_i]
            is_i_command = agent_i in self.command_agents

            for j, agent_j in enumerate(self.agents):
                if i == j:
                    continue

                state_j = self.agent_states[agent_j]
                is_j_command = agent_j in self.command_agents

                # 星型拓扑约束: 作战平台间不能直接通信
                if not is_i_command and not is_j_command:
                    self.comm_network[agent_i][agent_j] = {
                        'quality': 0,
                        'sinr': -100
                    }
                    continue

                # 传入接收机索引j，用于干扰判断
                quality, sinr = self._compute_comm_link_quality(
                    state_i, state_j, is_i_command, is_j_command,
                    is_enemy_link=False, receiver_index=j
                )

                self.comm_network[agent_i][agent_j] = {
                    'quality': quality,
                    'sinr': sinr
                }

    def _update_enemy_comm_network(self):
        """更新敌方通信网络 - 星型拓扑约束"""
        self.enemy_comm_network = {}

        for i in range(self.M):
            self.enemy_comm_network[i] = {}
            state_i = self.enemy_states[i]
            is_i_command = i in self.enemy_roles['command']

            for j in range(self.M):
                if i == j:
                    continue

                state_j = self.enemy_states[j]
                is_j_command = j in self.enemy_roles['command']

                # 星型拓扑约束
                if not is_i_command and not is_j_command:
                    self.enemy_comm_network[i][j] = {
                        'quality': 0,
                        'sinr': -100
                    }
                    continue

                # 传入接收机索引j，用于干扰判断
                quality, sinr = self._compute_comm_link_quality(
                    state_i, state_j, is_i_command, is_j_command,
                    is_enemy_link=True, receiver_index=j
                )

                self.enemy_comm_network[i][j] = {
                    'quality': quality,
                    'sinr': sinr
                }

    def _compute_comm_link_quality(self, sender_state, receiver_state,
                                   is_sender_command, is_receiver_command,
                                   is_enemy_link=False, receiver_index=None):
        """
        计算通信链路质量 - 自动频率调谐

        参数:
            sender_state: 发送方状态
            receiver_state: 接收方状态
            is_sender_command: 发送方是否是指挥平台
            is_receiver_command: 接收方是否是指挥平台
            is_enemy_link: 是否是敌方链路
            receiver_index: 接收机索引（用于干扰判断）
        """
        # 计算距离
        distance = np.linalg.norm(sender_state['position'] - receiver_state['position'])
        if distance < 1:
            distance = 1

        # 检查通信范围
        comm_range = min(sender_state.get('comm_range', 15000),
                         receiver_state.get('comm_range', 15000))
        if distance > comm_range:
            return 0, -100

        # 计算路径损耗
        freq = sender_state['comm_freq_center']
        path_loss = self._compute_path_loss(distance, freq)

        # 计算接收功率
        tx_power_dbm = 10 * np.log10(max(sender_state['comm_power'], 1e-6) * 1000)
        rx_power = tx_power_dbm + sender_state['tx_gain'] + receiver_state['rx_gain'] - path_loss

        # 星型拓扑通信增强
        if is_sender_command or is_receiver_command:
            rx_power += self.star_topo_gain

        # 计算干扰(接收方自动调谐到发射方频率)
        # 接收频段 = 发射方的发射频段
        rx_freq_low = sender_state['comm_freq_low']
        rx_freq_high = sender_state['comm_freq_high']

        interference = self._compute_interference_on_link(
            receiver_state['position'], rx_freq_low, rx_freq_high,
            receiver_state['rx_gain'], is_enemy_link, receiver_index
        )

        # 计算SINR
        bandwidth = sender_state['comm_freq_high'] - sender_state['comm_freq_low']
        noise = self.thermal_noise_density + 10 * np.log10(bandwidth) + self.noise_figure

        interference_linear = 10 ** (interference / 10) if interference > -100 else 0
        noise_linear = 10 ** (noise / 10)
        sinr = rx_power - 10 * np.log10(noise_linear + interference_linear)

        # 计算链路质量
        quality = self._compute_link_quality_from_sinr(sinr)

        return quality, sinr

    def _compute_interference_on_link(self, rx_position, rx_freq_low, rx_freq_high,
                                      rx_gain, is_enemy_link, receiver_index=None):
        """
        计算链路上的干扰 - 考虑频率自动调谐和干扰目标判断

        参数:
            rx_position: 接收机位置
            rx_freq_low: 接收频段下限
            rx_freq_high: 接收频段上限
            rx_gain: 接收增益
            is_enemy_link: 是否是敌方链路
            receiver_index: 接收机索引（用于判断是否是干扰目标）
                           - 对于我方链路：为我方平台索引(0~N-1)
                           - 对于敌方链路：为敌方平台索引(0~M-1)
        """
        total_interference_linear = 0

        if is_enemy_link:
            # 敌方链路,受我方干扰
            for agent in self.agents:
                state = self.agent_states[agent]
                if state['type'] == 'normal' and state['jam_target'] > 0:
                    # 判断干扰目标是否是当前接收机
                    # jam_target 的值是 1-based 索引（1表示敌方第0个平台）
                    if receiver_index is not None and state['jam_target'] != receiver_index + 1:
                        continue  # 干扰目标不是当前接收机，跳过

                    # 计算干扰频段与接收频段的重叠
                    overlap = self._compute_freq_overlap(
                        state['jam_freq_low'], state['jam_freq_high'],
                        rx_freq_low, rx_freq_high
                    )

                    if overlap > 0:
                        distance = np.linalg.norm(state['position'] - rx_position)
                        if distance < 1:
                            distance = 1

                        freq = state['jam_freq_center']
                        path_loss = self._compute_path_loss(distance, freq)

                        tx_power_dbm = 10 * np.log10(state['jam_power'] * 1000)
                        rx_power = tx_power_dbm + state['jam_tx_gain'] + rx_gain - path_loss

                        interference_linear = 10 ** (rx_power / 10) * overlap
                        total_interference_linear += interference_linear
        else:
            # 我方链路,受敌方干扰
            for enemy in self.enemy_states:
                if enemy.get('jam_power', 0) > 0 and enemy.get('jam_target', 0) > 0:
                    # 判断干扰目标是否是当前接收机
                    # jam_target 的值是 1-based 索引（1表示我方第0个平台）
                    if receiver_index is not None and enemy['jam_target'] != receiver_index + 1:
                        continue  # 干扰目标不是当前接收机，跳过

                    overlap = self._compute_freq_overlap(
                        enemy['jam_freq_low'], enemy['jam_freq_high'],
                        rx_freq_low, rx_freq_high
                    )

                    if overlap > 0:
                        distance = np.linalg.norm(enemy['position'] - rx_position)
                        if distance < 1:
                            distance = 1

                        freq = enemy['jam_freq_center']
                        path_loss = self._compute_path_loss(distance, freq)

                        tx_power_dbm = 10 * np.log10(enemy['jam_power'] * 1000)
                        rx_power = tx_power_dbm + enemy['jam_tx_gain'] + rx_gain - path_loss

                        interference_linear = 10 ** (rx_power / 10) * overlap
                        total_interference_linear += interference_linear

        if total_interference_linear > 0:
            return 10 * np.log10(total_interference_linear)
        else:
            return -100

    def _compute_path_loss(self, distance, freq):
        """计算路径损耗"""
        return (20 * np.log10(max(distance, 1)) +
                20 * np.log10(max(freq, 1e6)) +
                20 * np.log10(4 * np.pi / self.c))

    def _compute_link_quality_from_sinr(self, sinr):
        """计算链路质量"""
        if sinr <= self.sinr_min:
            return 0
        elif sinr >= self.sinr_max:
            return self.protocol_efficiency
        else:
            # Sigmoid映射
            normalized = 1 / (1 + np.exp(-self.k * (sinr - self.sinr_mid)))
            return self.protocol_efficiency * normalized

    def _compute_freq_overlap(self, freq1_low, freq1_high, freq2_low, freq2_high):
        """计算频谱重叠因子"""
        overlap = max(0, min(freq1_high, freq2_high) - max(freq1_low, freq2_low))
        bandwidth = max(freq2_high - freq2_low, 1e6)
        return overlap / bandwidth

    def _perform_reconnaissance(self):
        """执行侦察 - 简化的被动侦察模型"""
        detections = {}

        for agent in self.agents:
            state = self.agent_states[agent]
            detections[agent] = []

            if state['type'] != 'normal':
                continue  # 指挥平台不进行侦察

            # 获取接收机状态
            receiver_state, state_factor = self._compute_receiver_state(agent, is_enemy=False)

            if state_factor == 0:
                continue  # 接收机饱和

            for i, enemy in enumerate(self.enemy_states):
                # 检测通信信号
                sinr_comm = self._compute_detection_sinr(
                    agent, i, 'comm', is_enemy_detector=False
                )

                if sinr_comm > self.sinr_min_comm_detect:
                    # 计算检测概率
                    p_detect = state_factor * self._compute_detection_probability(sinr_comm)

                    if p_detect > self.detect_threshold:
                        if np.random.random() < p_detect:
                            # 生成观测
                            observation = self._generate_observation_with_uncertainty(
                                enemy, i, sinr_comm
                            )
                            detections[agent].append(observation)

        return detections

    def _enemy_reconnaissance(self):
        """敌方侦察"""
        detections = {}

        for i, enemy in enumerate(self.enemy_states):
            detections[i] = []

            if enemy['role'] != 'normal':
                continue

            # 获取接收机状态
            receiver_state, state_factor = self._compute_receiver_state_enemy(i)

            if state_factor == 0:
                continue

            for j, agent in enumerate(self.agents):
                # 检测通信信号
                sinr_comm = self._compute_detection_sinr(
                    i, j, 'comm', is_enemy_detector=True
                )

                if sinr_comm > self.sinr_min_comm_detect:
                    p_detect = state_factor * self._compute_detection_probability(sinr_comm)

                    if p_detect > self.detect_threshold:
                        if np.random.random() < p_detect:
                            agent_state = self.agent_states[agent]
                            observation = self._generate_observation_with_uncertainty_enemy(
                                agent_state, j, sinr_comm
                            )
                            detections[i].append(observation)

        return detections

    def _compute_receiver_state(self, agent, is_enemy=False):
        """计算接收机状态 - 考虑通信信号和定向干扰信号"""
        state = self.agent_states[agent]

        if state['type'] == 'command':
            return "Normal", 1.0

        # 获取当前agent在列表中的索引
        agent_idx = self.agents.index(agent)

        # 计算接收到的总功率
        total_power_linear = 0

        # 1. 敌方通信信号
        for i, enemy in enumerate(self.enemy_states):
            overlap = self._compute_freq_overlap(
                state['recon_freq_low'], state['recon_freq_high'],
                enemy['comm_freq_low'], enemy['comm_freq_high']
            )

            if overlap > 0:
                distance = np.linalg.norm(state['position'] - enemy['position'])
                if distance < 1:
                    distance = 1

                freq = enemy['comm_freq_center']
                path_loss = self._compute_path_loss(distance, freq)

                tx_power_dbm = 10 * np.log10(enemy['comm_power'] * 1000)
                rx_power = tx_power_dbm + enemy['tx_gain'] + state['recon_rx_gain'] - path_loss

                total_power_linear += overlap * (10 ** (rx_power / 10))

        # 2. 敌方定向干扰信号（仅当干扰目标是当前平台时）
        for i, enemy in enumerate(self.enemy_states):
            if enemy.get('jam_power', 0) > 0 and enemy.get('jam_target', 0) > 0:
                # 判断干扰是否指向当前平台
                if enemy['jam_target'] == agent_idx + 1:
                    overlap = self._compute_freq_overlap(
                        state['recon_freq_low'], state['recon_freq_high'],
                        enemy['jam_freq_low'], enemy['jam_freq_high']
                    )

                    if overlap > 0:
                        distance = np.linalg.norm(state['position'] - enemy['position'])
                        if distance < 1:
                            distance = 1

                        freq = enemy['jam_freq_center']
                        path_loss = self._compute_path_loss(distance, freq)

                        tx_power_dbm = 10 * np.log10(enemy['jam_power'] * 1000)
                        rx_power = tx_power_dbm + enemy['jam_tx_gain'] + state['recon_rx_gain'] - path_loss

                        total_power_linear += overlap * (10 ** (rx_power / 10))

        # 转换为dBm
        if total_power_linear > 0:
            total_power_dbm = 10 * np.log10(total_power_linear)
        else:
            total_power_dbm = -100

        # 判断接收机状态
        if total_power_dbm <= self.receiver_linear_limit:
            return "Normal", 1.0
        elif total_power_dbm <= self.receiver_saturate_limit:
            factor = np.exp(-self.receiver_compress_alpha *
                            (total_power_dbm - self.receiver_linear_limit))
            return "Compressed", factor
        else:
            return "Saturated", 0.0

    def _compute_receiver_state_enemy(self, enemy_idx):
        """计算敌方接收机状态 - 考虑通信信号和定向干扰信号"""
        enemy = self.enemy_states[enemy_idx]

        if enemy['role'] == 'command':
            return "Normal", 1.0

        total_power_linear = 0

        # 1. 我方通信信号
        for agent in self.agents:
            agent_state = self.agent_states[agent]

            overlap = self._compute_freq_overlap(
                enemy['recon_freq_low'], enemy['recon_freq_high'],
                agent_state['comm_freq_low'], agent_state['comm_freq_high']
            )

            if overlap > 0:
                distance = np.linalg.norm(enemy['position'] - agent_state['position'])
                if distance < 1:
                    distance = 1

                freq = agent_state['comm_freq_center']
                path_loss = self._compute_path_loss(distance, freq)

                tx_power_dbm = 10 * np.log10(agent_state['comm_power'] * 1000)
                rx_power = tx_power_dbm + agent_state['tx_gain'] + enemy['recon_rx_gain'] - path_loss

                total_power_linear += overlap * (10 ** (rx_power / 10))

        # 2. 我方定向干扰信号（仅当干扰目标是当前敌方平台时）
        for agent in self.agents:
            agent_state = self.agent_states[agent]
            if agent_state['type'] == 'normal' and agent_state.get('jam_target', 0) > 0:
                # 判断干扰是否指向当前敌方平台
                if agent_state['jam_target'] == enemy_idx + 1:
                    overlap = self._compute_freq_overlap(
                        enemy['recon_freq_low'], enemy['recon_freq_high'],
                        agent_state['jam_freq_low'], agent_state['jam_freq_high']
                    )

                    if overlap > 0:
                        distance = np.linalg.norm(enemy['position'] - agent_state['position'])
                        if distance < 1:
                            distance = 1

                        freq = agent_state['jam_freq_center']
                        path_loss = self._compute_path_loss(distance, freq)

                        tx_power_dbm = 10 * np.log10(agent_state['jam_power'] * 1000)
                        rx_power = tx_power_dbm + agent_state['jam_tx_gain'] + enemy['recon_rx_gain'] - path_loss

                        total_power_linear += overlap * (10 ** (rx_power / 10))

        if total_power_linear > 0:
            total_power_dbm = 10 * np.log10(total_power_linear)
        else:
            total_power_dbm = -100

        if total_power_dbm <= self.receiver_linear_limit:
            return "Normal", 1.0
        elif total_power_dbm <= self.receiver_saturate_limit:
            factor = np.exp(-self.receiver_compress_alpha *
                            (total_power_dbm - self.receiver_linear_limit))
            return "Compressed", factor
        else:
            return "Saturated", 0.0

    def _compute_detection_sinr(self, detector, target, signal_type, is_enemy_detector):
        """计算检测SINR - 仅考虑其他通信信号作为干扰"""
        if is_enemy_detector:
            # 敌方检测我方
            detector_state = self.enemy_states[detector]
            target_state = self.agent_states[self.agents[target]]

            signal_freq_center = target_state['comm_freq_center']
            signal_freq_low = target_state['comm_freq_low']
            signal_freq_high = target_state['comm_freq_high']
            signal_power = target_state['comm_power']
            signal_tx_gain = target_state['tx_gain']
        else:
            # 我方检测敌方
            detector_state = self.agent_states[detector]
            target_state = self.enemy_states[target]

            signal_freq_center = target_state['comm_freq_center']
            signal_freq_low = target_state['comm_freq_low']
            signal_freq_high = target_state['comm_freq_high']
            signal_power = target_state['comm_power']
            signal_tx_gain = target_state['tx_gain']

        # 计算频谱重叠
        overlap = self._compute_freq_overlap(
            detector_state['recon_freq_low'], detector_state['recon_freq_high'],
            signal_freq_low, signal_freq_high
        )

        if overlap <= 0:
            return -100

        # 计算目标信号功率
        distance = np.linalg.norm(detector_state['position'] - target_state['position'])
        if distance < 1:
            distance = 1

        freq = signal_freq_center
        path_loss = self._compute_path_loss(distance, freq)

        tx_power_dbm = 10 * np.log10(signal_power * 1000)
        rx_power = tx_power_dbm + signal_tx_gain + detector_state['recon_rx_gain'] - path_loss

        # 有效信号功率
        signal_power_eff = rx_power + 10 * np.log10(overlap)

        # 计算噪声功率
        recon_bandwidth = detector_state['recon_freq_high'] - detector_state['recon_freq_low']
        noise_dbm = self.thermal_noise_density + 10 * np.log10(recon_bandwidth) + self.noise_figure

        # SINR计算: 信号功率 / (噪声功率 + 干扰功率)
        noise_linear = 10 ** (noise_dbm / 10)
        sinr = signal_power_eff - 10 * np.log10(noise_linear)

        return sinr

    def _compute_detection_probability(self, sinr):
        """计算检测概率 - 线性映射"""
        if sinr <= self.sinr_min_comm_detect:
            return 0
        elif sinr >= self.sinr_max_comm_detect:
            return 1.0
        else:
            return (sinr - self.sinr_min_comm_detect) / \
                (self.sinr_max_comm_detect - self.sinr_min_comm_detect)

    def _generate_observation_with_uncertainty(self, target, target_idx, sinr):
        """生成带噪声的观测"""
        sinr_factor = np.exp(-sinr / 20)

        # 位置估计
        pos_noise_std = self.obs_uncertainty_base['position'] * sinr_factor
        observed_pos = target['position'] + np.random.normal(0, pos_noise_std, 2)

        # 速度大小估计
        vel_noise_std = self.obs_uncertainty_base['velocity'] * sinr_factor
        observed_speed = target['speed'] + np.random.normal(0, vel_noise_std)

        # 航向角估计
        heading_noise_std = self.obs_uncertainty_base['heading'] * sinr_factor
        observed_heading = target['heading'] + np.random.normal(0, heading_noise_std)

        # 通信频率估计
        freq_noise_std = self.obs_uncertainty_base['frequency'] * sinr_factor
        observed_comm_freq = target['comm_freq_center'] + np.random.normal(0, freq_noise_std)

        # 通信功率估计
        power_noise_std = self.obs_uncertainty_base['power'] * sinr_factor
        observed_comm_power = max(0, target['comm_power'] + np.random.normal(0, power_noise_std))

        # 干扰频率估计(简化:假设能检测到)
        observed_jam_freq = target.get('jam_freq_center', 0)
        if observed_jam_freq > 0:
            observed_jam_freq += np.random.normal(0, freq_noise_std)

        return {
            'target_id': target_idx,
            'position': observed_pos.astype(np.float32),
            'speed': float(observed_speed),
            'heading': float(observed_heading),
            'comm_freq_center': float(observed_comm_freq),
            'comm_power': float(observed_comm_power),
            'jam_freq_center': float(observed_jam_freq),
            'detected': True
        }

    def _generate_observation_with_uncertainty_enemy(self, target_state, target_idx, sinr):
        """生成敌方对我方的观测"""
        sinr_factor = np.exp(-sinr / 20)

        pos_noise_std = self.obs_uncertainty_base['position'] * sinr_factor
        observed_pos = target_state['position'] + np.random.normal(0, pos_noise_std, 2)

        vel_noise_std = self.obs_uncertainty_base['velocity'] * sinr_factor
        observed_speed = target_state['speed'] + np.random.normal(0, vel_noise_std)

        heading_noise_std = self.obs_uncertainty_base['heading'] * sinr_factor
        observed_heading = target_state['heading'] + np.random.normal(0, heading_noise_std)

        freq_noise_std = self.obs_uncertainty_base['frequency'] * sinr_factor
        observed_comm_freq = target_state['comm_freq_center'] + np.random.normal(0, freq_noise_std)

        power_noise_std = self.obs_uncertainty_base['power'] * sinr_factor
        observed_comm_power = max(0, target_state['comm_power'] + np.random.normal(0, power_noise_std))

        observed_jam_freq = target_state.get('jam_freq_center', 0)
        if observed_jam_freq > 0:
            observed_jam_freq += np.random.normal(0, freq_noise_std)

        return {
            'target_id': target_idx,
            'position': observed_pos.astype(np.float32),
            'speed': float(observed_speed),
            'heading': float(observed_heading),
            'comm_freq_center': float(observed_comm_freq),
            'comm_power': float(observed_comm_power),
            'jam_freq_center': float(observed_jam_freq),
            'detected': True
        }

    def _update_beliefs(self, detections):
        """更新我方信念 - 星型拓扑信息流"""
        # 清空检测标记
        for agent in self.agents:
            for enemy_belief in self.beliefs[agent]['enemy']:
                enemy_belief['detected'] = False

        # 作战平台 → 指挥平台报告
        cmd_reports = {}
        for cmd in self.command_agents:
            cmd_reports[cmd] = []

        for normal in self.normal_agents:
            # 找最佳指挥平台链路
            best_cmd, best_quality = None, 0
            for cmd in self.command_agents:
                if cmd in self.comm_network.get(normal, {}):
                    quality = self.comm_network[normal][cmd]['quality']
                    if quality > best_quality:
                        best_quality = quality
                        best_cmd = cmd

            if best_cmd and best_quality > 0:
                # 报告侦察结果
                if normal in detections and detections[normal]:
                    for det in detections[normal]:
                        # 添加传输噪声
                        noisy_det = self._add_transmission_noise(det, best_quality)
                        cmd_reports[best_cmd].append({
                            'source': normal,
                            'detection': noisy_det,
                            'quality': best_quality
                        })

        # 指挥平台融合信息
        for cmd in self.command_agents:
            fused_info = self._fuse_detections(cmd_reports[cmd])

            # 更新指挥平台的敌方信念
            for enemy_id, fused_det in fused_info.items():
                if 0 <= enemy_id < self.M:
                    self.beliefs[cmd]['enemy'][enemy_id] = fused_det

        # 指挥平台 → 作战平台分发
        for cmd in self.command_agents:
            for normal in self.normal_agents:
                if normal in self.comm_network.get(cmd, {}):
                    quality = self.comm_network[cmd][normal]['quality']
                    if quality > 0:
                        # 分发敌方信息
                        for enemy_id in range(self.M):
                            if self.beliefs[cmd]['enemy'][enemy_id]['detected']:
                                noisy_state = self._add_transmission_noise(
                                    self.beliefs[cmd]['enemy'][enemy_id], quality
                                )
                                self.beliefs[normal]['enemy'][enemy_id] = noisy_state

    def _update_enemy_beliefs(self, detections):
        """更新敌方信念 - 星型拓扑信息流"""
        # 清空检测标记
        for i in range(self.M):
            for target_belief in self.enemy_beliefs[i]['enemy']:
                target_belief['detected'] = False

        # 作战平台 → 指挥平台报告
        cmd_reports = {}
        for cmd_idx in self.enemy_roles['command']:
            cmd_reports[cmd_idx] = []

        for normal_idx in self.enemy_roles['normal']:
            # 找最佳指挥平台链路
            best_cmd, best_quality = None, 0
            for cmd_idx in self.enemy_roles['command']:
                if cmd_idx in self.enemy_comm_network.get(normal_idx, {}):
                    quality = self.enemy_comm_network[normal_idx][cmd_idx]['quality']
                    if quality > best_quality:
                        best_quality = quality
                        best_cmd = cmd_idx

            if best_cmd is not None and best_quality > 0:
                # 报告侦察结果
                if normal_idx in detections and detections[normal_idx]:
                    for det in detections[normal_idx]:
                        noisy_det = self._add_transmission_noise(det, best_quality)
                        cmd_reports[best_cmd].append({
                            'source': normal_idx,
                            'detection': noisy_det,
                            'quality': best_quality
                        })

        # 指挥平台融合
        for cmd_idx in self.enemy_roles['command']:
            for report in cmd_reports[cmd_idx]:
                if 'detection' in report:
                    det = report['detection']
                    target_idx = det.get('target_id', -1)

                    if 0 <= target_idx < self.N:
                        self.enemy_beliefs[cmd_idx]['enemy'][target_idx] = {
                            'state': {
                                'position': det['position'],
                                'speed': det['speed'],
                                'heading': det['heading'],
                                'comm_freq_center': det['comm_freq_center'],
                                'comm_power': det['comm_power'],
                                'jam_freq_center': det.get('jam_freq_center', 0),
                            },
                            'detected': True
                        }

        # 指挥平台 → 作战平台分发
        for cmd_idx in self.enemy_roles['command']:
            for normal_idx in self.enemy_roles['normal']:
                if normal_idx in self.enemy_comm_network.get(cmd_idx, {}):
                    quality = self.enemy_comm_network[cmd_idx][normal_idx]['quality']
                    if quality > 0:
                        for target_idx in range(self.N):
                            if self.enemy_beliefs[cmd_idx]['enemy'][target_idx]['detected']:
                                noisy_state = self._add_transmission_noise(
                                    self.enemy_beliefs[cmd_idx]['enemy'][target_idx], quality
                                )
                                self.enemy_beliefs[normal_idx]['enemy'][target_idx] = noisy_state

    def _add_transmission_noise(self, data, quality):
        """添加传输噪声"""
        if not isinstance(data, dict):
            return data

        noisy_data = copy.deepcopy(data)
        noise_factor = (1 - quality) ** 1.5

        if 'state' in data:
            state = data['state']
            noisy_state = {}

            if 'position' in state:
                pos_noise = self.transmission_noise_base['position'] * noise_factor
                noisy_state['position'] = state['position'] + np.random.normal(0, pos_noise, 2)

            if 'speed' in state:
                vel_noise = self.transmission_noise_base['velocity'] * noise_factor
                noisy_state['speed'] = state['speed'] + np.random.normal(0, vel_noise)

            if 'heading' in state:
                heading_noise = self.transmission_noise_base['heading'] * noise_factor
                noisy_state['heading'] = state['heading'] + np.random.normal(0, heading_noise)

            if 'comm_freq_center' in state:
                freq_noise = self.transmission_noise_base['frequency'] * noise_factor
                noisy_state['comm_freq_center'] = state['comm_freq_center'] + np.random.normal(0, freq_noise)

            if 'comm_power' in state:
                power_noise = self.transmission_noise_base['power'] * noise_factor
                noisy_state['comm_power'] = max(0, state['comm_power'] + np.random.normal(0, power_noise))

            if 'jam_freq_center' in state:
                freq_noise = self.transmission_noise_base['frequency'] * noise_factor
                noisy_state['jam_freq_center'] = state.get('jam_freq_center', 0) + np.random.normal(0, freq_noise)

            noisy_data['state'] = noisy_state
        else:
            # 直接是观测数据
            if 'position' in data:
                pos_noise = self.transmission_noise_base['position'] * noise_factor
                noisy_data['position'] = data['position'] + np.random.normal(0, pos_noise, 2)

            if 'speed' in data:
                vel_noise = self.transmission_noise_base['velocity'] * noise_factor
                noisy_data['speed'] = data['speed'] + np.random.normal(0, vel_noise)

            if 'heading' in data:
                heading_noise = self.transmission_noise_base['heading'] * noise_factor
                noisy_data['heading'] = data['heading'] + np.random.normal(0, heading_noise)

            if 'comm_freq_center' in data:
                freq_noise = self.transmission_noise_base['frequency'] * noise_factor
                noisy_data['comm_freq_center'] = data['comm_freq_center'] + np.random.normal(0, freq_noise)

            if 'comm_power' in data:
                power_noise = self.transmission_noise_base['power'] * noise_factor
                noisy_data['comm_power'] = max(0, data['comm_power'] + np.random.normal(0, power_noise))

            if 'jam_freq_center' in data:
                freq_noise = self.transmission_noise_base['frequency'] * noise_factor
                noisy_data['jam_freq_center'] = data.get('jam_freq_center', 0) + np.random.normal(0, freq_noise)

        if 'detected' not in noisy_data:
            noisy_data['detected'] = True

        return noisy_data

    def _fuse_detections(self, reports):
        """融合多个检测报告"""
        fused = {}

        reports_by_enemy = {}
        for report in reports:
            if 'detection' in report:
                det = report['detection']
                enemy_id = det.get('target_id', -1)
                if enemy_id >= 0:
                    if enemy_id not in reports_by_enemy:
                        reports_by_enemy[enemy_id] = []
                    reports_by_enemy[enemy_id].append(report)

        for enemy_id, enemy_reports in reports_by_enemy.items():
            if len(enemy_reports) == 1:
                det = enemy_reports[0]['detection']
                fused[enemy_id] = {
                    'state': {
                        'position': det['position'],
                        'speed': det['speed'],
                        'heading': det['heading'],
                        'comm_freq_center': det['comm_freq_center'],
                        'comm_power': det['comm_power'],
                        'jam_freq_center': det.get('jam_freq_center', 0),
                    },
                    'detected': True
                }
            else:
                # 加权融合
                total_quality = sum(r['quality'] for r in enemy_reports)

                if total_quality > 1e-6:
                    fused_state = {
                        'position': np.zeros(2),
                        'speed': 0,
                        'heading': 0,
                        'comm_freq_center': 0,
                        'comm_power': 0,
                        'jam_freq_center': 0,
                    }

                    for report in enemy_reports:
                        det = report['detection']
                        weight = report['quality'] / total_quality

                        fused_state['position'] += weight * det['position']
                        fused_state['speed'] += weight * det['speed']
                        fused_state['heading'] += weight * det['heading']
                        fused_state['comm_freq_center'] += weight * det['comm_freq_center']
                        fused_state['comm_power'] += weight * det['comm_power']
                        fused_state['jam_freq_center'] += weight * det.get('jam_freq_center', 0)

                    fused[enemy_id] = {
                        'state': fused_state,
                        'detected': True
                    }

        return fused

    def _compute_electromagnetic_advantage(self):
        """计算电磁优势度 - 零和设计"""
        # 计算通信势能
        psi_comm = self._compute_comm_potential()

        # 计算隐蔽势能
        psi_stealth = self._compute_stealth_potential()

        # 电磁优势度
        omega_em = (self.em_advantage_weights['w_comm'] * psi_comm +
                    self.em_advantage_weights['w_stealth'] * psi_stealth)

        return omega_em

    def _compute_comm_potential(self):
        """计算通信势能 - 考虑星型拓扑的双向通信"""
        # 我方通信质量（星型拓扑：指挥平台 ↔ 作战平台的双向链路）
        blue_comm_quality = 0
        blue_count = 0

        for cmd in self.command_agents:
            for normal in self.normal_agents:
                # 上行：作战平台 → 指挥平台
                if cmd in self.comm_network.get(normal, {}):
                    blue_comm_quality += self.comm_network[normal][cmd]['quality']
                    blue_count += 1

                # 下行：指挥平台 → 作战平台
                if normal in self.comm_network.get(cmd, {}):
                    blue_comm_quality += self.comm_network[cmd][normal]['quality']
                    blue_count += 1

        # 敌方通信质量（星型拓扑：指挥平台 ↔ 作战平台的双向链路）
        red_comm_quality = 0
        red_count = 0

        for cmd_idx in self.enemy_roles['command']:
            for normal_idx in self.enemy_roles['normal']:
                # 上行：作战平台 → 指挥平台
                if cmd_idx in self.enemy_comm_network.get(normal_idx, {}):
                    red_comm_quality += self.enemy_comm_network[normal_idx][cmd_idx]['quality']
                    red_count += 1

                # 下行：指挥平台 → 作战平台
                if normal_idx in self.enemy_comm_network.get(cmd_idx, {}):
                    red_comm_quality += self.enemy_comm_network[cmd_idx][normal_idx]['quality']
                    red_count += 1

        # 通信势能
        epsilon = 1e-6
        psi_comm = (blue_comm_quality - red_comm_quality) / \
                   (blue_comm_quality + red_comm_quality + epsilon)

        return psi_comm

    def _compute_stealth_potential(self):
        """计算隐蔽势能"""
        # 敌方被我方侦察到的程度
        red_detected_by_blue = 0
        for agent in self.agents:
            for enemy_belief in self.beliefs[agent]['enemy']:
                if enemy_belief['detected']:
                    red_detected_by_blue += 1

        # 我方被敌方侦察到的程度
        blue_detected_by_red = 0
        for i in range(self.M):
            for target_belief in self.enemy_beliefs[i]['enemy']:
                if target_belief['detected']:
                    blue_detected_by_red += 1

        # 隐蔽势能
        epsilon = 1e-6
        psi_stealth = (red_detected_by_blue - blue_detected_by_red) / \
                      (red_detected_by_blue + blue_detected_by_red + epsilon)

        return psi_stealth

    def _compute_spectrum_conflict_rate(self):
        """计算频谱冲突率"""
        total_conflict = 0
        num_pairs = 0

        for i, agent_i in enumerate(self.agents):
            state_i = self.agent_states[agent_i]
            for j, agent_j in enumerate(self.agents):
                if i >= j:
                    continue

                state_j = self.agent_states[agent_j]

                # 计算频段重叠
                overlap = self._compute_freq_overlap(
                    state_i['comm_freq_low'], state_i['comm_freq_high'],
                    state_j['comm_freq_low'], state_j['comm_freq_high']
                )

                if overlap > 0:
                    # 距离权重
                    distance = np.linalg.norm(state_i['position'] - state_j['position'])
                    if distance <= 5000:
                        w_dist = 1.0
                    else:
                        w_dist = np.exp(-(distance - 5000) / 3000)

                    total_conflict += overlap * w_dist

                num_pairs += 1

        # 计算通信频谱与侦察频谱冲突
        for i, agent_i in enumerate(self.agents):
            for j, agent_j in enumerate(self.agents):
                state_i = self.agent_states[agent_i]
                state_j = self.agent_states[agent_j]
                if i==j or state_j['type']=='command' :
                    continue


                overlap = self._compute_freq_overlap(state_i['comm_freq_low'], state_i['comm_freq_high'],
                                                     state_j['recon_freq_low'], state_j['recon_freq_high'],)

                total_conflict += overlap
                num_pairs += 1



        conflict_rate = total_conflict / num_pairs if num_pairs > 0 else 0.0
        return conflict_rate

    def _compute_rewards(self, omega_em, spectrum_conflict_rate):
        """计算奖励"""
        rewards = {}

        # 全局奖励
        global_reward = (self.reward_weights['global_coef'] * omega_em -
                         self.reward_weights['conflict_penalty'] * spectrum_conflict_rate)

        # 碰撞惩罚
        collision_penalties = self._compute_collision_penalties()

        for agent in self.agents:
            state = self.agent_states[agent]

            if state['type'] == 'command':
                # 指挥平台局部奖励
                # 连接质量
                conn_quality = 0
                conn_count = 0
                for normal in self.normal_agents:
                    if normal in self.comm_network and agent in self.comm_network[normal]:
                        conn_quality += self.comm_network[normal][agent]['quality']
                        conn_count += 1
                r_conn = conn_quality / max(1, conn_count)

                # 碰撞惩罚
                r_collision = collision_penalties[agent]

                local_reward = (self.cmd_reward_weights['connectivity'] * r_conn -
                                self.cmd_reward_weights['collision'] * r_collision)
            else:
                # 作战平台局部奖励
                # 干扰奖励
                r_jam = self._compute_jamming_reward(agent, state)

                # 侦察奖励
                r_detect = 0
                for enemy_belief in self.beliefs[agent]['enemy']:
                    if enemy_belief['detected']:
                        r_detect += 1.0
                r_detect = min(1.0, r_detect / self.M)

                # 连接质量
                r_conn = 0
                for cmd in self.command_agents:
                    if cmd in self.comm_network.get(agent, {}):
                        r_conn = max(r_conn, self.comm_network[agent][cmd]['quality'])

                # 碰撞惩罚
                r_collision = collision_penalties[agent]

                local_reward = (self.normal_reward_weights['jamming'] * r_jam +
                                self.normal_reward_weights['reconnaissance'] * r_detect +
                                self.normal_reward_weights['connectivity'] * r_conn -
                                self.normal_reward_weights['collision'] * r_collision)

            # 总奖励
            rewards[agent] = (self.reward_weights['global'] * global_reward +
                              self.reward_weights['local'] * local_reward)

        return rewards

    def _compute_jamming_reward(self, agent, state):
        """计算干扰奖励 - 平衡型：既鼓励主动，又看重效果"""
        if state.get('jam_target', 0) <= 0:
            return 0.0

        target_idx = state['jam_target'] - 1
        if not (0 <= target_idx < self.M):
            return 0.0

        reward_components = {}

        # 【1】选择奖励：0.15（鼓励选择目标，避免消极避战）
        reward_components['selection'] = 0.15

        # 【2】目标价值奖励：0.15-0.25（根据价值）
        is_command = target_idx in self.enemy_roles['command']
        reward_components['target_value'] = 0.25 if is_command else 0.15

        # 【3】接近奖励：0-0.25（鼓励靠近目标）
        target_pos = self.enemy_states[target_idx]['position']
        agent_pos = state['position']
        distance = np.linalg.norm(agent_pos - target_pos)

        # 使用高斯函数：中等距离最优（避免过近或过远）
        optimal_distance = 4000  # 4km最优
        distance_factor = np.exp(-((distance - optimal_distance) ** 2) / (2 * 2000 ** 2))
        reward_components['proximity'] = 0.25 * distance_factor

        # 【4】效果奖励：0-0.35（实际干扰效果）
        if is_command:
            # 干扰指挥平台：统计与作战平台的链路退化
            total_impact = 0
            count = 0
            for normal_idx in self.enemy_roles['normal']:
                if target_idx in self.enemy_comm_network.get(normal_idx, {}):
                    quality = self.enemy_comm_network[normal_idx][target_idx]['quality']
                    impact = 1 - quality  # 质量降低即为效果
                    total_impact += impact
                    count += 1
            effect = total_impact / max(1, count)
        else:
            # 干扰作战平台：统计与指挥平台的链路退化
            effect = 0
            for cmd_idx in self.enemy_roles['command']:
                if cmd_idx in self.enemy_comm_network.get(target_idx, {}):
                    quality = self.enemy_comm_network[target_idx][cmd_idx]['quality']
                    effect = max(effect, 1 - quality)

        reward_components['effectiveness'] = 0.35 * effect

        # 总奖励：最高1.0分
        total_reward = sum(reward_components.values())

        return min(1.0, total_reward)

    def _compute_collision_penalties(self):
        """计算碰撞惩罚"""
        penalties = {}

        for agent in self.agents:
            penalty = 0
            agent_pos = self.agent_states[agent]['position']

            # 与友方的碰撞风险
            for other_agent in self.agents:
                if other_agent != agent:
                    other_pos = self.agent_states[other_agent]['position']
                    distance = np.linalg.norm(agent_pos - other_pos)
                    if distance < self.safety_params['d_safe']:
                        penalty += self.safety_params['collision_penalty_coef'] * \
                                   (1 - distance / self.safety_params['d_safe'])

            # 与敌方的碰撞风险
            for enemy in self.enemy_states:
                distance = np.linalg.norm(agent_pos - enemy['position'])
                if distance < self.safety_params['d_safe']:
                    penalty += self.safety_params['collision_penalty_coef'] * \
                               (1 - distance / self.safety_params['d_safe'])

            penalties[agent] = min(1.0, penalty / (self.N + self.M - 1))

        return penalties

    def _get_all_observations(self):
        """获取所有智能体的观测"""
        observations = {}
        for agent in self.agents:
            observations[agent] = self._get_observation(agent)
        return observations

    def _get_observation(self, agent):
        """获取单个智能体的观测 - 完全归一化版本"""
        obs_list = []
        state = self.agent_states[agent]
        is_command = agent in self.command_agents

        # 1. 类型标识(2维)
        if is_command:
            obs_list.extend([1.0, 0.0])
        else:
            obs_list.extend([0.0, 1.0])

        # 2. 自身状态(归一化)
        if is_command:
            # 指挥平台: 6维
            obs_list.extend([
                state['position'][0] / self.aoi_center[0]*2,  # [0,1]
                state['position'][1] / self.aoi_center[0]*2,  # [0,1]
                (state['speed'] - 30) / (150 - 30),  # [0,1]
                state['heading'] / (2 * np.pi),  # [0,1]
                (state['comm_freq_center'] - 1.0e9) / 0.6e9,  # [0,1]
                state['comm_power'] / state['comm_power_range'][1],  # [0,1]
            ])
        else:
            # 作战平台: 8维
            obs_list.extend([
                state['position'][0] / self.aoi_center[0]*2,
                state['position'][1] / self.aoi_center[0]*2,
                (state['speed'] - 20) / (180 - 20),
                state['heading'] / (2 * np.pi),
                (state['comm_freq_center'] - 1.0e9) / 0.6e9,
                state['comm_power'] / state['comm_power_range'][1],
                (state['recon_freq_center'] - 1.0e9) / 0.6e9,
                (state['jam_freq_center'] - 1.0e9) / 0.6e9,
            ])

        # 3. 敌方信念状态(6×8=48维,归一化)
        for i in range(self.M):
            enemy_belief = self.beliefs[agent]['enemy'][i]
            if enemy_belief['detected']:
                enemy_state = enemy_belief['state']
                obs_list.extend([
                    enemy_state['position'][0] / self.aoi_center[0]*2,
                    enemy_state['position'][1] / self.aoi_center[0]*2,
                    (enemy_state['speed'] - 20) / (180 - 20),
                    enemy_state['heading'] / (2 * np.pi),
                    (enemy_state['comm_freq_center'] - 1.0e9) / 0.6e9,
                    enemy_state['comm_power'] / state['comm_power_range'][1],
                    (enemy_state['jam_freq_center'] - 1.0e9) / 0.6e9,
                    1.0  # detected flag
                ])
            else:
                obs_list.extend([0] * 8)

        # 4. 友方信念状态(5×8=40维,归一化)
        for friend_belief in self.beliefs[agent]['friendly']:
            if friend_belief.get('detected', False):
                friend_state = friend_belief['state']
                obs_list.extend([
                    friend_state['position'][0] / self.aoi_center[0]*2,
                    friend_state['position'][1] / self.aoi_center[0]*2,
                    (friend_state['speed'] - 20) / (180 - 20),
                    friend_state['heading'] / (2 * np.pi),
                    (friend_state['comm_freq_center'] - 1.0e9) / 0.6e9,
                    friend_state['comm_power'] / state['comm_power_range'][1],
                    (friend_state.get('recon_freq_center', 1.3e9) - 1.0e9) / 0.6e9,
                    (friend_state.get('jam_freq_center', 1.3e9) - 1.0e9) / 0.6e9,
                ])
            else:
                obs_list.extend([0] * 8)

        # 5. AOI中心距离(2维,归一化)
        dist_to_aoi = np.linalg.norm(state['position'] - self.aoi_center)
        obs_list.extend([
            dist_to_aoi / 12000,  # [0,1]
            min(state['position'][0], 8000 - state['position'][0]) / 8000,  # 到边界距离
        ])

        obs_array = np.array(obs_list, dtype=np.float32)
        obs_array = np.nan_to_num(obs_array, nan=0.0, posinf=1.0, neginf=0.0)
        obs_array = np.clip(obs_array, 0.0, 1.0)

        return obs_array

    def _create_info_dict(self):
        """创建info字典"""
        infos = {}

        if self.evaluation_mode:
            step_metrics = self._get_step_metrics()
            shared_info = {
                "omega_em": torch.tensor(float(step_metrics['omega_em']), dtype=torch.float32),
                "spectrum_conflict_rate": torch.tensor(float(step_metrics['spectrum_conflict_rate']),
                                                       dtype=torch.float32),
                "comm_quality_send": torch.tensor(step_metrics['comm_quality_send'], dtype=torch.float32),
                "comm_quality_recv": torch.tensor(step_metrics['comm_quality_recv'], dtype=torch.float32),
                "friendly_detection_matrix": torch.tensor(step_metrics['friendly_detection_matrix'],
                                                          dtype=torch.float32),
                "enemy_detection_matrix": torch.tensor(step_metrics['enemy_detection_matrix'], dtype=torch.float32),
                "friendly_positions": torch.tensor(step_metrics['friendly_positions'], dtype=torch.float32),
                "enemy_positions": torch.tensor(step_metrics['enemy_positions'], dtype=torch.float32),
            }
        else:
            # 非评估模式
            omega_em = self.omega_em_history[-1] if self.omega_em_history else 0
            spectrum_conflict_rate = self._compute_spectrum_conflict_rate()

            shared_info = {
                "omega_em": torch.tensor(float(omega_em), dtype=torch.float32),
                "spectrum_conflict_rate": torch.tensor(float(spectrum_conflict_rate), dtype=torch.float32),
            }

        for agent in self.agents:
            infos[agent] = shared_info.copy()

        return infos

    def _get_step_metrics(self):
        """计算当前步长的关键指标 - 评估模式
        注意:侦察矩阵使用原始侦察结果,不是融合后的信念
        """
        metrics = {}

        # 通信质量矩阵
        comm_quality_send = np.zeros((self.N, self.N), dtype=np.float32)
        comm_quality_recv = np.zeros((self.N, self.N), dtype=np.float32)

        for i, agent_i in enumerate(self.agents):
            for j, agent_j in enumerate(self.agents):
                if i != j and agent_i in self.comm_network and agent_j in self.comm_network[agent_i]:
                    comm_quality_send[i, j] = self.comm_network[agent_i][agent_j]['quality']
                    comm_quality_recv[i, j] = self.comm_network[agent_j][agent_i]['quality']

        metrics['comm_quality_send'] = comm_quality_send
        metrics['comm_quality_recv'] = comm_quality_recv

        # omega_em值
        if self.omega_em_history:
            metrics['omega_em'] = float(self.omega_em_history[-1])
        else:
            metrics['omega_em'] = 0.0

        # 频谱冲突率
        metrics['spectrum_conflict_rate'] = self._compute_spectrum_conflict_rate()

        # 我方智能体坐标
        friendly_positions = np.zeros((self.N, 2), dtype=np.float32)
        for i, agent in enumerate(self.agents):
            friendly_positions[i] = self.agent_states[agent]['position']
        metrics['friendly_positions'] = friendly_positions

        # 敌方坐标
        enemy_positions = np.zeros((self.M, 2), dtype=np.float32)
        for i, enemy in enumerate(self.enemy_states):
            enemy_positions[i] = enemy['position']
        metrics['enemy_positions'] = enemy_positions

        # 我方侦察矩阵 - 使用原始侦察结果
        friendly_detection_matrix = np.zeros((self.N, self.M), dtype=np.float32)
        for i, agent in enumerate(self.agents):
            if agent in self.raw_friendly_detections:
                for det in self.raw_friendly_detections[agent]:
                    target_id = det.get('target_id', -1)
                    if 0 <= target_id < self.M:
                        friendly_detection_matrix[i, target_id] = 1.0

        metrics['friendly_detection_matrix'] = friendly_detection_matrix

        # 敌方侦察矩阵 - 使用原始侦察结果
        enemy_detection_matrix = np.zeros((self.M, self.N), dtype=np.float32)
        for i in range(self.M):
            if i in self.raw_enemy_detections:
                for det in self.raw_enemy_detections[i]:
                    target_id = det.get('target_id', -1)
                    if 0 <= target_id < self.N:
                        enemy_detection_matrix[i, target_id] = 1.0

        metrics['enemy_detection_matrix'] = enemy_detection_matrix

        return metrics

    def render(self):
        """渲染环境(可选)"""
        pass

    def close(self):
        """关闭环境"""
        pass

class ElectronicWarfareTaskV4(Task):
    """电子战任务类"""
    EW_TASK_V4 = None

    @staticmethod
    def associated_class():
        return ElectronicWarfareClassV4


class ElectronicWarfareClassV4(TaskClass):
    """电子战任务类实现"""

    def get_env_fun(self, num_envs: int, continuous_actions: bool, seed: Optional[int], device):
        config = copy.deepcopy(self.config) if hasattr(self, 'config') else {}
        evaluation_mode = config.get('evaluation_mode', False)
        wrapper_config = {k: v for k, v in config.items() if k not in ['evaluation_mode', 'normalize']}

        def _make_env():
            env = ElectronicWarfareEnvV4(evaluation_mode=evaluation_mode)
            command_agents = [agent for agent in env.possible_agents if 'command' in agent]
            normal_agents = [agent for agent in env.possible_agents if 'normal' in agent]

            wrapped_env = PettingZooWrapper(
                env,
                categorical_actions=False,
                device=device,
                seed=seed,
                return_state=False,
                group_map={"command": command_agents, "normal": normal_agents},
                **wrapper_config,
            )
            return wrapped_env

        return _make_env

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return False

    def has_state(self) -> bool:
        return False

    def has_render(self, env: EnvBase) -> bool:
        return True

    def max_steps(self, env: EnvBase) -> int:
        return 300

    def group_map(self, env: EnvBase) -> Dict[str, List[str]]:
        return env.group_map

    def state_spec(self, env: EnvBase) -> Optional[CompositeSpec]:
        return None

    def action_mask_spec(self, env: EnvBase) -> Optional[CompositeSpec]:
        return None

    def observation_spec(self, env: EnvBase) -> CompositeSpec:
        observation_spec = env.observation_spec.clone()
        for group in self.group_map(env):
            group_obs_spec = observation_spec[group]
            for key in list(group_obs_spec.keys()):
                if key != "observation":
                    del group_obs_spec[key]
        return observation_spec

    def info_spec(self, env: EnvBase) -> Composite:
        """定义info的结构"""
        config = copy.deepcopy(self.config) if hasattr(self, 'config') else {}
        evaluation_mode = config.get('evaluation_mode', False)

        if evaluation_mode:
            info_content = Composite(
                omega_em=UnboundedContinuousTensorSpec(shape=()),
                spectrum_conflict_rate=UnboundedContinuousTensorSpec(shape=()),
                comm_quality_send=UnboundedContinuousTensorSpec(shape=(6, 6)),
                comm_quality_recv=UnboundedContinuousTensorSpec(shape=(6, 6)),
                friendly_detection_matrix=UnboundedContinuousTensorSpec(shape=(6, 6)),
                enemy_detection_matrix=UnboundedContinuousTensorSpec(shape=(6, 6)),
                friendly_positions=UnboundedContinuousTensorSpec(shape=(6, 2)),
                enemy_positions=UnboundedContinuousTensorSpec(shape=(6, 2)),
            )
        else:
            info_content = Composite(
                omega_em=UnboundedContinuousTensorSpec(shape=()),
                spectrum_conflict_rate=UnboundedContinuousTensorSpec(shape=()),
            )

        return Composite(
            command=Composite(info=info_content),
            normal=Composite(info=info_content)
        )

    def action_spec(self, env: EnvBase) -> CompositeSpec:
        return env.full_action_spec

    @staticmethod
    def env_name() -> str:
        return "electronic_warfare"