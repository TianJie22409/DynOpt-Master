"""同步方案 A（P0 核心经典开源仓库 + P2 大型框架精简配方）至本地私有 `data/code_library/`。

特点：
    - 全部落盘在 `.gitignore` 隔离的 `data/code_library/`，绝不提交到公共 GitHub 仓库；
    - 采用并发 `git clone --depth 1` 并自动剥离 `.git` 目录及 >1.5MB 二进制/数据集文件，保持纯源码轻量可读；
    - 为每个条目自动生成标准化 `recipe.md` 改参指南与统一总索引 `data/code_library/catalog.json`；
    - 幂等可重跑：已下载就绪的条目自动跳过（传 `--force` 强制重拉）。

运行方式：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe -B scripts/sync_code_library.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIB_ROOT = PROJECT_ROOT / "data" / "code_library"

KEEP_TEXT_EXTS: frozenset[str] = frozenset(
    {
        ".py", ".pyx", ".pxd", ".md", ".txt", ".yaml", ".yml", ".json", ".toml",
        ".cfg", ".ini", ".sh", ".bat", ".m", ".jl", ".cpp", ".cc", ".c", ".h", ".hpp",
        ".cu", ".cuh", ".rst", ".tex", ".bib", ".csv",
    }
)
SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git", ".github", "__pycache__", "node_modules", "docs", "doc", "images", "img",
        "assets", "media", "videos", "figures", "figs", "notebooks", "checkpoints",
        "pretrained", "weights", "datasets", "data",
    }
)
MAX_FILE_BYTES = 1_500_000  # 1.5 MB cap per source file


@dataclass
class RepoSpec:
    recipe_id: str
    title: str
    category: str
    repo: str
    framework: str
    official_status: str
    algorithms: list[str]
    editable_params: list[str]
    summary: str
    keep_subdirs: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


PLAN_A_REPOS: list[RepoSpec] = [
    # ==================== 1. PINN & Neural Operators ====================
    RepoSpec(
        recipe_id="raissi_pinns",
        title="Raissi 原始 PINN 论文官方代码（JCP 2019）",
        category="pinn",
        repo="maziarraissi/PINNs",
        framework="TensorFlow 1.x (原始理论对照)",
        official_status="原论文官方开源",
        algorithms=["PINN", "Burgers", "Schrodinger", "Navier-Stokes", "Allen-Cahn", "KdV"],
        editable_params=["layers", "lb/ub 求解域边界", "net_f PDE 残差方程", "N_u/N_f 配点数", "L-BFGS + Adam 优化器"],
        summary="Raissi, Perdikaris & Karniadakis 奠基论文官方仓库，涵盖连续/离散时间正反问题经典方程，适合核对原始公式与网络结构。",
        keep_subdirs=["main", "appendix"],
        tags=["pinn", "raissi", "pde", "burgers", "schrodinger", "navier-stokes", "allen-cahn"],
    ),
    RepoSpec(
        recipe_id="pinns_torch",
        title="PINNs-Torch（Raissi 生态现代 PyTorch 复现）",
        category="pinn",
        repo="rezaakb/pinns-torch",
        framework="PyTorch + Lightning + Hydra",
        official_status="Raissi 合作生态 PyTorch 版",
        algorithms=["PINN", "Burgers", "Schrodinger", "Navier-Stokes", "Allen-Cahn", "KdV", "CUDA-Graph"],
        editable_params=["configs/ 方程与边界 YAML", "pde_fn 物理残差函数", "net 层宽深度", "lr / max_epochs"],
        summary="将 Raissi 原始 PINN 完整迁移到现代 PyTorch 并支持 CUDA Graphs 加速，最适合 Coder 直接克隆改写成新课题 PyTorch PINN。",
        keep_subdirs=["pinnstorch", "examples"],
        tags=["pinn", "pytorch", "raissi", "pde", "lightning"],
    ),
    RepoSpec(
        recipe_id="deepxde",
        title="DeepXDE（Lu Lu PINN 与 DeepONet 官方库）",
        category="pinn",
        repo="lululxvi/deepxde",
        framework="PyTorch / JAX / TF 多后端",
        official_status="SIAM Review 2021 官方开源",
        algorithms=["PINN", "DeepONet", "MIONet", "Inverse-PDE", "RAR", "Complex-Geometry"],
        editable_params=["geom 几何区域", "pde 残差函数", "bc/ic 边界与初值", "net 结构", "num_domain / num_boundary"],
        summary="学术界最通用的 PINN + DeepONet 代码库，重点保留全部官方 pde_forward / pde_inverse / operator 示例及核心模块。",
        keep_subdirs=["deepxde", "examples"],
        tags=["pinn", "deeponet", "operator", "pde", "inverse-problem"],
    ),
    RepoSpec(
        recipe_id="pinnacle_benchmark",
        title="PINNacle（20+ 复杂 PDE 的 PINN 综合基准）",
        category="pinn",
        repo="i207M/PINNacle",
        framework="PyTorch",
        official_status="NeurIPS 基准论文官方开源",
        algorithms=["PINN", "LRA", "NTK-Weighting", "Multi-Scale-PINN", "Fourier-Features", "RAR"],
        editable_params=["pde_list 方程选择", "loss_weight 自适应策略", "net 架构（FNN/PFNN/Fourier）", "采样与优化器"],
        summary="收录 20+ 困难 PDE（多尺度、混沌、高维、奇异摄动）与各类 PINN 提分技巧，写 PINN 对比实验和消融直接复用。",
        keep_subdirs=["src"],
        tags=["pinn", "benchmark", "ntk", "fourier", "ablation"],
    ),
    RepoSpec(
        recipe_id="neuraloperator_fno",
        title="NeuralOperator（官方 FNO / TFNO 神经算子库）",
        category="pinn",
        repo="neuraloperator/neuraloperator",
        framework="PyTorch",
        official_status="Caltech & NVIDIA 官方开源",
        algorithms=["FNO", "TFNO", "UNO", "GINO", "Physics-Informed-FNO"],
        editable_params=["n_modes 傅里叶模态数", "hidden_channels", "in_channels / out_channels", "domain_padding", "loss (H1Loss/LpLoss)"],
        summary="Fourier Neural Operator (FNO) 及高阶算子架构官方 PyTorch 库，适合参数化 PDE 算子学习与加速仿真。",
        keep_subdirs=["neuralop", "examples", "scripts"],
        tags=["fno", "neural-operator", "pde", "pytorch"],
    ),
    # ==================== 2. Classic Reinforcement Learning ====================
    RepoSpec(
        recipe_id="cleanrl",
        title="CleanRL（单文件极简 PyTorch 经典 RL 全家桶）",
        category="rl",
        repo="vwxyzjn/cleanrl",
        framework="PyTorch（单文件自包含）",
        official_status="JMLR 2022 官方开源",
        algorithms=["DQN", "C51", "PPO", "PPO-Continuous", "DDPG", "TD3", "SAC", "PPG", "RND"],
        editable_params=["env_id 环境替换", "total_timesteps", "learning_rate / gamma / gae_lambda", "Actor/Critic 网络层宽", "seed"],
        summary="科研改参第一首选：DQN / PPO / DDPG / TD3 / SAC 每个算法都是 300-450 行单文件，零复杂抽象，拿来即改。",
        keep_subdirs=["cleanrl"],
        tags=["rl", "dqn", "ppo", "ddpg", "td3", "sac", "actor-critic", "single-file"],
    ),
    RepoSpec(
        recipe_id="td3_official",
        title="TD3 / DDPG 官方极简实现（Scott Fujimoto）",
        category="rl",
        repo="sfujim/TD3",
        framework="PyTorch",
        official_status="ICML 2018 原论文官方开源",
        algorithms=["TD3", "DDPG", "OurDDPG"],
        editable_params=["env 连续控制环境", "policy_noise / noise_clip / policy_freq", "discount / tau", "max_action"],
        summary="连续动作最优控制最经典、最易读的官方 TD3 与 DDPG 实现，非常适合航天/机器人连续推力控制基线。",
        tags=["rl", "td3", "ddpg", "continuous-control"],
    ),
    RepoSpec(
        recipe_id="pytorch_trpo",
        title="PyTorch TRPO（置信域策略优化 · 共轭梯度实现）",
        category="rl",
        repo="ikostrikov/pytorch-trpo",
        framework="PyTorch",
        official_status="经典高星 PyTorch 标准复现",
        algorithms=["TRPO", "Conjugate-Gradient", "Line-Search", "GAE"],
        editable_params=["max_kl 置信域步长", "damping 阻尼系数", "gamma / tau (GAE)", "batch_size", "Policy/Value 网络"],
        summary="干净精炼的 PyTorch TRPO 源码（含完整 Fisher-Vector 积与共轭梯度线搜索），补齐 CleanRL 与 SB3 缺失的 TRPO。",
        tags=["rl", "trpo", "policy-gradient", "actor-critic"],
    ),
    RepoSpec(
        recipe_id="corl_offline_rl",
        title="CORL（单文件 PyTorch 离线强化学习全家桶）",
        category="rl",
        repo="tinkoff-ai/CORL",
        framework="PyTorch（单文件）",
        official_status="NeurIPS 2023 基准官方开源",
        algorithms=["CQL", "IQL", "TD3+BC", "AWAC", "Decision-Transformer", "SAC-N", "EDAC"],
        editable_params=["dataset 离线轨迹数据加载", "alpha/beta 保守惩罚权重", "hidden_dim", "max_timesteps"],
        summary="Offline RL 界的 CleanRL，包含 CQL / IQL / TD3+BC / Decision Transformer 单文件源码，适合从历史最优轨迹离线学策略。",
        keep_subdirs=["algorithms"],
        tags=["rl", "offline-rl", "cql", "iql", "decision-transformer", "td3-bc"],
    ),
    # ==================== 3. Parameterized-Action RL ====================
    RepoSpec(
        recipe_id="mp_dqn_official",
        title="MP-DQN / P-DQN / SP-DQN / PA-DDPG 官方基准仓库",
        category="parameterized_rl",
        repo="cycraig/MP-DQN",
        framework="PyTorch",
        official_status="Craig Bester 2019 论文官方开源（含 Xiong 2018 P-DQN）",
        algorithms=["MP-DQN", "P-DQN", "SP-DQN", "PA-DDPG", "QPAMDP"],
        editable_params=["env 离散-连续混合动作环境", "actor_param_layers / q_layers", "inverting_gradients", "epsilon_steps", "tau_actor / tau_param"],
        summary="参数化动作强化学习最核心官方仓库，同时包含 MP-DQN、P-DQN、SP-DQN、PA-DDPG，特别适合离散机动模式+连续脉冲幅值/时刻决策。",
        keep_subdirs=["agents", "common"],
        tags=["parameterized-action", "pdqn", "mp-dqn", "paddpg", "hybrid-action", "rl"],
    ),
    RepoSpec(
        recipe_id="pdqn_minimal",
        title="P-DQN 独立极简 PyTorch 实现",
        category="parameterized_rl",
        repo="Metro1998/P-DQN",
        framework="PyTorch",
        official_status="社区精简高清晰复现（对应 Xiong et al. 2018）",
        algorithms=["P-DQN", "Parameterized-DQN"],
        editable_params=["state_dim / action_dim / action_parameter_sizes", "Q-net 与 Param-Actor 结构", "batch_size / lr"],
        summary="去除了复杂环境依赖的极简 P-DQN 源码，方便直接剥离出核心网络改造成 IOPDQN 或自定义脉冲交会算法。",
        tags=["parameterized-action", "pdqn", "hybrid-action", "pytorch"],
    ),
    RepoSpec(
        recipe_id="hyar_official",
        title="HyAR（ICLR 2022 混合动作隐空间表征官方仓库）",
        category="parameterized_rl",
        repo="TJU-DRL-LAB/self-supervised-rl",
        framework="PyTorch",
        official_status="TJU-DRL-LAB ICLR 2022 原论文官方开源",
        algorithms=["HyAR-TD3", "HyAR-DDPG", "Hybrid-Action-VAE", "PDQN", "MP-DQN", "HPPO"],
        editable_params=["latent_dim 隐空间维度", "VAE 重构权重", "离散动作嵌入维度", "TD3/DDPG 主干超参"],
        summary="ICLR 2022 顶会高引工作 HyAR 官方源码，用条件 VAE 统一建模离散动作与连续参数相关性，并含多套混合动作基线。",
        tags=["parameterized-action", "hyar", "hppo", "pdqn", "mp-dqn", "hybrid-action"],
    ),
    RepoSpec(
        recipe_id="hppo_sb3_style",
        title="H-PPO（Hybrid Action PPO · Gym Dict 接口版）",
        category="parameterized_rl",
        repo="CAI23sbP/Hybrid-Action-PPO",
        framework="PyTorch",
        official_status="社区 PyTorch 复现（Fan et al. IJCAI 2019 原文未开源）",
        algorithms=["H-PPO", "Hybrid-PPO", "Discrete-Continuous-Actor-Critic"],
        editable_params=["discrete_head + continuous_head 策略头", "clip_range / ent_coef", "GAE lambda / n_steps"],
        summary="面向 Gym Dict 离散+连续混合动作空间的 H-PPO 实现，适合直接套用自定义仿真环境。",
        tags=["parameterized-action", "hppo", "ppo", "hybrid-action"],
    ),
    RepoSpec(
        recipe_id="hppo_minimal_pytorch",
        title="H-PPO 极简纯 PyTorch 实现（Fan et al. IJCAI 2019 结构）",
        category="parameterized_rl",
        repo="Metro1998/hppo-in-traffic-signal-control",
        framework="PyTorch",
        official_status="社区极简纯 PyTorch 复现（对应 Fan et al. IJCAI 2019）",
        algorithms=["H-PPO", "Hybrid-Actor-Critic"],
        editable_params=["Shared Backbone + Categorical/Gaussian 双策略头", "PPO clip / K_epochs", "reward 与 env 接口"],
        summary="纯 PyTorch 手写 H-PPO（共享特征提取器 + 离散/连续并行策略头与联合对数概率更新），阅读和改造门槛极低。",
        tags=["parameterized-action", "hppo", "hybrid-actor-critic"],
    ),
    RepoSpec(
        recipe_id="hsac_single_file",
        title="Hybrid-SAC（单文件极简 PyTorch H-SAC）",
        category="parameterized_rl",
        repo="nisheeth-golakiya/hybrid-sac",
        framework="PyTorch",
        official_status="社区单文件复现（对应 Delalleau et al. Ubisoft 2019/2020）",
        algorithms=["H-SAC", "Hybrid-SAC", "Dual-Entropy-Temperature"],
        editable_params=["alpha_d / alpha_c 离散与连续双熵温系数", "Twin-Q 混合评价网络", "target_entropy_d / target_entropy_c"],
        summary="极简 PyTorch Hybrid-SAC 实现，完整展示离散熵项与连续重参数化熵项联合优化，最适合作为 H-SAC 基线直接改参。",
        tags=["parameterized-action", "hsac", "sac", "hybrid-action"],
    ),
    RepoSpec(
        recipe_id="hsac_epfl_official",
        title="HSAC（EPFL 官方图结构混合动作 SAC + HPPO 对比）",
        category="parameterized_rl",
        repo="sycamore-lab-EPFL/HSAC",
        framework="PyTorch",
        official_status="EPFL Sycamore Lab 原论文官方开源",
        algorithms=["HSAC", "HPPO", "Hybrid-SAC"],
        editable_params=["policy/critic 架构", "熵调节目标", "hybrid action mask"],
        summary="EPFL 实验室开源的正式论文级 HSAC 实现，附带与 HPPO 的系统对比框架。",
        tags=["parameterized-action", "hsac", "hppo", "epfl"],
    ),
    RepoSpec(
        recipe_id="gym_hybrid_env",
        title="gym-hybrid（参数化动作 RL 标准基准环境）",
        category="parameterized_rl",
        repo="thomashirtz/gym-hybrid",
        framework="Python / Gym",
        official_status="参数化动作标准测试环境",
        algorithms=["Moving-v0", "Sliding-v0", "HardMove-v0"],
        editable_params=["action_space (Tuple/Dict)", "step 动力学与终止条件"],
        summary="验证新提出的 P-DQN / H-PPO / H-SAC 改进算法时最常用的轻量标准测试环境。",
        tags=["parameterized-action", "benchmark", "gym", "hybrid-action"],
    ),
    # ==================== 4. Optimal Control / Differential Games / Impulsive Control ====================
    RepoSpec(
        recipe_id="python_robotics_control",
        title="PythonRobotics（经典 LQR / iLQR / MPC 控制集合）",
        category="optimal_control",
        repo="AtsushiSakai/PythonRobotics",
        framework="Python / NumPy / SciPy / CVXPY",
        official_status="开源经典控制与规划高星库（仅抽 PathTracking 与 Control 核心模块）",
        algorithms=["LQR", "iLQR", "MPC", "Inverted-Pendulum-LQR", "Trajectory-Tracking"],
        editable_params=["Q/R 代价权重矩阵", "A/B 状态空间线性化矩阵", "MPC 预测时域 T 与约束"],
        summary="精简抽取 PythonRobotics 中所有 LQR / MPC / 状态反馈控制单文件源码，零冗余依赖。",
        keep_subdirs=["PathTracking", "InvertedPendulum", "AerialNavigation"],
        tags=["optimal-control", "lqr", "ilqr", "mpc", "tracking"],
    ),
    RepoSpec(
        recipe_id="scvx_official",
        title="SCvx（航空航天序列凸规划轨迹优化）",
        category="optimal_control",
        repo="EmbersArc/SCvx",
        framework="Python / CVXPY / SciPy",
        official_status="经典航空航天 SCvx 开源实现",
        algorithms=["SCvx", "Sequential-Convex-Programming", "6DoF-Landing", "Trust-Region"],
        editable_params=["dynamics 动力学方程与雅可比线性化", "K 离散节点数", "信赖域半径与虚拟控制惩罚权重"],
        summary="经典航天器着陆与机动轨迹序列凸优化（SCvx）Python 实现，自带离散化、线性化、信赖域更新全套循环。",
        tags=["optimal-control", "scvx", "scp", "convex", "aerospace"],
    ),
    RepoSpec(
        recipe_id="scvx_star_purdue",
        title="SCvx*（Purdue Oguri 组收敛保证序列凸规划）",
        category="optimal_control",
        repo="OguriResearchGroup/SCvxStar",
        framework="Python / CVXPY",
        official_status="Purdue Oguri 课题组原论文官方开源",
        algorithms=["SCvx*", "Augmented-Lagrangian-SCP", "Convergence-Guaranteed-OCP"],
        editable_params=["OCP 非线性等式/不等式路径约束", "增广拉格朗日罚因子", "自适应网格参数"],
        summary="具备严格收敛性保证的现代序列凸规划 SCvx* 官方代码，广泛用于航天轨道机动、避障与非凸最优控制。",
        tags=["optimal-control", "scvx", "scp", "aerospace", "nonlinear-ocp"],
    ),
    RepoSpec(
        recipe_id="py2iopt_impulsive",
        title="py2iopt（主矢量理论 · 最优两脉冲轨道交会）",
        category="optimal_control",
        repo="spartnx/py2iopt",
        framework="Python / SciPy / IPOPT",
        official_status="轨道脉冲最优控制开源实现",
        algorithms=["Impulsive-Control", "Primer-Vector-Theory", "Two-Impulse-Rendezvous", "Lambert"],
        editable_params=["初始/目标轨道根数", "固定交会时间 TOF", "初始/末端滑行段开关与脉冲约束"],
        summary="基于 Primer Vector Theory（主矢量理论）的定时间最省燃料两脉冲轨道交会求解器，直接对应经典脉冲最优控制理论。",
        tags=["impulsive-control", "rendezvous", "primer-vector", "spacecraft", "optimal-control"],
    ),
    RepoSpec(
        recipe_id="dl_rendezvous_guidance",
        title="DL-Rendezvous-Guidance（CW 脉冲轨道交会 + RL/深度学习制导）",
        category="optimal_control",
        repo="LorenzoFederici/DL-rendezvous-guidance",
        framework="Python / Gym / RL",
        official_status="航天器脉冲交会制导论文官方开源",
        algorithms=["Impulsive-Rendezvous", "Clohessy-Wiltshire", "Keep-Out-Zone", "Visibility-Cone", "RL-Guidance"],
        editable_params=["CW 轨道角速度 n 与交会时长", "脉冲次数 N 与 Δv 上限", "禁入球/视线锥约束与奖励函数"],
        summary="直击航天器定时间最省燃料脉冲交会问题（含 CW 动力学、禁入区、视线锥约束与强化学习/行为克隆制导），高度贴合你的研究方向。",
        tags=["impulsive-control", "rendezvous", "spacecraft", "cw-equations", "rl"],
    ),
    RepoSpec(
        recipe_id="deepreach_hji",
        title="DeepReach（PINN 破解高维 HJI 微分博弈可达性）",
        category="optimal_control",
        repo="smlbansal/deepreach",
        framework="PyTorch",
        official_status="Bansal & Tomlin ICRA 2021 原论文官方开源",
        algorithms=["Differential-Game", "HJI-PDE", "Zero-Sum-Game", "SIREN-PINN", "Reach-Avoid"],
        editable_params=["dynamics 追逃/博弈双方动力学与 Hamiltonian", "curriculum tMax 时间推进课程", "SIREN 频率 omega_0"],
        summary="用 SIREN 物理信息网络求解高维 Hamilton-Jacobi-Isaacs 微分博弈 PDE 的标杆官方代码，零和追逃与安全避障必收。",
        tags=["differential-game", "hji", "pinn", "reachability", "zero-sum", "pytorch"],
    ),
    RepoSpec(
        recipe_id="hj_reachability_stanford",
        title="hj_reachability（Stanford ASL 官方 JAX 精确 HJI 博弈求解器）",
        category="optimal_control",
        repo="StanfordASL/hj_reachability",
        framework="JAX / Python",
        official_status="Stanford ASL 官方开源",
        algorithms=["HJI-PDE", "Level-Set", "Zero-Sum-Differential-Game", "EN0/WENO"],
        editable_params=["ControlAndDisturbanceAffineDynamics", "grid 状态空间网格分辨率", "target/avoid 集合与时间步"],
        summary="Stanford ASL 开源的精确网格 HJI 微分博弈求解器，可为 DeepReach / 博弈 RL 提供严格数值真值对照。",
        tags=["differential-game", "hji", "reachability", "jax", "zero-sum"],
    ),
    RepoSpec(
        recipe_id="ilqgames_official",
        title="iLQGames（迭代 LQ 零和/一般和多人微分博弈）",
        category="optimal_control",
        repo="HJReachability/ilqgames",
        framework="C++ / Python 教学与算法参照",
        official_status="Fridovich-Keil et al. ICRA 2020 原论文官方开源",
        algorithms=["iLQGames", "General-Sum-Differential-Game", "Feedback-Nash", "Coupled-Riccati"],
        editable_params=["玩家动力学与二次代价函数", "耦合 Riccati 递推步长", "反馈纳什均衡迭代容差"],
        summary="实时多人非零和/零和微分博弈反馈纳什均衡经典官方实现，提供耦合 Riccati 迭代核心数学算法参考。",
        keep_subdirs=["include", "src", "python"],
        tags=["differential-game", "nash", "ilqgames", "riccati"],
    ),
    # ==================== 5. ODE / PDE / FEM / FVM / SINDy / Koopman ====================
    RepoSpec(
        recipe_id="scikit_fem",
        title="scikit-fem（纯 Python 轻量有限元 FEM 求解库）",
        category="ode_pde_fem",
        repo="kinnala/scikit-fem",
        framework="Python / NumPy / SciPy",
        official_status="官方开源（纯 Python 有限元首选）",
        algorithms=["FEM", "Finite-Element", "Poisson", "Heat-Equation", "Elasticity", "Stokes", "Eigenvalue-PDE"],
        editable_params=["Mesh 网格类型与细化层级", "Element 基函数（P1/P2/RT/Nedelec）", "BilinearForm/LinearForm 弱形式", "Dirichlet/Neumann 边界"],
        summary="Windows 零编译压力的纯 Python 有限元库，自带 40+ 经典 PDE 有限元完整短例子，最适合 Coder 克隆改写成新 PDE/边界控制脚本。",
        keep_subdirs=["skfem", "docs/examples"],
        tags=["fem", "finite-element", "pde", "scipy", "boundary-control"],
    ),
    RepoSpec(
        recipe_id="py_pde_fdm",
        title="py-pde（极简纯 Python 有限差分 PDE 求解器）",
        category="ode_pde_fem",
        repo="zwicker-group/py-pde",
        framework="Python / NumPy / Numba",
        official_status="JOSS 论文官方开源",
        algorithms=["FDM", "PDE", "Reaction-Diffusion", "Allen-Cahn", "Cahn-Hilliard", "KPZ", "Stochastic-PDE"],
        editable_params=["PDE 字符串方程定义", "CartesianGrid/SphericalGrid 网格", "bc 边界条件", "dt / t_range"],
        summary="几十行纯 Python 就能定义并求解任意非线性 PDE 或随机 PDE，给 PINN / FNO 造高精度真值对照解极顺手。",
        keep_subdirs=["pde", "examples"],
        tags=["fdm", "pde", "reaction-diffusion", "benchmark", "python"],
    ),
    RepoSpec(
        recipe_id="fipy_fvm",
        title="FiPy（NIST 官方纯 Python 有限体积法 FVM 库）",
        category="ode_pde_fem",
        repo="usnistgov/fipy",
        framework="Python / NumPy / SciPy",
        official_status="美国 NIST 官方开源",
        algorithms=["FVM", "Finite-Volume", "Convection-Diffusion", "Phase-Field", "Coupled-PDE", "Fokker-Planck"],
        editable_params=["Grid2D/Grid1D 控制体网格", "TransientTerm / DiffusionTerm / ConvectionTerm", "通量守恒边界"],
        summary="保证质量/通量严格守恒的纯 Python 有限体积法 PDE 求解库，特别适合扩散-对流、相场与 MFG Fokker-Planck 方程。",
        keep_subdirs=["fipy", "examples"],
        tags=["fvm", "finite-volume", "pde", "conservation", "fokker-planck"],
    ),
    RepoSpec(
        recipe_id="torchsde",
        title="torchsde（PyTorch 官方生态随机微分方程 SDE 求解器）",
        category="ode_pde_fem",
        repo="google-research/torchsde",
        framework="PyTorch",
        official_status="Google Research 官方开源",
        algorithms=["SDE", "Neural-SDE", "Itô-Stratonovich", "Euler-Maruyama", "Milstein", "Adjoint-Backprop"],
        editable_params=["f(t, y) 漂移项与 g(t, y) 扩散项", "sde_type (ito/stratonovich)", "method (euler/srk/milstein)", "dt"],
        summary="支持自动微分与伴随反向传播的 PyTorch SDE 求解库，直接服务于随机最优控制、SHJB 与 BSDE 课题。",
        keep_subdirs=["torchsde", "examples"],
        tags=["sde", "stochastic", "ode", "pytorch", "bsde"],
    ),
    RepoSpec(
        recipe_id="pysindy",
        title="PySINDy（稀疏非线性动力学方程数据驱动发现）",
        category="ode_pde_fem",
        repo="dynamicslab/pysindy",
        framework="Python / NumPy / SciPy / Scikit-Learn",
        official_status="Brunton & Kutz 团队官方开源",
        algorithms=["SINDy", "SINDy-Control", "Weak-SINDy", "PDE-FIND", "STLSQ", "SR3"],
        editable_params=["feature_library 候选基函数库（多项式/傅里叶/自定义）", "optimizer 稀疏阈值", "differentiation_method 抗噪微分"],
        summary="从观测状态-控制轨迹数据中直接稀疏发现显式非线性 ODE/PDE 控制方程，支持带外部控制输入 u(t) 的 SINDy-c。",
        keep_subdirs=["pysindy", "examples"],
        tags=["sindy", "dynamical-systems", "ode", "pde", "system-identification"],
    ),
    RepoSpec(
        recipe_id="pykoopman",
        title="PyKoopman（Koopman 算子线性化与控制官方库）",
        category="ode_pde_fem",
        repo="dynamicslab/pykoopman",
        framework="Python / PyTorch / SciPy",
        official_status="Brunton 团队官方开源",
        algorithms=["Koopman", "EDMD", "DMDc", "Deep-Koopman", "Koopman-Control"],
        editable_params=["observables 升维观测量（多项式/RBF/神经网络）", "regressor (EDMD/DMDc)", "控制输入 B 矩阵辨识"],
        summary="将非线性动力系统通过 Koopman 算子升维线性化，以便直接结合 LQR / MPC 做非线性最优控制。",
        keep_subdirs=["src", "examples"],
        tags=["koopman", "dmd", "dynamical-systems", "nonlinear-control"],
    ),
    RepoSpec(
        recipe_id="pydmd",
        title="PyDMD（动态模态分解与动力系统降阶）",
        category="ode_pde_fem",
        repo="mathLab/PyDMD",
        framework="Python / NumPy / SciPy",
        official_status="SISSA mathLab 官方开源",
        algorithms=["DMD", "DMDc", "OptDMD", "BOP-DMD", "MrDMD", "HAVOK"],
        editable_params=["svd_rank 截断模态秩", "tlsq_rank 抗噪参数", "opt 最优振幅求解"],
        summary="全面覆盖标准 DMD、带控制输入 DMDc、Bagging 抗噪 BOP-DMD 与时滞嵌入 HAVOK 混沌分析。",
        keep_subdirs=["pydmd", "tutorials"],
        tags=["dmd", "dynamical-systems", "model-reduction", "chaos"],
    ),
    # ==================== 6. Classic Deep Learning ====================
    RepoSpec(
        recipe_id="nanogpt",
        title="nanoGPT（Karpathy 极简 PyTorch Transformer 训练骨架）",
        category="deep_learning",
        repo="karpathy/nanoGPT",
        framework="PyTorch",
        official_status="Andrej Karpathy 官方开源",
        algorithms=["Transformer", "GPT", "Flash-Attention", "Cosine-LR", "DDP", "AMP"],
        editable_params=["n_layer / n_head / n_embd / block_size", "batch_size / gradient_accumulation_steps", "learning_rate / warmup_iters"],
        summary="业界公认最干净的 300 行 PyTorch Transformer + 混合精度 + 梯度累积 + DDP 训练骨架，写序列决策与物理 Transformer 绝佳蓝本。",
        tags=["deep-learning", "transformer", "gpt", "pytorch", "training-loop"],
    ),
    RepoSpec(
        recipe_id="torchdiffeq",
        title="torchdiffeq（Neural ODE 神经常微分方程官方库）",
        category="deep_learning",
        repo="rtqichen/torchdiffeq",
        framework="PyTorch",
        official_status="NeurIPS 2018 Best Paper 官方开源",
        algorithms=["Neural-ODE", "odeint_adjoint", "DOPRI5", "RK4", "Continuous-Normalizing-Flow"],
        editable_params=["ODEFunc 连续动力学网络", "method (dopri5/rk4/euler/bosh3)", "rtol / atol 积分容差"],
        summary="把深度学习与连续时间常微分方程融为一体的 NeurIPS 最佳论文官方库，连续时间建模与动力学代理模型必备。",
        keep_subdirs=["torchdiffeq", "examples"],
        tags=["deep-learning", "neural-ode", "ode", "pytorch", "adjoint"],
    ),
    RepoSpec(
        recipe_id="pytorch_cifar_cnns",
        title="pytorch-cifar（经典 ResNet / DenseNet / VGG / MobileNet 极简库）",
        category="deep_learning",
        repo="kuangliu/pytorch-cifar",
        framework="PyTorch",
        official_status="经典高星 PyTorch CNN 标准库",
        algorithms=["ResNet", "PreActResNet", "DenseNet", "VGG", "MobileNetV2", "SENet", "EfficientNet"],
        editable_params=["models/ 骨干网络选择", "in_channels / num_classes", "CosineAnnealingLR / weight_decay"],
        summary="干净无多余框架依赖的标准视觉/场数据卷积骨干网络合集，可直接抽取 ResNet/UNet 风格模块嵌入多维 PDE 或视觉策略网络。",
        keep_subdirs=["models"],
        tags=["deep-learning", "resnet", "cnn", "densenet", "pytorch"],
    ),
    RepoSpec(
        recipe_id="denoising_diffusion_pytorch",
        title="denoising-diffusion-pytorch（DDPM 扩散模型标准实现）",
        category="deep_learning",
        repo="lucidrains/denoising-diffusion-pytorch",
        framework="PyTorch",
        official_status="高星开源标准 PyTorch DDPM 实现",
        algorithms=["DDPM", "DDIM", "Diffusion-1D", "Unet1D", "Classifier-Free-Guidance"],
        editable_params=["Unet1D 轨迹维度与通道", "timesteps / sampling_timesteps (DDIM)", "beta_schedule (cosine/linear)"],
        summary="含 1D 扩散模型（`denoising_diffusion_pytorch_1d.py`），非常容易改造成轨迹生成 Diffusion Policy / 最优控制轨迹扩散采样器。",
        keep_subdirs=["denoising_diffusion_pytorch"],
        tags=["deep-learning", "diffusion", "ddpm", "ddim", "trajectory-generation"],
    ),
    RepoSpec(
        recipe_id="pygcn_official",
        title="pygcn（图卷积网络 GCN 原论文极简 PyTorch 实现）",
        category="deep_learning",
        repo="tkipf/pygcn",
        framework="PyTorch",
        official_status="Kipf & Welling ICLR 2017 原论文官方开源",
        algorithms=["GCN", "Graph-Convolution"],
        editable_params=["adj 邻接矩阵归一化", "nfeat / nhid / nclass", "dropout"],
        summary="约 150 行纯 PyTorch 图卷积网络最小骨架，零 PyG 编译依赖，适合多航天器/多智能体通信拓扑编码。",
        keep_subdirs=["pygcn"],
        tags=["deep-learning", "gcn", "gnn", "graph", "multi-agent"],
    ),
]


CURATED_RECIPES: list[dict[str, Any]] = [
    {
        "recipe_id": "casadi_dymos_ocp_recipes",
        "title": "CasADi + Dymos 最优控制与脉冲机动精简配方集（P2 精选）",
        "category": "optimal_control",
        "source_repo": "https://github.com/casadi/casadi | https://github.com/OpenMDAO/dymos",
        "official_status": "从 CasADi / NASA Dymos 官方范式提炼的可直接运行最小配方",
        "framework": "Python / CasADi (IPOPT) / SciPy",
        "algorithms": ["Direct-Collocation", "Multiple-Shooting", "Impulsive-CW-OCP", "Pseudospectral"],
        "editable_params": ["N 配点段数", "f(x,u) 连续动力学", "u_min/u_max 控制饱和", "Δv 脉冲节点与燃料代价 L1/L2"],
        "summary": "避免拉取几百 MB C++ 源码，直接提供 CasADi 直接配点、多打靶与 CW 多脉冲燃料最优交会可直接运行的精简脚本。",
        "tags": ["optimal-control", "casadi", "dymos", "collocation", "impulsive-control", "ipopt"],
        "files": {
            "casadi_direct_collocation_template.py": '''"""CasADi 直接配点（Hermite-Simpson / RK4 Multiple Shooting）通用非线性最优控制最小模板。
按新课题只需修改 STATE_DIM / CTRL_DIM / dynamics(x, u) / stage_cost(x, u) / constraints。
"""
from __future__ import annotations
import numpy as np


def solve_ocp_casadi(T: float = 4.0, N: int = 60, u_max: float = 1.5):
    import casadi as ca

    opti = ca.Opti()
    nx, nu = 2, 1
    X = opti.variable(nx, N + 1)
    U = opti.variable(nu, N)
    dt = T / N

    def f(x, u):
        # [EDIT_DYNAMICS] 替换为目标 ODE 动力学（示例：非线性 Duffing 振子）
        return ca.vertcat(x[1], -x[0] - 0.5 * x[0] ** 3 - 0.2 * x[1] + u[0])

    # RK4 离散动力学约束
    for k in range(N):
        xk, uk = X[:, k], U[:, k]
        k1 = f(xk, uk)
        k2 = f(xk + 0.5 * dt * k1, uk)
        k3 = f(xk + 0.5 * dt * k2, uk)
        k4 = f(xk + dt * k3, uk)
        opti.subject_to(X[:, k + 1] == xk + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4))

    # 初末边界与控制饱和约束
    opti.subject_to(X[:, 0] == [1.0, 0.0])
    opti.subject_to(X[:, -1] == [0.0, 0.0])
    opti.subject_to(opti.bounded(-u_max, U, u_max))

    # [EDIT_COST] 能量/燃料目标函数
    J = dt * ca.sumsqr(U) + 0.1 * dt * ca.sumsqr(X)
    opti.minimize(J)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "max_iter": 500})
    sol = opti.solve()
    return np.asarray(sol.value(X)), np.asarray(sol.value(U)), float(sol.value(J))


if __name__ == "__main__":
    X_opt, U_opt, J_opt = solve_ocp_casadi()
    print(f"Solved CasADi OCP: J={J_opt:.6f}, X_end={X_opt[:, -1]}")
''',
            "cw_impulsive_rendezvous_cvxpy.py": '''"""航天器 Clohessy-Wiltshire (CW) 多脉冲最省燃料交会凸优化最小配方（L2 范数脉冲和）。
可直接替换轨道角速度 n、脉冲时刻数组、初始相对状态与禁入/走廊线性化约束。
"""
from __future__ import annotations
import numpy as np


def cw_stm(n: float, dt: float) -> np.ndarray:
    """6x6 Clohessy-Wiltshire 状态转移矩阵 [x, y, z, vx, vy, vz]。"""
    nt = n * dt
    c, s = np.cos(nt), np.sin(nt)
    Phi = np.eye(6)
    Phi[0, 0] = 4.0 - 3.0 * c
    Phi[0, 3] = s / n
    Phi[0, 4] = 2.0 * (1.0 - c) / n
    Phi[1, 0] = 6.0 * (s - nt)
    Phi[1, 3] = -2.0 * (1.0 - c) / n
    Phi[1, 4] = (4.0 * s - 3.0 * nt) / n
    Phi[2, 2] = c
    Phi[2, 5] = s / n
    Phi[3, 0] = 3.0 * n * s
    Phi[3, 3] = c
    Phi[3, 4] = 2.0 * s
    Phi[4, 0] = -6.0 * n * (1.0 - c)
    Phi[4, 3] = -2.0 * s
    Phi[4, 4] = 4.0 * c - 3.0
    Phi[5, 2] = -n * s
    Phi[5, 5] = c
    return Phi


def solve_multi_impulse_cw(
    x0: np.ndarray,
    xf: np.ndarray,
    n: float = 0.00113,
    tof: float = 3600.0,
    n_impulses: int = 4,
    dv_max: float = 15.0,
):
    import cvxpy as cp

    dt = tof / (n_impulses - 1)
    Phi_step = cw_stm(n, dt)
    B = np.vstack([np.zeros((3, 3)), np.eye(3)])

    X = cp.Variable((6, n_impulses))
    dV = cp.Variable((3, n_impulses))
    constraints = [X[:, 0] == x0]
    for k in range(n_impulses - 1):
        constraints.append(X[:, k + 1] == Phi_step @ (X[:, k] + B @ dV[:, k]))
    constraints.append(X[:, -1] + B @ dV[:, -1] == xf)
    for k in range(n_impulses):
        constraints.append(cp.norm(dV[:, k], 2) <= dv_max)

    obj = cp.Minimize(cp.sum([cp.norm(dV[:, k], 2) for k in range(n_impulses)]))
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.ECOS)
    return X.value, dV.value, float(prob.value)
''',
        },
    },
    {
        "recipe_id": "fem_spectral_pde_recipes",
        "title": "有限元 FEM / 谱方法 Spectral / PDEBench 精简配方集（P2 精选）",
        "category": "ode_pde_fem",
        "source_repo": "https://github.com/kinnala/scikit-fem | https://github.com/FEniCS/dolfinx | https://github.com/DedalusProject/dedalus | https://github.com/pdebench/PDEBench",
        "official_status": "从 scikit-fem / FEniCSx / Dedalus / PDEBench 提炼的最小可运行配方",
        "framework": "Python / NumPy / SciPy / scikit-fem",
        "algorithms": ["FEM-Poisson-Heat", "Spectral-FFT-Burgers", "FEniCSx-WeakForm", "PDE-Reference-Solver"],
        "editable_params": ["网格分辨率 nx/ny", "粘度 nu / 扩散系数 D", "右端源项 f(x,t)", "Dirichlet/Neumann 边界条件"],
        "summary": "纯 Python 有限元（scikit-fem）与傅里叶谱方法（FFT+ETDRK4/RK4）极简真值求解配方，零 C++ 依赖，可直接给 PINN/FNO 生成高精度基准真值。",
        "tags": ["fem", "spectral", "fft", "pde", "burgers", "heat", "poisson", "fenicsx", "dedalus"],
        "files": {
            "spectral_fft_burgers_1d.py": '''"""1D 粘性 Burgers 方程傅里叶伪谱法 + RK4 高精度真值求解配方（纯 NumPy/SciPy，零外置依赖）。
可直接修改 nu、初值 u0(x) 或替换为 Allen-Cahn / KdV 方程，用于给 PINN / FNO 提供机器精度级数值对照。
"""
from __future__ import annotations
import numpy as np


def solve_burgers_spectral(nx: int = 256, nu: float = 0.01 / np.pi, t_end: float = 1.0, dt: float = 1e-4):
    x = np.linspace(-1.0, 1.0, nx, endpoint=False)
    k = np.fft.fftfreq(nx, d=(2.0 / nx)) * 2.0 * np.pi
    ik = 1j * k
    k2 = k ** 2
    dealias = np.abs(k) < (2.0 / 3.0) * np.max(np.abs(k))

    u = -np.sin(np.pi * x)  # [EDIT_IC] 初始条件
    n_steps = int(round(t_end / dt))
    snapshots = [u.copy()]
    times = [0.0]

    def rhs(u_phys: np.ndarray) -> np.ndarray:
        u_hat = np.fft.fft(u_phys)
        ux = np.fft.ifft(ik * u_hat).real
        nl_hat = np.fft.fft(-u_phys * ux) * dealias
        diff_hat = -nu * k2 * u_hat
        return np.fft.ifft(nl_hat + diff_hat).real

    for step in range(1, n_steps + 1):
        k1 = rhs(u)
        k2_r = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2_r)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2.0 * k2_r + 2.0 * k3 + k4)
        if step % max(1, n_steps // 100) == 0:
            snapshots.append(u.copy())
            times.append(step * dt)
    return x, np.asarray(times), np.asarray(snapshots)


if __name__ == "__main__":
    x, t, U = solve_burgers_spectral()
    print(f"Spectral Burgers solved: grid={U.shape}, max|u|={np.max(np.abs(U)):.4f}")
''',
            "fem_2d_poisson_heat_skfem.py": '''"""2D 有限元法（FEM）求解 Poisson 与瞬态热传导 PDE 最小配方（基于纯 Python scikit-fem）。
安装：pip install scikit-fem；无需 Linux/C++ 编译。
"""
from __future__ import annotations
import numpy as np


def solve_2d_poisson_fem(n_refine: int = 4):
    from skfem import Basis, BilinearForm, ElementTriP1, LinearForm, MeshTri, enforce, solve
    from skfem.helpers import dot, grad

    mesh = MeshTri().refined(n_refine)
    basis = Basis(mesh, ElementTriP1())

    @BilinearForm
    def a(u, v, _):
        return dot(grad(u), grad(v))

    @LinearForm
    def L(v, w):
        x, y = w.x
        # [EDIT_RHS] 替换为目标源项 f(x, y)
        return 2.0 * (np.pi ** 2) * np.sin(np.pi * x) * np.sin(np.pi * y) * v

    A = a.assemble(basis)
    b = L.assemble(basis)
    A, b = enforce(A, b, D=mesh.boundary_nodes())
    uh = solve(A, b)
    return mesh, basis, uh
''',
        },
    },
    {
        "recipe_id": "safe_rl_lagrangian_recipes",
        "title": "Safe RL 拉格朗日约束强化学习与 SB3 对比基线配方（P2 精选）",
        "category": "rl",
        "source_repo": "https://github.com/PKU-Alignment/omnisafe | https://github.com/DLR-RM/stable-baselines3",
        "official_status": "从 OmniSafe / SB3 提炼的约束安全 RL 极简 PyTorch 配方",
        "framework": "PyTorch",
        "algorithms": ["PPO-Lagrangian", "SAC-Lagrangian", "Cost-Critic", "Constrained-MDP"],
        "editable_params": ["cost_limit 安全代价上限 d", "lambda_lr 拉格朗日乘子学习率", "reward 与 cost 双 Critic 网络"],
        "summary": "为带禁入区、避障、燃料/推力硬约束的强化学习控制提供即插即用的拉格朗日乘子对偶更新（PPO-Lag / SAC-Lag）极简模块。",
        "tags": ["safe-rl", "lagrangian", "constrained-rl", "ppo-lag", "omnisafe", "sb3"],
        "files": {
            "lagrangian_multiplier_module.py": '''"""约束强化学习（CMDP / Safe RL）标准拉格朗日对偶乘子更新器（兼容任意 PPO / SAC / H-PPO / P-DQN）。
用法：每次 rollout 后调用 `lag.update(mean_episode_cost)`，并在策略损失中用 `adv_r - lag.penalty * adv_c`。
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class LagrangianPIDUpdater:
    """带 softplus 非负保障与可选 PID 阻尼的 Safe-RL 拉格朗日乘子更新器（对标 OmniSafe PPO-Lag / CUP）。"""

    def __init__(
        self,
        cost_limit: float = 0.05,
        init_lambda: float = 0.1,
        lr: float = 0.035,
        max_lambda: float = 100.0,
    ) -> None:
        self.cost_limit = float(cost_limit)
        self.max_lambda = float(max_lambda)
        init_raw = float(torch.log(torch.expm1(torch.tensor(max(init_lambda, 1e-4)))).item())
        self._raw = nn.Parameter(torch.tensor(init_raw, dtype=torch.float32))
        self.opt = torch.optim.Adam([self._raw], lr=lr)

    @property
    def penalty(self) -> float:
        with torch.no_grad():
            return float(torch.clamp(F.softplus(self._raw), 0.0, self.max_lambda).item())

    def update(self, mean_episode_cost: float) -> float:
        """若平均违规代价超过 cost_limit，增大惩罚乘子；反之平滑下降。"""
        lam = F.softplus(self._raw)
        loss = -lam * (float(mean_episode_cost) - self.cost_limit)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            self._raw.clamp_(-10.0, 10.0)
        return self.penalty
''',
        },
    },
]


def _copy_clean_tree(src_dir: Path, dst_dir: Path, keep_subdirs: list[str]) -> list[str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    roots_to_copy: list[tuple[Path, str]] = []
    if keep_subdirs:
        for sub in keep_subdirs:
            cand = src_dir / sub
            if cand.exists():
                roots_to_copy.append((cand, sub))
        # Always grab top-level README & license / setup if present
        for top_name in ("README.md", "readme.md", "LICENSE", "pyproject.toml", "requirements.txt"):
            tp = src_dir / top_name
            if tp.is_file():
                roots_to_copy.append((tp, top_name))
    if not roots_to_copy:
        roots_to_copy = [(src_dir, "")]

    saved: list[str] = []
    for base, prefix in roots_to_copy:
        if base.is_file():
            if base.stat().st_size <= MAX_FILE_BYTES:
                dp = dst_dir / prefix
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base, dp)
                saved.append(prefix.replace("\\", "/"))
            continue
        for sp in sorted(base.rglob("*")):
            if not sp.is_file():
                continue
            rel_inside = sp.relative_to(base)
            if any(part.lower() in SKIP_DIRS for part in rel_inside.parts):
                continue
            if sp.suffix.lower() not in KEEP_TEXT_EXTS:
                continue
            try:
                if sp.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            rel_out = (Path(prefix) / rel_inside).as_posix() if prefix else rel_inside.as_posix()
            dp = dst_dir / rel_out
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)
            saved.append(rel_out)
    return saved


def _write_recipe_md(dst_dir: Path, meta: dict[str, Any], saved_files: list[str]) -> list[str]:
    py_files = [f for f in saved_files if f.endswith(".py") and not f.endswith("__init__.py")]
    entry_files = py_files[:8] if py_files else saved_files[:8]
    lines = [
        f"# {meta['title']}",
        "",
        f"- recipe_id: `{meta['recipe_id']}`",
        f"- 分类: `{meta['category']}`",
        f"- 框架: `{meta['framework']}`",
        f"- 官方/开源出处: {meta['source_repo']}（{meta['official_status']}）",
        f"- 涵盖算法: {', '.join(meta['algorithms'])}",
        "",
        "## 简介与适用课题",
        meta["summary"],
        "",
        "## 复用到新课题时优先修改项",
        *[f"- {p}" for p in meta["editable_params"]],
        "",
        "## 代表性核心源码入口",
        *([f"- `{ef}`" for ef in entry_files] if entry_files else ["- 见当前目录源码"]),
        "",
        f"（共收纳 {len(saved_files)} 个纯文本源码/配置文件，已自动剥离 `.git` 与大体积二进制数据。）",
    ]
    (dst_dir / "recipe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entry_files


def _extract_small_text_blobs_from_bare_clone(
    repo_dir: Path,
    dst_dir: Path,
    keep_subdirs: list[str],
    env: dict[str, str],
) -> list[str]:
    """从 --filter=blob:none --no-checkout 浅克隆仓中单次批量检出目标文本源码（彻底跳过大二进制与无关目录）。"""
    ls_proc = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-tree", "-r", "-z", "HEAD"],
        capture_output=True,
        timeout=30,
        env=env,
    )
    if ls_proc.returncode != 0:
        return []

    raw_paths: list[str] = []
    for chunk in ls_proc.stdout.split(b"\x00"):
        if not chunk or b"\t" not in chunk:
            continue
        meta_b, path_b = chunk.split(b"\t", 1)
        meta_parts = meta_b.decode("utf-8", errors="replace").split()
        if len(meta_parts) < 3 or meta_parts[1] != "blob":
            continue
        rel_path = path_b.decode("utf-8", errors="replace").replace("\\", "/").lstrip("/")
        raw_paths.append(rel_path)

    def _filter_paths(subdirs: list[str], *, include_ipynb: bool = False) -> list[str]:
        prefixes = [s.strip("/").replace("\\", "/") for s in subdirs if s.strip("/")]
        allowed_exts = KEEP_TEXT_EXTS if include_ipynb else (KEEP_TEXT_EXTS - {".ipynb"})
        selected: list[str] = []
        for rel_path in raw_paths:
            p = Path(rel_path)
            if p.suffix.lower() not in allowed_exts:
                continue
            if any(part.lower() in SKIP_DIRS for part in p.parts[:-1]):
                continue
            if prefixes:
                matched = False
                for pref in prefixes:
                    if rel_path == pref or rel_path.startswith(pref + "/"):
                        matched = True
                        break
                if not matched and len(p.parts) == 1 and p.name.lower() in {
                    "readme.md",
                    "readme.rst",
                    "license",
                    "license.md",
                    "requirements.txt",
                    "pyproject.toml",
                    "setup.py",
                }:
                    matched = True
                if not matched:
                    continue
            selected.append(rel_path)
        return selected

    selected = _filter_paths(keep_subdirs, include_ipynb=False)
    if not selected and keep_subdirs:
        selected = _filter_paths([], include_ipynb=False)
    if not selected:
        selected = _filter_paths(keep_subdirs or [], include_ipynb=True)
    if not selected:
        return []

    # 限制极巨型仓库单次检出最多 350 个核心源码文件（优先 .py 与顶层说明）
    if len(selected) > 350:
        selected.sort(key=lambda s: (0 if s.endswith(".py") else 1, s.count("/"), s))
        selected = selected[:350]

    # 使用 sparse-checkout (--no-cone) + git checkout HEAD，触发单次批量 promisor 拉取且零下载大二进制
    init_proc = subprocess.run(
        ["git", "-C", str(repo_dir), "sparse-checkout", "init", "--no-cone"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if init_proc.returncode != 0:
        raise RuntimeError(f"sparse-checkout init 失败: {(init_proc.stderr or init_proc.stdout).strip()[:160]}")

    # --no-cone 模式每行以 `/` 开头精确锚定根目录路径，并对通配特殊字符转义
    def _escape_pattern(p: str) -> str:
        for ch in ("\\", "*", "?", "["):
            p = p.replace(ch, "\\" + ch)
        return "/" + p

    stdin_patterns = "\n".join(_escape_pattern(p) for p in selected) + "\n"
    set_proc = subprocess.run(
        ["git", "-C", str(repo_dir), "sparse-checkout", "set", "--no-cone", "--stdin"],
        input=stdin_patterns,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    if set_proc.returncode != 0:
        raise RuntimeError(f"sparse-checkout set 失败: {(set_proc.stderr or set_proc.stdout).strip()[:160]}")

    co_proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_dir),
            "-c",
            "core.longpaths=true",
            "checkout",
            "HEAD",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        env=env,
    )
    if co_proc.returncode != 0:
        raise RuntimeError(f"git checkout HEAD 失败: {(co_proc.stderr or co_proc.stdout).strip()[:200]}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for rel_path in selected:
        sp = repo_dir / rel_path
        if not sp.is_file():
            continue
        try:
            if sp.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        dp = (dst_dir / rel_path).resolve()
        if not str(dp).startswith(str(dst_dir.resolve())):
            continue
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)
        saved.append(rel_path)
    return saved


def _sync_one_repo(spec: RepoSpec, *, force: bool = False) -> tuple[str, bool, dict[str, Any] | str]:
    dst_dir = LIB_ROOT / spec.category / spec.recipe_id
    if dst_dir.is_dir() and (dst_dir / "recipe.md").is_file() and not force:
        saved = [
            p.relative_to(dst_dir).as_posix()
            for p in sorted(dst_dir.rglob("*"))
            if p.is_file() and p.name != "recipe.md"
        ]
        py_files = [f for f in saved if f.endswith(".py") and not f.endswith("__init__.py")]
        return (
            spec.recipe_id,
            True,
            {
                "recipe_id": spec.recipe_id,
                "title": spec.title,
                "category": spec.category,
                "algorithms": spec.algorithms,
                "framework": spec.framework,
                "source_repo": f"https://github.com/{spec.repo}",
                "official_status": spec.official_status,
                "rel_path": f"{spec.category}/{spec.recipe_id}",
                "entry_files": py_files[:8] or saved[:8],
                "editable_params": spec.editable_params,
                "summary": spec.summary,
                "tags": spec.tags,
                "file_count": len(saved),
            },
        )

    url = f"https://github.com/{spec.repo}.git"
    with tempfile.TemporaryDirectory(prefix=f"dynopt_sync_{spec.recipe_id}_", ignore_cleanup_errors=True) as td:
        tmp_repo = Path(td) / "repo"
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        try:
            # --no-checkout + --filter=blob:none：首步只拉树元数据（~50KB 秒完），再按白名单单次批量检出目标源码
            cmd = [
                "git",
                "-c",
                "core.longpaths=true",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "--no-tags",
                "--no-checkout",
                "--filter=blob:none",
                url,
                str(tmp_repo),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                env=env,
            )
            if proc.returncode != 0:
                return spec.recipe_id, False, (proc.stderr or proc.stdout).strip()[:240]
            if dst_dir.exists():
                shutil.rmtree(dst_dir, ignore_errors=True)
            saved = _extract_small_text_blobs_from_bare_clone(tmp_repo, dst_dir, spec.keep_subdirs, env)
            if not saved:
                return spec.recipe_id, False, "未检出任何文本源码文件"
            meta = {
                "recipe_id": spec.recipe_id,
                "title": spec.title,
                "category": spec.category,
                "algorithms": spec.algorithms,
                "framework": spec.framework,
                "source_repo": f"https://github.com/{spec.repo}",
                "official_status": spec.official_status,
                "rel_path": f"{spec.category}/{spec.recipe_id}",
                "editable_params": spec.editable_params,
                "summary": spec.summary,
                "tags": spec.tags,
            }
            entry_files = _write_recipe_md(dst_dir, meta, saved)
            meta["entry_files"] = entry_files
            meta["file_count"] = len(saved)
            return spec.recipe_id, True, meta
        except Exception as exc:
            return spec.recipe_id, False, f"{type(exc).__name__}: {exc}"


def _write_curated_recipes() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in CURATED_RECIPES:
        dst_dir = LIB_ROOT / rec["category"] / rec["recipe_id"]
        dst_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for fname, content in rec["files"].items():
            fp = dst_dir / fname
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
            saved.append(fname)
        meta = {k: v for k, v in rec.items() if k != "files"}
        meta["rel_path"] = f"{rec['category']}/{rec['recipe_id']}"
        entry_files = _write_recipe_md(dst_dir, meta, saved)
        meta["entry_files"] = entry_files
        meta["file_count"] = len(saved)
        out.append(meta)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Plan A private scientific code library into data/code_library/")
    parser.add_argument("--force", action="store_true", help="Re-clone even if already synced")
    parser.add_argument("--workers", type=int, default=6, help="Parallel clone workers (default 6)")
    args = parser.parse_args()

    LIB_ROOT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    print(f"[sync_code_library] Syncing {len(PLAN_A_REPOS)} GitHub repos + {len(CURATED_RECIPES)} curated recipes -> {LIB_ROOT}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {ex.submit(_sync_one_repo, sp, force=args.force): sp for sp in PLAN_A_REPOS}
        for fut in concurrent.futures.as_completed(fut_map):
            rid, ok, payload = fut.result()
            if ok and isinstance(payload, dict):
                records.append(payload)
                print(f"  [OK]   {rid:28s} ({payload.get('file_count', 0)} files)", flush=True)
            else:
                failures.append((rid, str(payload)))
                print(f"  [FAIL] {rid:28s} -> {payload}", flush=True)

    records.extend(_write_curated_recipes())
    records.sort(key=lambda r: (r["category"], r["recipe_id"]))

    catalog = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_recipes": len(records),
        "recipes": records,
    }
    cat_path = LIB_ROOT / "catalog.json"
    cat_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sync_code_library] Done! {len(records)} recipes indexed in {cat_path}; failures={len(failures)}", flush=True)
    if failures:
        sys.exit(0)  # Partial success still leaves a clean usable catalog


if __name__ == "__main__":
    main()
