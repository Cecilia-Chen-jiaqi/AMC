# -*- coding: utf-8 -*-
"""
第二阶段：
蒙特卡洛模拟估算粉丝投票
基于逆向工程和幸存者筛选方法
使用第一阶段预处理的数据
包含投票上限非线性响应（参数优化的Sigmoid饱和函数）
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 自定义JSON编码器 ====================

class NumpyJSONEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理NumPy和Pandas数据类型"""

    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif pd.isna(obj):
            return None
        else:
            return super().default(obj)


# ==================== 1. 加载第一阶段处理的数据 ====================

print("=" * 60)
print("加载第一阶段预处理数据")
print("=" * 60)

try:
    # 加载第一阶段处理的数据
    df_clean = pd.read_csv('cleaned_data.csv', encoding='utf-8')
    df_std = pd.read_csv('standardized_scores.csv', encoding='utf-8')
    features_df = pd.read_csv('score_features.csv', encoding='utf-8')
    survival_df = pd.read_csv('survival_data.csv', encoding='utf-8')

    print("数据加载完成:")
    print(f"- 清洗数据: {df_clean.shape}")
    print(f"- 标准化数据: {df_std.shape}")
    print(f"- 特征数据: {features_df.shape}")
    print(f"- 生存数据: {survival_df.shape}")

    # 显示基本统计
    print(f"\n赛季范围: {df_clean['season'].min()} - {df_clean['season'].max()}")
    print(f"选手总数: {df_clean['celebrity_name'].nunique()}")
    print(f"评委分列示例: {[col for col in df_clean.columns if 'week' in col and 'total' in col][:5]}")

except FileNotFoundError as e:
    print(f"文件未找到: {e}")
    print("请先运行第一阶段代码生成预处理数据")
    exit()


# ==================== 2. 创建淘汰配置表 ====================

def create_elimination_configuration(df_clean):
    """创建详细的淘汰配置表"""
    print("\n" + "=" * 60)
    print("创建淘汰配置表")
    print("=" * 60)

    config_data = []

    # 获取所有赛季
    seasons = sorted(df_clean['season'].unique())

    for season in seasons:
        season_data = df_clean[df_clean['season'] == season]

        # 确定赛季类型（全明星赛为S15）
        season_type = 'all_stars' if season == 15 else 'regular'

        # 确定评分系统（严格遵循理论）
        if season in [1, 2] or season >= 28:
            voting_method = 'rank'  # 排名制
        else:
            voting_method = 'percent'  # 百分比制

        # 确定是否有评委拯救环节（S28+）
        judge_save = bool(season >= 28)

        # 找出该赛季的所有周次
        week_columns = [col for col in season_data.columns if col.startswith('week') and '_total' in col]
        weeks = sorted([int(col.replace('week', '').replace('_total', '')) for col in week_columns])

        # 逐周分析
        for week in weeks:
            week_col = f'week{week}_total'

            if week_col not in season_data.columns:
                continue

            # 获取本周在场选手（有有效评分的选手）
            present_mask = season_data[week_col].notna() & (season_data[week_col] > 0)
            present_contestants = season_data.loc[present_mask, 'celebrity_name'].tolist()

            if not present_contestants:
                continue

            # 确定本周淘汰者（检查下周是否没有分数）
            eliminated = []

            if week < max(weeks):
                next_week_col = f'week{week + 1}_total'
                for contestant in present_contestants:
                    contestant_data = season_data[season_data['celebrity_name'] == contestant]
                    if len(contestant_data) > 0:
                        next_week_score = contestant_data.iloc[0][next_week_col]
                        if pd.isna(next_week_score) or next_week_score == 0:
                            eliminated.append(contestant)
            else:
                # 最后一周：根据placement判断
                for contestant in present_contestants:
                    contestant_data = season_data[season_data['celebrity_name'] == contestant]
                    if len(contestant_data) > 0:
                        placement = contestant_data.iloc[0]['placement']
                        if placement > 3:  # 非前三名
                            eliminated.append(contestant)

            # 检查是否为双重淘汰
            is_double_elimination = (len(eliminated) > 1)

            # 记录配置
            config_data.append({
                'season': int(season),
                'week': int(week),
                'season_type': season_type,
                'voting_method': voting_method,
                'judge_save': judge_save,
                'contestants': present_contestants,
                'eliminated': eliminated,
                'num_contestants': int(len(present_contestants)),
                'num_eliminated': int(len(eliminated)),
                'is_double_elimination': is_double_elimination
            })

    config_df = pd.DataFrame(config_data)

    # 统计信息
    print(f"创建了 {len(config_df)} 条周次记录")
    print(f"评分系统分布: {config_df['voting_method'].value_counts().to_dict()}")
    print(f"赛季类型分布: {config_df['season_type'].value_counts().to_dict()}")
    print(f"评委拯救规则分布: S{config_df[config_df['judge_save']]['season'].min()}+")
    print(
        f"淘汰统计: 单淘汰 {len(config_df[config_df['num_eliminated'] == 1])}, 双淘汰 {len(config_df[config_df['num_eliminated'] > 1])}")

    return config_df


config_df = create_elimination_configuration(df_clean)


# ==================== 3. 投票上限非线性响应模块（参数优化的Sigmoid饱和函数） ====================

class VotingCapNonlinearity:
    """
    投票上限导致的非线性响应模型
    基于理论：核心粉丝投票能力存在上限，形成饱和效应
    优化参数：更平缓的Sigmoid函数，更强的饱和效应
    """

    @staticmethod
    def sigmoid_saturation(judge_score, k=5, x0=0.5):
        """
        优化的Logistic Sigmoid 饱和函数
        参数优化：更平缓的过渡，更早的饱和

        参数:
        - k: 陡峭度，减小到5（更平缓的过渡）
        - x0: 饱和点，降低到0.5（更早开始饱和）
        """
        return 1 / (1 + np.exp(-k * (judge_score - x0)))

    @staticmethod
    def sigmoid_soft(judge_score, k=3, x0=0.4):
        """
        软Sigmoid函数：更平缓的饱和
        用于模拟更温和的投票上限效应
        """
        return 1 / (1 + np.exp(-k * (judge_score - x0)))

    @staticmethod
    def sigmoid_strong(judge_score, k=8, x0=0.6):
        """
        强Sigmoid函数：更陡峭的饱和
        用于模拟更严格的投票上限效应
        """
        return 1 / (1 + np.exp(-k * (judge_score - x0)))

    @staticmethod
    def piecewise_sigmoid(judge_score, thresholds=[0.3, 0.6], k_values=[2, 6, 10]):
        """
        分段Sigmoid函数：不同分数段使用不同的饱和强度
        - 低分段(0-0.3): 弱饱和
        - 中分段(0.3-0.6): 中等饱和
        - 高分段(0.6-1.0): 强饱和
        """
        if judge_score <= thresholds[0]:
            return 1 / (1 + np.exp(-k_values[0] * (judge_score - thresholds[0] / 2)))
        elif judge_score <= thresholds[1]:
            return 1 / (1 + np.exp(-k_values[1] * (judge_score - (thresholds[0] + thresholds[1]) / 2)))
        else:
            return 1 / (1 + np.exp(-k_values[2] * (judge_score - (thresholds[1] + 1) / 2)))

    @staticmethod
    def adaptive_sigmoid(judge_score, base_k=4, max_k=12, x0=0.5):
        """
        自适应Sigmoid：陡峭度随分数增加而增加
        模拟随着分数提高，投票上限效应越来越强
        """
        # 分数越高，k值越大（饱和越强）
        k = base_k + max_k * judge_score
        return 1 / (1 + np.exp(-k * (judge_score - x0)))

    @staticmethod
    def calculate_voting_cap_effect(judge_scores, method='adaptive_sigmoid', **kwargs):
        """
        计算投票上限效应的主函数
        """
        judge_scores = np.array(judge_scores, dtype=np.float64)

        if method == 'sigmoid_optimized':
            k = kwargs.get('k', 5)  # 更平缓
            x0 = kwargs.get('x0', 0.5)  # 更早饱和
            result = np.array([VotingCapNonlinearity.sigmoid_saturation(
                js, k, x0) for js in judge_scores])

        elif method == 'sigmoid_soft':
            k = kwargs.get('k', 3)
            x0 = kwargs.get('x0', 0.4)
            result = np.array([VotingCapNonlinearity.sigmoid_soft(
                js, k, x0) for js in judge_scores])

        elif method == 'sigmoid_strong':
            k = kwargs.get('k', 8)
            x0 = kwargs.get('x0', 0.6)
            result = np.array([VotingCapNonlinearity.sigmoid_strong(
                js, k, x0) for js in judge_scores])

        elif method == 'piecewise':
            thresholds = kwargs.get('thresholds', [0.3, 0.6])
            k_values = kwargs.get('k_values', [2, 6, 10])
            result = np.array([VotingCapNonlinearity.piecewise_sigmoid(
                js, thresholds, k_values) for js in judge_scores])

        elif method == 'adaptive_sigmoid':
            base_k = kwargs.get('base_k', 4)
            max_k = kwargs.get('max_k', 12)
            x0 = kwargs.get('x0', 0.5)
            result = np.array([VotingCapNonlinearity.adaptive_sigmoid(
                js, base_k, max_k, x0) for js in judge_scores])

        else:
            result = judge_scores  # 默认无效应

        # 确保结果在[0,1]范围内
        result = np.clip(result, 0, 1)

        return result


# ==================== 4. 蒙特卡洛模拟器核心类（参数优化版） ====================

class DWTSMonteCarloSolverOptimized:
    """
    DWTS粉丝投票蒙特卡洛求解器优化版
    针对Sigmoid函数参数进行优化
    """

    def __init__(self, df_clean, config_df, num_simulations=50000, random_seed=42,
                 include_voting_cap=True, voting_cap_method='adaptive_sigmoid',
                 voting_cap_params=None, lambda_param=0.8, gamma=0.2):
        """
        初始化求解器

        参数:
        - df_clean: 清洗后的数据
        - config_df: 淘汰配置表
        - num_simulations: 蒙特卡洛模拟次数
        - random_seed: 随机种子
        - include_voting_cap: 是否包含投票上限效应
        - voting_cap_method: 非线性响应方法
        - voting_cap_params: 非线性响应参数
        - lambda_param: 惯性系数（可调整）
        - gamma: 表现系数（可调整）
        """
        self.df = df_clean
        self.config = config_df
        self.num_simulations = num_simulations
        self.random_seed = random_seed
        np.random.seed(random_seed)

        # 投票上限参数
        self.include_voting_cap = include_voting_cap
        self.voting_cap_method = voting_cap_method
        self.voting_cap_params = voting_cap_params or {}
        self.nonlinearity = VotingCapNonlinearity()

        # 存储结果
        self.fan_vote_estimates = {}  # 粉丝投票估计
        self.all_predictions = []  # 所有预测记录
        self.accuracy_metrics = {}  # 准确性指标
        self.simulation_details = {}  # 模拟细节

        # 理论参数设置（可优化）
        self.zipf_alpha = 1.5  # Zipf定律参数
        self.gamma = gamma  # 表现系数 γ（可调整）
        self.lambda_param = lambda_param  # 惯性系数 λ（可调整）
        self.noise_std = 0.05  # 演化噪声标准差

        print(f"初始化蒙特卡洛求解器(优化版):")
        print(f"  模拟次数: {num_simulations:,}")
        print(f"  Zipf参数 α: {self.zipf_alpha}")
        print(f"  惯性系数 λ: {self.lambda_param}")
        print(f"  表现系数 γ: {self.gamma}")
        print(f"  噪声标准差: {self.noise_std}")
        print(f"  投票上限非线性响应: {include_voting_cap}")
        if include_voting_cap:
            print(f"    响应方法: {voting_cap_method}")
            print(f"    参数: {voting_cap_params}")
            print(f"    优化策略: 自适应/分段Sigmoid函数")

    # ==================== 参数优化功能 ====================

    def parameter_sensitivity_analysis(self, test_seasons, param_grid):
        """
        参数敏感性分析
        param_grid: 参数网格，如 {
            'lambda_param': [0.6, 0.7, 0.8, 0.9],
            'gamma': [0.1, 0.2, 0.3, 0.4],
            'voting_cap_params': [...]
        }
        """
        print("\n" + "=" * 60)
        print("参数敏感性分析")
        print("=" * 60)

        best_params = None
        best_accuracy = 0
        results = []

        # 提取参数组合
        from itertools import product

        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))

        print(f"测试 {len(param_combinations)} 种参数组合...")

        for i, combination in enumerate(param_combinations[:10]):  # 限制测试数量
            params = dict(zip(param_names, combination))

            print(f"\n测试组合 {i + 1}/{len(param_combinations[:10])}: {params}")

            # 创建临时求解器
            temp_solver = DWTSMonteCarloSolverOptimized(
                df_clean=self.df,
                config_df=self.config,
                num_simulations=2000,  # 使用较少模拟次数进行快速测试
                random_seed=self.random_seed,
                include_voting_cap=self.include_voting_cap,
                voting_cap_method=self.voting_cap_method,
                voting_cap_params=params.get('voting_cap_params', self.voting_cap_params),
                lambda_param=params.get('lambda_param', self.lambda_param),
                gamma=params.get('gamma', self.gamma)
            )

            # 模拟测试赛季
            temp_results = temp_solver.simulate_all_seasons(test_seasons)

            if temp_results is not None and len(temp_results) > 0:
                # 评估准确性
                temp_solver.evaluate_model_accuracy()
                accuracy = temp_solver.accuracy_metrics.get('overall_accuracy', 0)

                results.append({
                    'params': params,
                    'accuracy': accuracy
                })

                print(f"  准确性: {accuracy:.4f}")

                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_params = params
                    print(f"  ✓ 新的最佳参数")
            else:
                print(f"  模拟失败")

        # 打印最佳参数
        print(f"\n最佳参数组合:")
        print(f"  准确性: {best_accuracy:.4f}")
        print(f"  参数: {best_params}")

        # 更新求解器参数
        if best_params:
            self.lambda_param = best_params.get('lambda_param', self.lambda_param)
            self.gamma = best_params.get('gamma', self.gamma)
            if 'voting_cap_params' in best_params:
                self.voting_cap_params = best_params['voting_cap_params']

            print(f"已更新求解器参数:")
            print(f"  λ = {self.lambda_param}, γ = {self.gamma}")
            print(f"  Sigmoid参数: {self.voting_cap_params}")

        return best_params, best_accuracy, results

    def optimize_sigmoid_parameters(self, test_seasons):
        """
        专门优化Sigmoid函数参数
        """
        print("\n" + "=" * 60)
        print("Sigmoid函数参数优化")
        print("=" * 60)

        if not self.include_voting_cap:
            print("未启用投票上限效应，跳过参数优化")
            return None

        # 定义参数网格
        param_grids = {
            'adaptive_sigmoid': {
                'lambda_param': [0.7, 0.8, 0.9],
                'gamma': [0.1, 0.2, 0.3],
                'voting_cap_params': [
                    {'base_k': 2, 'max_k': 6, 'x0': 0.4},
                    {'base_k': 4, 'max_k': 8, 'x0': 0.5},
                    {'base_k': 6, 'max_k': 12, 'x0': 0.6}
                ]
            },
            'piecewise': {
                'lambda_param': [0.7, 0.8],
                'gamma': [0.15, 0.25],
                'voting_cap_params': [
                    {'thresholds': [0.3, 0.6], 'k_values': [1, 4, 8]},
                    {'thresholds': [0.4, 0.7], 'k_values': [2, 6, 10]},
                    {'thresholds': [0.2, 0.5], 'k_values': [3, 8, 12]}
                ]
            },
            'sigmoid_optimized': {
                'lambda_param': [0.75, 0.85],
                'gamma': [0.15, 0.25, 0.35],
                'voting_cap_params': [
                    {'k': 4, 'x0': 0.45},
                    {'k': 6, 'x0': 0.55},
                    {'k': 8, 'x0': 0.65}
                ]
            }
        }

        best_overall = None
        best_accuracy = 0

        for method, grid in param_grids.items():
            print(f"\n测试方法: {method}")
            self.voting_cap_method = method

            best_params, accuracy, _ = self.parameter_sensitivity_analysis(
                test_seasons, grid)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_overall = {
                    'method': method,
                    'params': best_params,
                    'accuracy': accuracy
                }

        # 应用最佳参数
        if best_overall:
            print(f"\n🎯 最优配置:")
            print(f"  方法: {best_overall['method']}")
            print(f"  准确性: {best_overall['accuracy']:.4f}")
            print(f"  参数: {best_overall['params']}")

            self.voting_cap_method = best_overall['method']
            if best_overall['params']:
                self.lambda_param = best_overall['params'].get('lambda_param', self.lambda_param)
                self.gamma = best_overall['params'].get('gamma', self.gamma)
                self.voting_cap_params = best_overall['params'].get('voting_cap_params', self.voting_cap_params)

        return best_overall

    # ==================== 原有功能（保持不变） ====================

    def initialize_week1(self, contestants, is_all_stars=False):
        """第一周初始化"""
        n_contestants = len(contestants)

        if is_all_stars:
            alpha = 1.2
        else:
            alpha = self.zipf_alpha

        ranks = np.arange(1, n_contestants + 1)
        zipf_probs = 1 / (ranks ** alpha)
        zipf_probs = zipf_probs / zipf_probs.sum()

        fan_votes = np.zeros((self.num_simulations, n_contestants), dtype=np.float64)

        for i in range(self.num_simulations):
            shuffled_probs = np.random.permutation(zipf_probs)
            noise = np.random.normal(0, 0.01, n_contestants)
            noisy_probs = np.clip(shuffled_probs + noise, 0.001, 0.999)
            fan_votes[i] = noisy_probs / noisy_probs.sum()

        return fan_votes

    def normalize_judge_scores(self, judge_scores_raw):
        """归一化评委分"""
        judge_scores = np.array(judge_scores_raw, dtype=np.float64)

        if judge_scores.max() > judge_scores.min():
            normalized = (judge_scores - judge_scores.min()) / (judge_scores.max() - judge_scores.min())
        else:
            normalized = np.ones_like(judge_scores) / len(judge_scores)

        return normalized

    def get_judge_scores_for_week(self, season, week, contestants):
        """获取评委分"""
        season_data = self.df[self.df['season'] == season]

        raw_scores = []
        for contestant in contestants:
            contestant_row = season_data[season_data['celebrity_name'] == contestant]
            if len(contestant_row) > 0:
                week_col = f'week{week}_total'
                score = contestant_row.iloc[0].get(week_col, 0.0)
                if pd.isna(score):
                    score = 0.0
                raw_scores.append(float(score))
            else:
                raw_scores.append(0.0)

        raw_scores = np.array(raw_scores, dtype=np.float64)
        normalized_scores = self.normalize_judge_scores(raw_scores)

        return raw_scores, normalized_scores

    def evolve_fan_votes_with_cap(self, prev_votes, judge_scores_norm):
        """演化方程"""
        n_sim, n_contestants = prev_votes.shape

        if self.include_voting_cap:
            if judge_scores_norm.ndim == 1:
                judge_scores_norm = judge_scores_norm.reshape(1, -1)

            transformed_judge_scores = np.zeros_like(judge_scores_norm)
            for i in range(n_contestants):
                judge_scores_1d = judge_scores_norm[:, i] if judge_scores_norm.ndim == 2 else judge_scores_norm[i]

                transformed = self.nonlinearity.calculate_voting_cap_effect(
                    judge_scores_1d,
                    method=self.voting_cap_method,
                    **self.voting_cap_params
                )
                transformed_judge_scores[:, i] = transformed if transformed.ndim > 0 else transformed

            judge_effect = transformed_judge_scores
        else:
            judge_effect = judge_scores_norm

        base_votes = self.lambda_param * prev_votes + self.gamma * judge_effect
        noise = np.random.normal(0, self.noise_std, (n_sim, n_contestants))
        raw_votes = np.clip(base_votes + noise, 0.001, None)
        new_votes = raw_votes / raw_votes.sum(axis=1, keepdims=True)

        return new_votes

    def calculate_combined_score(self, fan_votes, judge_scores, voting_method):
        """计算总成绩"""
        n_sim, n_contestants = fan_votes.shape

        if voting_method == 'rank':
            combined_scores = np.zeros((n_sim, n_contestants), dtype=np.float64)
            for i in range(n_sim):
                judge_ranks = stats.rankdata(-judge_scores, method='average')
                fan_ranks = stats.rankdata(-fan_votes[i], method='average')
                combined_scores[i] = judge_ranks + fan_ranks

        elif voting_method == 'percent':
            if judge_scores.sum() > 0:
                judge_percent = judge_scores / judge_scores.sum()
            else:
                judge_percent = np.ones(n_contestants) / n_contestants
            judge_percent_2d = judge_percent.reshape(1, -1)
            combined_scores = judge_percent_2d + fan_votes

        else:
            raise ValueError(f"未知的投票制度: {voting_method}")

        return combined_scores

    def filter_simulations(self, combined_scores, eliminated_indices,
                           voting_method, judge_save, num_eliminated):
        """筛选模拟样本"""
        n_sim, n_contestants = combined_scores.shape

        if len(eliminated_indices) == 0:
            return np.ones(n_sim, dtype=bool)

        valid_mask = np.ones(n_sim, dtype=bool)

        for sim_idx in range(n_sim):
            if voting_method == 'rank':
                sorted_indices = np.argsort(combined_scores[sim_idx])[::-1]
            else:
                sorted_indices = np.argsort(combined_scores[sim_idx])

            if num_eliminated > 1:
                if not all(e_idx in sorted_indices[:num_eliminated] for e_idx in eliminated_indices):
                    valid_mask[sim_idx] = False
            elif judge_save:
                if not all(e_idx in sorted_indices[:2] for e_idx in eliminated_indices):
                    valid_mask[sim_idx] = False
            else:
                if sorted_indices[0] not in eliminated_indices:
                    valid_mask[sim_idx] = False

        return valid_mask

    def simulate_week(self, season, week, config_row, prev_fan_votes=None):
        """模拟单周比赛"""
        contestants = config_row['contestants']
        eliminated = config_row['eliminated']
        voting_method = config_row['voting_method']
        judge_save = config_row['judge_save']
        season_type = config_row['season_type']
        num_eliminated = config_row['num_eliminated']

        n_contestants = len(contestants)
        contestant_to_idx = {name: i for i, name in enumerate(contestants)}

        judge_scores_raw, judge_scores_norm = self.get_judge_scores_for_week(
            season, week, contestants)

        if week == 1 or prev_fan_votes is None:
            fan_votes = self.initialize_week1(contestants, season_type == 'all_stars')
        else:
            if prev_fan_votes.shape[1] == n_contestants:
                fan_votes = self.evolve_fan_votes_with_cap(prev_fan_votes, judge_scores_norm)
            else:
                fan_votes = self.initialize_week1(contestants, season_type == 'all_stars')

        combined_scores = self.calculate_combined_score(
            fan_votes, judge_scores_raw, voting_method)

        eliminated_indices = [contestant_to_idx[name] for name in eliminated
                              if name in contestant_to_idx]

        valid_mask = self.filter_simulations(
            combined_scores, eliminated_indices, voting_method,
            judge_save, num_eliminated)

        valid_fan_votes = fan_votes[valid_mask]
        valid_count = int(valid_mask.sum())
        valid_ratio = float(valid_count / self.num_simulations)

        week_predictions = []

        if valid_count > 0:
            avg_fan_votes = np.mean(valid_fan_votes, axis=0)

            if voting_method == 'rank':
                judge_ranks = stats.rankdata(-judge_scores_raw, method='average')
                fan_ranks = stats.rankdata(-avg_fan_votes, method='average')
                predicted_scores = judge_ranks + fan_ranks
                predicted_worst_indices = np.argsort(predicted_scores)[::-1]
            else:
                if judge_scores_raw.sum() > 0:
                    judge_percent = judge_scores_raw / judge_scores_raw.sum()
                else:
                    judge_percent = np.ones(len(contestants)) / len(contestants)
                predicted_scores = judge_percent + avg_fan_votes
                predicted_worst_indices = np.argsort(predicted_scores)

            if num_eliminated > 1:
                predicted_eliminated = [contestants[i] for i in predicted_worst_indices[:num_eliminated]]
            elif judge_save:
                predicted_eliminated = [contestants[i] for i in predicted_worst_indices[:2]]
            else:
                predicted_eliminated = [contestants[predicted_worst_indices[0]]]

            for i, contestant in enumerate(contestants):
                week_predictions.append({
                    'season': int(season),
                    'week': int(week),
                    'contestant': str(contestant),
                    'actual': 1 if contestant in eliminated else 0,
                    'predicted': 1 if contestant in predicted_eliminated else 0,
                    'fan_vote_mean': float(avg_fan_votes[i]),
                    'judge_score': float(judge_scores_raw[i]),
                    'judge_score_norm': float(judge_scores_norm[i]),
                    'voting_method': voting_method,
                    'judge_save': judge_save,
                    'num_eliminated': int(num_eliminated),
                    'valid_ratio': valid_ratio
                })

        return valid_fan_votes, valid_ratio, week_predictions

    def estimate_from_survivors(self, valid_fan_votes, contestant_idx):
        """参数估计"""
        if len(valid_fan_votes) == 0:
            return {
                'mean': 0.0, 'std': 0.0, 'n_samples': 0,
                'ci_low': 0.0, 'ci_high': 0.0, 'certainty': 0.0
            }

        contestant_votes = valid_fan_votes[:, contestant_idx]
        mean_vote = float(np.mean(contestant_votes))
        std_vote = float(np.std(contestant_votes))

        n_samples = len(contestant_votes)
        if n_samples > 1:
            ci_low = float(np.percentile(contestant_votes, 2.5))
            ci_high = float(np.percentile(contestant_votes, 97.5))
        else:
            ci_low = ci_high = mean_vote

        if mean_vote > 0:
            certainty = float(1 - (std_vote / mean_vote))
            certainty = np.clip(certainty, 0, 1)
        else:
            certainty = 0.0

        return {
            'mean': mean_vote,
            'std': std_vote,
            'n_samples': n_samples,
            'ci_low': ci_low,
            'ci_high': ci_high,
            'certainty': certainty
        }

    def simulate_season(self, season, progress_bar=True):
        """模拟单个赛季"""
        print(f"\n模拟赛季 {season}...")

        season_config = self.config[self.config['season'] == season].copy()
        season_config = season_config.sort_values('week')

        if len(season_config) == 0:
            print(f"  赛季 {season} 无配置数据，跳过")
            return pd.DataFrame(), []

        season_results = []
        season_predictions = []
        prev_fan_votes = None

        if progress_bar:
            week_iterator = tqdm(season_config.iterrows(), total=len(season_config), desc=f"赛季 {season}")
        else:
            week_iterator = season_config.iterrows()

        for _, config_row in week_iterator:
            week = config_row['week']
            contestants = config_row['contestants']
            eliminated = config_row['eliminated']

            valid_fan_votes, valid_ratio, week_preds = self.simulate_week(
                season, week, config_row, prev_fan_votes)

            season_predictions.extend(week_preds)

            for i, contestant in enumerate(contestants):
                estimates = self.estimate_from_survivors(valid_fan_votes, i)
                was_eliminated = contestant in eliminated

                judge_scores_raw, judge_scores_norm = self.get_judge_scores_for_week(
                    season, week, [contestant])

                season_results.append({
                    'season': int(season),
                    'week': int(week),
                    'contestant': str(contestant),
                    'fan_vote_mean': estimates['mean'],
                    'fan_vote_std': estimates['std'],
                    'confidence_low': estimates['ci_low'],
                    'confidence_high': estimates['ci_high'],
                    'certainty': estimates['certainty'],
                    'n_samples': estimates['n_samples'],
                    'valid_ratio': valid_ratio,
                    'judge_score': float(judge_scores_raw[0]),
                    'judge_score_norm': float(judge_scores_norm[0]),
                    'voting_method': config_row['voting_method'],
                    'judge_save': config_row['judge_save'],
                    'was_eliminated': was_eliminated,
                    'num_eliminated': config_row['num_eliminated'],
                    'season_type': config_row['season_type']
                })

            prev_fan_votes = valid_fan_votes

        results_df = pd.DataFrame(season_results)
        self.fan_vote_estimates[season] = results_df
        self.all_predictions.extend(season_predictions)

        print(f"  赛季 {season} 完成: {len(results_df)} 条记录, {len(season_predictions)} 条预测")
        return results_df, season_predictions

    def simulate_all_seasons(self, seasons_to_simulate=None):
        """模拟指定赛季"""
        print("\n" + "=" * 60)
        print("开始蒙特卡洛模拟")
        print("=" * 60)

        if seasons_to_simulate is None:
            seasons_to_simulate = sorted(self.config['season'].unique())

        all_results = []

        for season in seasons_to_simulate:
            if season in self.config['season'].unique():
                season_results, _ = self.simulate_season(season, progress_bar=True)
                if len(season_results) > 0:
                    all_results.append(season_results)

        if all_results:
            full_results = pd.concat(all_results, ignore_index=True)

            method_name = self.voting_cap_method if self.include_voting_cap else 'linear'
            full_results.to_csv(f'fan_vote_estimates_{method_name}.csv', index=False, encoding='utf-8')

            if self.all_predictions:
                pred_df = pd.DataFrame(self.all_predictions)
                pred_df.to_csv(f'model_predictions_{method_name}.csv', index=False, encoding='utf-8')

            print(f"\n所有赛季模拟完成!")
            print(f"总记录数: {len(full_results):,}")
            print(f"总预测数: {len(self.all_predictions):,}")

            return full_results
        else:
            print("没有生成任何结果")
            return None

    # ==================== 新增：可视化Sigmoid函数效果 ====================

    def visualize_sigmoid_effects(self):
        """可视化Sigmoid函数效果"""
        print("\n" + "=" * 60)
        print("Sigmoid函数效果可视化")
        print("=" * 60)

        x = np.linspace(0, 1, 100)

        # 测试不同的Sigmoid函数
        functions = {
            '原始Sigmoid (k=10, x0=0.6)': VotingCapNonlinearity.sigmoid_saturation(x, k=10, x0=0.6),
            '优化Sigmoid (k=5, x0=0.5)': VotingCapNonlinearity.sigmoid_saturation(x, k=5, x0=0.5),
            '软Sigmoid (k=3, x0=0.4)': VotingCapNonlinearity.sigmoid_soft(x, k=3, x0=0.4),
            '强Sigmoid (k=8, x0=0.6)': VotingCapNonlinearity.sigmoid_strong(x, k=8, x0=0.6),
            '自适应Sigmoid': VotingCapNonlinearity.adaptive_sigmoid(x, base_k=4, max_k=12, x0=0.5),
            '线性(无饱和)': x
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 不同Sigmoid函数对比
        ax1 = axes[0, 0]
        for name, y in functions.items():
            ax1.plot(x, y, label=name, linewidth=2)
        ax1.set_xlabel('归一化评委分')
        ax1.set_ylabel('响应强度')
        ax1.set_title('不同Sigmoid函数对比')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='lower right', fontsize=9)

        # 2. 边际效应对比
        ax2 = axes[0, 1]
        for name, y in functions.items():
            marginal = np.diff(y) / np.diff(x)
            ax2.plot(x[:-1], marginal, label=name, linewidth=2)
        ax2.set_xlabel('归一化评委分')
        ax2.set_ylabel('边际效应')
        ax2.set_title('不同函数的边际效应')
        ax2.axhline(y=0.1, color='r', linestyle='--', alpha=0.5, label='饱和阈值')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='upper right', fontsize=9)

        # 3. 当前使用的Sigmoid函数
        ax3 = axes[1, 0]
        if self.include_voting_cap:
            current_y = self.nonlinearity.calculate_voting_cap_effect(
                x, method=self.voting_cap_method, **self.voting_cap_params)
            ax3.plot(x, current_y, 'b-', linewidth=3, label=f'当前函数: {self.voting_cap_method}')
            ax3.plot(x, x, 'r--', linewidth=2, label='线性(无饱和)')
            ax3.fill_between(x, current_y, x, where=(current_y < x),
                             color='red', alpha=0.3, label='饱和区域')
            ax3.set_xlabel('归一化评委分')
            ax3.set_ylabel('响应强度')
            ax3.set_title('当前使用的Sigmoid函数')
            ax3.grid(True, alpha=0.3)
            ax3.legend()

        # 4. Sigmoid函数参数影响
        ax4 = axes[1, 1]
        k_values = [3, 5, 8, 12]
        for k in k_values:
            y = VotingCapNonlinearity.sigmoid_saturation(x, k=k, x0=0.5)
            ax4.plot(x, y, label=f'k={k}')
        ax4.set_xlabel('归一化评委分')
        ax4.set_ylabel('响应强度')
        ax4.set_title('不同k值的影响 (x0=0.5)')
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        plt.tight_layout()
        plt.savefig('sigmoid_functions_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("Sigmoid函数对比图已保存为 sigmoid_functions_comparison.png")


# ==================== 5. 主执行流程（带参数优化） ====================

print("\n" + "=" * 80)
print("DWTS粉丝投票估算模型 - 参数优化版")
print("=" * 80)

# 测试赛季
test_seasons = [1, 2, 4, 11, 27, 28]  # 代表性的赛季

# ==================== 第一步：参数优化 ====================

print("\n" + "=" * 80)
print("第一步：自动参数优化")
print("=" * 80)

# 创建优化求解器
optimizer = DWTSMonteCarloSolverOptimized(
    df_clean=df_clean,
    config_df=config_df,
    num_simulations=3000,  # 优化时使用较少模拟次数
    random_seed=42,
    include_voting_cap=True,
    voting_cap_method='adaptive_sigmoid',  # 初始方法
    voting_cap_params={'base_k': 4, 'max_k': 12, 'x0': 0.5},
    lambda_param=0.8,
    gamma=0.2
)

# 可视化不同Sigmoid函数效果
optimizer.visualize_sigmoid_effects()

# 执行参数优化
optimize = input("\n是否要执行参数优化？(y/n): ")
if optimize.lower() == 'y':
    best_config = optimizer.optimize_sigmoid_parameters(test_seasons)

    if best_config:
        print(f"\n🎯 最优参数配置:")
        print(f"  方法: {best_config['method']}")
        print(f"  准确性: {best_config['accuracy']:.4f}")
        print(f"  参数: {best_config['params']}")

        # 使用最优参数创建最终求解器
        solver = DWTSMonteCarloSolverOptimized(
            df_clean=df_clean,
            config_df=config_df,
            num_simulations=10000,  # 最终模拟使用更多次数
            random_seed=42,
            include_voting_cap=True,
            voting_cap_method=best_config['method'],
            voting_cap_params=best_config['params'].get('voting_cap_params', {}),
            lambda_param=best_config['params'].get('lambda_param', 0.8),
            gamma=best_config['params'].get('gamma', 0.2)
        )
    else:
        print("参数优化失败，使用默认配置")
        solver = optimizer
        solver.num_simulations = 10000  # 增加模拟次数
else:
    print("跳过参数优化，使用默认配置")
    solver = optimizer
    solver.num_simulations = 10000  # 增加模拟次数

# ==================== 第二步：完整模拟 ====================

print("\n" + "=" * 80)
print("第二步：完整蒙特卡洛模拟")
print("=" * 80)

print(f"\n使用配置:")
print(f"  模拟次数: {solver.num_simulations:,}")
print(f"  Sigmoid方法: {solver.voting_cap_method}")
print(f"  Sigmoid参数: {solver.voting_cap_params}")
print(f"  λ = {solver.lambda_param}, γ = {solver.gamma}")

results = solver.simulate_all_seasons(test_seasons)

if results is not None and len(results) > 0:
    # 评估模型准确性
    accuracy_report = solver.evaluate_model_accuracy()

    # 分析幸存者偏差
    solver.analyze_survivor_bias(results)

    # 分析争议案例
    solver.analyze_controversial_cases(results)

    # 非线性效应分析
    nonlinear_analysis = solver.analyze_nonlinear_effects(results)

    # ==================== 第三步：与线性模型比较 ====================

    print("\n" + "=" * 80)
    print("第三步：与线性模型比较")
    print("=" * 80)

    run_comparison = input("\n是否要与线性模型比较？(y/n): ")
    if run_comparison.lower() == 'y':
        print("\n创建线性模型作为基准...")
        linear_solver = DWTSMonteCarloSolverOptimized(
            df_clean=df_clean,
            config_df=config_df,
            num_simulations=5000,
            random_seed=42,
            include_voting_cap=False,  # 线性模型
            lambda_param=0.8,
            gamma=0.2
        )

        linear_results = linear_solver.simulate_all_seasons(test_seasons)

        if linear_results is not None and len(linear_results) > 0:
            linear_accuracy = linear_solver.evaluate_model_accuracy()

            nonlinear_acc = accuracy_report.get('overall_accuracy', 0)
            linear_acc = linear_accuracy.get('overall_accuracy', 0)

            print(f"\n📊 模型比较结果:")
            print(f"  非线性模型准确性: {nonlinear_acc:.4f}")
            print(f"  线性模型准确性: {linear_acc:.4f}")
            print(f"  差异: {nonlinear_acc - linear_acc:.4f}")

            if nonlinear_acc > linear_acc + 0.01:
                print(f"  ✅ 非线性模型显著改进准确性!")
                print(f"     改进幅度: {(nonlinear_acc - linear_acc) * 100:.2f}%")
            elif nonlinear_acc > linear_acc:
                print(f"  ⚠ 非线性模型略有改进")
                print(f"     改进幅度: {(nonlinear_acc - linear_acc) * 100:.2f}%")
            elif nonlinear_acc < linear_acc - 0.01:
                print(f"  ❌ 线性模型表现更好")
                print(f"     差异: {(linear_acc - nonlinear_acc) * 100:.2f}%")
            else:
                print(f"  ≈ 两个模型表现相近")

    # ==================== 第四步：生成报告 ====================

    print("\n" + "=" * 80)
    print("第四步：生成综合报告")
    print("=" * 80)

    # 生成理论验证总结
    print(f"\n📈 理论验证总结:")

    # 幸存者偏差验证
    eliminated_stats = results[results['was_eliminated'] == True]
    survived_stats = results[results['was_eliminated'] == False]

    if len(eliminated_stats) > 0 and len(survived_stats) > 0:
        eliminated_std = eliminated_stats['fan_vote_std'].mean()
        survived_std = survived_stats['fan_vote_std'].mean()

        if eliminated_std < survived_std:
            print(f"  ✅ 幸存者偏差验证成功")
            print(f"     淘汰选手标准差: {eliminated_std:.4f}")
            print(f"     存活选手标准差: {survived_std:.4f}")
            print(f"     比例: {eliminated_std / survived_std:.2f}")
        else:
            print(f"  ⚠ 幸存者偏差验证部分成功")

    # 非线性效应验证
    if nonlinear_analysis is not None and 'marginal_effect_ratio' in nonlinear_analysis.columns:
        marginal_effects = nonlinear_analysis['marginal_effect_ratio'].dropna().values
        if len(marginal_effects) > 0:
            low_marginal = marginal_effects[marginal_effects < 0.1]
            if len(low_marginal) > 0:
                print(f"  ✅ 投票上限效应验证成功")
                print(f"     检测到 {len(low_marginal)} 个边际效应<0.1的区间")
                print(f"     最低边际效应: {np.min(marginal_effects):.4f}")
            else:
                print(f"  ⚠ 投票上限效应验证不明显")
                print(f"     最低边际效应: {np.min(marginal_effects):.4f}")

    # 模型性能总结
    print(f"\n🎯 模型性能总结:")
    print(f"  总体准确性: {accuracy_report.get('overall_accuracy', 0):.4f}")
    print(
        f"  预测正确数: {accuracy_report.get('correct_predictions', 0)}/{accuracy_report.get('total_predictions', 0)}")

    # 保存最终报告
    method_name = solver.voting_cap_method if solver.include_voting_cap else 'linear'
    with open(f'final_report_{method_name}.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("DWTS粉丝投票估算模型 - 最终报告\n")
        f.write("=" * 80 + "\n\n")

        f.write("模型配置:\n")
        f.write(f"  模拟次数: {solver.num_simulations:,}\n")
        f.write(f"  Sigmoid方法: {solver.voting_cap_method}\n")
        f.write(f"  Sigmoid参数: {solver.voting_cap_params}\n")
        f.write(f"  λ = {solver.lambda_param}, γ = {solver.gamma}\n\n")

        f.write("性能指标:\n")
        f.write(f"  准确性: {accuracy_report.get('overall_accuracy', 0):.4f}\n")
        f.write(f"  精确率: {accuracy_report.get('precision', 0):.4f}\n")
        f.write(f"  召回率: {accuracy_report.get('recall', 0):.4f}\n")
        f.write(f"  F1分数: {accuracy_report.get('f1_score', 0):.4f}\n\n")

        f.write("理论验证:\n")
        f.write(f"  幸存者偏差验证: {'成功' if eliminated_std < survived_std else '部分成功'}\n")
        f.write(f"  投票上限效应: {'检测到' if len(low_marginal) > 0 else '未明显检测到'}\n\n")

        f.write("结论:\n")
        if accuracy_report.get('overall_accuracy', 0) > 0.7:
            f.write("模型表现出色，能够准确预测淘汰结果。\n")
            if solver.include_voting_cap:
                f.write("Sigmoid函数成功模拟了投票上限导致的饱和效应。\n")
        elif accuracy_report.get('overall_accuracy', 0) > 0.6:
            f.write("模型表现良好，具有一定的预测能力。\n")
        else:
            f.write("模型表现一般，可能需要进一步优化。\n")

    print(f"\n📁 生成的文件:")
    print(f"  1. fan_vote_estimates_{method_name}.csv - 粉丝投票估计")
    print(f"  2. model_predictions_{method_name}.csv - 模型预测记录")
    print(f"  3. final_report_{method_name}.txt - 最终报告")
    print(f"  4. sigmoid_functions_comparison.png - Sigmoid函数对比图")

else:
    print("模拟失败，请检查数据配置")

print("\n" + "=" * 80)
print("蒙特卡洛模拟分析全部完成！")
print("=" * 80)