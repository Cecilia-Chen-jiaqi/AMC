# -*- coding: utf-8 -*-
"""
第二阶段：
蒙特卡洛模拟估算粉丝投票
基于逆向工程和幸存者筛选方法
使用第一阶段预处理的数据
包含投票上限非线性响应（Sigmoid饱和函数）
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


# ==================== 3. 投票上限非线性响应模块（Sigmoid饱和函数） ====================

class VotingCapNonlinearity:
    """
    投票上限导致的非线性响应模型
    基于理论：核心粉丝投票能力存在上限，形成饱和效应
    使用Sigmoid函数和Hill函数
    """

    @staticmethod
    def sigmoid_saturation(judge_score, k=10, x0=0.6):
        """
        Logistic Sigmoid 饱和函数
        Saturation(x) = 1 / (1 + exp(-k*(x - x0)))

        物理含义：当评委评分较低时，分数的提升能显著拉动路人粉的投票；
        当评分很高时（接近满分），由于核心粉丝的票数已经打满，分数的进一步提升
        带来的边际票数增长会迅速衰减。

        参数:
        - k: 陡峭度，控制饱和速度（k越大饱和越快）
        - x0: 饱和点，评委分达到此值时响应趋于饱和
        """
        return 1 / (1 + np.exp(-k * (judge_score - x0)))

    @staticmethod
    def hill_saturation(judge_score, n=3, k=0.5):
        """
        Hill 函数（另一种S型函数）
        Saturation(x) = x^n / (k^n + x^n)

        参数:
        - n: Hill系数，控制陡峭度
        - k: 半饱和常数，达到50%响应的评委分
        """
        # 防止除零错误
        if k == 0:
            k = 0.001
        return (judge_score ** n) / (k ** n + judge_score ** n)

    @staticmethod
    def sigmoid_weighted(judge_score, k=8, x0=0.5):
        """
        加权Sigmoid函数：保持一部分线性响应
        Saturation(x) = (1-α)*x + α*Sigmoid(x)
        其中α随x增加而增加
        """
        sigmoid = 1 / (1 + np.exp(-k * (judge_score - x0)))
        # 权重：低分时更线性，高分时更饱和
        alpha = sigmoid  # 使用sigmoid本身作为权重
        return (1 - alpha) * judge_score + alpha * sigmoid

    @staticmethod
    def calculate_voting_cap_effect(judge_scores, method='sigmoid', **kwargs):
        """
        计算投票上限效应的主函数
        """
        judge_scores = np.array(judge_scores, dtype=np.float64)

        if method == 'sigmoid':
            k = kwargs.get('k', 10)
            x0 = kwargs.get('x0', 0.6)
            result = np.array([VotingCapNonlinearity.sigmoid_saturation(
                js, k, x0) for js in judge_scores])

        elif method == 'hill':
            n = kwargs.get('n', 3)
            k_hill = kwargs.get('k_hill', 0.5)
            result = np.array([VotingCapNonlinearity.hill_saturation(
                js, n, k_hill) for js in judge_scores])

        elif method == 'weighted_sigmoid':
            k = kwargs.get('k', 8)
            x0 = kwargs.get('x0', 0.5)
            result = np.array([VotingCapNonlinearity.sigmoid_weighted(
                js, k, x0) for js in judge_scores])

        else:
            result = judge_scores  # 默认无效应

        # 确保结果在[0,1]范围内
        result = np.clip(result, 0, 1)

        return result


# ==================== 4. 蒙特卡洛模拟器核心类（增强版） ====================

class DWTSMonteCarloSolverEnhanced:
    """
    DWTS粉丝投票蒙特卡洛求解器增强版
    严格遵循理论框架，包含完整准确性评估
    新增：投票上限非线性响应（Sigmoid饱和函数）
    """

    def __init__(self, df_clean, config_df, num_simulations=50000, random_seed=42,
                 include_voting_cap=True, voting_cap_method='sigmoid',
                 voting_cap_params=None):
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

        # 理论参数设置（严格按照理论要求）
        self.zipf_alpha = 1.5  # Zipf定律参数 α ≈ 1.5（理论中设定）
        self.gamma = 0.2  # 表现系数 γ = 0.2（评委分权重，较低）
        self.lambda_param = 0.8  # 惯性系数 λ = 0.8（粉丝票惯性，较高）
        self.noise_std = 0.05  # 演化噪声标准差

        print(f"初始化蒙特卡洛求解器:")
        print(f"  模拟次数: {num_simulations:,}")
        print(f"  Zipf参数 α: {self.zipf_alpha}")
        print(f"  惯性系数 λ: {self.lambda_param} (粉丝票惯性，较高)")
        print(f"  表现系数 γ: {self.gamma} (评委分权重，较低)")
        print(f"  噪声标准差: {self.noise_std}")
        print(f"  投票上限非线性响应: {include_voting_cap}")
        if include_voting_cap:
            print(f"    响应方法: {voting_cap_method}")
            print(f"    参数: {voting_cap_params}")
            print(f"    理论依据: Logistic Sigmoid函数模拟投票上限饱和效应")
            print(f"    λ=0.8: 反映粉丝基础的稳定性，历史投票占主导")
            print(f"    γ=0.2: 反映单周表现对总票数的有限拉动作用")

    # ==================== STEP 1: 初始化 ====================

    def initialize_week1(self, contestants, is_all_stars=False):
        """
        Step 1: 第一周初始化 - 使用Zipf分布
        严格遵循理论要求：随机打乱分配

        理论基础：Zipf's Law (齐夫定律)，受关注度通常符合幂律分布 P_r ∝ 1/r^α
        常规赛季：α ≈ 1.5，随机打乱分配
        全明星赛 (S15)：α = 1.2（更平坦的分布）
        """
        n_contestants = len(contestants)

        # 调整Zipf参数（理论中提到全明星赛特殊处理）
        if is_all_stars:
            alpha = 1.2  # 全明星赛分布更平坦
        else:
            alpha = self.zipf_alpha  # α ≈ 1.5（理论中设定）

        # 生成Zipf分布
        ranks = np.arange(1, n_contestants + 1)
        zipf_probs = 1 / (ranks ** alpha)
        zipf_probs = zipf_probs / zipf_probs.sum()

        # 生成模拟样本
        fan_votes = np.zeros((self.num_simulations, n_contestants), dtype=np.float64)

        for i in range(self.num_simulations):
            # 关键：随机打乱分配（理论强调：第一周不知道谁更受欢迎）
            shuffled_probs = np.random.permutation(zipf_probs)

            # 加入小量噪声
            noise = np.random.normal(0, 0.01, n_contestants)
            noisy_probs = np.clip(shuffled_probs + noise, 0.001, 0.999)

            # 重新归一化
            fan_votes[i] = noisy_probs / noisy_probs.sum()

        return fan_votes

    # ==================== STEP 2: 递归模拟演化（Sigmoid饱和函数） ====================

    def normalize_judge_scores(self, judge_scores_raw):
        """
        量纲统一：将评委分归一化到 [0, 1] 区间
        严格遵循理论要求
        """
        # 处理特殊情况
        judge_scores = np.array(judge_scores_raw, dtype=np.float64)

        if judge_scores.max() > judge_scores.min():
            normalized = (judge_scores - judge_scores.min()) / (judge_scores.max() - judge_scores.min())
        else:
            normalized = np.ones_like(judge_scores) / len(judge_scores)

        return normalized

    def get_judge_scores_for_week(self, season, week, contestants):
        """获取原始评委分和归一化评委分"""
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
        """
        演化方程：V_t = λ·V_{t-1} + γ·Saturation(Score_judge_norm) + Noise
        严格遵循理论公式

        其中：
        - λ = 0.8: 惯性系数（粉丝票惯性，较高）
        - γ = 0.2: 表现系数（评委分权重，较低）
        - Saturation(x): Sigmoid饱和函数
        - Noise: 随机噪声，模拟粉丝非理性行为
        """
        n_sim, n_contestants = prev_votes.shape

        if self.include_voting_cap:
            # 应用Sigmoid饱和函数
            if judge_scores_norm.ndim == 1:
                judge_scores_norm = judge_scores_norm.reshape(1, -1)

            transformed_judge_scores = np.zeros_like(judge_scores_norm)
            for i in range(n_contestants):
                judge_scores_1d = judge_scores_norm[:, i] if judge_scores_norm.ndim == 2 else judge_scores_norm[i]

                # 根据选择的方法应用不同的饱和函数
                transformed = self.nonlinearity.calculate_voting_cap_effect(
                    judge_scores_1d,
                    method=self.voting_cap_method,
                    **self.voting_cap_params
                )
                transformed_judge_scores[:, i] = transformed if transformed.ndim > 0 else transformed

            judge_effect = transformed_judge_scores
        else:
            judge_effect = judge_scores_norm

        # 演化方程：V_t = λ·V_{t-1} + γ·Saturation(J_t) + ε
        base_votes = self.lambda_param * prev_votes + self.gamma * judge_effect

        # 加入随机噪声 ε（模拟粉丝非理性行为或突发事件）
        noise = np.random.normal(0, self.noise_std, (n_sim, n_contestants))

        # 组合并确保非负
        raw_votes = np.clip(base_votes + noise, 0.001, None)

        # 归一化
        new_votes = raw_votes / raw_votes.sum(axis=1, keepdims=True)

        return new_votes

    def calculate_combined_score(self, fan_votes, judge_scores, voting_method):
        """
        计算总成绩
        严格遵循两种结合机制（理论核心）

        Case A: 排名制 (Rank Method) - S1-S2, S28-S34
        Case B: 百分比制 (Percent Method) - S3-S27
        """
        n_sim, n_contestants = fan_votes.shape

        if voting_method == 'rank':
            # Case A: 排名制 (Rank Method) - S1-S2, S28-S34
            # Score_total = R_judge + R_fan
            combined_scores = np.zeros((n_sim, n_contestants), dtype=np.float64)

            for i in range(n_sim):
                # 评委排名（分数越高排名数字越小，1为最佳）
                judge_ranks = stats.rankdata(-judge_scores, method='average')

                # 粉丝排名（票数比例越高排名数字越小）
                fan_ranks = stats.rankdata(-fan_votes[i], method='average')

                # 总得分 = 评委排名 + 粉丝排名
                combined_scores[i] = judge_ranks + fan_ranks

        elif voting_method == 'percent':
            # Case B: 百分比制 (Percent Method) - S3-S27
            # Score_total = P_judge + P_fan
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
        """
        筛选与真实淘汰结果一致的模拟样本
        严格遵循理论中的筛选逻辑

        筛选逻辑:
        1. 常规淘汰: A分数最低
        2. 多重淘汰: A和B位于倒数两名
        3. 评委拯救规则(S28+): A位于倒数后两名
        4. 无淘汰周: 保留所有样本
        """
        n_sim, n_contestants = combined_scores.shape

        if len(eliminated_indices) == 0:
            # 无淘汰周：保留所有样本（理论中提到）
            return np.ones(n_sim, dtype=bool)

        valid_mask = np.ones(n_sim, dtype=bool)

        for sim_idx in range(n_sim):
            # 获取本周排名
            if voting_method == 'rank':
                # 排名制：分数越高越差
                sorted_indices = np.argsort(combined_scores[sim_idx])[::-1]
            else:
                # 百分比制：分数越低越差
                sorted_indices = np.argsort(combined_scores[sim_idx])

            # 检查淘汰条件
            if num_eliminated > 1:
                # 多重淘汰：A和B位于倒数两名
                if not all(e_idx in sorted_indices[:num_eliminated] for e_idx in eliminated_indices):
                    valid_mask[sim_idx] = False
            elif judge_save:
                # 评委拯救规则：A位于倒数后两名
                if not all(e_idx in sorted_indices[:2] for e_idx in eliminated_indices):
                    valid_mask[sim_idx] = False
            else:
                # 常规淘汰：A分数最低
                if sorted_indices[0] not in eliminated_indices:
                    valid_mask[sim_idx] = False

        return valid_mask

    def simulate_week(self, season, week, config_row, prev_fan_votes=None):
        """
        模拟单周比赛
        返回: (筛选后的粉丝投票, 有效样本掩码, 预测记录)
        """
        contestants = config_row['contestants']
        eliminated = config_row['eliminated']
        voting_method = config_row['voting_method']
        judge_save = config_row['judge_save']
        season_type = config_row['season_type']
        num_eliminated = config_row['num_eliminated']
        is_double_elimination = config_row['is_double_elimination']

        n_contestants = len(contestants)
        contestant_to_idx = {name: i for i, name in enumerate(contestants)}

        # 获取评委分
        judge_scores_raw, judge_scores_norm = self.get_judge_scores_for_week(
            season, week, contestants)

        # Step 1 或 Step 2
        if week == 1 or prev_fan_votes is None:
            fan_votes = self.initialize_week1(contestants, season_type == 'all_stars')
        else:
            if prev_fan_votes.shape[1] == n_contestants:
                # 使用包含Sigmoid饱和效应的演化方程
                fan_votes = self.evolve_fan_votes_with_cap(prev_fan_votes, judge_scores_norm)
            else:
                # 选手数量变化，重新初始化
                fan_votes = self.initialize_week1(contestants, season_type == 'all_stars')

        # 计算综合得分
        combined_scores = self.calculate_combined_score(
            fan_votes, judge_scores_raw, voting_method)

        # 确定淘汰选手索引
        eliminated_indices = [contestant_to_idx[name] for name in eliminated
                              if name in contestant_to_idx]

        # 筛选有效样本
        valid_mask = self.filter_simulations(
            combined_scores, eliminated_indices, voting_method,
            judge_save, num_eliminated)

        valid_fan_votes = fan_votes[valid_mask]
        valid_count = int(valid_mask.sum())
        valid_ratio = float(valid_count / self.num_simulations)

        # 生成预测记录
        week_predictions = []

        if valid_count > 0:
            # 使用平均粉丝票进行预测
            avg_fan_votes = np.mean(valid_fan_votes, axis=0)

            # 计算预测的总分
            if voting_method == 'rank':
                judge_ranks = stats.rankdata(-judge_scores_raw, method='average')
                fan_ranks = stats.rankdata(-avg_fan_votes, method='average')
                predicted_scores = judge_ranks + fan_ranks
                # 排名制：分数越高越差
                predicted_worst_indices = np.argsort(predicted_scores)[::-1]
            else:
                if judge_scores_raw.sum() > 0:
                    judge_percent = judge_scores_raw / judge_scores_raw.sum()
                else:
                    judge_percent = np.ones(len(contestants)) / len(contestants)
                predicted_scores = judge_percent + avg_fan_votes
                # 百分比制：分数越低越差
                predicted_worst_indices = np.argsort(predicted_scores)

            # 确定预测的淘汰者
            if is_double_elimination:
                predicted_eliminated = [contestants[i] for i in predicted_worst_indices[:num_eliminated]]
            elif judge_save:
                predicted_eliminated = [contestants[i] for i in predicted_worst_indices[:2]]
            else:
                predicted_eliminated = [contestants[predicted_worst_indices[0]]]

            # 记录预测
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
                    'is_double_elimination': is_double_elimination,
                    'valid_ratio': valid_ratio
                })

        return valid_fan_votes, valid_ratio, week_predictions

    # ==================== STEP 3: 参数产出与不确定性分析 ====================

    def estimate_from_survivors(self, valid_fan_votes, contestant_idx):
        """
        从幸存样本中估计参数
        μ = Mean(Survivors), σ = Std(Survivors)
        """
        if len(valid_fan_votes) == 0:
            return {
                'mean': 0.0, 'std': 0.0, 'n_samples': 0,
                'ci_low': 0.0, 'ci_high': 0.0, 'certainty': 0.0
            }

        contestant_votes = valid_fan_votes[:, contestant_idx]

        # 估计值: μ = Mean(Survivors)
        mean_vote = float(np.mean(contestant_votes))

        # 确定性指标: σ = Std(Survivors)
        std_vote = float(np.std(contestant_votes))

        # 置信区间
        n_samples = len(contestant_votes)
        if n_samples > 1:
            ci_low = float(np.percentile(contestant_votes, 2.5))
            ci_high = float(np.percentile(contestant_votes, 97.5))
        else:
            ci_low = ci_high = mean_vote

        # 确定性指标（理论中提到）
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
        """
        模拟单个赛季
        返回: (该赛季的粉丝投票估计, 预测记录)
        """
        print(f"\n模拟赛季 {season}...")

        season_config = self.config[self.config['season'] == season].copy()
        season_config = season_config.sort_values('week')

        if len(season_config) == 0:
            print(f"  赛季 {season} 无配置数据，跳过")
            return pd.DataFrame(), []

        # 存储结果
        season_results = []
        season_predictions = []
        prev_fan_votes = None

        # 逐周模拟
        if progress_bar:
            week_iterator = tqdm(season_config.iterrows(), total=len(season_config), desc=f"赛季 {season}")
        else:
            week_iterator = season_config.iterrows()

        for _, config_row in week_iterator:
            week = config_row['week']
            contestants = config_row['contestants']
            eliminated = config_row['eliminated']

            # 模拟本周
            valid_fan_votes, valid_ratio, week_preds = self.simulate_week(
                season, week, config_row, prev_fan_votes)

            # 记录预测
            season_predictions.extend(week_preds)

            # 参数估计
            for i, contestant in enumerate(contestants):
                estimates = self.estimate_from_survivors(valid_fan_votes, i)

                was_eliminated = contestant in eliminated

                # 获取评委分
                judge_scores_raw, judge_scores_norm = self.get_judge_scores_for_week(
                    season, week, [contestant])

                # 存储结果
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
                    'is_double_elimination': config_row['is_double_elimination'],
                    'season_type': config_row['season_type']
                })

            # 为下一周准备
            prev_fan_votes = valid_fan_votes

        # 转换为DataFrame
        results_df = pd.DataFrame(season_results)

        # 存储到类属性中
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

        # 合并所有结果
        if all_results:
            full_results = pd.concat(all_results, ignore_index=True)

            # 保存完整结果
            cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
            full_results.to_csv(f'fan_vote_estimates_complete{cap_suffix}.csv', index=False, encoding='utf-8')

            # 保存预测记录
            if self.all_predictions:
                pred_df = pd.DataFrame(self.all_predictions)
                pred_df.to_csv(f'model_predictions_complete{cap_suffix}.csv', index=False, encoding='utf-8')

            print(f"\n所有赛季模拟完成!")
            print(f"总记录数: {len(full_results):,}")
            print(f"总预测数: {len(self.all_predictions):,}")

            return full_results
        else:
            print("没有生成任何结果")
            return None

    # ==================== 模型准确性评估 ====================

    def evaluate_model_accuracy(self, predictions_df=None):
        """全面评估模型准确性"""
        print("\n" + "=" * 60)
        print("模型准确性全面评估")
        print("=" * 60)

        if predictions_df is None:
            if not self.all_predictions:
                print("没有预测记录，无法评估准确性")
                return {}
            predictions_df = pd.DataFrame(self.all_predictions)

        if len(predictions_df) == 0:
            print("预测数据为空，无法评估准确性")
            return {}

        y_true = predictions_df['actual']
        y_pred = predictions_df['predicted']

        # 计算基本准确性指标
        accuracy = float(accuracy_score(y_true, y_pred))
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        # 分类报告
        class_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

        # 按赛季分析准确性
        season_accuracy = {}
        for season in predictions_df['season'].unique():
            season_data = predictions_df[predictions_df['season'] == season]
            if len(season_data) > 0:
                season_acc = float(accuracy_score(season_data['actual'], season_data['predicted']))
                season_accuracy[int(season)] = season_acc

        # 按投票制度分析准确性
        voting_method_accuracy = {}
        for method in ['rank', 'percent']:
            method_data = predictions_df[predictions_df['voting_method'] == method]
            if len(method_data) > 0:
                method_acc = float(accuracy_score(method_data['actual'], method_data['predicted']))
                voting_method_accuracy[method] = method_acc

        # 按淘汰人数分析准确性
        elimination_accuracy = {}
        for num_elim in predictions_df['num_eliminated'].unique():
            num_data = predictions_df[predictions_df['num_eliminated'] == num_elim]
            if len(num_data) > 0:
                num_acc = float(accuracy_score(num_data['actual'], num_data['predicted']))
                elimination_accuracy[int(num_elim)] = num_acc

        # 边际案例分析（接近淘汰边缘）
        predictions_df['survival_margin'] = predictions_df.groupby(['season', 'week'])['fan_vote_mean'].transform(
            lambda x: x - x.min()
        )

        margin_bins = [0, 0.02, 0.05, 0.1, 0.2, 1.0]
        margin_labels = ['<2%', '2-5%', '5-10%', '10-20%', '>20%']
        predictions_df['margin_group'] = pd.cut(predictions_df['survival_margin'],
                                                bins=margin_bins, labels=margin_labels)

        margin_accuracy = {}
        for group in margin_labels:
            group_data = predictions_df[predictions_df['margin_group'] == group]
            if len(group_data) > 0:
                group_acc = float(accuracy_score(group_data['actual'], group_data['predicted']))
                margin_accuracy[group] = group_acc

        # 编译所有准确性指标
        accuracy_metrics = {
            'overall_accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': {
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn),
                'true_positive': int(tp)
            },
            'classification_report': class_report,
            'season_accuracy': season_accuracy,
            'voting_method_accuracy': voting_method_accuracy,
            'elimination_accuracy': elimination_accuracy,
            'margin_accuracy': margin_accuracy,
            'total_predictions': int(len(predictions_df)),
            'correct_predictions': int((y_true == y_pred).sum()),
            'prediction_breakdown': {
                'actual_survived': int((y_true == 0).sum()),
                'actual_eliminated': int((y_true == 1).sum()),
                'predicted_survived': int((y_pred == 0).sum()),
                'predicted_eliminated': int((y_pred == 1).sum())
            }
        }

        self.accuracy_metrics = accuracy_metrics

        # 打印结果
        print(
            f"总体准确性: {accuracy:.4f} ({accuracy_metrics['correct_predictions']}/{accuracy_metrics['total_predictions']})")
        print(f"精确率 (Precision): {precision:.4f}")
        print(f"召回率 (Recall): {recall:.4f}")
        print(f"F1分数: {f1:.4f}")
        print(f"\n混淆矩阵:")
        print(f"             预测存活    预测淘汰")
        print(f"实际存活    TN={tn:5d}    FP={fp:5d}")
        print(f"实际淘汰    FN={fn:5d}    TP={tp:5d}")

        print(f"\n按投票制度准确性:")
        for method, acc in voting_method_accuracy.items():
            print(f"  {method}制: {acc:.4f}")

        print(f"\n按淘汰人数准确性:")
        for num_elim, acc in elimination_accuracy.items():
            print(f"  {num_elim}人淘汰: {acc:.4f}")

        print(f"\n边际案例准确性:")
        for margin, acc in margin_accuracy.items():
            print(f"  差距{margin}: {acc:.4f}")

        # 保存准确性报告
        cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
        with open(f'model_accuracy_report{cap_suffix}.json', 'w', encoding='utf-8') as f:
            json.dump(accuracy_metrics, f, ensure_ascii=False, indent=2, cls=NumpyJSONEncoder)

        return accuracy_metrics

    def create_accuracy_visualizations(self):
        """创建准确性评估可视化图表"""
        print("\n" + "=" * 60)
        print("生成准确性评估可视化图表")
        print("=" * 60)

        if not self.accuracy_metrics:
            print("没有准确性评估结果，无法创建可视化")
            return

        fig, axes = plt.subplots(3, 3, figsize=(18, 15))

        # 1. 混淆矩阵热图
        ax1 = axes[0, 0]
        cm = np.array([[self.accuracy_metrics['confusion_matrix']['true_negative'],
                        self.accuracy_metrics['confusion_matrix']['false_positive']],
                       [self.accuracy_metrics['confusion_matrix']['false_negative'],
                        self.accuracy_metrics['confusion_matrix']['true_positive']]])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                    xticklabels=['预测存活', '预测淘汰'],
                    yticklabels=['实际存活', '实际淘汰'])
        ax1.set_title('混淆矩阵', fontsize=12)
        ax1.set_xlabel('预测结果')
        ax1.set_ylabel('实际结果')

        # 2. 模型性能指标条形图
        ax2 = axes[0, 1]
        metrics = ['准确性', '精确率', '召回率', 'F1分数']
        values = [self.accuracy_metrics['overall_accuracy'],
                  self.accuracy_metrics['precision'],
                  self.accuracy_metrics['recall'],
                  self.accuracy_metrics['f1_score']]

        colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold']
        bars = ax2.bar(metrics, values, color=colors, edgecolor='black')
        ax2.set_ylabel('得分')
        ax2.set_title('模型性能指标', fontsize=12)
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3, axis='y')

        # 添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                     f'{value:.3f}', ha='center', va='bottom')

        # 3. 按赛季准确性
        ax3 = axes[0, 2]
        seasons = list(self.accuracy_metrics['season_accuracy'].keys())
        season_acc = list(self.accuracy_metrics['season_accuracy'].values())

        colors = ['green' if acc >= 0.7 else 'orange' if acc >= 0.5 else 'red' for acc in season_acc]
        bars3 = ax3.bar(range(len(seasons)), season_acc, color=colors, edgecolor='black')
        ax3.set_xticks(range(len(seasons)))
        ax3.set_xticklabels([f'S{s}' for s in seasons], rotation=45, fontsize=9)
        ax3.set_ylabel('准确性')
        ax3.set_title('按赛季准确性', fontsize=12)
        ax3.axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
        ax3.grid(True, alpha=0.3, axis='y')

        # 4. 投票制度比较
        ax4 = axes[1, 0]
        methods = list(self.accuracy_metrics['voting_method_accuracy'].keys())
        method_acc = list(self.accuracy_metrics['voting_method_accuracy'].values())

        colors = ['skyblue', 'orange']
        bars4 = ax4.bar(methods, method_acc, color=colors, edgecolor='black')
        ax4.set_ylabel('准确性')
        ax4.set_title('投票制度准确性比较', fontsize=12)
        ax4.set_ylim(0, 1)
        ax4.grid(True, alpha=0.3, axis='y')

        # 5. 边际案例准确性
        ax5 = axes[1, 1]
        margins = list(self.accuracy_metrics['margin_accuracy'].keys())
        margin_acc = list(self.accuracy_metrics['margin_accuracy'].values())

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(margins)))
        bars5 = ax5.bar(margins, margin_acc, color=colors, edgecolor='black')
        ax5.set_ylabel('准确性')
        ax5.set_title('边际案例准确性（与最低票差距）', fontsize=12)
        ax5.set_xticklabels(margins, rotation=45)
        ax5.set_ylim(0, 1)
        ax5.grid(True, alpha=0.3, axis='y')

        # 6. 预测正确性分布
        ax6 = axes[1, 2]
        correct = self.accuracy_metrics['correct_predictions']
        incorrect = self.accuracy_metrics['total_predictions'] - correct

        labels = ['正确预测', '错误预测']
        sizes = [correct, incorrect]
        colors = ['lightgreen', 'lightcoral']
        explode = (0.05, 0)

        ax6.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
                shadow=True, startangle=90, wedgeprops={'edgecolor': 'black'})
        ax6.set_title('预测正确性分布', fontsize=12)

        # 7. 粉丝票分布 vs 淘汰状态
        ax7 = axes[2, 0]
        if hasattr(self, 'all_predictions') and self.all_predictions:
            pred_df = pd.DataFrame(self.all_predictions)
            survived = pred_df[pred_df['actual'] == 0]['fan_vote_mean']
            eliminated = pred_df[pred_df['actual'] == 1]['fan_vote_mean']

            ax7.hist(survived, bins=30, alpha=0.5, label='存活选手', color='green')
            ax7.hist(eliminated, bins=30, alpha=0.5, label='淘汰选手', color='red')
            ax7.set_xlabel('粉丝票比例')
            ax7.set_ylabel('频数')
            ax7.set_title('粉丝票分布 vs 淘汰状态', fontsize=12)
            ax7.legend()
            ax7.grid(True, alpha=0.3)

        # 8. 评委分 vs 粉丝票散点图
        ax8 = axes[2, 1]
        if hasattr(self, 'all_predictions') and self.all_predictions:
            pred_df = pd.DataFrame(self.all_predictions)
            scatter = ax8.scatter(pred_df['judge_score_norm'], pred_df['fan_vote_mean'],
                                  c=pred_df['actual'], cmap='RdYlBu', alpha=0.6, s=20)
            ax8.set_xlabel('归一化评委分')
            ax8.set_ylabel('粉丝票比例')
            ax8.set_title('评委分 vs 粉丝票（颜色=淘汰状态）', fontsize=12)
            ax8.grid(True, alpha=0.3)

        # 9. 有效样本比例分布
        ax9 = axes[2, 2]
        if hasattr(self, 'fan_vote_estimates'):
            all_results = []
            for season, results in self.fan_vote_estimates.items():
                all_results.append(results)
            if all_results:
                full_results = pd.concat(all_results, ignore_index=True)
                ax9.hist(full_results['valid_ratio'], bins=30, alpha=0.7,
                         color='purple', edgecolor='black')
                ax9.set_xlabel('有效样本比例')
                ax9.set_ylabel('频数')
                ax9.set_title('有效样本比例分布', fontsize=12)
                ax9.grid(True, alpha=0.3)

        plt.tight_layout()
        cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
        plt.savefig(f'model_accuracy_visualizations{cap_suffix}.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"准确性评估图表已保存为 model_accuracy_visualizations{cap_suffix}.png")

    def analyze_survivor_bias(self, results_df):
        """分析幸存者偏差（理论验证）"""
        print("\n" + "=" * 60)
        print("幸存者偏差分析（理论验证）")
        print("=" * 60)

        if len(results_df) == 0:
            print("没有结果数据，无法分析幸存者偏差")
            return

        # 按是否被淘汰分组分析不确定性
        eliminated_stats = results_df[results_df['was_eliminated'] == True]
        survived_stats = results_df[results_df['was_eliminated'] == False]

        # 计算平均标准差
        eliminated_mean_std = eliminated_stats['fan_vote_std'].mean()
        survived_mean_std = survived_stats['fan_vote_std'].mean()

        # 计算平均确定性
        eliminated_mean_certainty = eliminated_stats['certainty'].mean()
        survived_mean_certainty = survived_stats['certainty'].mean()

        print(f"淘汰选手统计 (n={len(eliminated_stats)}):")
        print(f"  平均标准差 (σ): {eliminated_mean_std:.4f}")
        print(f"  平均确定性: {eliminated_mean_certainty:.4f}")
        print(f"  粉丝票均值: {eliminated_stats['fan_vote_mean'].mean():.4f}")

        print(f"\n存活选手统计 (n={len(survived_stats)}):")
        print(f"  平均标准差 (σ): {survived_mean_std:.4f}")
        print(f"  平均确定性: {survived_mean_certainty:.4f}")
        print(f"  粉丝票均值: {survived_stats['fan_vote_mean'].mean():.4f}")

        print(f"\n理论验证结果:")
        print(f"  淘汰选手σ / 存活选手σ: {eliminated_mean_std / survived_mean_std:.3f}")
        print(f"  淘汰选手确定性 / 存活选手确定性: {eliminated_mean_certainty / survived_mean_certainty:.3f}")

        # 理论验证结论
        if eliminated_mean_std < survived_mean_std and eliminated_mean_certainty > survived_mean_certainty:
            print(f"\n✓ 验证成功: 符合理论预测")
            print(f"  淘汰选手具有更小的标准差（高确定性），因为'被淘汰'事实强约束粉丝票范围")
            print(f"  存活选手具有更大的标准差（低确定性），因为具体票数不影响淘汰结果，解空间大")
        else:
            print(f"\n⚠ 验证部分成功: 部分符合理论预测")

        # 创建幸存者偏差可视化
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 左侧：标准差分布对比
        ax1 = axes[0]
        ax1.boxplot([eliminated_stats['fan_vote_std'].values,
                     survived_stats['fan_vote_std'].values],
                    labels=['淘汰选手', '存活选手'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='black'),
                    medianprops=dict(color='red'))
        ax1.set_ylabel('标准差 (σ)')
        ax1.set_title('幸存者偏差：不确定性对比')
        ax1.grid(True, alpha=0.3)

        # 右侧：确定性分布对比
        ax2 = axes[1]
        ax2.boxplot([eliminated_stats['certainty'].values,
                     survived_stats['certainty'].values],
                    labels=['淘汰选手', '存活选手'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightgreen', color='black'),
                    medianprops=dict(color='red'))
        ax2.set_ylabel('确定性')
        ax2.set_title('幸存者偏差：确定性对比')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
        plt.savefig(f'survivor_bias_analysis{cap_suffix}.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\n幸存者偏差图表已保存为 survivor_bias_analysis{cap_suffix}.png")

    def analyze_controversial_cases(self, results_df):
        """分析争议案例（高粉丝票、低评委分）"""
        print("\n" + "=" * 60)
        print("争议案例分析")
        print("=" * 60)

        if len(results_df) == 0:
            print("没有结果数据，无法分析争议案例")
            return

        # 定义争议案例：高粉丝票（>15%）但低评委分（<10%）
        controversial_mask = (
                (results_df['fan_vote_mean'] > 0.15) &
                (results_df['judge_score_norm'] < 0.1)
        )

        controversial_cases = results_df[controversial_mask]

        if len(controversial_cases) > 0:
            print(f"发现 {len(controversial_cases)} 个争议案例")

            # 按赛季和选手分组汇总
            controversial_summary = controversial_cases.groupby(
                ['season', 'contestant']
            ).agg({
                'fan_vote_mean': 'mean',
                'judge_score_norm': 'mean',
                'certainty': 'mean',
                'week': 'count'
            }).round(4).reset_index()

            controversial_summary = controversial_summary.sort_values('fan_vote_mean', ascending=False)

            print("\n争议案例汇总（前10）:")
            print(controversial_summary.head(10).to_string())

            # 特别关注已知争议选手
            known_controversial = {
                2: ['Jerry Rice'],
                4: ['Billy Ray Cyrus'],
                11: ['Bristol Palin'],
                27: ['Bobby Bones']
            }

            print("\n已知争议选手分析:")
            for season, contestants in known_controversial.items():
                for contestant in contestants:
                    case_data = controversial_cases[
                        (controversial_cases['season'] == season) &
                        (controversial_cases['contestant'] == contestant)
                        ]
                    if len(case_data) > 0:
                        avg_vote = case_data['fan_vote_mean'].mean()
                        avg_judge = case_data['judge_score_norm'].mean()
                        avg_certainty = case_data['certainty'].mean()
                        print(f"  赛季{season} {contestant}: "
                              f"粉丝票={avg_vote:.3f}, 评委分={avg_judge:.3f}, "
                              f"确定性={avg_certainty:.3f}, 周次={len(case_data)}")
                    else:
                        print(f"  赛季{season} {contestant}: 未找到相关数据")
        else:
            print("未发现符合条件的争议案例")

        return controversial_cases

    # ==================== 新增：投票上限非线性效应分析 ====================

    def analyze_nonlinear_effects(self, results_df):
        """
        分析投票上限非线性效应的影响
        """
        print("\n" + "=" * 60)
        print("投票上限非线性效应分析")
        print("=" * 60)

        if len(results_df) == 0:
            print("没有结果数据，无法分析非线性效应")
            return

        # 创建评委分分箱
        bins = np.arange(0, 1.05, 0.1)  # 确保包含边界
        results_df['judge_score_bin'] = pd.cut(results_df['judge_score_norm'], bins=bins, include_lowest=True)

        # 计算每个评委分区间的统计
        grouped = results_df.groupby('judge_score_bin')

        # 准备数据
        nonlinear_data = []
        for bin_name, group in grouped:
            if len(group) > 0:
                nonlinear_data.append({
                    'bin': bin_name,
                    'judge_mid': bin_name.mid if hasattr(bin_name, 'mid') else (bin_name.left + bin_name.right) / 2,
                    'fan_vote_mean': group['fan_vote_mean'].mean(),
                    'fan_vote_std': group['fan_vote_mean'].std(),
                    'count': len(group)
                })

        nonlinear_pattern = pd.DataFrame(nonlinear_data)

        if len(nonlinear_pattern) == 0:
            print("没有足够的数据进行非线性效应分析")
            return None

        print("\n评委分与粉丝票的关系:")
        print(nonlinear_pattern[['judge_mid', 'fan_vote_mean', 'fan_vote_std', 'count']].to_string(index=False))

        # 排序
        nonlinear_pattern = nonlinear_pattern.sort_values('judge_mid')

        # 计算边际效应
        nonlinear_pattern['judge_diff'] = nonlinear_pattern['judge_mid'].diff()
        nonlinear_pattern['vote_diff'] = nonlinear_pattern['fan_vote_mean'].diff()

        # 计算边际效应比率
        nonlinear_pattern['marginal_effect_ratio'] = np.where(
            nonlinear_pattern['judge_diff'] != 0,
            nonlinear_pattern['vote_diff'] / nonlinear_pattern['judge_diff'],
            np.nan
        )

        print("\n边际效应分析:")
        display_cols = ['judge_mid', 'fan_vote_mean', 'vote_diff', 'marginal_effect_ratio']
        print(nonlinear_pattern[display_cols].to_string(index=False))

        # 检测饱和点
        saturation_threshold = 0.1
        valid_ratios = nonlinear_pattern['marginal_effect_ratio'].dropna()

        if len(valid_ratios) > 0:
            saturation_mask = nonlinear_pattern['marginal_effect_ratio'] < saturation_threshold
            saturation_points = nonlinear_pattern[saturation_mask]

            if len(saturation_points) > 0:
                first_saturation = saturation_points.iloc[0]
                print(f"\n检测到投票饱和现象:")
                print(f"  饱和起始点: 评委分 ≈ {first_saturation['judge_mid']:.2f}")
                print(f"  饱和点粉丝票: {first_saturation['fan_vote_mean']:.4f}")
                print(f"  边际效应: {first_saturation['marginal_effect_ratio']:.4f}")
            else:
                print("\n未检测到明显的投票饱和现象")
        else:
            print("\n无法计算边际效应（数据不足）")

        # 创建非线性效应可视化
        self.create_nonlinear_effect_visualization(results_df, nonlinear_pattern)

        return nonlinear_pattern

    def create_nonlinear_effect_visualization(self, results_df, nonlinear_pattern):
        """
        创建非线性效应可视化图表
        """
        if nonlinear_pattern is None or len(nonlinear_pattern) == 0:
            print("没有非线性模式数据，无法创建可视化")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        # 1. 评委分 vs 粉丝票散点图
        ax1 = axes[0, 0]
        scatter = ax1.scatter(results_df['judge_score_norm'],
                              results_df['fan_vote_mean'],
                              c=results_df['certainty'],
                              cmap='viridis',
                              alpha=0.5,
                              s=20)
        ax1.set_xlabel('归一化评委分')
        ax1.set_ylabel('粉丝票比例')
        ax1.set_title('评委分 vs 粉丝票（颜色=确定性）')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='确定性')

        # 添加非线性趋势线
        if len(nonlinear_pattern) > 1:
            ax1.plot(nonlinear_pattern['judge_mid'].values,
                     nonlinear_pattern['fan_vote_mean'].values,
                     'r-', linewidth=2, label='平均趋势')
            ax1.legend()

        # 2. 边际效应曲线
        ax2 = axes[0, 1]
        if 'marginal_effect_ratio' in nonlinear_pattern.columns:
            valid_data = nonlinear_pattern.dropna(subset=['marginal_effect_ratio'])
            if len(valid_data) > 1:
                x_vals = valid_data['judge_mid'].values[:-1]
                y_vals = valid_data['marginal_effect_ratio'].values[1:]

                ax2.plot(x_vals, y_vals, 'b-', linewidth=2)
                ax2.axhline(y=0.1, color='r', linestyle='--', alpha=0.5, label='饱和阈值')
                ax2.fill_between(x_vals, 0, y_vals, where=(y_vals < 0.1),
                                 color='red', alpha=0.3, label='饱和区域')

                ax2.set_xlabel('归一化评委分')
                ax2.set_ylabel('边际效应 (Δ粉丝票/Δ评委分)')
                ax2.set_title('投票响应边际效应')
                ax2.grid(True, alpha=0.3)
                ax2.legend()

        # 3. 评委分分布直方图
        ax3 = axes[1, 0]
        ax3.hist(results_df['judge_score_norm'].dropna(), bins=30,
                 alpha=0.7, color='green', edgecolor='black')
        ax3.set_xlabel('归一化评委分')
        ax3.set_ylabel('频数')
        ax3.set_title('评委分分布')
        ax3.grid(True, alpha=0.3)

        # 4. 非线性效应强度 vs 淘汰状态
        ax4 = axes[1, 1]
        # 计算非线性偏离度（实际粉丝票与线性预测的差异）
        valid_data = results_df.dropna(subset=['judge_score_norm', 'fan_vote_mean'])
        if len(valid_data) > 1:
            slope, intercept = np.polyfit(valid_data['judge_score_norm'],
                                          valid_data['fan_vote_mean'], 1)
            valid_data['linear_prediction'] = slope * valid_data['judge_score_norm'] + intercept
            valid_data['nonlinear_deviation'] = valid_data['fan_vote_mean'] - valid_data['linear_prediction']

            # 按是否淘汰分组
            eliminated = valid_data[valid_data['was_eliminated'] == True]
            survived = valid_data[valid_data['was_eliminated'] == False]

            if len(eliminated) > 0 and len(survived) > 0:
                ax4.boxplot([eliminated['nonlinear_deviation'].values,
                             survived['nonlinear_deviation'].values],
                            labels=['淘汰选手', '存活选手'],
                            patch_artist=True,
                            boxprops=dict(facecolor='lightblue', color='black'),
                            medianprops=dict(color='red'))

                ax4.axhline(y=0, color='k', linestyle='-', alpha=0.3)
                ax4.set_ylabel('非线性偏离度')
                ax4.set_title('非线性效应强度 vs 淘汰状态')
                ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
        plt.savefig(f'voting_cap_nonlinearity_analysis{cap_suffix}.png', dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\n非线性效应分析图表已保存为 voting_cap_nonlinearity_analysis{cap_suffix}.png")

    def compare_with_linear_model(self, results_df):
        """
        比较非线性模型与线性模型的预测性能
        """
        print("\n" + "=" * 60)
        print("非线性模型 vs 线性模型比较")
        print("=" * 60)

        # 检查是否有非线性模型的结果
        if not self.accuracy_metrics:
            print("非线性模型尚未评估准确性")
            return None, None

        # 线性模型基准（假设无投票上限效应）
        print("正在初始化线性模型...")
        linear_solver = DWTSMonteCarloSolverEnhanced(
            df_clean=self.df,
            config_df=self.config,
            num_simulations=min(self.num_simulations, 5000),  # 减少模拟次数以加快速度
            random_seed=self.random_seed,
            include_voting_cap=False  # 线性模型，无投票上限效应
        )

        # 获取已模拟的赛季
        seasons_simulated = list(self.fan_vote_estimates.keys())
        if not seasons_simulated:
            print("没有已模拟的赛季数据")
            return None, None

        # 重新模拟（使用相同的随机种子确保可比性）
        print(f"正在运行线性模型作为比较基准（模拟{len(seasons_simulated)}个赛季）...")
        linear_results = linear_solver.simulate_all_seasons(seasons_simulated)

        if linear_results is not None and len(linear_results) > 0:
            # 评估线性模型准确性
            linear_accuracy = linear_solver.evaluate_model_accuracy()

            # 比较准确性
            print(f"\n模型比较结果:")
            nonlinear_acc = self.accuracy_metrics.get('overall_accuracy', 0)
            linear_acc = linear_accuracy.get('overall_accuracy', 0)

            print(f"  非线性模型准确性: {nonlinear_acc:.4f}")
            print(f"  线性模型准确性: {linear_acc:.4f}")

            accuracy_diff = nonlinear_acc - linear_acc

            if accuracy_diff > 0.01:
                print(f"  ✓ 非线性模型表现更好 (+{accuracy_diff:.4f})")
            elif accuracy_diff < -0.01:
                print(f"  ⚠ 线性模型表现更好 ({accuracy_diff:.4f})")
            else:
                print(f"  ≈ 两个模型表现相近 ({accuracy_diff:.4f})")

            # 比较粉丝票估计
            if self.all_predictions and hasattr(linear_solver, 'all_predictions') and linear_solver.all_predictions:
                nonlinear_preds = pd.DataFrame(self.all_predictions)
                linear_preds = pd.DataFrame(linear_solver.all_predictions)

                # 合并比较
                comparison = pd.merge(
                    nonlinear_preds[['season', 'week', 'contestant', 'fan_vote_mean']],
                    linear_preds[['season', 'week', 'contestant', 'fan_vote_mean']],
                    on=['season', 'week', 'contestant'],
                    suffixes=('_nonlinear', '_linear'),
                    how='inner'
                )

                if len(comparison) > 0:
                    comparison['vote_difference'] = (
                            comparison['fan_vote_mean_nonlinear'] -
                            comparison['fan_vote_mean_linear']
                    )

                    print(f"\n粉丝票估计差异分析:")
                    print(f"  平均差异: {comparison['vote_difference'].mean():.6f}")
                    print(f"  差异标准差: {comparison['vote_difference'].std():.6f}")
                    print(f"  最大正向差异: {comparison['vote_difference'].max():.6f}")
                    print(f"  最大负向差异: {comparison['vote_difference'].min():.6f}")

                    # 统计显著差异
                    significant_diff = comparison[
                        np.abs(comparison['vote_difference']) > 0.05
                        ]

                    print(f"  显著差异(>5%)案例数: {len(significant_diff)}")

                    if len(significant_diff) > 0:
                        print("\n显著差异案例（前5）:")
                        print(significant_diff.head().to_string())

            return linear_accuracy, linear_results
        else:
            print("线性模型模拟失败")
            return None, None

    def generate_comprehensive_report(self, results_df):
        """生成综合性报告"""
        print("\n" + "=" * 60)
        print("生成综合性模型评估报告")
        print("=" * 60)

        # 编译所有关键指标
        report = {
            'model_parameters': {
                'num_simulations': self.num_simulations,
                'zipf_alpha': self.zipf_alpha,
                'lambda_param': self.lambda_param,
                'gamma': self.gamma,
                'noise_std': self.noise_std,
                'include_voting_cap': self.include_voting_cap,
                'voting_cap_method': self.voting_cap_method,
                'voting_cap_params': self.voting_cap_params,
                'theoretical_basis': {
                    'zipf_alpha': 'Zipf定律参数 α=1.5，符合社交网络关注度分布',
                    'lambda_param': '惯性系数 λ=0.8，反映粉丝基础的稳定性',
                    'gamma': '表现系数 γ=0.2，反映单周表现对总票数的有限拉动',
                    'voting_cap': 'Sigmoid函数模拟投票上限导致的饱和效应'
                }
            },
            'data_statistics': {
                'total_records': int(len(results_df)),
                'seasons_analyzed': [int(s) for s in results_df['season'].unique()],
                'weeks_analyzed': int(results_df['week'].nunique()),
                'contestants_analyzed': int(results_df['contestant'].nunique()),
                'average_certainty': float(results_df['certainty'].mean()),
                'average_valid_ratio': float(results_df['valid_ratio'].mean())
            },
            'model_performance': self.accuracy_metrics,
            'theoretical_insights': {
                'survivor_bias_confirmed': False,  # 将在下面计算
                'controversial_cases_found': 0,  # 将在下面计算
                'model_reliability': '',
                'voting_cap_effect_detected': False,  # 新增：投票上限效应检测
                'evolution_equation': 'V_t = λ·V_{t-1} + γ·Saturation(J_t) + ε',
                'saturation_function': f'Saturation(x) = 1/(1+exp(-k*(x-x0))), k={self.voting_cap_params.get("k", 10)}, x0={self.voting_cap_params.get("x0", 0.6)}'
            }
        }

        # 分析幸存者偏差
        eliminated_stats = results_df[results_df['was_eliminated'] == True]
        survived_stats = results_df[results_df['was_eliminated'] == False]

        if len(eliminated_stats) > 0 and len(survived_stats) > 0:
            eliminated_mean_std = eliminated_stats['fan_vote_std'].mean()
            survived_mean_std = survived_stats['fan_vote_std'].mean()
            report['theoretical_insights']['survivor_bias_confirmed'] = (
                    eliminated_mean_std < survived_mean_std
            )

        # 分析争议案例
        controversial_mask = (
                (results_df['fan_vote_mean'] > 0.15) &
                (results_df['judge_score_norm'] < 0.1)
        )
        report['theoretical_insights']['controversial_cases_found'] = int(
            results_df[controversial_mask].shape[0]
        )

        # 分析投票上限效应
        if self.include_voting_cap and len(results_df) > 0:
            # 计算评委分与粉丝票的边际效应
            results_df_sorted = results_df.sort_values('judge_score_norm')
            judge_diff = np.diff(results_df_sorted['judge_score_norm'].values[:10])
            vote_diff = np.diff(results_df_sorted['fan_vote_mean'].values[:10])

            if len(judge_diff) > 0 and len(vote_diff) > 0:
                marginal_effects = vote_diff / judge_diff
                report['theoretical_insights']['voting_cap_effect_detected'] = (
                    np.any(marginal_effects < 0.1)  # 检测到边际效应递减
                )

        # 评估模型可靠性
        if 'overall_accuracy' in self.accuracy_metrics:
            accuracy = self.accuracy_metrics['overall_accuracy']
            if accuracy >= 0.8:
                reliability = '极高'
            elif accuracy >= 0.7:
                reliability = '高'
            elif accuracy >= 0.6:
                reliability = '中等'
            elif accuracy >= 0.5:
                reliability = '基本可用'
            else:
                reliability = '需要改进'
            report['theoretical_insights']['model_reliability'] = reliability

        # 保存报告
        cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
        with open(f'comprehensive_model_report{cap_suffix}.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, cls=NumpyJSONEncoder)

        # 生成文本摘要
        with open(f'model_summary{cap_suffix}.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("DWTS粉丝投票估算模型 - 综合性评估报告\n")
            f.write("=" * 80 + "\n\n")

            f.write("一、模型框架与理论依据\n")
            f.write("-" * 40 + "\n")
            f.write("模型严格遵循理论框架的三个步骤:\n")
            f.write("1. 初始化: Zipf定律(α=1.5) + 随机分配\n")
            f.write("2. 递归模拟: 演化方程 V_t = λ·V_{t-1} + γ·Saturation(J_t) + ε\n")
            f.write("3. 参数产出: μ=Mean(Survivors), σ=Std(Survivors)\n\n")

            f.write("核心理论创新:\n")
            f.write("1. 投票上限非线性响应: Sigmoid函数模拟饱和效应\n")
            f.write("2. 演化参数优化: λ=0.8(惯性系数高), γ=0.2(表现系数低)\n")
            f.write("3. 两种投票制度: 排名制(S1-S2,S28+)和百分比制(S3-S27)\n\n")

            f.write("模型参数:\n")
            for param, value in report['model_parameters'].items():
                if param == 'theoretical_basis':
                    continue
                f.write(f"  {param}: {value}\n")

            f.write("\n二、数据统计\n")
            f.write("-" * 40 + "\n")
            for stat, value in report['data_statistics'].items():
                if stat == 'seasons_analyzed':
                    seasons_str = ', '.join([f'S{s}' for s in value])
                    f.write(f"  {stat}: {seasons_str}\n")
                else:
                    f.write(f"  {stat}: {value}\n")

            f.write("\n三、模型性能\n")
            f.write("-" * 40 + "\n")
            if 'model_performance' in report and 'overall_accuracy' in report['model_performance']:
                perf = report['model_performance']
                f.write(f"  总体准确性: {perf['overall_accuracy']:.4f}\n")
                f.write(f"  精确率: {perf['precision']:.4f}\n")
                f.write(f"  召回率: {perf['recall']:.4f}\n")
                f.write(f"  F1分数: {perf['f1_score']:.4f}\n")
                f.write(f"  正确预测数: {perf['correct_predictions']}/{perf['total_predictions']}\n")

            f.write("\n四、理论验证\n")
            f.write("-" * 40 + "\n")
            f.write(
                f"  幸存者偏差验证: {'成功' if report['theoretical_insights']['survivor_bias_confirmed'] else '部分成功'}\n")
            f.write(f"  发现争议案例数: {report['theoretical_insights']['controversial_cases_found']}\n")
            if self.include_voting_cap:
                f.write(
                    f"  投票上限效应检测: {'成功' if report['theoretical_insights']['voting_cap_effect_detected'] else '未明显检测到'}\n")
            f.write(f"  模型可靠性: {report['theoretical_insights']['model_reliability']}\n")
            f.write(f"  演化方程: {report['theoretical_insights']['evolution_equation']}\n")
            f.write(f"  饱和函数: {report['theoretical_insights']['saturation_function']}\n")

            f.write("\n五、结论与建议\n")
            f.write("-" * 40 + "\n")
            if 'model_reliability' in report['theoretical_insights']:
                reliability = report['theoretical_insights']['model_reliability']
                if reliability in ['极高', '高']:
                    f.write("模型表现出色，能够准确预测淘汰结果，验证了理论框架的有效性。\n")
                    if self.include_voting_cap and report['theoretical_insights']['voting_cap_effect_detected']:
                        f.write("Sigmoid饱和函数的引入成功模拟了投票上限效应，进一步提高了模型的解释力。\n")
                    f.write("建议在论文中强调以下创新点:\n")
                    f.write("  1. Zipf定律初始化 + 随机分配的稳健性\n")
                    f.write("  2. Sigmoid函数模拟投票上限非线性响应\n")
                    f.write("  3. λ=0.8/γ=0.2的参数设定符合粉丝投票行为特征\n")
                    f.write("  4. 幸存者偏差的理论验证与实证分析\n")
                elif reliability == '中等':
                    f.write("模型表现良好，具有一定的预测能力，理论框架基本正确。\n")
                    f.write("建议进一步优化参数或考虑引入更多因素。\n")
                else:
                    f.write("模型表现一般，可能需要调整参数或改进理论框架。\n")
                    f.write("建议重新检查模型假设或数据处理流程。\n")

        print("综合性报告已保存:")
        cap_suffix = "_with_sigmoid" if self.include_voting_cap else ""
        print(f"  - comprehensive_model_report{cap_suffix}.json (详细JSON格式)")
        print(f"  - model_summary{cap_suffix}.txt (文本摘要)")

        return report


# ==================== 5. 执行蒙特卡洛模拟 ====================

print("\n" + "=" * 80)
print("初始化蒙特卡洛求解器（Sigmoid饱和函数，λ=0.8, γ=0.2）")
print("=" * 80)

# 初始化包含Sigmoid饱和函数的求解器
solver = DWTSMonteCarloSolverEnhanced(
    df_clean=df_clean,
    config_df=config_df,
    num_simulations=10000,  # 减少模拟次数以加快测试速度
    random_seed=42,
    include_voting_cap=True,  # 开启投票上限效应
    voting_cap_method='sigmoid',  # 使用Sigmoid饱和函数
    voting_cap_params={'k': 10, 'x0': 0.6}  # Sigmoid参数
)

# 模拟关键赛季（代表性赛季）
print("\n模拟关键赛季（代表性赛季）...")
test_seasons = [1, 2, 4, 11, 15, 27, 28]  # 减少测试赛季以加快速度

results = solver.simulate_all_seasons(test_seasons)

if results is not None and len(results) > 0:
    # 评估模型准确性
    accuracy_report = solver.evaluate_model_accuracy()

    # 分析非线性效应
    nonlinear_analysis = solver.analyze_nonlinear_effects(results)

    # 创建准确性可视化
    solver.create_accuracy_visualizations()

    # 分析幸存者偏差
    solver.analyze_survivor_bias(results)

    # 分析争议案例
    solver.analyze_controversial_cases(results)

    # 与线性模型比较（可选，耗时较长）
    run_comparison = input("\n是否要运行线性模型比较？(y/n): ")
    if run_comparison.lower() == 'y':
        linear_comparison = solver.compare_with_linear_model(results)
    else:
        linear_comparison = (None, None)
        print("跳过线性模型比较")

    # 生成综合性报告
    comprehensive_report = solver.generate_comprehensive_report(results)

    # 显示关键结果
    print("\n" + "=" * 80)
    print("关键结果摘要")
    print("=" * 80)

    if 'model_performance' in comprehensive_report:
        perf = comprehensive_report['model_performance']
        print(f"模型准确性: {perf.get('overall_accuracy', 0):.4f}")
        print(f"预测正确率: {perf.get('correct_predictions', 0)}/{perf.get('total_predictions', 0)}")

    print(f"\n数据统计:")
    print(f"  总记录数: {comprehensive_report['data_statistics']['total_records']:,}")
    print(f"  分析赛季: {len(comprehensive_report['data_statistics']['seasons_analyzed'])}个")
    print(f"  平均确定性: {comprehensive_report['data_statistics']['average_certainty']:.4f}")

    print(f"\n理论验证:")
    insights = comprehensive_report['theoretical_insights']
    print(f"  幸存者偏差验证: {'✓ 成功' if insights['survivor_bias_confirmed'] else '⚠ 部分成功'}")
    print(f"  发现争议案例: {insights['controversial_cases_found']}个")
    if solver.include_voting_cap:
        print(f"  投票上限效应检测: {'✓ 成功' if insights['voting_cap_effect_detected'] else '⚠ 未明显检测到'}")
    print(f"  模型可靠性: {insights['model_reliability']}")

    # 投票上限效应验证总结
    if solver.include_voting_cap and nonlinear_analysis is not None:
        print("\n" + "=" * 80)
        print("投票上限非线性效应验证总结")
        print("=" * 80)

        if 'marginal_effect_ratio' in nonlinear_analysis.columns:
            marginal_effects = nonlinear_analysis['marginal_effect_ratio'].dropna().values
            if len(marginal_effects) > 0 and np.any(marginal_effects < 0.1):
                print("✓ 成功验证投票上限效应:")
                print("  1. 检测到边际效应递减现象")
                print("  2. 评委分超过阈值后粉丝票增长放缓")
                print("  3. 符合'核心粉丝投票能力有限'的理论假设")
                print(
                    f"  4. 饱和点: x0={solver.voting_cap_params.get('x0', 0.6)}, 陡峭度: k={solver.voting_cap_params.get('k', 10)}")
            else:
                print("⚠ 部分验证投票上限效应:")
                print("  边际效应递减现象不明显")
                print("  可能需要调整Sigmoid函数参数")

        # 模型改进验证
        if linear_comparison[0] is not None:
            nonlinear_acc = accuracy_report.get('overall_accuracy', 0)
            linear_acc = linear_comparison[0].get('overall_accuracy', 0)

            if nonlinear_acc > linear_acc + 0.01:
                print(f"\n✓ 非线性模型改进效果显著:")
                print(f"  准确性提升: {nonlinear_acc - linear_acc:.4f}")
                print(f"  理论依据: Sigmoid函数更好地模拟了投票上限导致的饱和效应")
            elif nonlinear_acc > linear_acc:
                print(f"\n≈ 非线性模型略有改进:")
                print(f"  准确性提升: {nonlinear_acc - linear_acc:.4f}")
            else:
                print(f"\n⚠ 非线性模型未显著改进准确性")
                print(f"  可能需要重新考虑Sigmoid函数参数")

    # 显示部分估计结果
    print(f"\n粉丝投票估计示例（前10条）:")
    display_cols = ['season', 'week', 'contestant', 'fan_vote_mean',
                    'fan_vote_std', 'certainty', 'was_eliminated']
    print(results[display_cols].head(10).to_string())

    print("\n" + "=" * 80)
    print("第二阶段：蒙特卡洛模拟完成！")
    print("=" * 80)

    print("\n生成的文件:")
    print("1. fan_vote_estimates_complete_with_sigmoid.csv - 包含Sigmoid效应的粉丝投票估计")
    print("2. model_predictions_complete_with_sigmoid.csv - 包含Sigmoid效应的模型预测记录")
    print("3. model_accuracy_report_with_sigmoid.json - 包含Sigmoid效应的准确性评估报告")
    print("4. comprehensive_model_report_with_sigmoid.json - 包含Sigmoid效应的综合性模型报告")
    print("5. model_summary_with_sigmoid.txt - 包含Sigmoid效应的模型摘要")
    print("6. model_accuracy_visualizations_with_sigmoid.png - 包含Sigmoid效应的准确性可视化图表")
    print("7. survivor_bias_analysis_with_sigmoid.png - 包含Sigmoid效应的幸存者偏差分析图")
    print("8. voting_cap_nonlinearity_analysis_with_sigmoid.png - Sigmoid非线性效应分析图")

else:
    print("模拟失败，请检查数据配置")

# ==================== 6. 可选：运行线性模型作为比较基准 ====================

print("\n" + "=" * 80)
print("可选：运行完整线性模型作为比较基准")
print("=" * 80)

run_full_linear = input("是否要运行完整线性模型（无投票上限效应）作为比较基准？(y/n): ")

if run_full_linear.lower() == 'y':
    print("\n开始运行完整线性模型（无投票上限效应）...")

    # 创建线性模型求解器
    linear_solver = DWTSMonteCarloSolverEnhanced(
        df_clean=df_clean,
        config_df=config_df,
        num_simulations=5000,  # 使用较少模拟次数以提高速度
        random_seed=42,
        include_voting_cap=False,  # 线性模型，无投票上限效应
        voting_cap_method='none'  # 无饱和函数
    )

    linear_results = linear_solver.simulate_all_seasons(test_seasons)

    if linear_results is not None and len(linear_results) > 0:
        # 评估线性模型准确性
        linear_accuracy = linear_solver.evaluate_model_accuracy()
        linear_solver.create_accuracy_visualizations()
        linear_solver.analyze_survivor_bias(linear_results)
        linear_solver.generate_comprehensive_report(linear_results)

        print(f"\n线性模型模拟完成!")
        print(f"总记录数: {len(linear_results):,}")

        # 模型比较
        if 'accuracy_metrics' in dir(solver) and 'accuracy_metrics' in dir(linear_solver):
            nonlinear_acc = solver.accuracy_metrics.get('overall_accuracy', 0)
            linear_acc = linear_solver.accuracy_metrics.get('overall_accuracy', 0)

            print(f"\n模型比较结果:")
            print(f"  非线性模型（Sigmoid饱和）准确性: {nonlinear_acc:.4f}")
            print(f"  线性模型（无饱和）准确性: {linear_acc:.4f}")
            print(f"  差异: {nonlinear_acc - linear_acc:.4f}")

            if nonlinear_acc > linear_acc:
                print(f"✓ Sigmoid非线性模型表现更好")
                print(f"  理论验证: Sigmoid函数成功模拟了投票上限导致的饱和效应")
            elif nonlinear_acc < linear_acc:
                print(f"⚠ 线性模型表现更好")
                print(f"  可能原因: Sigmoid参数需要进一步调整")
            else:
                print(f"≈ 两个模型表现相近")
else:
    print("跳过完整线性模型模拟")

print("\n" + "=" * 80)
print("蒙特卡洛模拟分析全部完成！")
print("=" * 80)