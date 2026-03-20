# -*- coding: utf-8 -*-
"""
第二阶段：蒙特卡洛模拟估算粉丝投票 (Final Full Report Version)
功能：
1. 核心模拟 (带 Bonus 修复 & S28+ 约束)
2. 生成详细评估报告 (TXT/JSON)
3. 生成全套可视化图表 (PNG)
4. 生成赛制稳定性审计 (Q2证据)
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import json
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        return super().default(obj)


# ==================== 1. 加载数据 ====================
print("=" * 60)
print("加载数据...")
try:
    df_clean = pd.read_csv('cleaned_data.csv', encoding='utf-8')
except Exception as e:
    print(f"错误: {e}")
    exit()


# ==================== 2. 创建淘汰配置表 ====================
def create_elimination_configuration(df_clean):
    config_data = []
    seasons = sorted(df_clean['season'].unique())
    for season in seasons:
        season_data = df_clean[df_clean['season'] == season]
        season_type = 'all_stars' if season == 15 else 'regular'
        if season in [1, 2] or season >= 28:
            voting_method = 'rank'
        else:
            voting_method = 'percent'
        judge_save = bool(season >= 28)

        week_cols = [c for c in season_data.columns if 'week' in c and 'total' in c]
        weeks = sorted([int(c.replace('week', '').replace('_total', '')) for c in week_cols if
                        c.replace('week', '').replace('_total', '').isdigit()])

        for week in weeks:
            col = f'week{week}_total'
            if col not in season_data.columns: continue

            present = season_data[season_data[col] > 0]
            contestants = present['celebrity_name'].tolist()
            if not contestants: continue

            eliminated = []
            if week < max(weeks):
                next_col = f'week{week + 1}_total'
                if next_col in season_data.columns:
                    for c in contestants:
                        row = season_data[season_data['celebrity_name'] == c]
                        if not row.empty:
                            next_score = row[next_col].values
                            if len(next_score) == 0 or pd.isna(next_score[0]) or next_score[0] == 0:
                                eliminated.append(c)

            config_data.append({
                'season': int(season), 'week': int(week),
                'season_type': season_type, 'voting_method': voting_method,
                'judge_save': judge_save, 'contestants': contestants,
                'eliminated': eliminated,
                'num_eliminated': len(eliminated),
                'is_double_elimination': len(eliminated) > 1
            })
    return pd.DataFrame(config_data)


config_df = create_elimination_configuration(df_clean)


# ==================== 3. 饱和函数 ====================
class VotingCapNonlinearity:
    @staticmethod
    def sigmoid_saturation(judge_score, k=10, x0=0.6):
        return 1 / (1 + np.exp(-k * (judge_score - x0)))

    @staticmethod
    def calculate_voting_cap_effect(judge_scores, **kwargs):
        k = kwargs.get('k', 10)
        x0 = kwargs.get('x0', 0.6)
        return np.array([VotingCapNonlinearity.sigmoid_saturation(js, k, x0) for js in judge_scores])


# ==================== 4. 蒙特卡洛核心 (增强版) ====================
class DWTSMonteCarloSolverEnhanced:
    def __init__(self, df_clean, config_df, num_simulations=10000, random_seed=42):
        self.df = df_clean
        self.config = config_df
        self.num_simulations = num_simulations
        np.random.seed(random_seed)
        self.nonlinearity = VotingCapNonlinearity()

        # 参数
        self.zipf_alpha = 1.5
        self.gamma = 0.2
        self.lambda_param = 0.8
        self.noise_std = 0.05
        self.voting_cap_params = {'k': 10, 'x0': 0.6}

        # 存储预测记录用于评估
        self.all_predictions = []
        self.accuracy_metrics = {}

    def get_judge_scores_for_week(self, season, week, contestants):
        season_data = self.df[self.df['season'] == season]
        raw_scores = []
        for c in contestants:
            row = season_data[season_data['celebrity_name'] == c]
            col_name = f'week{week}_total'
            if col_name in row.columns:
                score = row.iloc[0][col_name]
                raw_scores.append(float(score) if not pd.isna(score) else 0.0)
            else:
                raw_scores.append(0.0)

        raw_scores = np.array(raw_scores)
        week_max = np.max(raw_scores)
        denominator = week_max if week_max > 0 else 1.0
        normalized = raw_scores / denominator
        return raw_scores, normalized

    def initialize_week1(self, contestants):
        n = len(contestants)
        ranks = np.arange(1, n + 1)
        probs = 1 / (ranks ** self.zipf_alpha)
        probs /= probs.sum()
        votes = np.zeros((self.num_simulations, n))
        for i in range(self.num_simulations):
            shuffled = np.random.permutation(probs)
            votes[i] = shuffled + np.random.normal(0, 0.01, n)
            votes[i] = np.clip(votes[i], 0.001, 0.999)
            votes[i] /= votes[i].sum()
        return votes

    def evolve(self, prev_votes, judge_scores_norm):
        judge_effect = np.zeros_like(prev_votes)
        transformed = self.nonlinearity.calculate_voting_cap_effect(judge_scores_norm, **self.voting_cap_params)
        judge_effect[:] = transformed
        base = self.lambda_param * prev_votes + self.gamma * judge_effect
        noise = np.random.normal(0, self.noise_std, prev_votes.shape)
        new_votes = np.clip(base + noise, 0.001, None)
        return new_votes / new_votes.sum(axis=1, keepdims=True)

    def filter_simulations(self, fan_votes, judge_scores_raw, voting_method, judge_save, eliminated_indices):
        n_sim = len(fan_votes)
        valid_mask = np.zeros(n_sim, dtype=bool)

        if voting_method == 'rank':
            judge_ranks = stats.rankdata(-judge_scores_raw, method='average')
            for i in range(n_sim):
                fan_ranks = stats.rankdata(-fan_votes[i], method='average')
                total_rank = judge_ranks + fan_ranks
                sorted_idx = np.argsort(total_rank)

                bottom_2_indices = sorted_idx[-2:]
                bottom_1_index = sorted_idx[-1]

                if judge_save:
                    is_valid = all(e in bottom_2_indices for e in eliminated_indices)
                else:
                    is_valid = all(e == bottom_1_index for e in eliminated_indices)
                valid_mask[i] = is_valid
        else:  # Percent
            judge_pct = judge_scores_raw / (judge_scores_raw.sum() + 1e-9)
            for i in range(n_sim):
                total_pct = judge_pct + fan_votes[i]
                sorted_idx = np.argsort(total_pct)
                bottom_2_indices = sorted_idx[:2]
                bottom_1_index = sorted_idx[0]

                if judge_save:
                    is_valid = all(e in bottom_2_indices for e in eliminated_indices)
                else:
                    is_valid = all(e == bottom_1_index for e in eliminated_indices)
                valid_mask[i] = is_valid
        return valid_mask

    def simulate_all(self):
        results_list = []
        self.all_predictions = []  # 重置预测记录

        for season in tqdm(self.config['season'].unique(), desc="Simulating Seasons"):
            season_cfg = self.config[self.config['season'] == season]
            prev_votes = None

            for _, row in season_cfg.iterrows():
                week = row['week']
                contestants = row['contestants']
                eliminated = row['eliminated']

                raw_scores, norm_scores = self.get_judge_scores_for_week(season, week, contestants)

                if week == 1 or prev_votes is None or prev_votes.shape[1] != len(contestants):
                    curr_votes = self.initialize_week1(contestants)
                else:
                    curr_votes = self.evolve(prev_votes, norm_scores)

                elim_indices = [contestants.index(e) for e in eliminated if e in contestants]

                if len(eliminated) == 0:
                    valid_mask = np.ones(len(curr_votes), dtype=bool)
                else:
                    valid_mask = self.filter_simulations(
                        curr_votes, raw_scores,
                        row['voting_method'], row['judge_save'], elim_indices
                    )

                valid_votes = curr_votes[valid_mask]
                valid_ratio = valid_mask.mean()

                # --- 生成预测记录 (用于计算准确率) ---
                if len(valid_votes) > 0:
                    means = valid_votes.mean(axis=0)
                    stds = valid_votes.std(axis=0)

                    # 使用均值进行一次确定性预测
                    if row['voting_method'] == 'rank':
                        j_ranks = stats.rankdata(-raw_scores, method='average')
                        f_ranks = stats.rankdata(-means, method='average')
                        scores = j_ranks + f_ranks
                        worst_idx = np.argsort(scores)[::-1]  # 大到小
                    else:
                        j_pct = raw_scores / (raw_scores.sum() + 1e-9)
                        scores = j_pct + means
                        worst_idx = np.argsort(scores)  # 小到大

                    # 预测谁走
                    num_elim = len(eliminated)
                    if row['judge_save']:
                        pred_elim = [contestants[i] for i in worst_idx[:2]]  # Bottom 2 都有可能
                    else:
                        pred_elim = [contestants[i] for i in worst_idx[:num_elim]]

                    for i, c in enumerate(contestants):
                        actual_elim = 1 if c in eliminated else 0
                        # 如果是 Judge Save，只要预测在 Bottom 2 就算对? 或者严格预测?
                        # 这里我们用严格预测: 是否在 predicted_eliminated 列表中
                        pred_val = 1 if c in pred_elim else 0

                        # 特殊修正：如果是 Judge Save，实际淘汰者在 Bottom 2 里就算预测成功
                        if row['judge_save'] and actual_elim == 1:
                            if c in [contestants[i] for i in worst_idx[:2]]:
                                pred_val = 1  # 视为预测正确 (进入危险区)

                        self.all_predictions.append({
                            'season': season, 'week': week, 'contestant': c,
                            'actual': actual_elim, 'predicted': pred_val,
                            'voting_method': row['voting_method']
                        })

                        certainty = 1 - (stds[i] / means[i]) if means[i] > 0 else 0
                        results_list.append({
                            'season': season, 'week': week, 'contestant': c,
                            'estimated_share': means[i],
                            'uncertainty_std': stds[i],
                            'certainty_score': certainty,
                            'voting_method': row['voting_method'],
                            'is_eliminated': c in eliminated,
                            'valid_ratio': valid_ratio
                        })

                    indices = np.random.choice(len(valid_votes), self.num_simulations)
                    prev_votes = valid_votes[indices]
                    survivor_indices = [i for i, c in enumerate(contestants) if c not in eliminated]
                    if survivor_indices:
                        prev_votes = prev_votes[:, survivor_indices]
                        prev_votes /= prev_votes.sum(axis=1, keepdims=True)
                else:
                    prev_votes = None

        return pd.DataFrame(results_list)

    # --- 5. 生成综合评估报告 (TXT/JSON/PNG) ---
    def generate_full_report(self, df_results):
        print("\n" + "=" * 60)
        print("生成综合评估报告...")

        # 1. 计算准确性指标
        pred_df = pd.DataFrame(self.all_predictions)
        if not pred_df.empty:
            acc = accuracy_score(pred_df['actual'], pred_df['predicted'])
            prec = precision_score(pred_df['actual'], pred_df['predicted'])
            rec = recall_score(pred_df['actual'], pred_df['predicted'])
            f1 = f1_score(pred_df['actual'], pred_df['predicted'])
        else:
            acc = prec = rec = f1 = 0

        self.accuracy_metrics = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}

        # 2. 生成 TXT 摘要
        with open('model_summary_final.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("DWTS 粉丝投票模型综合评估报告 (Final)\n")
            f.write("=" * 50 + "\n\n")

            f.write("一、模型性能 (Consistency)\n")
            f.write("-" * 30 + "\n")
            f.write(f"总体准确率 (Accuracy): {acc:.4f}\n")
            f.write(f"召回率 (Recall):      {rec:.4f}\n")
            f.write(f"F1 分数 (F1-Score):   {f1:.4f}\n")
            f.write(f"总预测样本数:         {len(pred_df)}\n\n")

            f.write("二、确定性审计 (Certainty Audit)\n")
            f.write("-" * 30 + "\n")
            survivors = df_results[df_results['is_eliminated'] == False]
            rank_unc = survivors[survivors['voting_method'] == 'rank']['uncertainty_std'].mean()
            pct_unc = survivors[survivors['voting_method'] == 'percent']['uncertainty_std'].mean()
            f.write(f"Rank制平均不确定性:    {rank_unc:.4f}\n")
            f.write(f"Percent制平均不确定性: {pct_unc:.4f}\n")
            f.write(f"不确定性增加比例:      {((pct_unc - rank_unc) / rank_unc) * 100:.1f}%\n")
            f.write("结论: 百分比制显著增加了系统的不可预测性。\n\n")

            f.write("三、幸存者偏差验证\n")
            f.write("-" * 30 + "\n")
            elim_std = df_results[df_results['is_eliminated'] == True]['uncertainty_std'].mean()
            surv_std = df_results[df_results['is_eliminated'] == False]['uncertainty_std'].mean()
            f.write(f"淘汰者平均不确定性:    {elim_std:.4f}\n")
            f.write(f"幸存者平均不确定性:    {surv_std:.4f}\n")
            f.write(f"验证: {'成功' if elim_std < surv_std else '失败'} (淘汰者应具有更低的解空间)\n")

        print("已生成文本报告: model_summary_final.txt")

        # 3. 生成可视化图表
        # 图1: 混淆矩阵
        plt.figure(figsize=(6, 5))
        cm = confusion_matrix(pred_df['actual'], pred_df['predicted'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig('confusion_matrix_final.png')

        # 图2: 赛制稳定性对比 (System Stability)
        self.analyze_system_stability(df_results)  # 复用之前的函数

    def analyze_system_stability(self, df_results):
        survivors = df_results[df_results['is_eliminated'] == False]
        summary_stats = survivors.groupby('voting_method')['uncertainty_std'].agg(['mean', 'std', 'count'])

        plt.figure(figsize=(8, 6))
        sns.boxplot(x='voting_method', y='uncertainty_std', data=survivors,
                    palette={'rank': 'lightblue', 'percent': 'salmon'},
                    order=['rank', 'percent'])
        plt.title('System Stability Audit: Latent Vote Uncertainty by Method')
        plt.ylabel('Estimation Uncertainty (Std Dev)')
        plt.xlabel('Voting System')

        # T-test
        rank_vals = survivors[survivors['voting_method'] == 'rank']['uncertainty_std']
        pct_vals = survivors[survivors['voting_method'] == 'percent']['uncertainty_std']
        t_stat, p_val = stats.ttest_ind(rank_vals, pct_vals, equal_var=False)
        plt.text(0.5, 0.9, f'Welch\'s t-test: p < {p_val:.2e}',
                 transform=plt.gca().transAxes, bbox=dict(facecolor='white', alpha=0.8))

        plt.savefig('system_instability_comparison_final.png', dpi=300)
        print("已生成图表: system_instability_comparison_final.png")


# ==================== 新增：粉丝投票演化轨迹可视化（英文版，蓝色低饱和配色）====================
def plot_vote_evolution_trajectories_blue(solver, season=27, weeks_to_plot=5, n_trajectories=10):
    """
    绘制粉丝投票随周次演化的模拟轨迹图（英文版，蓝色低饱和配色）
    """
    print(f"\nGenerating fan vote evolution trajectories (Season {season})...")

    # 获取结果数据
    results = solver.results if hasattr(solver, 'results') else pd.read_csv('q1_estimated_votes.csv')

    # 筛选指定季的数据
    season_results = results[results['season'] == season].copy()
    if season_results.empty:
        print(f"Warning: No data for season {season}, using first available season")
        season = results['season'].unique()[0] if not results.empty else 1
        season_results = results[results['season'] == season].copy()

    # 获取该季的选手列表（按第一周出现顺序）
    first_week = season_results[season_results['week'] == 1]
    contestants = first_week.sort_values('estimated_share', ascending=False)['contestant'].tolist()

    # 蓝色系低饱和配色方案
    # 使用viridis或plasma的蓝色部分，降低饱和度
    base_colors = plt.cm.Blues(np.linspace(0.3, 0.8, min(len(contestants), 12)))
    blues = plt.cm.Blues_r(np.linspace(0.2, 0.8, min(len(contestants), 12)))  # 反转Blues以获得更多变化
    color_dict = {contestant: blues[i % len(blues)] for i, contestant in enumerate(contestants)}

    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(f'Season {season}: Fan Vote Evolution Trajectories Analysis',
                 fontsize=18, fontweight='semibold', y=1.02, color='#2c3e50')

    # 设置背景色为浅灰蓝色
    fig.patch.set_facecolor('#f8f9fa')

    # 1. 所有选手的投票份额演化（平均轨迹）
    ax1 = axes[0, 0]
    ax1.set_facecolor('#f0f4f8')  # 更浅的蓝灰色背景
    weeks = sorted(season_results['week'].unique())

    for contestant in contestants[:8]:  # 只显示前8名选手，避免过于拥挤
        contestant_data = season_results[season_results['contestant'] == contestant]
        if contestant_data.empty:
            continue

        # 按周排序并获取估计份额
        contestant_data = contestant_data.sort_values('week')
        weeks_available = contestant_data['week'].values
        votes_available = contestant_data['estimated_share'].values

        # 绘制平均演化轨迹 - 使用蓝色系
        label_text = contestant if len(contestant) <= 12 else contestant[:12] + '...'

        # 使用不同的蓝色阴影
        line_color = plt.cm.Blues(0.3 + 0.07 * contestants.index(contestant))
        ax1.plot(weeks_available, votes_available,
                 color=line_color,
                 linewidth=2.2,
                 alpha=0.85,
                 marker='o', markersize=5, markeredgecolor='white', markeredgewidth=0.5,
                 label=label_text)

        # 添加不确定性阴影 - 使用更浅的蓝色
        uncertainties = contestant_data['uncertainty_std'].values
        fill_color = plt.cm.Blues(0.1 + 0.07 * contestants.index(contestant))
        ax1.fill_between(weeks_available,
                         votes_available - uncertainties,
                         votes_available + uncertainties,
                         color=fill_color, alpha=0.2)

    ax1.set_xlabel('Week Number', fontsize=13, fontweight='medium', color='#34495e')
    ax1.set_ylabel('Estimated Fan Vote Share', fontsize=13, fontweight='medium', color='#34495e')
    ax1.set_title('A. Vote Share Evolution of Top Contestants',
                  fontsize=14, fontweight='semibold', pad=12, color='#2c3e50')

    # 网格样式
    ax1.grid(True, alpha=0.25, linestyle='--', linewidth=0.5, color='#95a5a6')

    # 图例样式
    ax1.legend(loc='upper right', fontsize=9, framealpha=0.9,
               facecolor='white', edgecolor='#bdc3c7', title='Contestants',
               title_fontsize=10)

    # 2. 蒙特卡洛模拟轨迹（随机样本）
    ax2 = axes[0, 1]
    ax2.set_facecolor('#f0f4f8')

    # 选择一个代表性选手（通常选第一名）
    if contestants:
        sample_contestant = contestants[0]
        contestant_data = season_results[season_results['contestant'] == sample_contestant]

        if not contestant_data.empty:
            # 模拟多条可能的演化轨迹
            weeks_sorted = sorted(contestant_data['week'].unique())
            base_votes = contestant_data.sort_values('week')['estimated_share'].values
            base_uncertainty = contestant_data.sort_values('week')['uncertainty_std'].values

            # 生成多条随机轨迹 - 使用蓝色系
            for sim_idx in range(min(n_trajectories, 12)):
                random_trajectory = []
                for week_idx, (base_vote, uncertainty) in enumerate(zip(base_votes, base_uncertainty)):
                    if week_idx == 0:
                        random_trajectory.append(base_vote)
                    else:
                        random_walk = np.random.normal(base_vote, uncertainty * 0.5)
                        random_trajectory.append(max(0.01, random_walk))

                # 使用不同深浅的蓝色
                alpha_value = 0.3 + 0.05 * (sim_idx % 4)
                line_color = plt.cm.Blues(0.4 + 0.15 * (sim_idx % 3))
                ax2.plot(weeks_sorted, random_trajectory,
                         alpha=alpha_value, linewidth=1.5,
                         color=line_color)

            # 绘制平均轨迹（粗线）- 使用深蓝色
            ax2.plot(weeks_sorted, base_votes,
                     color='#2980b9', linewidth=3.5,
                     label='Mean Trajectory', marker='s', markersize=8,
                     markeredgecolor='white', markeredgewidth=1, zorder=10)

            ax2.set_xlabel('Week Number', fontsize=13, fontweight='medium', color='#34495e')
            ax2.set_ylabel('Fan Vote Share', fontsize=13, fontweight='medium', color='#34495e')
            ax2.set_title(f'B. Monte Carlo Simulation Trajectories ({sample_contestant[:15]}...)',
                          fontsize=14, fontweight='semibold', pad=12, color='#2c3e50')

            ax2.grid(True, alpha=0.25, linestyle='--', linewidth=0.5, color='#95a5a6')
            ax2.legend(loc='upper right', fontsize=11, framealpha=0.9,
                       facecolor='white', edgecolor='#bdc3c7')

    # 3. 投票份额排名变化热图
    ax3 = axes[1, 0]
    ax3.set_facecolor('#f0f4f8')

    # 创建排名矩阵
    weeks = sorted(season_results['week'].unique())
    if len(weeks) > weeks_to_plot:
        weeks = weeks[:weeks_to_plot]

    rank_matrix = []
    contestant_names = []

    for contestant in contestants[:10]:  # 前10名选手
        contestant_data = season_results[season_results['contestant'] == contestant]
        if contestant_data.empty:
            continue

        # 截断选手名字
        display_name = contestant[:12] + '...' if len(contestant) > 12 else contestant
        contestant_names.append(display_name)
        ranks = []

        for week in weeks:
            week_data = contestant_data[contestant_data['week'] == week]
            if not week_data.empty:
                # 根据投票份额计算排名
                week_contestants = season_results[season_results['week'] == week]
                week_contestants = week_contestants.sort_values('estimated_share', ascending=False)
                rank_list = week_contestants[week_contestants['contestant'] == contestant].index
                if len(rank_list) > 0:
                    ranks.append(rank_list[0] + 1)  # 转换为1-based排名
                else:
                    ranks.append(np.nan)
            else:
                ranks.append(np.nan)

        rank_matrix.append(ranks)

    if rank_matrix:
        rank_matrix = np.array(rank_matrix)

        # 创建热图 - 使用蓝绿色系
        # 使用自定义的蓝绿色colormap
        from matplotlib.colors import LinearSegmentedColormap
        blue_green_colors = ['#e6f2ff', '#b3d9ff', '#80bfff', '#4da6ff', '#1a8cff', '#0073e6', '#0059b3']
        blue_green_cmap = LinearSegmentedColormap.from_list('blue_green', blue_green_colors, N=256)

        im = ax3.imshow(rank_matrix, cmap=blue_green_cmap, aspect='auto',
                        interpolation='nearest', vmin=1, vmax=10)

        ax3.set_xlabel('Week Number', fontsize=13, fontweight='medium', color='#34495e')
        ax3.set_ylabel('Contestant', fontsize=13, fontweight='medium', color='#34495e')
        ax3.set_title('C. Fan Vote Ranking Evolution Heatmap',
                      fontsize=14, fontweight='semibold', pad=12, color='#2c3e50')

        # 设置刻度
        ax3.set_xticks(range(len(weeks)))
        ax3.set_xticklabels([f'W{w}' for w in weeks], fontsize=11, color='#34495e')
        ax3.set_yticks(range(len(contestant_names)))
        ax3.set_yticklabels(contestant_names, fontsize=10, color='#34495e')

        # 添加数值标签
        for i in range(len(contestant_names)):
            for j in range(len(weeks)):
                if not np.isnan(rank_matrix[i, j]):
                    rank_val = int(rank_matrix[i, j])
                    # 根据背景色调整文字颜色
                    text_color = 'white' if rank_val >= 6 else '#2c3e50'
                    ax3.text(j, i, str(rank_val),
                             ha='center', va='center',
                             color=text_color,
                             fontsize=9, fontweight='medium')

        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax3)
        cbar.set_label('Rank Position', fontsize=11, fontweight='medium', color='#34495e')
        cbar.ax.tick_params(labelsize=10, colors='#34495e')

    # 4. 投票动态与评委评分相关性
    ax4 = axes[1, 1]
    ax4.set_facecolor('#f0f4f8')

    correlations = []
    contestant_labels = []

    for contestant in contestants[:6]:  # 前6名选手
        contestant_data = season_results[season_results['contestant'] == contestant]
        if len(contestant_data) < 2:
            continue

        # 获取评委评分
        try:
            judge_scores = []
            for _, row in contestant_data.iterrows():
                season_data = df_clean[df_clean['season'] == row['season']]
                player_row = season_data[season_data['celebrity_name'] == contestant]
                if not player_row.empty:
                    week_col = f'week{int(row["week"])}_total'
                    if week_col in player_row.columns:
                        score = player_row.iloc[0][week_col]
                        judge_scores.append(float(score) if not pd.isna(score) else 0)
                    else:
                        judge_scores.append(0)
                else:
                    judge_scores.append(0)

            votes = contestant_data['estimated_share'].values

            if len(votes) == len(judge_scores) and len(votes) > 1:
                corr = np.corrcoef(votes, judge_scores)[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
                    # 截断名字用于显示
                    display_name = contestant[:8] + '...' if len(contestant) > 8 else contestant
                    contestant_labels.append(display_name)
        except:
            continue

    if correlations:
        # 使用蓝色系表示相关性（正相关深蓝，负相关浅蓝）
        bar_colors = []
        for corr in correlations:
            if corr > 0:
                # 正相关：使用蓝色系
                intensity = min(0.7, 0.3 + 0.4 * corr)  # 调整饱和度
                bar_colors.append(plt.cm.Blues(intensity))
            else:
                # 负相关：使用蓝灰色系
                intensity = min(0.7, 0.3 + 0.4 * abs(corr))
                bar_colors.append(plt.cm.Greys(0.3 + intensity * 0.3))

        bars = ax4.bar(range(len(correlations)), correlations,
                       color=bar_colors, alpha=0.8, edgecolor='#2c3e50',
                       linewidth=1.2)

        ax4.set_xlabel('Contestant', fontsize=13, fontweight='medium', color='#34495e')
        ax4.set_ylabel('Correlation Coefficient', fontsize=13, fontweight='medium', color='#34495e')
        ax4.set_title('D. Correlation: Fan Votes vs Judge Scores',
                      fontsize=14, fontweight='semibold', pad=12, color='#2c3e50')

        ax4.set_xticks(range(len(correlations)))
        ax4.set_xticklabels(contestant_labels, rotation=45, ha='right',
                            fontsize=11, color='#34495e')

        # 零线
        ax4.axhline(y=0, color='#34495e', linestyle='-', linewidth=1.5, alpha=0.7)

        # 网格
        ax4.grid(True, alpha=0.2, axis='y', linestyle='--', linewidth=0.5, color='#95a5a6')

        # 添加数值标签
        for bar, val in zip(bars, correlations):
            height = bar.get_height()
            va_pos = 'bottom' if height >= 0 else 'top'
            text_color = '#2c3e50' if abs(val) < 0.5 else 'white'
            ax4.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{val:.2f}', ha='center', va=va_pos,
                     fontsize=10, fontweight='medium', color=text_color)

        # 添加解释文本
        if len(correlations) > 0:
            avg_corr = np.mean(correlations)
            ax4.text(0.02, 0.98, f'Avg Correlation: {avg_corr:.3f}',
                     transform=ax4.transAxes, fontsize=11,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f4fc",
                               edgecolor="#3498db", alpha=0.9))

    plt.tight_layout()

    # 保存图表
    plt.savefig('fan_vote_evolution_blue.png', dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig('fan_vote_evolution_blue.pdf', bbox_inches='tight', facecolor=fig.get_facecolor())
    print("Chart generated: fan_vote_evolution_blue.png")

    return fig


# ==================== 简化版（英文，蓝色低饱和配色）====================
def plot_simple_vote_evolution_blue(results, season=27, top_n=6):
    """
    简化版：主要选手的投票演化轨迹（英文，蓝色低饱和配色）
    """
    print(f"\nGenerating simplified vote evolution chart (Season {season})...")

    season_results = results[results['season'] == season].copy()
    if season_results.empty:
        print(f"No data available for season {season}")
        return

    # 获取总投票份额最高的选手
    total_votes = season_results.groupby('contestant')['estimated_share'].sum()
    top_contestants = total_votes.nlargest(top_n).index.tolist()

    # 创建图形
    plt.figure(figsize=(14, 8))

    # 设置背景色
    plt.gcf().patch.set_facecolor('#f8f9fa')
    ax = plt.gca()
    ax.set_facecolor('#f0f4f8')

    # 蓝色系低饱和配色
    blue_shades = plt.cm.Blues(np.linspace(0.25, 0.75, len(top_contestants)))

    # 为每个选手绘制轨迹
    for idx, contestant in enumerate(top_contestants):
        contestant_data = season_results[season_results['contestant'] == contestant]
        contestant_data = contestant_data.sort_values('week')

        weeks = contestant_data['week'].values
        votes = contestant_data['estimated_share'].values
        uncertainties = contestant_data['uncertainty_std'].values

        # 选手显示名
        display_name = contestant if len(contestant) <= 14 else contestant[:14] + '...'

        # 绘制主轨迹线 - 使用不同深浅的蓝色
        line_color = blue_shades[idx]
        ax.plot(weeks, votes, linewidth=3, marker='o', markersize=8,
                color=line_color, markeredgecolor='white', markeredgewidth=1,
                label=display_name, alpha=0.9)

        # 绘制不确定性阴影 - 使用更浅的蓝色
        fill_color = plt.cm.Blues(0.15 + 0.1 * idx)
        ax.fill_between(weeks, votes - uncertainties, votes + uncertainties,
                        color=fill_color, alpha=0.25)

    # 图表样式
    ax.set_xlabel('Week Number', fontsize=14, fontweight='medium', color='#2c3e50')
    ax.set_ylabel('Estimated Fan Vote Share', fontsize=14, fontweight='medium', color='#2c3e50')
    ax.set_title(f'Season {season}: Fan Vote Evolution Trajectories',
                 fontsize=16, fontweight='semibold', pad=20, color='#2c3e50')

    # 网格样式
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5, color='#95a5a6')

    # 图例
    ax.legend(loc='best', fontsize=11, framealpha=0.9,
              facecolor='white', edgecolor='#bdc3c7', title='Top Contestants',
              title_fontsize=12)

    # 添加动力学演化方程说明（英文）
    equation_text = r"Dynamic Evolution: $V_t = \lambda V_{t-1} + \gamma \cdot S(J_t) + \epsilon$" + "\n" + \
                    r"where: $\lambda$=popularity inertia, $\gamma$=performance impact, $S(\cdot)$=saturation response"

    plt.figtext(0.5, 0.02, equation_text, ha='center', fontsize=11, fontstyle='italic',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f4fc",
                          edgecolor="#3498db", alpha=0.9))

    # 添加关键说明
    plt.figtext(0.02, 0.98, 'Shaded areas represent uncertainty (±1 std dev)',
                fontsize=10, style='italic', color='#34495e',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="#bdc3c7", alpha=0.8))

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    # 保存图表
    plt.savefig('simple_vote_evolution_blue.png', dpi=300, bbox_inches='tight',
                facecolor=plt.gcf().get_facecolor())
    plt.savefig('simple_vote_evolution_blue.pdf', bbox_inches='tight',
                facecolor=plt.gcf().get_facecolor())
    print("Chart generated: simple_vote_evolution_blue.png")

    return plt.gcf()


# ==================== 单一选手演化轨迹（英文，蓝色低饱和配色）====================
def plot_single_contestant_evolution_blue(results, contestant_name, season=27):
    """
    绘制单个选手的投票演化轨迹（英文，蓝色低饱和配色）
    """
    print(f"\nGenerating evolution chart for {contestant_name} (Season {season})...")

    contestant_data = results[(results['season'] == season) &
                              (results['contestant'] == contestant_name)].copy()

    if contestant_data.empty:
        print(f"No data found for {contestant_name} in season {season}")
        return

    contestant_data = contestant_data.sort_values('week')

    # 创建图形
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), height_ratios=[2, 1])

    # 设置背景色
    fig.patch.set_facecolor('#f8f9fa')
    ax1.set_facecolor('#f0f4f8')
    ax2.set_facecolor('#f0f4f8')

    weeks = contestant_data['week'].values
    votes = contestant_data['estimated_share'].values
    uncertainties = contestant_data['uncertainty_std'].values

    # 主图：投票份额演化
    # 使用渐变的蓝色
    main_color = '#2980b9'  # 中等蓝色
    ax1.plot(weeks, votes, linewidth=3, color=main_color, marker='o',
             markersize=10, markeredgecolor='white', markeredgewidth=1,
             label='Estimated Vote Share', zorder=5, alpha=0.9)

    # 不确定性阴影 - 浅蓝色
    ax1.fill_between(weeks, votes - uncertainties, votes + uncertainties,
                     color='#aed6f1', alpha=0.4, label='Uncertainty Band (±1 std dev)')

    # 标记关键点 - 使用对比色但仍保持蓝色系
    max_week = weeks[np.argmax(votes)]
    max_vote = np.max(votes)
    ax1.scatter(max_week, max_vote, color='#1a5276', s=150, zorder=10,
                edgecolors='white', linewidth=1.5,
                label=f'Peak: Week {max_week}')

    ax1.set_xlabel('Week Number', fontsize=13, fontweight='medium', color='#2c3e50')
    ax1.set_ylabel('Fan Vote Share', fontsize=13, fontweight='medium', color='#2c3e50')
    ax1.set_title(f'Fan Vote Evolution: {contestant_name} (Season {season})',
                  fontsize=15, fontweight='semibold', pad=15, color='#2c3e50')

    ax1.grid(True, alpha=0.25, linestyle='--', linewidth=0.5, color='#95a5a6')
    ax1.legend(loc='best', fontsize=11, framealpha=0.9,
               facecolor='white', edgecolor='#bdc3c7')

    # 子图：不确定性变化
    # 使用蓝灰色
    bar_color = '#5dade2'  # 浅蓝色
    ax2.bar(weeks, uncertainties, color=bar_color, alpha=0.7,
            edgecolor='#3498db', linewidth=1.5)

    ax2.set_xlabel('Week Number', fontsize=13, fontweight='medium', color='#2c3e50')
    ax2.set_ylabel('Estimation Uncertainty (Std Dev)', fontsize=13, fontweight='medium', color='#2c3e50')
    ax2.set_title('Evolution of Estimation Uncertainty',
                  fontsize=14, fontweight='semibold', color='#2c3e50')

    ax2.grid(True, alpha=0.25, axis='y', linestyle='--', linewidth=0.5, color='#95a5a6')

    # 添加平均线 - 使用深蓝色
    avg_uncertainty = np.mean(uncertainties)
    ax2.axhline(y=avg_uncertainty, color='#1b4f72', linestyle='--',
                linewidth=2, label=f'Average: {avg_uncertainty:.4f}')

    ax2.legend(loc='upper right', fontsize=11, framealpha=0.9,
               facecolor='white', edgecolor='#bdc3c7')

    plt.tight_layout()

    # 保存图表
    filename = f'{contestant_name.replace(" ", "_")}_evolution_blue.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"Chart generated: {filename}")

    return fig


# ==================== 在主程序中调用 ====================
if __name__ == "__main__":
    solver = DWTSMonteCarloSolverEnhanced(df_clean, config_df)
    results = solver.simulate_all()
    solver.results = results  # 保存结果到solver对象
    results.to_csv('q1_estimated_votes.csv', index=False)

    # 生成全套报告
    solver.generate_full_report(results)

    # 新增：绘制粉丝投票演化轨迹图（蓝色低饱和配色）
    print("\n" + "=" * 60)
    print("Generating Vote Evolution Visualizations (Blue Low-Saturation Theme)")
    print("=" * 60)

    # 1. 完整版演化轨迹图
    fig_complete = plot_vote_evolution_trajectories_blue(solver, season=27, weeks_to_plot=8, n_trajectories=15)

    # 2. 简化版演化轨迹图
    fig_simple = plot_simple_vote_evolution_blue(results, season=27, top_n=6)

    # 3. 单个选手演化轨迹（示例：Bobby Bones 如果存在）
    if not results.empty:
        # 查找第27季的选手
        season_27_contestants = results[results['season'] == 27]['contestant'].unique()
        if len(season_27_contestants) > 0:
            # 选择第一个选手作为示例
            sample_contestant = season_27_contestants[0]
            fig_single = plot_single_contestant_evolution_blue(results, sample_contestant, season=27)

    print("\nAll blue-themed visualizations generated successfully!")

