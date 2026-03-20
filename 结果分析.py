# -*- coding: utf-8 -*-
"""
第三阶段：深度分析与结果解释
对蒙特卡洛模拟结果进行深入分析，提取关键洞察
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import json
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import statsmodels.api as sm
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 加载第二阶段结果 ====================

print("=" * 60)
print("加载第二阶段蒙特卡洛模拟结果")
print("=" * 60)

try:
    # 加载粉丝投票估计结果
    fan_vote_estimates = pd.read_csv('fan_vote_estimates_complete.csv', encoding='utf-8')
    model_predictions = pd.read_csv('model_predictions_complete.csv', encoding='utf-8')

    # 加载模型评估报告
    with open('comprehensive_model_report.json', 'r', encoding='utf-8') as f:
        model_report = json.load(f)

    print("数据加载完成:")
    print(f"- 粉丝投票估计: {fan_vote_estimates.shape}")
    print(f"- 模型预测: {model_predictions.shape}")
    print(f"- 模型准确性: {model_report['model_performance']['overall_accuracy']:.4f}")

except FileNotFoundError as e:
    print(f"文件未找到: {e}")
    print("请先运行第二阶段蒙特卡洛模拟")
    exit()


# ==================== 2. 粉丝投票模式分析 ====================

class FanVoteAnalyzer:
    """粉丝投票深度分析器"""

    def __init__(self, fan_vote_estimates, model_predictions, model_report):
        self.fan_votes = fan_vote_estimates
        self.predictions = model_predictions
        self.report = model_report

        # 创建合并数据集
        self.merged_data = self._prepare_merged_data()

    def _prepare_merged_data(self):
        """准备合并数据集"""
        # 添加选手类别（淘汰/存活）
        fan_votes_enhanced = self.fan_votes.copy()
        fan_votes_enhanced['performance_category'] = pd.cut(
            fan_votes_enhanced['fan_vote_mean'],
            bins=[0, 0.05, 0.1, 0.15, 0.25, 1.0],
            labels=['极低票(<5%)', '低票(5-10%)', '中票(10-15%)', '高票(15-25%)', '超高票(>25%)']
        )

        # 添加相对排名
        fan_votes_enhanced['relative_rank'] = fan_votes_enhanced.groupby(
            ['season', 'week']
        )['fan_vote_mean'].rank(ascending=False, method='dense')

        # 添加安全边际
        fan_votes_enhanced['safety_margin'] = fan_votes_enhanced.groupby(
            ['season', 'week']
        ).apply(lambda x: x['fan_vote_mean'] - x['fan_vote_mean'].min()).reset_index(level=[0, 1], drop=True)

        return fan_votes_enhanced

    def analyze_fan_vote_distribution(self):
        """分析粉丝投票分布特征"""
        print("\n" + "=" * 60)
        print("1. 粉丝投票分布特征分析")
        print("=" * 60)

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1.1 总体分布
        ax1 = axes[0, 0]
        ax1.hist(self.merged_data['fan_vote_mean'], bins=50, alpha=0.7,
                 color='skyblue', edgecolor='black', density=True)
        ax1.axvline(self.merged_data['fan_vote_mean'].mean(), color='red',
                    linestyle='--', label=f'均值={self.merged_data["fan_vote_mean"].mean():.3f}')
        ax1.set_xlabel('粉丝投票比例')
        ax1.set_ylabel('概率密度')
        ax1.set_title('粉丝投票总体分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 1.2 按投票制度分布
        ax2 = axes[0, 1]
        voting_methods = self.merged_data['voting_method'].unique()
        colors = {'rank': 'lightblue', 'percent': 'lightcoral'}

        for method in voting_methods:
            method_data = self.merged_data[self.merged_data['voting_method'] == method]
            ax2.hist(method_data['fan_vote_mean'], bins=30, alpha=0.5,
                     label=f'{method}制', color=colors.get(method, 'gray'), density=True)

        ax2.set_xlabel('粉丝投票比例')
        ax2.set_ylabel('概率密度')
        ax2.set_title('不同投票制度下的粉丝投票分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 1.3 按淘汰状态分布
        ax3 = axes[0, 2]
        survived = self.merged_data[self.merged_data['was_eliminated'] == False]
        eliminated = self.merged_data[self.merged_data['was_eliminated'] == True]

        ax3.hist(survived['fan_vote_mean'], bins=30, alpha=0.5,
                 label=f'存活 (n={len(survived)})', color='lightgreen', density=True)
        ax3.hist(eliminated['fan_vote_mean'], bins=30, alpha=0.5,
                 label=f'淘汰 (n={len(eliminated)})', color='lightcoral', density=True)

        ax3.set_xlabel('粉丝投票比例')
        ax3.set_ylabel('概率密度')
        ax3.set_title('淘汰状态与粉丝投票分布')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 1.4 粉丝投票 vs 评委分散点图
        ax4 = axes[1, 0]
        scatter = ax4.scatter(self.merged_data['judge_score_norm'],
                              self.merged_data['fan_vote_mean'],
                              c=self.merged_data['certainty'],
                              cmap='RdYlBu_r', alpha=0.6, s=20)
        ax4.set_xlabel('归一化评委分')
        ax4.set_ylabel('粉丝投票比例')
        ax4.set_title('粉丝投票 vs 评委分 (颜色=确定性)')
        plt.colorbar(scatter, ax=ax4, label='确定性')
        ax4.grid(True, alpha=0.3)

        # 1.5 按性能类别分布
        ax5 = axes[1, 1]
        performance_counts = self.merged_data['performance_category'].value_counts().sort_index()
        colors_cat = ['red', 'orange', 'yellow', 'lightgreen', 'green']
        bars = ax5.bar(range(len(performance_counts)), performance_counts.values,
                       color=colors_cat, edgecolor='black')
        ax5.set_xticks(range(len(performance_counts)))
        ax5.set_xticklabels(performance_counts.index, rotation=45, ha='right')
        ax5.set_ylabel('频数')
        ax5.set_title('粉丝投票性能类别分布')
        ax5.grid(True, alpha=0.3, axis='y')

        # 1.6 不确定性分布
        ax6 = axes[1, 2]
        ax6.hist(self.merged_data['certainty'], bins=50, alpha=0.7,
                 color='purple', edgecolor='black', density=True)
        ax6.axvline(self.merged_data['certainty'].mean(), color='red',
                    linestyle='--', label=f'均值={self.merged_data["certainty"].mean():.3f}')
        ax6.set_xlabel('确定性')
        ax6.set_ylabel('概率密度')
        ax6.set_title('模型确定性分布')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('fan_vote_distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 统计摘要
        print("\n粉丝投票统计摘要:")
        print(f"  均值: {self.merged_data['fan_vote_mean'].mean():.4f}")
        print(f"  标准差: {self.merged_data['fan_vote_mean'].std():.4f}")
        print(f"  中位数: {self.merged_data['fan_vote_mean'].median():.4f}")
        print(f"  最小值: {self.merged_data['fan_vote_mean'].min():.4f}")
        print(f"  最大值: {self.merged_data['fan_vote_mean'].max():.4f}")
        print(f"  偏度: {stats.skew(self.merged_data['fan_vote_mean'].dropna()):.4f}")
        print(f"  峰度: {stats.kurtosis(self.merged_data['fan_vote_mean'].dropna()):.4f}")

        print(f"\n确定性统计摘要:")
        print(f"  均值: {self.merged_data['certainty'].mean():.4f}")
        print(f"  标准差: {self.merged_data['certainty'].std():.4f}")
        print(f"  确定性>0.8的比例: {(self.merged_data['certainty'] > 0.8).mean():.2%}")
        print(f"  确定性<0.2的比例: {(self.merged_data['certainty'] < 0.2).mean():.2%}")

    def analyze_fan_vote_dynamics(self):
        """分析粉丝投票动态变化"""
        print("\n" + "=" * 60)
        print("2. 粉丝投票动态变化分析")
        print("=" * 60)

        # 选择代表性选手进行时间序列分析
        representative_contestants = self._select_representative_contestants()

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 2.1 粉丝投票时间序列（冠军案例）
        ax1 = axes[0, 0]
        champion_cases = representative_contestants['champions'].head(3)
        for _, contestant in champion_cases.iterrows():
            contestant_data = self.merged_data[
                (self.merged_data['contestant'] == contestant['contestant']) &
                (self.merged_data['season'] == contestant['season'])
                ].sort_values('week')

            if len(contestant_data) > 0:
                ax1.plot(contestant_data['week'], contestant_data['fan_vote_mean'],
                         'o-', linewidth=2, label=f"S{contestant['season']} {contestant['contestant']}")

        ax1.set_xlabel('周次')
        ax1.set_ylabel('粉丝投票比例')
        ax1.set_title('冠军选手粉丝投票时间序列')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)

        # 2.2 粉丝投票时间序列（争议案例）
        ax2 = axes[0, 1]
        controversial_cases = representative_contestants['controversial'].head(3)
        for _, contestant in controversial_cases.iterrows():
            contestant_data = self.merged_data[
                (self.merged_data['contestant'] == contestant['contestant']) &
                (self.merged_data['season'] == contestant['season'])
                ].sort_values('week')

            if len(contestant_data) > 0:
                ax2.plot(contestant_data['week'], contestant_data['fan_vote_mean'],
                         's--', linewidth=2, label=f"S{contestant['season']} {contestant['contestant']}")

        ax2.set_xlabel('周次')
        ax2.set_ylabel('粉丝投票比例')
        ax2.set_title('争议选手粉丝投票时间序列')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)

        # 2.3 粉丝投票与评委分相关性分析
        ax3 = axes[1, 0]
        # 按赛季计算相关性
        season_correlations = []
        for season in self.merged_data['season'].unique():
            season_data = self.merged_data[self.merged_data['season'] == season]
            if len(season_data) > 10:
                corr = season_data['judge_score_norm'].corr(season_data['fan_vote_mean'])
                if not np.isnan(corr):
                    season_correlations.append({'season': season, 'correlation': corr})

        if season_correlations:
            corr_df = pd.DataFrame(season_correlations)
            bars = ax3.bar(range(len(corr_df)), corr_df['correlation'],
                           color=np.where(corr_df['correlation'] > 0, 'lightblue', 'lightcoral'),
                           edgecolor='black')
            ax3.set_xticks(range(len(corr_df)))
            ax3.set_xticklabels([f'S{s}' for s in corr_df['season']], rotation=45)
            ax3.set_ylabel('相关系数')
            ax3.set_title('各赛季粉丝票与评委分相关性')
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax3.grid(True, alpha=0.3, axis='y')

        # 2.4 粉丝投票稳定性分析
        ax4 = axes[1, 1]
        # 计算每个选手的粉丝投票稳定性（标准差）
        contestant_stability = self.merged_data.groupby(['season', 'contestant']).agg({
            'fan_vote_mean': ['mean', 'std', 'count']
        }).reset_index()

        contestant_stability.columns = ['season', 'contestant', 'mean_vote', 'std_vote', 'weeks_count']
        contestant_stability['cv'] = contestant_stability['std_vote'] / contestant_stability['mean_vote']

        # 筛选至少有3周的选手
        stable_contestants = contestant_stability[contestant_stability['weeks_count'] >= 3]

        ax4.scatter(stable_contestants['mean_vote'], stable_contestants['cv'],
                    alpha=0.6, s=30, c='blue', edgecolor='black')
        ax4.set_xlabel('平均粉丝投票比例')
        ax4.set_ylabel('变异系数 (CV = σ/μ)')
        ax4.set_title('粉丝投票稳定性分析')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('fan_vote_dynamics_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 动态分析统计
        print("\n动态分析统计:")
        if season_correlations:
            corr_df = pd.DataFrame(season_correlations)
            print(f"  平均相关性: {corr_df['correlation'].mean():.4f}")
            print(f"  正相关赛季数: {(corr_df['correlation'] > 0).sum()}")
            print(f"  负相关赛季数: {(corr_df['correlation'] < 0).sum()}")

        print(f"\n稳定性分析:")
        print(f"  平均变异系数: {stable_contestants['cv'].mean():.4f}")
        print(f"  稳定性最好(CV最小)选手:")
        stable_sorted = stable_contestants.sort_values('cv').head(5)
        for _, row in stable_sorted.iterrows():
            print(f"    S{row['season']} {row['contestant']}: CV={row['cv']:.4f}")

    def _select_representative_contestants(self):
        """选择代表性选手"""
        # 按赛季和选手分组
        contestant_stats = self.merged_data.groupby(['season', 'contestant']).agg({
            'fan_vote_mean': ['mean', 'std', 'max'],
            'judge_score_norm': 'mean',
            'was_eliminated': 'max',
            'week': 'count'
        }).reset_index()

        contestant_stats.columns = ['season', 'contestant', 'mean_vote', 'std_vote',
                                    'max_vote', 'mean_judge', 'was_eliminated', 'weeks']

        # 冠军选手（高粉丝票、存活到最后）
        champions = contestant_stats[
            (contestant_stats['mean_vote'] > 0.15) &
            (contestant_stats['was_eliminated'] == False) &
            (contestant_stats['weeks'] >= 6)
            ].sort_values('mean_vote', ascending=False)

        # 争议选手（高粉丝票、低评委分）
        controversial = contestant_stats[
            (contestant_stats['mean_vote'] > 0.15) &
            (contestant_stats['mean_judge'] < 0.2)
            ].sort_values('mean_vote', ascending=False)

        # 早淘汰但高粉丝票选手
        early_exit_high_vote = contestant_stats[
            (contestant_stats['mean_vote'] > 0.1) &
            (contestant_stats['weeks'] <= 4)
            ].sort_values('mean_vote', ascending=False)

        return {
            'champions': champions,
            'controversial': controversial,
            'early_exit_high_vote': early_exit_high_vote
        }

    def analyze_voting_system_impact(self):
        """分析投票制度影响"""
        print("\n" + "=" * 60)
        print("3. 投票制度影响分析")
        print("=" * 60)

        # 准备数据
        rank_data = self.merged_data[self.merged_data['voting_method'] == 'rank']
        percent_data = self.merged_data[self.merged_data['voting_method'] == 'percent']

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 3.1 粉丝投票分布对比
        ax1 = axes[0, 0]
        ax1.hist(rank_data['fan_vote_mean'], bins=30, alpha=0.5,
                 label='排名制', color='lightblue', density=True)
        ax1.hist(percent_data['fan_vote_mean'], bins=30, alpha=0.5,
                 label='百分比制', color='lightcoral', density=True)
        ax1.set_xlabel('粉丝投票比例')
        ax1.set_ylabel('概率密度')
        ax1.set_title('不同投票制度的粉丝投票分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 3.2 不确定性对比
        ax2 = axes[0, 1]
        ax2.boxplot([rank_data['certainty'].values, percent_data['certainty'].values],
                    labels=['排名制', '百分比制'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightgreen', color='black'),
                    medianprops=dict(color='red'))
        ax2.set_ylabel('确定性')
        ax2.set_title('不同投票制度下的模型确定性')
        ax2.grid(True, alpha=0.3)

        # 3.3 粉丝票与评委分相关性对比
        ax3 = axes[0, 2]

        # 计算滑动相关性
        def calculate_moving_correlation(data, window=10):
            correlations = []
            for i in range(0, len(data) - window + 1, window):
                window_data = data.iloc[i:i + window]
                if len(window_data) >= 5:
                    corr = window_data['judge_score_norm'].corr(window_data['fan_vote_mean'])
                    if not np.isnan(corr):
                        correlations.append(corr)
            return correlations

        rank_corrs = calculate_moving_correlation(rank_data)
        percent_corrs = calculate_moving_correlation(percent_data)

        ax3.hist(rank_corrs, bins=20, alpha=0.5, label='排名制', color='lightblue', density=True)
        ax3.hist(percent_corrs, bins=20, alpha=0.5, label='百分比制', color='lightcoral', density=True)
        ax3.set_xlabel('粉丝票-评委分相关系数')
        ax3.set_ylabel('概率密度')
        ax3.set_title('粉丝票与评委分相关性分布')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 3.4 淘汰预测准确性对比
        ax4 = axes[1, 0]
        # 从预测数据中提取
        if hasattr(self, 'predictions'):
            pred_rank = self.predictions[self.predictions['voting_method'] == 'rank']
            pred_percent = self.predictions[self.predictions['voting_method'] == 'percent']

            accuracy_rank = accuracy_score(pred_rank['actual'], pred_rank['predicted'])
            accuracy_percent = accuracy_score(pred_percent['actual'], pred_percent['predicted'])

            bars = ax4.bar(['排名制', '百分比制'], [accuracy_rank, accuracy_percent],
                           color=['lightblue', 'lightcoral'], edgecolor='black')
            ax4.set_ylabel('预测准确性')
            ax4.set_title('不同投票制度的淘汰预测准确性')
            ax4.set_ylim(0, 1)
            ax4.grid(True, alpha=0.3, axis='y')

            # 添加数值标签
            for bar, acc in zip(bars, [accuracy_rank, accuracy_percent]):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                         f'{acc:.3f}', ha='center', va='bottom')

        # 3.5 有效样本比例对比
        ax5 = axes[1, 1]
        ax5.boxplot([rank_data['valid_ratio'].values, percent_data['valid_ratio'].values],
                    labels=['排名制', '百分比制'],
                    patch_artist=True,
                    boxprops=dict(facecolor='gold', color='black'),
                    medianprops=dict(color='red'))
        ax5.set_ylabel('有效样本比例')
        ax5.set_title('不同投票制度的有效样本比例')
        ax5.grid(True, alpha=0.3)

        # 3.6 投票制度对淘汰边缘选手的影响
        ax6 = axes[1, 2]
        # 分析淘汰边缘选手（粉丝票最低的25%）
        rank_bottom = rank_data[rank_data['fan_vote_mean'] <= rank_data['fan_vote_mean'].quantile(0.25)]
        percent_bottom = percent_data[percent_data['fan_vote_mean'] <= percent_data['fan_vote_mean'].quantile(0.25)]

        elimination_rate_rank = rank_bottom['was_eliminated'].mean()
        elimination_rate_percent = percent_bottom['was_eliminated'].mean()

        bars = ax6.bar(['排名制', '百分比制'], [elimination_rate_rank, elimination_rate_percent],
                       color=['lightblue', 'lightcoral'], edgecolor='black')
        ax6.set_ylabel('淘汰概率')
        ax6.set_title('淘汰边缘选手的淘汰概率')
        ax6.set_ylim(0, 1)
        ax6.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('voting_system_impact_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 投票制度影响统计
        print("\n投票制度影响统计:")
        print(f"排名制 (n={len(rank_data)}):")
        print(f"  平均粉丝票: {rank_data['fan_vote_mean'].mean():.4f}")
        print(f"  平均确定性: {rank_data['certainty'].mean():.4f}")
        print(f"  平均有效样本比例: {rank_data['valid_ratio'].mean():.4f}")

        print(f"\n百分比制 (n={len(percent_data)}):")
        print(f"  平均粉丝票: {percent_data['fan_vote_mean'].mean():.4f}")
        print(f"  平均确定性: {percent_data['certainty'].mean():.4f}")
        print(f"  平均有效样本比例: {percent_data['valid_ratio'].mean():.4f}")

        # 统计检验
        t_stat, p_value = stats.ttest_ind(
            rank_data['fan_vote_mean'].dropna(),
            percent_data['fan_vote_mean'].dropna(),
            equal_var=False
        )
        print(f"\n统计检验 (粉丝票均值差异):")
        print(f"  t统计量: {t_stat:.4f}")
        print(f"  p值: {p_value:.6f}")
        if p_value < 0.05:
            print(f"  结论: 两种投票制度的粉丝票均值有显著差异 (p < 0.05)")
        else:
            print(f"  结论: 两种投票制度的粉丝票均值无显著差异 (p >= 0.05)")

    def analyze_judge_save_impact(self):
        """分析评委拯救规则影响"""
        print("\n" + "=" * 60)
        print("4. 评委拯救规则影响分析")
        print("=" * 60)

        # 分离有评委拯救和无评委拯救的数据
        judge_save_data = self.merged_data[self.merged_data['judge_save'] == True]
        no_judge_save_data = self.merged_data[self.merged_data['judge_save'] == False]

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 4.1 不确定性对比
        ax1 = axes[0, 0]
        ax1.boxplot([no_judge_save_data['certainty'].values, judge_save_data['certainty'].values],
                    labels=['无评委拯救', '有评委拯救'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightblue', color='black'),
                    medianprops=dict(color='red'))
        ax1.set_ylabel('确定性')
        ax1.set_title('评委拯救规则对确定性的影响')
        ax1.grid(True, alpha=0.3)

        # 4.2 淘汰概率对比
        ax2 = axes[0, 1]
        elimination_rate_no = no_judge_save_data['was_eliminated'].mean()
        elimination_rate_yes = judge_save_data['was_eliminated'].mean()

        bars = ax2.bar(['无评委拯救', '有评委拯救'], [elimination_rate_no, elimination_rate_yes],
                       color=['lightblue', 'lightcoral'], edgecolor='black')
        ax2.set_ylabel('淘汰概率')
        ax2.set_title('评委拯救规则对淘汰概率的影响')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3, axis='y')

        # 4.3 有效样本比例对比
        ax3 = axes[0, 2]
        ax3.boxplot([no_judge_save_data['valid_ratio'].values, judge_save_data['valid_ratio'].values],
                    labels=['无评委拯救', '有评委拯救'],
                    patch_artist=True,
                    boxprops=dict(facecolor='lightgreen', color='black'),
                    medianprops=dict(color='red'))
        ax3.set_ylabel('有效样本比例')
        ax3.set_title('评委拯救规则对有效样本的影响')
        ax3.grid(True, alpha=0.3)

        # 4.4 粉丝票分布对比
        ax4 = axes[1, 0]
        ax4.hist(no_judge_save_data['fan_vote_mean'], bins=30, alpha=0.5,
                 label='无评委拯救', color='lightblue', density=True)
        ax4.hist(judge_save_data['fan_vote_mean'], bins=30, alpha=0.5,
                 label='有评委拯救', color='lightcoral', density=True)
        ax4.set_xlabel('粉丝投票比例')
        ax4.set_ylabel('概率密度')
        ax4.set_title('评委拯救规则下的粉丝投票分布')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        # 4.5 安全边际分布
        ax5 = axes[1, 1]
        ax5.hist(no_judge_save_data['safety_margin'], bins=30, alpha=0.5,
                 label='无评委拯救', color='lightblue', density=True)
        ax5.hist(judge_save_data['safety_margin'], bins=30, alpha=0.5,
                 label='有评委拯救', color='lightcoral', density=True)
        ax5.set_xlabel('安全边际 (与最低票差距)')
        ax5.set_ylabel('概率密度')
        ax5.set_title('评委拯救规则下的安全边际分布')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

        # 4.6 预测准确性对比
        ax6 = axes[1, 2]
        if hasattr(self, 'predictions'):
            pred_no = self.predictions[self.predictions['judge_save'] == False]
            pred_yes = self.predictions[self.predictions['judge_save'] == True]

            if len(pred_no) > 0 and len(pred_yes) > 0:
                accuracy_no = accuracy_score(pred_no['actual'], pred_no['predicted'])
                accuracy_yes = accuracy_score(pred_yes['actual'], pred_yes['predicted'])

                bars = ax6.bar(['无评委拯救', '有评委拯救'], [accuracy_no, accuracy_yes],
                               color=['lightblue', 'lightcoral'], edgecolor='black')
                ax6.set_ylabel('预测准确性')
                ax6.set_title('评委拯救规则对预测准确性的影响')
                ax6.set_ylim(0, 1)
                ax6.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('judge_save_impact_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 评委拯救规则影响统计
        print("\n评委拯救规则影响统计:")
        print(f"无评委拯救 (n={len(no_judge_save_data)}):")
        print(f"  平均确定性: {no_judge_save_data['certainty'].mean():.4f}")
        print(f"  平均淘汰概率: {no_judge_save_data['was_eliminated'].mean():.4f}")
        print(f"  平均安全边际: {no_judge_save_data['safety_margin'].mean():.4f}")

        print(f"\n有评委拯救 (n={len(judge_save_data)}):")
        print(f"  平均确定性: {judge_save_data['certainty'].mean():.4f}")
        print(f"  平均淘汰概率: {judge_save_data['was_eliminated'].mean():.4f}")
        print(f"  平均安全边际: {judge_save_data['safety_margin'].mean():.4f}")

        # 关键发现
        print(f"\n关键发现:")
        certainty_diff = judge_save_data['certainty'].mean() - no_judge_save_data['certainty'].mean()
        if certainty_diff > 0:
            print(f"  1. 评委拯救规则使模型确定性提高 {certainty_diff:.4f}")
        else:
            print(f"  1. 评委拯救规则使模型确定性降低 {abs(certainty_diff):.4f}")

        elimination_diff = judge_save_data['was_eliminated'].mean() - no_judge_save_data['was_eliminated'].mean()
        if elimination_diff > 0:
            print(f"  2. 评委拯救规则使淘汰概率提高 {elimination_diff:.4f}")
        else:
            print(f"  2. 评委拯救规则使淘汰概率降低 {abs(elimination_diff):.4f}")

    def analyze_seasonal_patterns(self):
        """分析季节性模式"""
        print("\n" + "=" * 60)
        print("5. 季节性模式分析")
        print("=" * 60)

        # 按赛季计算统计
        seasonal_stats = self.merged_data.groupby('season').agg({
            'fan_vote_mean': ['mean', 'std', 'skew', lambda x: stats.kurtosis(x.dropna())],
            'certainty': 'mean',
            'valid_ratio': 'mean',
            'was_eliminated': 'mean',
            'contestant': 'nunique'
        }).reset_index()

        seasonal_stats.columns = ['season', 'mean_vote', 'std_vote', 'skew_vote', 'kurtosis_vote',
                                  'mean_certainty', 'mean_valid_ratio', 'elimination_rate', 'num_contestants']

        fig, axes = plt.subplots(3, 3, figsize=(18, 15))

        # 5.1 平均粉丝票随赛季变化
        ax1 = axes[0, 0]
        ax1.plot(seasonal_stats['season'], seasonal_stats['mean_vote'], 'o-',
                 linewidth=2, color='blue', markersize=6)
        ax1.set_xlabel('赛季')
        ax1.set_ylabel('平均粉丝投票比例')
        ax1.set_title('平均粉丝票随赛季变化')
        ax1.grid(True, alpha=0.3)

        # 5.2 模型确定性随赛季变化
        ax2 = axes[0, 1]
        ax2.plot(seasonal_stats['season'], seasonal_stats['mean_certainty'], 's--',
                 linewidth=2, color='green', markersize=6)
        ax2.set_xlabel('赛季')
        ax2.set_ylabel('平均确定性')
        ax2.set_title('模型确定性随赛季变化')
        ax2.grid(True, alpha=0.3)

        # 5.3 淘汰率随赛季变化
        ax3 = axes[0, 2]
        ax3.plot(seasonal_stats['season'], seasonal_stats['elimination_rate'], 'd-.',
                 linewidth=2, color='red', markersize=6)
        ax3.set_xlabel('赛季')
        ax3.set_ylabel('淘汰率')
        ax3.set_title('淘汰率随赛季变化')
        ax3.grid(True, alpha=0.3)

        # 5.4 粉丝票偏度分析
        ax4 = axes[1, 0]
        scatter = ax4.scatter(seasonal_stats['season'], seasonal_stats['skew_vote'],
                              c=seasonal_stats['mean_vote'], cmap='RdYlBu', s=100, alpha=0.8)
        ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax4.set_xlabel('赛季')
        ax4.set_ylabel('粉丝票偏度')
        ax4.set_title('粉丝票分布偏度随赛季变化')
        plt.colorbar(scatter, ax=ax4, label='平均粉丝票')
        ax4.grid(True, alpha=0.3)

        # 5.5 粉丝票峰度分析
        ax5 = axes[1, 1]
        scatter = ax5.scatter(seasonal_stats['season'], seasonal_stats['kurtosis_vote'],
                              c=seasonal_stats['std_vote'], cmap='viridis', s=100, alpha=0.8)
        ax5.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax5.set_xlabel('赛季')
        ax5.set_ylabel('粉丝票峰度')
        ax5.set_title('粉丝票分布峰度随赛季变化')
        plt.colorbar(scatter, ax=ax5, label='粉丝票标准差')
        ax4.grid(True, alpha=0.3)

        # 5.6 有效样本比例随赛季变化
        ax6 = axes[1, 2]
        ax6.plot(seasonal_stats['season'], seasonal_stats['mean_valid_ratio'], '^-',
                 linewidth=2, color='purple', markersize=6)
        ax6.set_xlabel('赛季')
        ax6.set_ylabel('平均有效样本比例')
        ax6.set_title('有效样本比例随赛季变化')
        ax6.grid(True, alpha=0.3)

        # 5.7 相关性热图
        ax7 = axes[2, 0]
        correlation_matrix = seasonal_stats[['mean_vote', 'std_vote', 'skew_vote',
                                             'kurtosis_vote', 'mean_certainty',
                                             'elimination_rate', 'num_contestants']].corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, ax=ax7, square=True, cbar_kws={'shrink': 0.8})
        ax7.set_title('季节性指标相关性热图')

        # 5.8 主成分分析
        ax8 = axes[2, 1]
        # 选择数值特征进行PCA
        features = seasonal_stats[['mean_vote', 'std_vote', 'skew_vote',
                                   'kurtosis_vote', 'mean_certainty',
                                   'elimination_rate']].dropna()

        if len(features) >= 3:
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(features)

            scatter = ax8.scatter(pca_result[:, 0], pca_result[:, 1],
                                  c=seasonal_stats['season'].iloc[:len(pca_result)],
                                  cmap='rainbow', s=100, alpha=0.8)
            ax8.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
            ax8.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
            ax8.set_title('季节性模式PCA分析')
            plt.colorbar(scatter, ax=ax8, label='赛季')
            ax8.grid(True, alpha=0.3)

        # 5.9 赛季聚类分析
        ax9 = axes[2, 2]
        if len(features) >= 4:
            # 标准化特征
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            features_scaled = scaler.fit_transform(features)

            # 使用肘部法则确定最佳聚类数
            distortions = []
            K = range(1, min(10, len(features_scaled)))
            for k in K:
                kmeans = KMeans(n_clusters=k, random_state=42)
                kmeans.fit(features_scaled)
                distortions.append(kmeans.inertia_)

            ax9.plot(K, distortions, 'bo-', linewidth=2)
            ax9.set_xlabel('聚类数 k')
            ax9.set_ylabel('距离平方和')
            ax9.set_title('赛季聚类分析 (肘部法则)')
            ax9.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('seasonal_patterns_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 季节性模式分析
        print("\n季节性模式关键发现:")

        # 早期赛季 vs 后期赛季比较
        early_seasons = seasonal_stats[seasonal_stats['season'] <= 10]
        late_seasons = seasonal_stats[seasonal_stats['season'] >= 25]

        if len(early_seasons) > 0 and len(late_seasons) > 0:
            print(f"早期赛季 (S1-S10, n={len(early_seasons)}):")
            print(f"  平均粉丝票: {early_seasons['mean_vote'].mean():.4f}")
            print(f"  平均确定性: {early_seasons['mean_certainty'].mean():.4f}")
            print(f"  平均淘汰率: {early_seasons['elimination_rate'].mean():.4f}")

            print(f"\n后期赛季 (S25+, n={len(late_seasons)}):")
            print(f"  平均粉丝票: {late_seasons['mean_vote'].mean():.4f}")
            print(f"  平均确定性: {late_seasons['mean_certainty'].mean():.4f}")
            print(f"  平均淘汰率: {late_seasons['elimination_rate'].mean():.4f}")

            # 变化趋势
            vote_change = late_seasons['mean_vote'].mean() - early_seasons['mean_vote'].mean()
            certainty_change = late_seasons['mean_certainty'].mean() - early_seasons['mean_certainty'].mean()

            print(f"\n变化趋势:")
            if vote_change > 0:
                print(
                    f"  粉丝票增加: {vote_change:.4f} (+{(vote_change / early_seasons['mean_vote'].mean()) * 100:.1f}%)")
            else:
                print(f"  粉丝票减少: {abs(vote_change):.4f}")

            if certainty_change > 0:
                print(f"  确定性提高: {certainty_change:.4f}")
            else:
                print(f"  确定性降低: {abs(certainty_change):.4f}")

    def analyze_contestant_profiles(self):
        """分析选手档案与粉丝投票的关系"""
        print("\n" + "=" * 60)
        print("6. 选手档案与粉丝投票关系分析")
        print("=" * 60)

        # 注意：这里需要第一阶段的原始数据来获取选手特征
        # 假设我们有原始数据或从第一阶段加载

        try:
            # 尝试加载第一阶段的数据来获取选手特征
            features_df = pd.read_csv('score_features.csv', encoding='utf-8')
            cleaned_data = pd.read_csv('cleaned_data.csv', encoding='utf-8')

            # 合并数据
            contestant_features = features_df[['contestant_id', 'celebrity_name', 'season',
                                               'avg_score', 'std_score', 'improvement_slope',
                                               'num_weeks']].copy()

            # 从清洗数据中获取更多特征
            contestant_info = cleaned_data[['celebrity_name', 'season',
                                            'celebrity_age_during_season',
                                            'celebrity_industry', 'placement']].copy()

            # 合并特征
            contestant_features = contestant_features.merge(
                contestant_info,
                on=['celebrity_name', 'season'],
                how='left'
            )

            # 与粉丝投票数据合并
            fan_vote_summary = self.merged_data.groupby(['season', 'contestant']).agg({
                'fan_vote_mean': 'mean',
                'fan_vote_std': 'mean',
                'certainty': 'mean',
                'was_eliminated': 'max',
                'week': 'count'
            }).reset_index()

            merged_profiles = fan_vote_summary.merge(
                contestant_features,
                left_on=['season', 'contestant'],
                right_on=['season', 'celebrity_name'],
                how='inner'
            )

            if len(merged_profiles) > 10:
                fig, axes = plt.subplots(2, 3, figsize=(18, 12))

                # 6.1 年龄与粉丝投票关系
                ax1 = axes[0, 0]
                scatter = ax1.scatter(merged_profiles['celebrity_age_during_season'],
                                      merged_profiles['fan_vote_mean'],
                                      c=merged_profiles['certainty'], cmap='RdYlBu',
                                      alpha=0.7, s=50, edgecolor='black')
                ax1.set_xlabel('年龄')
                ax1.set_ylabel('平均粉丝投票比例')
                ax1.set_title('年龄与粉丝投票关系')
                plt.colorbar(scatter, ax=ax1, label='确定性')
                ax1.grid(True, alpha=0.3)

                # 6.2 评委分与粉丝投票关系
                ax2 = axes[0, 1]
                scatter = ax2.scatter(merged_profiles['avg_score'],
                                      merged_profiles['fan_vote_mean'],
                                      c=merged_profiles['was_eliminated'], cmap='RdYlBu_r',
                                      alpha=0.7, s=50, edgecolor='black')
                ax2.set_xlabel('平均评委分')
                ax2.set_ylabel('平均粉丝投票比例')
                ax2.set_title('评委分与粉丝投票关系')
                plt.colorbar(scatter, ax=ax2, label='是否淘汰')
                ax2.grid(True, alpha=0.3)

                # 6.3 进步趋势与粉丝投票关系
                ax3 = axes[0, 2]
                scatter = ax3.scatter(merged_profiles['improvement_slope'],
                                      merged_profiles['fan_vote_mean'],
                                      c=merged_profiles['placement'], cmap='viridis',
                                      alpha=0.7, s=50, edgecolor='black')
                ax3.set_xlabel('进步趋势斜率')
                ax3.set_ylabel('平均粉丝投票比例')
                ax3.set_title('进步趋势与粉丝投票关系')
                plt.colorbar(scatter, ax=ax3, label='最终排名')
                ax3.grid(True, alpha=0.3)

                # 6.4 职业分布与平均粉丝票
                ax4 = axes[1, 0]
                industry_stats = merged_profiles.groupby('celebrity_industry').agg({
                    'fan_vote_mean': 'mean',
                    'avg_score': 'mean',
                    'certainty': 'mean'
                }).reset_index().sort_values('fan_vote_mean', ascending=False).head(10)

                bars = ax4.bar(range(len(industry_stats)), industry_stats['fan_vote_mean'],
                               color=plt.cm.Set3(range(len(industry_stats))), edgecolor='black')
                ax4.set_xticks(range(len(industry_stats)))
                ax4.set_xticklabels(industry_stats['celebrity_industry'], rotation=45, ha='right')
                ax4.set_ylabel('平均粉丝投票比例')
                ax4.set_title('不同职业的平均粉丝票 (Top 10)')
                ax4.grid(True, alpha=0.3, axis='y')

                # 6.5 回归分析：粉丝票的影响因素
                ax5 = axes[1, 1]
                # 准备回归数据
                reg_data = merged_profiles[['fan_vote_mean', 'avg_score',
                                            'improvement_slope', 'celebrity_age_during_season']].dropna()

                if len(reg_data) > 20:
                    # 标准化
                    from sklearn.preprocessing import StandardScaler
                    scaler = StandardScaler()
                    X = scaler.fit_transform(reg_data[['avg_score', 'improvement_slope',
                                                       'celebrity_age_during_season']])
                    y = reg_data['fan_vote_mean']

                    # 多元线性回归
                    X_with_const = sm.add_constant(X)
                    model = sm.OLS(y, X_with_const).fit()

                    # 绘制系数图
                    coefficients = model.params[1:]  # 排除常数项
                    feature_names = ['平均评委分', '进步趋势', '年龄']

                    colors = ['green' if coef > 0 else 'red' for coef in coefficients]
                    bars_reg = ax5.bar(feature_names, coefficients, color=colors, edgecolor='black')
                    ax5.set_ylabel('回归系数')
                    ax5.set_title('粉丝投票影响因素的回归分析')
                    ax5.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
                    ax5.grid(True, alpha=0.3, axis='y')

                    # 添加p值星号
                    p_values = model.pvalues[1:]
                    for i, (bar, p_val) in enumerate(zip(bars_reg, p_values)):
                        height = bar.get_height()
                        if p_val < 0.001:
                            star = '***'
                        elif p_val < 0.01:
                            star = '**'
                        elif p_val < 0.05:
                            star = '*'
                        else:
                            star = 'ns'

                        ax5.text(bar.get_x() + bar.get_width() / 2.,
                                 height + (0.02 if height >= 0 else -0.02),
                                 star, ha='center', va='bottom' if height >= 0 else 'top',
                                 fontweight='bold')

                # 6.6 聚类分析：选手类型
                ax6 = axes[1, 2]
                # 使用K-means聚类
                clustering_features = merged_profiles[['fan_vote_mean', 'avg_score',
                                                       'improvement_slope']].dropna()

                if len(clustering_features) >= 10:
                    scaler = StandardScaler()
                    features_scaled = scaler.fit_transform(clustering_features)

                    # 使用3个聚类
                    kmeans = KMeans(n_clusters=3, random_state=42)
                    clusters = kmeans.fit_predict(features_scaled)

                    # 降维可视化
                    pca = PCA(n_components=2)
                    pca_result = pca.fit_transform(features_scaled)

                    scatter = ax6.scatter(pca_result[:, 0], pca_result[:, 1],
                                          c=clusters, cmap='tab10', s=50, alpha=0.7,
                                          edgecolor='black')
                    ax6.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)')
                    ax6.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)')
                    ax6.set_title('选手类型聚类分析 (K=3)')
                    ax6.grid(True, alpha=0.3)

                    # 分析聚类特征
                    clustering_features['cluster'] = clusters
                    cluster_stats = clustering_features.groupby('cluster').mean()

                    print("\n选手聚类分析:")
                    for cluster_id in sorted(cluster_stats.index):
                        stats_row = cluster_stats.loc[cluster_id]
                        print(f"  聚类 {cluster_id} (n={(clusters == cluster_id).sum()}):")
                        print(f"    平均粉丝票: {stats_row['fan_vote_mean']:.4f}")
                        print(f"    平均评委分: {stats_row['avg_score']:.4f}")
                        print(f"    平均进步趋势: {stats_row['improvement_slope']:.4f}")

                plt.tight_layout()
                plt.savefig('contestant_profiles_analysis.png', dpi=300, bbox_inches='tight')
                plt.show()

                # 选手档案分析统计
                print("\n选手档案分析统计:")
                print(f"  分析选手数: {len(merged_profiles)}")
                print(f"  平均年龄: {merged_profiles['celebrity_age_during_season'].mean():.1f}")
                print(f"  职业种类数: {merged_profiles['celebrity_industry'].nunique()}")

                # 粉丝票与评委分相关性
                corr_vote_score = merged_profiles['fan_vote_mean'].corr(merged_profiles['avg_score'])
                print(f"  粉丝票与评委分相关性: {corr_vote_score:.4f}")

                # 粉丝票与年龄相关性
                corr_vote_age = merged_profiles['fan_vote_mean'].corr(merged_profiles['celebrity_age_during_season'])
                print(f"  粉丝票与年龄相关性: {corr_vote_age:.4f}")

            else:
                print("合并后的选手数据不足，无法进行详细分析")

        except FileNotFoundError:
            print("第一阶段特征数据未找到，跳过选手档案分析")
            print("请确保已运行第一阶段并生成 score_features.csv 和 cleaned_data.csv")

    def perform_comprehensive_analysis(self):
        """执行全面分析"""
        print("\n" + "=" * 60)
        print("开始深度分析与结果解释")
        print("=" * 60)

        # 执行各项分析
        self.analyze_fan_vote_distribution()
        self.analyze_fan_vote_dynamics()
        self.analyze_voting_system_impact()
        self.analyze_judge_save_impact()
        self.analyze_seasonal_patterns()
        self.analyze_contestant_profiles()

        # 生成综合分析报告
        self.generate_comprehensive_insights()


# ==================== 3. 执行深度分析 ====================

print("\n" + "=" * 60)
print("初始化深度分析器")
print("=" * 60)

# 初始化分析器
analyzer = FanVoteAnalyzer(fan_vote_estimates, model_predictions, model_report)

# 执行全面分析
analyzer.perform_comprehensive_analysis()

print("\n" + "=" * 60)
print("第三阶段：深度分析与结果解释 完成！")
print("=" * 60)

print("\n生成的分析文件:")
print("1. fan_vote_distribution_analysis.png - 粉丝投票分布分析")
print("2. fan_vote_dynamics_analysis.png - 粉丝投票动态分析")
print("3. voting_system_impact_analysis.png - 投票制度影响分析")
print("4. judge_save_impact_analysis.png - 评委拯救规则影响分析")
print("5. seasonal_patterns_analysis.png - 季节性模式分析")
print("6. contestant_profiles_analysis.png - 选手档案分析")

print("\n" + "=" * 60)
print("所有分析完成！")
print("=" * 60)