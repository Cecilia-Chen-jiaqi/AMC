# -*- coding: utf-8 -*-
"""
第一阶段：数据预处理与基础统计
日期：2026年1月30日
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 1. 数据加载与初步检查 ====================

def load_and_explore_data(filepath):
    """加载数据并进行初步探索"""
    print("=" * 60)
    print("1. 数据加载与初步探索")
    print("=" * 60)

    # 加载数据
    df = pd.read_csv(filepath, encoding='utf-8')

    # 显示基本信息
    print(f"数据集形状: {df.shape}")
    print(f"\n数据列名:")
    for i, col in enumerate(df.columns):
        print(f"{i + 1:2d}. {col}")

    # 显示前几行数据
    print(f"\n前5行数据:")
    print(df.head())

    # 基本统计信息
    print(f"\n基本统计信息:")
    print(df.describe())

    return df


# ==================== 2. 数据清洗与预处理 ====================

def clean_and_preprocess(df):
    """数据清洗与预处理"""
    print("\n" + "=" * 60)
    print("2. 数据清洗与预处理")
    print("=" * 60)

    # 创建数据副本
    df_clean = df.copy()

    # 2.1 处理评分列
    # 识别所有评分列
    score_cols = [col for col in df_clean.columns if 'judge' in col]

    # 将N/A转换为NaN，0分保持为0（表示已淘汰）
    for col in score_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        # 0分需要特殊处理，因为可能是有效得分（虽然少见）或淘汰标志
        # 我们将0分视为淘汰后的标记

    # 2.2 创建选手ID
    df_clean['contestant_id'] = df_clean.apply(
        lambda x: f"S{x['season']:02d}_{x['celebrity_name'].replace(' ', '_')}",
        axis=1
    )

    # 2.3 提取周数和评委信息
    week_scores = {}
    for col in score_cols:
        # 解析列名格式：weekX_judgeY_score
        parts = col.split('_')
        week = int(parts[0].replace('week', ''))
        judge = parts[1].replace('judge', '')

        if week not in week_scores:
            week_scores[week] = {}
        week_scores[week][judge] = col

    # 2.4 创建每周总评分列
    max_week = max(week_scores.keys())
    for week in range(1, max_week + 1):
        if week in week_scores:
            judge_cols = [week_scores[week][j] for j in week_scores[week]]
            # 计算每周总评分（忽略NaN）
            df_clean[f'week{week}_total'] = df_clean[judge_cols].sum(axis=1, skipna=True)
            # 计算每周平均评分
            df_clean[f'week{week}_avg'] = df_clean[judge_cols].mean(axis=1, skipna=True)
            # 计算有效评委数
            df_clean[f'week{week}_judges_count'] = df_clean[judge_cols].notna().sum(axis=1)

    print(f"识别到 {max_week} 周数据")
    print(f"创建了每周总评分、平均分和评委数列")

    return df_clean, week_scores


# ==================== 3. 创建缺失值掩码矩阵 ====================

def create_missing_mask(df, week_scores):
    """创建缺失值掩码矩阵"""
    print("\n" + "=" * 60)
    print("3. 创建缺失值掩码矩阵")
    print("=" * 60)

    max_week = max(week_scores.keys())
    seasons = df['season'].unique()

    # 存储掩码数据
    masks = {}

    for season in seasons:
        season_data = df[df['season'] == season].copy()
        contestants = season_data['contestant_id'].tolist()

        # 创建该赛季的掩码矩阵
        mask_matrix = pd.DataFrame(index=contestants, columns=range(1, max_week + 1))

        for contestant in contestants:
            contestant_data = season_data[season_data['contestant_id'] == contestant].iloc[0]

            for week in range(1, max_week + 1):
                if week in week_scores:
                    judge_cols = [week_scores[week][j] for j in week_scores[week]]
                    scores = contestant_data[judge_cols].values

                    # 判断是否在场
                    if all(pd.isna(scores)) or (scores == 0).all():
                        # 全部为NaN或0分 -> 已淘汰或未参赛
                        mask_matrix.loc[contestant, week] = 0
                    else:
                        # 有有效评分 -> 在场
                        mask_matrix.loc[contestant, week] = 1
                else:
                    # 该周无数据
                    mask_matrix.loc[contestant, week] = 0

        masks[season] = mask_matrix.astype(int)
        print(f"赛季 {season}: {len(contestants)} 位选手，掩码矩阵形状 {mask_matrix.shape}")

    return masks


# ==================== 4. 分数标准化 ====================

def standardize_scores(df, week_scores):
    """分数标准化（按赛季和周次）"""
    print("\n" + "=" * 60)
    print("4. 分数标准化处理")
    print("=" * 60)

    df_std = df.copy()
    max_week = max(week_scores.keys())

    # 方法1：Z-score标准化（按赛季和周次）
    for season in df['season'].unique():
        season_mask = df['season'] == season

        for week in range(1, max_week + 1):
            if week in week_scores:
                col_name = f'week{week}_total'

                # 获取该赛季该周在场的选手分数
                week_mask = df_std[f'week{week}_total'].notna()
                valid_scores = df_std.loc[season_mask & week_mask, col_name]

                if len(valid_scores) > 1:
                    # 计算均值和标准差
                    mean_score = valid_scores.mean()
                    std_score = valid_scores.std()

                    if std_score > 0:
                        # Z-score标准化
                        df_std.loc[season_mask & week_mask, f'week{week}_zscore'] = (
                                                                                            df_std.loc[
                                                                                                season_mask & week_mask, col_name] - mean_score
                                                                                    ) / std_score
                    else:
                        df_std.loc[season_mask & week_mask, f'week{week}_zscore'] = 0

    # 方法2：Min-Max归一化（按赛季）
    for season in df['season'].unique():
        season_mask = df['season'] == season

        for week in range(1, max_week + 1):
            if week in week_scores:
                col_name = f'week{week}_total'

                # 获取该赛季该周在场的选手分数
                week_mask = df_std[col_name].notna()
                valid_scores = df_std.loc[season_mask & week_mask, col_name]

                if len(valid_scores) > 1:
                    min_score = valid_scores.min()
                    max_score = valid_scores.max()

                    if max_score > min_score:
                        # Min-Max归一化
                        df_std.loc[season_mask & week_mask, f'week{week}_minmax'] = (
                                                                                            df_std.loc[
                                                                                                season_mask & week_mask, col_name] - min_score
                                                                                    ) / (max_score - min_score)
                    else:
                        df_std.loc[season_mask & week_mask, f'week{week}_minmax'] = 0.5

    print("标准化完成：")
    print("  - Z-score标准化列: weekX_zscore")
    print("  - Min-Max归一化列: weekX_minmax")

    return df_std


# ==================== 5. 评分特征计算 ====================

def calculate_score_features(df, week_scores):
    """计算每个选手的评分特征"""
    print("\n" + "=" * 60)
    print("5. 计算选手评分特征")
    print("=" * 60)

    features = []
    max_week = max(week_scores.keys())

    for idx, row in df.iterrows():
        # 收集选手的所有评分
        scores = []
        zscores = []

        for week in range(1, max_week + 1):
            if week in week_scores:
                total_col = f'week{week}_total'
                zscore_col = f'week{week}_zscore'

                if pd.notna(row[total_col]) and row[total_col] > 0:
                    scores.append(row[total_col])
                    if zscore_col in df.columns and pd.notna(row[zscore_col]):
                        zscores.append(row[zscore_col])

        if scores:  # 确保有评分数据
            scores_array = np.array(scores)
            weeks_array = np.array(range(1, len(scores) + 1))

            # 计算特征
            features_dict = {
                'contestant_id': row['contestant_id'],
                'celebrity_name': row['celebrity_name'],
                'season': row['season'],
                'placement': row['placement'],
                'avg_score': np.mean(scores_array),
                'std_score': np.std(scores_array),
                'min_score': np.min(scores_array),
                'max_score': np.max(scores_array),
                'score_range': np.ptp(scores_array),  # 极差
                'num_weeks': len(scores_array)
            }

            # 计算进步趋势（线性回归斜率）
            if len(scores_array) > 1:
                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    weeks_array, scores_array
                )
                features_dict.update({
                    'improvement_slope': slope,
                    'r_squared': r_value ** 2,
                    'trend_p_value': p_value
                })
            else:
                features_dict.update({
                    'improvement_slope': 0,
                    'r_squared': 0,
                    'trend_p_value': 1
                })

            # 计算标准化分数的特征
            if zscores:
                zscores_array = np.array(zscores)
                features_dict.update({
                    'avg_zscore': np.mean(zscores_array),
                    'std_zscore': np.std(zscores_array)
                })

            features.append(features_dict)

    features_df = pd.DataFrame(features)

    # 显示部分结果
    print("选手评分特征示例（前10位）:")
    display_cols = ['contestant_id', 'celebrity_name', 'season', 'avg_score',
                    'std_score', 'improvement_slope', 'num_weeks']
    print(features_df[display_cols].head(10).to_string())

    return features_df


# ==================== 6. 生存分析（Kaplan-Meier曲线） ====================

def calculate_survival_data(df, masks):
    """计算生存分析数据"""
    print("\n" + "=" * 60)
    print("6. 准备生存分析数据")
    print("=" * 60)

    survival_data = []

    for season in sorted(masks.keys()):
        mask_matrix = masks[season]
        contestants = mask_matrix.index.tolist()

        for contestant in contestants:
            # 获取选手的生存周次
            survival_weeks = []
            for week in mask_matrix.columns:
                if mask_matrix.loc[contestant, week] == 1:
                    survival_weeks.append(week)

            if survival_weeks:
                # 生存时间（最后在场的周次）
                time = max(survival_weeks)
                # 事件（1=淘汰，0=审查）
                event = 1  # 默认为淘汰

                # 检查是否为审查（因退赛或赛季结束）
                contestant_info = df[df['contestant_id'] == contestant].iloc[0]
                result = str(contestant_info['results']).lower()

                if 'withdrew' in result or 'final' in result or 'place' in result:
                    # 退赛或进入决赛视为审查
                    event = 0

                # 获取选手特征
                age = contestant_info['celebrity_age_during_season']
                industry = contestant_info['celebrity_industry']
                placement = contestant_info['placement']

                survival_data.append({
                    'contestant_id': contestant,
                    'season': season,
                    'time': time,  # 生存时间（周）
                    'event': event,  # 事件：1=淘汰，0=审查
                    'age': age,
                    'industry': industry,
                    'placement': placement
                })

    survival_df = pd.DataFrame(survival_data)

    print(f"生存数据记录数: {len(survival_df)}")
    print("\n生存数据示例:")
    print(survival_df.head(10).to_string())

    return survival_df


def plot_kaplan_meier(survival_df, group_by='industry'):
    """绘制Kaplan-Meier生存曲线"""
    print("\n" + "=" * 60)
    print(f"7. Kaplan-Meier生存曲线（按{group_by}分组）")
    print("=" * 60)

    # 准备生存数据
    from lifelines import KaplanMeierFitter

    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 左侧：整体生存曲线
    ax1 = axes[0]
    kmf = KaplanMeierFitter()

    # 整体生存曲线
    kmf.fit(survival_df['time'], event_observed=survival_df['event'])
    kmf.plot_survival_function(ax=ax1, label='所有选手')

    ax1.set_title('整体生存曲线 (Kaplan-Meier)')
    ax1.set_xlabel('比赛周数')
    ax1.set_ylabel('生存概率')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 右侧：按分组绘制生存曲线
    ax2 = axes[1]

    if group_by == 'industry':
        # 按职业分组
        industries = survival_df['industry'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(industries)))

        for industry, color in zip(industries, colors):
            group_data = survival_df[survival_df['industry'] == industry]
            if len(group_data) > 0:
                kmf_group = KaplanMeierFitter()
                kmf_group.fit(group_data['time'], event_observed=group_data['event'])
                kmf_group.plot_survival_function(
                    ax=ax2,
                    label=f'{industry} (n={len(group_data)})',
                    color=color
                )

        ax2.set_title('按职业分组的生存曲线')

    elif group_by == 'age_group':
        # 按年龄分组
        survival_df['age_group'] = pd.cut(
            survival_df['age'],
            bins=[0, 30, 50, 100],
            labels=['青年(<30)', '中年(30-50)', '老年(>50)']
        )

        age_groups = survival_df['age_group'].dropna().unique()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

        for age_group, color in zip(age_groups, colors):
            group_data = survival_df[survival_df['age_group'] == age_group]
            if len(group_data) > 0:
                kmf_group = KaplanMeierFitter()
                kmf_group.fit(group_data['time'], event_observed=group_data['event'])
                kmf_group.plot_survival_function(
                    ax=ax2,
                    label=f'{age_group} (n={len(group_data)})',
                    color=color
                )

        ax2.set_title('按年龄分组的生存曲线')

    ax2.set_xlabel('比赛周数')
    ax2.set_ylabel('生存概率')
    ax2.grid(True, alpha=0.3)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig(f'kaplan_meier_{group_by}.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 计算和显示生存统计
    print("\n生存统计摘要:")
    if group_by == 'industry':
        for industry in survival_df['industry'].unique():
            group_data = survival_df[survival_df['industry'] == industry]
            median_survival = group_data['time'].median()
            mean_survival = group_data['time'].mean()
            print(
                f"{industry}: 中位生存周数={median_survival:.1f}, 平均生存周数={mean_survival:.1f}, 人数={len(group_data)}")

    elif group_by == 'age_group':
        if 'age_group' in survival_df.columns:
            for age_group in survival_df['age_group'].dropna().unique():
                group_data = survival_df[survival_df['age_group'] == age_group]
                median_survival = group_data['time'].median()
                mean_survival = group_data['time'].mean()
                print(
                    f"{age_group}: 中位生存周数={median_survival:.1f}, 平均生存周数={mean_survival:.1f}, 人数={len(group_data)}")


# ==================== 8. Log-Rank检验 ====================

def perform_logrank_test(survival_df, group_column='industry'):
    """执行Log-Rank检验"""
    print("\n" + "=" * 60)
    print(f"8. Log-Rank检验（检验{group_column}组间生存差异）")
    print("=" * 60)

    from lifelines.statistics import logrank_test

    # 获取所有分组
    groups = survival_df[group_column].unique()

    if len(groups) < 2:
        print("分组不足，无法进行Log-Rank检验")
        return

    # 执行Log-Rank检验
    results = []

    for i, group1 in enumerate(groups):
        for j, group2 in enumerate(groups):
            if i < j:  # 避免重复比较
                group1_data = survival_df[survival_df[group_column] == group1]
                group2_data = survival_df[survival_df[group_column] == group2]

                # Log-Rank检验
                result = logrank_test(
                    group1_data['time'],
                    group2_data['time'],
                    event_observed_A=group1_data['event'],
                    event_observed_B=group2_data['event']
                )

                results.append({
                    'group1': group1,
                    'group2': group2,
                    'test_statistic': result.test_statistic,
                    'p_value': result.p_value,
                    'n1': len(group1_data),
                    'n2': len(group2_data)
                })

    results_df = pd.DataFrame(results)

    # 显示显著的比较
    print("Log-Rank检验结果（p < 0.05）:")
    significant = results_df[results_df['p_value'] < 0.05]

    if len(significant) > 0:
        print(significant[['group1', 'group2', 'p_value', 'n1', 'n2']].to_string())

        # 总体卡方检验（多组比较）
        from lifelines.statistics import multivariate_logrank_test

        try:
            overall_test = multivariate_logrank_test(
                survival_df['time'],
                survival_df[group_column],
                event_observed=survival_df['event']
            )

            print(f"\n多组Log-Rank检验（总体）:")
            print(f"卡方统计量: {overall_test.test_statistic:.3f}")
            print(f"自由度: {overall_test.degrees_of_freedom}")
            print(f"p值: {overall_test.p_value:.6f}")

            if overall_test.p_value < 0.05:
                print("结论: 拒绝原假设，不同组间的生存曲线有显著差异")
            else:
                print("结论: 不能拒绝原假设，不同组间的生存曲线无显著差异")

        except Exception as e:
            print(f"多组Log-Rank检验出错: {e}")
    else:
        print("未发现显著差异 (所有p值 >= 0.05)")

    return results_df


# ==================== 9. 专业舞者影响分析 ====================

def analyze_pro_partners(df, survival_df):
    """分析专业舞者对生存的影响"""
    print("\n" + "=" * 60)
    print("9. 专业舞者影响分析")
    print("=" * 60)

    # 统计专业舞者带出的冠军次数
    champion_partners = df[df['placement'] == 1]['ballroom_partner'].value_counts()

    print("专业舞者冠军次数排名 (前10):")
    print(champion_partners.head(10))

    # 统计每个舞者搭档选手的平均生存周数
    partner_survival = []

    for partner in df['ballroom_partner'].unique():
        if pd.notna(partner):
            # 获取该舞者的所有选手
            partner_contestants = df[df['ballroom_partner'] == partner]['contestant_id'].unique()

            # 计算生存统计
            partner_data = survival_df[survival_df['contestant_id'].isin(partner_contestants)]

            if len(partner_data) > 0:
                partner_survival.append({
                    'partner': partner,
                    'num_contestants': len(partner_data),
                    'avg_survival_weeks': partner_data['time'].mean(),
                    'median_survival_weeks': partner_data['time'].median(),
                    'champion_count': champion_partners.get(partner, 0)
                })

    partner_survival_df = pd.DataFrame(partner_survival)

    # 筛选至少带过3位选手的舞者
    qualified_partners = partner_survival_df[partner_survival_df['num_contestants'] >= 3]

    print("\n专业舞者生存表现 (至少带过3位选手):")
    print(qualified_partners.sort_values('avg_survival_weeks', ascending=False).head(10).to_string())

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 左侧：冠军次数分布
    ax1 = axes[0]
    top_partners = champion_partners.head(10)
    colors = plt.cm.Set3(range(len(top_partners)))
    bars = ax1.bar(range(len(top_partners)), top_partners.values, color=colors)
    ax1.set_title('专业舞者冠军次数排名 (Top 10)')
    ax1.set_xlabel('专业舞者')
    ax1.set_ylabel('冠军次数')
    ax1.set_xticks(range(len(top_partners)))
    ax1.set_xticklabels(top_partners.index, rotation=45, ha='right')

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{int(height)}', ha='center', va='bottom')

    # 右侧：平均生存周数 vs 冠军次数
    ax2 = axes[1]
    scatter = ax2.scatter(
        qualified_partners['num_contestants'],
        qualified_partners['avg_survival_weeks'],
        s=qualified_partners['champion_count'] * 50 + 100,  # 大小表示冠军次数
        c=qualified_partners['champion_count'],
        cmap='RdYlBu',
        alpha=0.7,
        edgecolors='black'
    )

    ax2.set_title('专业舞者表现分析')
    ax2.set_xlabel('搭档选手数量')
    ax2.set_ylabel('平均生存周数')

    # 添加颜色条
    plt.colorbar(scatter, ax=ax2, label='冠军次数')

    # 标记顶级舞者
    top_performers = qualified_partners.nlargest(3, 'avg_survival_weeks')
    for _, row in top_performers.iterrows():
        ax2.annotate(
            row['partner'],
            xy=(row['num_contestants'], row['avg_survival_weeks']),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=9,
            fontweight='bold'
        )

    plt.tight_layout()
    plt.savefig('professional_partners_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==================== 10. 数据质量检查 ====================

def data_quality_check(df, week_scores):
    """数据质量检查"""
    print("\n" + "=" * 60)
    print("10. 数据质量检查")
    print("=" * 60)

    max_week = max(week_scores.keys())

    # 10.1 异常值检测
    print("10.1 异常值检测:")
    all_scores = []
    for week in range(1, max_week + 1):
        if week in week_scores:
            col_name = f'week{week}_total'
            valid_scores = df[df[col_name] > 0][col_name].dropna()
            all_scores.extend(valid_scores.tolist())

    all_scores_array = np.array(all_scores)

    if len(all_scores_array) > 0:
        Q1 = np.percentile(all_scores_array, 25)
        Q3 = np.percentile(all_scores_array, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = all_scores_array[(all_scores_array < lower_bound) | (all_scores_array > upper_bound)]

        print(f"  评分总数: {len(all_scores_array)}")
        print(f"  Q1 (25%分位数): {Q1:.2f}")
        print(f"  Q3 (75%分位数): {Q3:.2f}")
        print(f"  IQR: {IQR:.2f}")
        print(f"  异常值边界: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"  异常值数量: {len(outliers)} ({len(outliers) / len(all_scores_array) * 100:.1f}%)")

        if len(outliers) > 0:
            print(f"  异常值范围: [{outliers.min():.1f}, {outliers.max():.1f}]")

    # 10.2 评委一致性检验
    print("\n10.2 评委一致性检验:")
    judge_correlations = []

    for week in range(1, max_week + 1):
        if week in week_scores:
            judge_cols = [week_scores[week][j] for j in week_scores[week]]

            if len(judge_cols) >= 2:
                # 只考虑该周有评分的记录
                week_data = df[judge_cols].dropna()

                if len(week_data) >= 2:
                    # 计算评委间的相关系数
                    corr_matrix = week_data.corr()

                    # 提取非对角线元素
                    correlations = []
                    for i in range(len(judge_cols)):
                        for j in range(i + 1, len(judge_cols)):
                            if i != j:
                                corr = corr_matrix.iloc[i, j]
                                if not np.isnan(corr):
                                    correlations.append(corr)

                    if correlations:
                        judge_correlations.append({
                            'week': week,
                            'avg_correlation': np.mean(correlations),
                            'min_correlation': np.min(correlations),
                            'max_correlation': np.max(correlations)
                        })

    if judge_correlations:
        judge_corr_df = pd.DataFrame(judge_correlations)
        print(f"  平均评委间相关系数: {judge_corr_df['avg_correlation'].mean():.3f}")
        print(f"  最低相关系数: {judge_corr_df['min_correlation'].min():.3f}")
        print(f"  最高相关系数: {judge_corr_df['max_correlation'].max():.3f}")

        # 绘制相关系数分布
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(judge_corr_df['avg_correlation'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(judge_corr_df['avg_correlation'].mean(), color='red', linestyle='--',
                   label=f'均值: {judge_corr_df["avg_correlation"].mean():.3f}')
        ax.set_title('评委间相关系数分布')
        ax.set_xlabel('相关系数')
        ax.set_ylabel('频数')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('judge_correlation_distribution.png', dpi=300)
        plt.show()


# ==================== 11. 保存处理后的数据 ====================

def save_processed_data(df_clean, df_std, features_df, survival_df, masks):
    """保存处理后的数据"""
    print("\n" + "=" * 60)
    print("11. 保存处理后的数据")
    print("=" * 60)

    # 保存清洗后的原始数据
    df_clean.to_csv('cleaned_data.csv', index=False, encoding='utf-8')
    print("✓ cleaned_data.csv: 清洗后的完整数据")

    # 保存标准化数据
    df_std.to_csv('standardized_scores.csv', index=False, encoding='utf-8')
    print("✓ standardized_scores.csv: 标准化评分数据")

    # 保存特征数据
    features_df.to_csv('score_features.csv', index=False, encoding='utf-8')
    print("✓ score_features.csv: 选手评分特征数据")

    # 保存生存数据
    survival_df.to_csv('survival_data.csv', index=False, encoding='utf-8')
    print("✓ survival_data.csv: 生存分析数据")

    # 保存掩码数据
    mask_summary = []
    for season, mask_matrix in masks.items():
        mask_matrix.to_csv(f'mask_season_{season}.csv')
        mask_summary.append({
            'season': season,
            'n_contestants': mask_matrix.shape[0],
            'n_weeks': mask_matrix.shape[1],
            'active_cells': mask_matrix.sum().sum(),
            'density': mask_matrix.sum().sum() / (mask_matrix.shape[0] * mask_matrix.shape[1])
        })

    mask_summary_df = pd.DataFrame(mask_summary)
    mask_summary_df.to_csv('mask_summary.csv', index=False)
    print("✓ mask_season_*.csv: 各赛季掩码矩阵")
    print("✓ mask_summary.csv: 掩码数据汇总")

    # 创建汇总统计
    summary_stats = {
        'total_contestants': len(df_clean),
        'total_seasons': df_clean['season'].nunique(),
        'age_min': df_clean['celebrity_age_during_season'].min(),
        'age_max': df_clean['celebrity_age_during_season'].max(),
        'age_mean': df_clean['celebrity_age_during_season'].mean(),
        'industries_count': df_clean['celebrity_industry'].nunique(),
        'avg_survival_weeks': survival_df['time'].mean() if len(survival_df) > 0 else 0,
        'median_survival_weeks': survival_df['time'].median() if len(survival_df) > 0 else 0
    }

    summary_df = pd.DataFrame([summary_stats])
    summary_df.to_csv('summary_statistics.csv', index=False)
    print("✓ summary_statistics.csv: 描述性统计汇总")

    print("\n所有数据文件已保存完成！")


# ==================== 12. 主函数 ====================

def main():
    """主函数：执行完整的数据预处理流程"""
    print("DWTS数据分析 - 第一阶段：数据预处理与基础统计")
    print("=" * 60)

    # 文件路径
    filepath = '2026_MCM_Problem_C_Data.csv'

    try:
        # 1. 加载数据
        df_raw = load_and_explore_data(filepath)

        # 2. 数据清洗与预处理
        df_clean, week_scores = clean_and_preprocess(df_raw)

        # 3. 创建掩码矩阵
        masks = create_missing_mask(df_clean, week_scores)

        # 4. 分数标准化
        df_std = standardize_scores(df_clean, week_scores)

        # 5. 计算评分特征
        features_df = calculate_score_features(df_std, week_scores)

        # 6. 生存分析数据
        survival_df = calculate_survival_data(df_std, masks)

        # 7. 绘制生存曲线
        plot_kaplan_meier(survival_df, group_by='industry')
        plot_kaplan_meier(survival_df, group_by='age_group')

        # 8. Log-Rank检验
        logrank_results = perform_logrank_test(survival_df, 'industry')

        # 9. 专业舞者分析
        analyze_pro_partners(df_clean, survival_df)

        # 10. 数据质量检查
        data_quality_check(df_clean, week_scores)

        # 11. 保存数据
        save_processed_data(df_clean, df_std, features_df, survival_df, masks)

        print("\n" + "=" * 60)
        print("第一阶段：数据预处理与基础统计 完成！")
        print("=" * 60)

        return {
            'df_raw': df_raw,
            'df_clean': df_clean,
            'df_std': df_std,
            'features_df': features_df,
            'survival_df': survival_df,
            'masks': masks,
            'week_scores': week_scores
        }

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        return None


# ==================== 执行主函数 ====================

if __name__ == "__main__":

    # 执行主函数
    processed_data = main()

    if processed_data:
        print("\n数据处理完成，输出文件:")
        print("1. cleaned_data.csv - 清洗后的数据")
        print("2. standardized_scores.csv - 标准化评分")
        print("3. score_features.csv - 选手特征")
        print("4. survival_data.csv - 生存分析数据")
        print("5. mask_season_*.csv - 掩码矩阵")
        print("6. 多张可视化图表")