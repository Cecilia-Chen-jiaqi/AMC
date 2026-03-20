# -*- coding: utf-8 -*-
"""
Q2 赛制审计核心代码
功能：1. 数据加载与审计 2. 两步反事实分析 3. 生成3张美化图表（中文无方框/全显示）
"""
import pandas as pd
import numpy as np
from scipy.stats import kendalltau
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

# ==================== 全局核心配置：彻底解决中文显示+屏蔽冗余警告 ====================
warnings.filterwarnings('ignore')  # 屏蔽字体/绘图冗余警告，日志干净
# 强制指定Windows原生支持的中文字体，彻底解决方框/不显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']    # 黑体：完美支持中文+全角符号
plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示异常
plt.rcParams['font.family'] = 'sans-serif'     # 无衬线字体，图表更清爽
plt.rcParams['figure.facecolor'] = 'white'     # 画布背景白
plt.rcParams['axes.facecolor'] = 'white'       # 坐标轴背景白
sns.set_style('white')                         # 基础简洁风格，手动加柔和网格

# 低饱和蓝色系配色（统一三张图，视觉柔和，学术图表风格）
COLOR_PERCENT = '#b8d8e6'  # 浅蓝 - Percent制
COLOR_RANK = '#8fb9cc'     # 中浅蓝 - Rank制
COLOR_SAVE = '#69a3bc'     # 淡蓝 - Rank+Save制
COLOR_FIT = '#999999'      # 浅灰 - 拟合线/辅助线
COLOR_ELIMINATE = '#e69898'# 低饱和红 - 淘汰标注（小面积使用，醒目不突兀）
COLOR_GRID = '#eeeeee'     # 超浅灰 - 网格线（不干扰核心数据）
COLOR_LABEL = '#555555'    # 深灰 - 数值标签（清晰对比）
COLOR_TITLE = '#333333'    # 深灰 - 标题/轴标签（层次分明）

# ==================== 1. 加载Q1粉丝票与评委分数据 ====================
print("加载 Q1 估算结果与真实评委分...")
try:
    df_fan = pd.read_csv('q1_estimated_votes.csv')
    df_clean = pd.read_csv('cleaned_data.csv')

    # 统一选手名格式为小写，避免后续匹配/索引错位问题
    for df in [df_fan, df_clean]:
        if 'contestant' in df.columns:
            df['contestant'] = df['contestant'].str.strip().str.lower()
        if 'celebrity_name' in df.columns:
            df['celebrity_name'] = df['celebrity_name'].str.strip().str.lower()
        if 'season' in df.columns:
            df['season'] = df['season'].astype(int)
        if 'week' in df.columns:
            df['week'] = df['week'].astype(int)

    df_clean.rename(columns={'celebrity_name': 'contestant'}, inplace=True)
    print(f"成功加载：Q1粉丝票{df_fan.shape}条，评委分{df_clean.shape}条")

except FileNotFoundError as e:
    print(f"错误: 未找到文件 - {e}")
    exit()
except Exception as e:
    print(f"错误: 数据加载失败 - {e}")
    exit()

# ==================== 2. 核心计分逻辑（Percent/Rank双赛制） ====================
def simulate_scoring(df_week, method='percent'):
    temp = df_week.copy()
    temp = temp[temp['judge_score'] > 0].reset_index(drop=True)
    if temp.empty:
        return temp

    # Percent制：分数求和排名（降序，分数越高排名越前）
    if method == 'percent':
        j_sum = temp['judge_score'].sum()
        temp['score_j'] = temp['judge_score'] / (j_sum + 1e-9)  # 避免除0
        temp['score_f'] = temp['estimated_share']
        temp['total'] = temp['score_j'] + temp['score_f']
        temp['final_rank'] = temp['total'].rank(ascending=False, method='min')
    # Rank制：排名求和再排名（升序，排名和越小排名越前）
    else:
        temp['rank_j'] = temp['judge_score'].rank(ascending=False, method='min')
        temp['rank_f'] = temp['estimated_share'].rank(ascending=False, method='min')
        temp['total'] = temp['rank_j'] + temp['rank_f']
        temp['final_rank'] = temp['total'].rank(ascending=True, method='min')
    return temp

# ==================== 3. 全赛季-周数组合审计，计算不公指数/翻转率 ====================
audit_results = []
seasons = sorted(df_fan['season'].unique())

for s in seasons:
    s_fan = df_fan[df_fan['season'] == s].reset_index(drop=True)
    weeks = sorted(s_fan['week'].unique())

    for w in weeks:
        week_fan = s_fan[s_fan['week'] == w].reset_index(drop=True)
        if week_fan.empty:
            continue

        # 匹配对应周的评委分列
        judge_col = f'week{w}_total'
        if judge_col not in df_clean.columns:
            print(f"警告：赛季{s}周{w}无评委分列{judge_col}，跳过")
            continue

        # 合并粉丝票与评委分数据
        week_judge = df_clean[df_clean['season'] == s][['contestant', judge_col]].copy()
        week_data = pd.merge(week_fan, week_judge, on='contestant', how='left')
        week_data['judge_score'] = week_data[judge_col].fillna(0).astype(float)
        week_data.drop(columns=[judge_col], inplace=True)

        # 计算双赛制结果
        res_p = simulate_scoring(week_data, method='percent')
        res_r = simulate_scoring(week_data, method='rank')

        # 计算不公指数（1-Kendall相关系数）和翻转率
        valid_data = week_data[week_data['judge_score'] > 0].reset_index(drop=True)
        if len(valid_data) < 2:
            tau_p = tau_r = np.nan
            flip_p = flip_r = np.nan
        else:
            j_ranks = valid_data['judge_score'].rank(ascending=False, method='min')
            p_ranks = res_p[res_p['contestant'].isin(valid_data['contestant'])]['final_rank'].values
            r_ranks = res_r[res_r['contestant'].isin(valid_data['contestant'])]['final_rank'].values

            # Kendall等级相关系数（衡量评委排名与赛制排名的一致性）
            tau_p, _ = kendalltau(j_ranks, p_ranks)
            tau_r, _ = kendalltau(j_ranks, r_ranks)
            # 翻转率：与评委排名不一致的选手比例
            flip_p = np.sum(j_ranks != p_ranks) / len(j_ranks)
            flip_r = np.sum(j_ranks != r_ranks) / len(j_ranks)

        # 确定各赛制冠军
        def get_winner(df):
            if not df.empty and 'final_rank' in df.columns:
                return df.nsmallest(1, 'final_rank')['contestant'].values[0]
            return '未知'
        winner_p = get_winner(res_p)
        winner_r = get_winner(res_r)

        # 存入审计结果
        audit_results.append({
            'season': s, 'week': w,
            'injustice_p': 1 - tau_p if not np.isnan(tau_p) else np.nan,
            'injustice_r': 1 - tau_r if not np.isnan(tau_r) else np.nan,
            'flip_p': flip_p,
            'flip_r': flip_r,
            'winner_p': winner_p,
            'winner_r': winner_r,
            'contestant_count': len(valid_data)
        })

# 清洗审计数据（剔除空值）
df_audit = pd.DataFrame(audit_results).dropna(subset=['injustice_p', 'injustice_r', 'flip_p', 'flip_r'])
print(f"\n全量审计完成：共{df_audit.shape[0]}个赛季-周数组合")

# ==================== 4. S27 (Bobby Bones) 两步反事实专项分析 ====================
print("\n" + "="*60)
print("S27 (Bobby Bones) 两步反事实审计")
print("="*60)
s27_data = df_audit[df_audit['season'] == 27]
eliminate_candidate = None  # Rank+Save淘汰选手
save_winner = None          # Rank+Save冠军
s27_save_res = None         # Rank+Save赛制结果
s27_percent_res = None      # Percent赛制结果
s27_rank_res = None         # Rank赛制结果

if s27_data.empty:
    print("警告：未找到S27的审计数据")
else:
    s27_final_week = s27_data['week'].max()
    s27_final = s27_data[s27_data['week'] == s27_final_week].iloc[0]

    # 打印S27基础结果
    print(f"赛季27 决赛周{s27_final_week}")
    print(f"现状 (Percent制) 冠军: {s27_final['winner_p'].title()}")
    print(f"现状 (Percent制) 不公指数: {s27_final['injustice_p']:.4f}")
    print(f"反事实 Step 1 (Rank制) 冠军: {s27_final['winner_r'].title()}")
    print(f"反事实 Step 1 (Rank制) 不公指数: {s27_final['injustice_r']:.4f}")

    # 提取S27决赛周原始数据，重新计算各赛制结果
    s27_fan = df_fan[(df_fan['season'] == 27) & (df_fan['week'] == s27_final_week)].copy()
    judge_col = f'week{s27_final_week}_total'
    s27_judge = df_clean[(df_clean['season'] == 27)][['contestant', judge_col]].copy()
    s27_week_data = pd.merge(s27_fan, s27_judge, on='contestant', how='left')
    s27_week_data['judge_score'] = s27_week_data[judge_col].fillna(0).astype(float)

    # 计算Percent/Rank赛制结果
    s27_percent_res = simulate_scoring(s27_week_data, method='percent')
    s27_rank_res = simulate_scoring(s27_week_data, method='rank')

    # 计算Rank+Save赛制结果（淘汰排名后2名中评委分更低的选手）
    if len(s27_rank_res) >= 2:
        bottom2 = s27_rank_res.nlargest(2, 'final_rank').reset_index(drop=True)  # 排名最后2名
        eliminate_candidate = bottom2.nsmallest(1, 'judge_score')['contestant'].values[0]  # 淘汰评委分更低者
        s27_save_res = s27_rank_res[s27_rank_res['contestant'] != eliminate_candidate].copy()  # 剔除淘汰选手
        s27_save_res['final_rank_save'] = s27_save_res['total'].rank(ascending=True, method='min')  # 重新排名
        save_winner = s27_save_res.nsmallest(1, 'final_rank_save')['contestant'].values[0]

        # 打印Rank+Save结果
        print(f"反事实 Step 2 (Rank + Save) 淘汰: {eliminate_candidate.title()}")
        print(f"反事实 Step 2 (Rank + Save) 冠军: {save_winner.title()}")

# ==================== 5. 图表1：不公指数与翻转率的线性关系图（中文全显示） ====================
print("\n生成：不公指数与翻转率关系图...")
plt.figure(figsize=(10, 6), dpi=300)  # 300DPI高清，适合论文/报告
# 合并绘图数据
plot_df = pd.DataFrame({
    'injustice': pd.concat([df_audit['injustice_p'], df_audit['injustice_r']], ignore_index=True),
    'flip_rate': pd.concat([df_audit['flip_p'], df_audit['flip_r']], ignore_index=True),
    'system': ['Percent'] * len(df_audit) + ['Rank'] * len(df_audit)
})
# 散点图：无描边、低透明度防重叠、赛制分色
sns.scatterplot(x='injustice', y='flip_rate', hue='system', data=plot_df,
                palette=[COLOR_PERCENT, COLOR_RANK], s=50, alpha=0.8, linewidth=0)
# 线性拟合线：浅灰虚线，标注相关系数+P值（学术性）
slope, intercept, r_value, p_value, std_err = stats.linregress(plot_df['injustice'], plot_df['flip_rate'])
x_line = np.linspace(plot_df['injustice'].min(), plot_df['injustice'].max(), 100)
y_line = slope * x_line + intercept
plt.plot(x_line, y_line, '--', color=COLOR_FIT, linewidth=1.5,
         label=f'拟合线 (r={r_value:.3f}, p={p_value:.3e})')

# 图表样式优化
plt.title('不公指数与翻转率的线性关系', fontsize=14, fontweight=500, pad=20, color=COLOR_TITLE)
plt.xlabel('不公指数 (1 - Kendall τ)', fontsize=12, color=COLOR_TITLE)
plt.ylabel('翻转率 (排名不一致比例)', fontsize=12, color=COLOR_TITLE)
plt.legend(fontsize=11, frameon=False, loc='upper left')  # 无图例边框，更简洁
plt.grid(True, alpha=0.8, color=COLOR_GRID, linewidth=1)   # 超浅灰网格，不干扰数据
# 隐藏冗余边框，仅保留左下浅灰边框
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')
# 刻度文字浅灰化，层次分明
plt.xticks(color='#666666')
plt.yticks(color='#666666')
# 紧凑布局，避免留白/文字截断
plt.tight_layout()
# 保存高清图表（无方框，中文全显示）
plt.savefig('q2_injustice_flip_correlation.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================== 6. 图表2：S27三赛制排名对比图（淘汰标注精准+中文全显示） ====================
print("生成：Bobby Bones 赛制转换对比图...")
if s27_data.empty or s27_save_res is None or s27_percent_res is None or s27_rank_res is None:
    print("跳过Bobby案例图：数据不足")
else:
    plt.figure(figsize=(12, 7), dpi=300)
    # 整理三赛制数据，统一列名
    s27_percent_res['赛制'] = 'Percent'
    s27_rank_res['赛制'] = 'Rank'
    s27_save_res['赛制'] = 'Rank+Save'
    s27_percent_res['排名'] = s27_percent_res['final_rank']
    s27_rank_res['排名'] = s27_rank_res['final_rank']
    s27_save_res['排名'] = s27_save_res['final_rank_save']

    # 合并数据，拆分「匹配用小写选手名」和「显示用首字母大写选手名」
    plot_bobby = pd.concat([
        s27_percent_res[['contestant', '排名', '赛制']],
        s27_rank_res[['contestant', '排名', '赛制']],
        s27_save_res[['contestant', '排名', '赛制']]
    ], ignore_index=True)
    plot_bobby['选手名'] = plot_bobby['contestant'].str.title()  # 图表显示用（首字母大写）
    plot_bobby['contestant'] = plot_bobby['contestant'].str.lower()  # 匹配淘汰选手用（小写）

    # 条形图：赛制分色、无描边、适中宽度防拥挤
    sns.barplot(x='选手名', y='排名', hue='赛制', data=plot_bobby,
                palette=[COLOR_PERCENT, COLOR_RANK, COLOR_SAVE], width=0.65, linewidth=0)

    # 精准标注淘汰选手：解决大小写匹配，贴在选手条形正上方
    if eliminate_candidate:
        eliminate_candidate = eliminate_candidate.lower()
        # 找到淘汰选手的显示名
        eliminate_show = plot_bobby[plot_bobby['contestant'] == eliminate_candidate]['选手名'].iloc[0]
        x_pos = list(plot_bobby['选手名'].unique()).index(eliminate_show)
        # 取该选手最高排名，确定标注垂直位置（避免重叠）
        max_rank = plot_bobby[plot_bobby['contestant'] == eliminate_candidate]['排名'].max()
        y_pos = max_rank + 0.6
        # 红底白字标注，带圆角无描边
        plt.text(x=x_pos, y=y_pos,
                 s=f'{eliminate_show}\n被淘汰',
                 color='white', fontweight='bold', ha='center', fontsize=10,
                 bbox=dict(facecolor=COLOR_ELIMINATE, edgecolor='none', pad=3, alpha=0.9))

    # 图表样式优化
    plt.title('S27 Bobby Bones：三赛制排名对比', fontsize=14, fontweight=500, pad=20, color=COLOR_TITLE)
    plt.xlabel('选手', fontsize=12, color=COLOR_TITLE)
    plt.ylabel('最终排名（越小越靠前）', fontsize=12, color=COLOR_TITLE)
    plt.xticks(rotation=45, ha='right', color='#666666')  # 选手名旋转45度，避免重叠
    plt.yticks(color='#666666')
    plt.legend(fontsize=11, frameon=False, loc='upper right')  # 无图例边框
    plt.grid(True, axis='y', alpha=0.8, color=COLOR_GRID, linewidth=1)  # 仅横向网格，更整洁
    # 隐藏冗余边框
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#dddddd')
    ax.spines['bottom'].set_color('#dddddd')
    # 调整y轴范围，确保标注完全显示
    plt.ylim(0, plot_bobby['排名'].max() + 1.2)
    plt.tight_layout()
    # 保存高清图表
    plt.savefig('q2_bobby_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

# ==================== 7. 图表3：Percent vs Rank 赛制不公指数对比图（数值清晰+中文全显示） ====================
print("生成：赛制不公指数对比图...")
plt.figure(figsize=(10, 6), dpi=300)
# 整理审计数据用于绘图
plot_data = pd.melt(df_audit, id_vars=['season'],
                    value_vars=['injustice_p', 'injustice_r'],
                    var_name='System', value_name='Injustice_Index')
plot_data['赛制'] = plot_data['System'].map({'injustice_p': 'Percent', 'injustice_r': 'Rank'})

# 条形图：赛制分色、无描边
sns.barplot(x='赛制', y='Injustice_Index', hue='赛制', data=plot_data,
            palette=[COLOR_PERCENT, COLOR_RANK], legend=False, linewidth=0)

# 数值标签：深灰、居中、轻微上移，清晰不重叠
for bar in plt.gca().patches:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.003,
             f'{height:.4f}', ha='center', va='bottom', fontsize=12,
             color=COLOR_LABEL, fontweight=500)

# 图表样式优化
plt.title('Percent vs Rank 赛制不公指数对比', fontsize=14, fontweight=500, pad=20, color=COLOR_TITLE)
plt.ylabel('不公指数', fontsize=12, color=COLOR_TITLE)
plt.xlabel('赛制', fontsize=12, color=COLOR_TITLE)
plt.xticks(color='#666666')
plt.yticks(color='#666666')
plt.grid(True, axis='y', alpha=0.8, color=COLOR_GRID, linewidth=1)  # 仅横向网格
# 隐藏冗余边框
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#dddddd')
ax.spines['bottom'].set_color('#dddddd')
# 调整y轴范围，避免数值标签溢出
plt.ylim(0, plot_data['Injustice_Index'].max() * 1.1)
plt.tight_layout()
# 保存高清图表
plt.savefig('q2_injustice_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# ==================== 8. 最终赛制审计统计结论 ====================
print(f"\n【赛制审计最终统计结果】")
print(f"有效审计样本数: {df_audit.shape[0]}")
p_mean = df_audit['injustice_p'].mean()
r_mean = df_audit['injustice_r'].mean()
print(f"Percent制 平均不公指数: {p_mean:.4f}")
print(f"Rank制    平均不公指数: {r_mean:.4f}")
if p_mean > 0:
    optimize_rate = ((p_mean - r_mean) / p_mean) * 100
    print(f"排名制相对优化率: {optimize_rate:+.2f}%")

# 输出赛制优劣结论
if r_mean < p_mean - 0.01:
    print("结论: 排名制显著降低不公指数，更公平")
elif r_mean > p_mean + 0.01:
    print("结论: 排名制不公指数更高，需检查数据/逻辑")
else:
    print("结论: 两种赛制不公指数差异不显著")

print("\n✅ 三张高清图表生成完成（中文全显示/无方框）：")
print(" - q2_injustice_flip_correlation.png （不公指数与翻转率线性关系）")
print(" - q2_bobby_comparison.png            （S27三赛制排名对比）")
print(" - q2_injustice_comparison.png        （双赛制不公指数对比）")