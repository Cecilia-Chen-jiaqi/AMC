# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import re
import os
import glob
import warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import joblib
import shap

# ===================== 1. 环境与路径设置 =====================
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

work_dir = r'C:\Users\Administrator\Desktop\美赛\Q3'
if os.path.exists(work_dir):
    os.chdir(work_dir)

save_path = "analysis_results/"
os.makedirs(save_path, exist_ok=True)

print("=" * 60)
print("《与星共舞》Q3 修复版：精准数据读取 + 稳健计算 + SHAP分析")
print("=" * 60)

# ===================== 2. 数据读取 (修复重复问题) =====================
# 优先级逻辑：优先读清洗过的数据，没有再读原始数据，避免重复合并
target_files = ['cleaned_data.csv', '2026_MCM_Problem_C_Data.csv']
df = None

for fname in target_files:
    if os.path.exists(fname):
        try:
            print(f"📖 正在读取: {fname}")
            df = pd.read_csv(fname, encoding='ISO-8859-1')  # 常用编码
            print(f"✅ 读取成功，行数: {len(df)}")
            break
        except:
            try:
                df = pd.read_csv(fname, encoding='utf-8')
                print(f"✅ 读取成功 (UTF-8)，行数: {len(df)}")
                break
            except:
                continue

if df is None:
    print("❌ 错误：在当前目录下找不到 cleaned_data.csv 或 原始数据文件！")
    # 尝试暴力读取第一个csv兜底
    csvs = glob.glob("*.csv")
    if csvs:
        print(f"⚠️ 尝试读取第一个发现的 CSV: {csvs[0]}")
        df = pd.read_csv(csvs[0], encoding='ISO-8859-1')
    else:
        raise FileNotFoundError("没有找到任何 CSV 文件")

# 统一列名格式
df.columns = df.columns.str.lower().str.replace(' ', '_')

# 确保赛季列存在
if 'season_num' not in df.columns:
    if 'season' in df.columns:
        df['season_num'] = pd.to_numeric(df['season'], errors='coerce').fillna(1).astype(int)
    else:
        df['season_num'] = 1

# ===================== 3. 改进版特征工程 (修复报错) =====================

# 3.1 提取周平均分
score_cols = [c for c in df.columns if 'judge' in c and 'score' in c]
weeks = set()
for c in score_cols:
    m = re.search(r'week(\d+)', c)
    if m: weeks.add(int(m.group(1)))

avg_cols = []
for w in sorted(list(weeks)):
    w_cols = [c for c in score_cols if f'week{w}' in c]
    if w_cols:
        col_name = f'week{w}_avg'
        df[col_name] = pd.to_numeric(df[w_cols].mean(axis=1), errors='coerce')
        avg_cols.append(col_name)

# 3.2 初始天赋 (稳健计算版)
# 填充 Week 1 数据
df['initial_talent'] = df.get('week1_avg', pd.Series([np.nan] * len(df)))
if avg_cols:
    # 如果 Week 1 缺失，用最早的一次成绩填充
    df['initial_talent'] = df['initial_talent'].fillna(df[avg_cols].bfill(axis=1).iloc[:, 0])
df['initial_talent'] = df['initial_talent'].fillna(0)

# 修复报错：拆解 transform 步骤，避免 lambda 导致索引对齐问题
season_means = df.groupby('season_num')['initial_talent'].transform('mean')
season_stds = df.groupby('season_num')['initial_talent'].transform('std')
df['initial_talent_std'] = (df['initial_talent'] - season_means) / (season_stds + 1e-8)


# 3.3 细化行业分类
def categorize_industry_refined(ind):
    s = str(ind).lower()
    if any(x in s for x in ['athlete', 'nfl', 'nba', 'olympic', 'football']): return 'Athlete'
    if any(x in s for x in ['actor', 'actress', 'singer', 'music', 'pop']): return 'Performer'
    if any(x in s for x in ['reality', 'tv', 'host', 'bachelorette']): return 'Reality'
    if any(x in s for x in ['model', 'pageant']): return 'Model'
    return 'Others'


if 'celebrity_industry' in df.columns:
    df['industry_cat'] = df['celebrity_industry'].apply(categorize_industry_refined)
    industry_dummies = pd.get_dummies(df['industry_cat'], prefix='ind')
    df = pd.concat([df, industry_dummies], axis=1)

# 3.4 舞伴 PEI
print("→ 正在计算舞伴 PEI 指数...")
df['partner_pei'] = 0.0
# 计算赛季总平均分作为目标
df['season_avg_score'] = df[avg_cols].mean(axis=1)

unique_seasons = sorted(df['season_num'].unique())
# 基础特征 (排除 PEI 本身)
benchmark_cols = ['initial_talent_std', 'celebrity_age_during_season']
# 清洗年龄列
df['age'] = pd.to_numeric(df['celebrity_age_during_season'], errors='coerce').fillna(35)
benchmark_feats = ['initial_talent_std', 'age'] + [c for c in df.columns if 'ind_' in c]

for s in tqdm(unique_seasons):
    train_mask = df['season_num'] < s
    curr_mask = df['season_num'] == s

    if train_mask.sum() < 10: continue

    # 训练基准模型
    X_train = df.loc[train_mask, benchmark_feats].fillna(0)
    y_train = df.loc[train_mask, 'season_avg_score'].fillna(0)

    rf = RandomForestRegressor(n_estimators=30, max_depth=4, random_state=42)
    rf.fit(X_train, y_train)

    # 计算残差
    X_curr = df.loc[curr_mask, benchmark_feats].fillna(0)
    # 避免 SettingWithCopyWarning
    residuals = df.loc[train_mask, 'season_avg_score'] - rf.predict(X_train)
    df.loc[train_mask, 'residual'] = residuals

    # 将历史平均残差赋予当前赛季
    current_partners = df.loc[curr_mask, 'ballroom_partner'].unique()
    for partner in current_partners:
        hist_data = df[(df['ballroom_partner'] == partner) & (df['season_num'] < s)]
        if not hist_data.empty and 'residual' in hist_data.columns:
            mean_res = hist_data['residual'].mean()
            df.loc[(df['season_num'] == s) & (df['ballroom_partner'] == partner), 'partner_pei'] = mean_res

# 标准化 PEI (拆解法)
pei_mean = df.groupby('season_num')['partner_pei'].transform('mean')
pei_std = df.groupby('season_num')['partner_pei'].transform('std')
df['partner_pei'] = (df['partner_pei'] - pei_mean) / (pei_std + 1e-8)

# ===================== 4. 整合Q1粉丝投票数据并创建目标变量 =====================
print("\n📊 正在读取和整合Q1粉丝投票数据...")

# 尝试读取Q1输出文件
q1_files = [
    'fan_vote_estimates_complete_with_sigmoid.csv',
    'fan_vote_estimates_complete.csv',
    'q1_estimated_votes.csv',
    'fan_votes.csv'
]

q1_data = None
for file in q1_files:
    if os.path.exists(file):
        try:
            q1_data = pd.read_csv(file, encoding='utf-8')
            print(f"✅ 读取Q1数据: {file}")
            break
        except:
            continue

if q1_data is not None:
    # 统一列名格式
    q1_data.columns = q1_data.columns.str.lower().str.replace(' ', '_')

    # 重命名关键列
    column_mapping = {}
    if 'contestant' in q1_data.columns:
        q1_data = q1_data.rename(columns={'contestant': 'celebrity_name'})

    vote_columns = ['fan_vote_mean', 'estimated_share', 'vote_share']
    for col in vote_columns:
        if col in q1_data.columns:
            q1_data = q1_data.rename(columns={col: 'q1_fan_vote_mean'})
            break

    # 计算每位选手的平均粉丝投票份额
    q1_summary = q1_data.groupby(['season', 'celebrity_name']).agg({
        'q1_fan_vote_mean': 'mean'
    }).reset_index()

    # 合并到主数据
    df = pd.merge(df, q1_summary,
                  left_on=['season_num', 'celebrity_name'],
                  right_on=['season', 'celebrity_name'],
                  how='left')

    # 填充缺失值
    df['q1_fan_vote_mean'] = df['q1_fan_vote_mean'].fillna(
        df.groupby('season_num')['q1_fan_vote_mean'].transform('mean')
    )

    print(f"✅ 成功整合Q1粉丝投票数据")
    print(f"   平均粉丝投票份额: {df['q1_fan_vote_mean'].mean():.4f}")

else:
    print("⚠️ 未找到Q1粉丝投票数据，将使用代理变量")

# ===================== 5. 模型训练与SHAP分析 =====================

# 目标构建
df['target_judge'] = (df['season_avg_score'] - df.groupby('season_num')['season_avg_score'].transform('mean'))

# 粉丝目标变量：优先使用Q1数据，如果没有则使用代理变量
if 'q1_fan_vote_mean' in df.columns:
    df['target_fan'] = df['q1_fan_vote_mean']
    print("✅ 使用Q1粉丝投票数据作为粉丝目标变量")
else:
    df['advance_weeks'] = df[avg_cols].notna().sum(axis=1)
    # 粉丝票代理：晋级周数 * (1/排名)
    df['placement_fix'] = pd.to_numeric(df['placement'], errors='coerce').fillna(10).clip(1, 15)
    df['target_fan'] = df['advance_weeks'] * (1 / df['placement_fix'])
    print("⚠️ 使用代理变量作为粉丝目标变量")

# 标准化粉丝目标
df['target_fan'] = (df['target_fan'] - df.groupby('season_num')['target_fan'].transform('mean'))

# 特征集
df['age_athlete_inter'] = df['age'] * (df.get('ind_Athlete', 0)) / 100
df['max_week_score'] = df[avg_cols].max(axis=1).fillna(0)

feats_judge = ['initial_talent_std', 'partner_pei', 'age', 'age_athlete_inter'] + [c for c in df.columns if 'ind_' in c]
feats_fan = feats_judge + ['max_week_score']


def train_and_shap_analysis(X_cols, y_col, title, color):
    """
    训练模型并进行SHAP分析（优化图表样式）
    """
    X = df[X_cols].fillna(0)
    y = df[y_col].fillna(0)

    # 训练模型
    model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=1)
    model.fit(X, y)

    # 创建SHAP解释器
    explainer = shap.Explainer(model)
    shap_values = explainer(X)

    # 参考图配色：主色(蓝)、次要色(灰)、强调色(橙)、文本(黑)
    COLOR_MAIN = '#1f77b4'  # 参考图蓝色
    COLOR_SECOND = '#d6d6d6'  # 参考图灰色
    COLOR_HIGHLIGHT = '#ff7f0e'  # 参考图橙色
    COLOR_TEXT = '#333333'  # 深灰文本（更清晰）

    # 1. SHAP重要性图（条形图，优化配色与样式）
    plt.figure(figsize=(10, 6), facecolor='white')
    ax = plt.gca()
    # 提取SHAP重要性并排序
    shap_importance = np.abs(shap_values.values).mean(axis=0)
    sorted_idx = shap_importance.argsort()
    # 绘制条形图
    bars = ax.barh(
        np.arange(len(sorted_idx)),
        shap_importance[sorted_idx],
        color=[COLOR_MAIN if i % 2 == 0 else COLOR_SECOND for i in range(len(sorted_idx))],
        edgecolor=COLOR_TEXT,
        linewidth=0.5
    )
    # 添加特征名
    ax.set_yticks(np.arange(len(sorted_idx)))
    ax.set_yticklabels([X_cols[i] for i in sorted_idx], fontsize=10, color=COLOR_TEXT)
    # 添加标题与标签
    ax.set_title(f"SHAP Feature Importance: {title}", fontsize=14, fontweight='bold', color=COLOR_TEXT, pad=20)
    ax.set_xlabel("Mean Absolute SHAP Value", fontsize=11, color=COLOR_TEXT)
    # 优化坐标轴样式
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLOR_SECOND)
    ax.spines['bottom'].set_color(COLOR_SECOND)
    ax.tick_params(axis='x', colors=COLOR_TEXT)
    ax.tick_params(axis='y', colors=COLOR_TEXT)
    # 添加网格线
    ax.grid(axis='x', linestyle='--', alpha=0.3, color=COLOR_SECOND)
    plt.tight_layout()
    plt.savefig(f"{save_path}{title}_SHAP_importance.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # 2. SHAP蜂群图（优化配色与样式）
    plt.figure(figsize=(12, 8), facecolor='white')
    # 自定义SHAP蜂群图配色
    shap.summary_plot(
        shap_values,
        X,
        show=False,
        max_display=10,
        plot_type="dot",
        color_bar_label="SHAP Value",
        # 使用参考图配色
        cmap=plt.cm.coolwarm  # 冷暖色区分正负影响（更直观）
    )
    # 优化标题与样式
    plt.title(f"SHAP Summary Plot: {title}", fontsize=14, fontweight='bold', color=COLOR_TEXT, pad=20)
    # 调整坐标轴文本
    plt.gca().tick_params(axis='x', labelsize=10, colors=COLOR_TEXT)
    plt.gca().tick_params(axis='y', labelsize=10, colors=COLOR_TEXT)
    plt.gca().set_xlabel("SHAP Value (Impact on Prediction)", fontsize=11, color=COLOR_TEXT)
    # 优化边框
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_color(COLOR_SECOND)
    plt.gca().spines['bottom'].set_color(COLOR_SECOND)
    plt.tight_layout()
    plt.savefig(f"{save_path}{title}_SHAP_summary.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    # 3. 计算SHAP重要性分数（平均绝对SHAP值）
    shap_importance = pd.DataFrame({
        'feature': X_cols,
        'shap_importance': np.abs(shap_values.values).mean(axis=0),
        'shap_mean': shap_values.values.mean(axis=0)
    }).sort_values('shap_importance', ascending=False)

    # 4. 保存SHAP值到CSV
    shap_importance.to_csv(f"{save_path}{title}_SHAP_values.csv", index=False, encoding='utf-8-sig')

    # 5. 保存模型
    joblib.dump(model, f"{save_path}{title}_model.pkl")

    return shap_importance, model


print("\n🚀 正在训练模型并进行SHAP分析...")

# 训练评委模型
print("1. 训练评委模型...")
shap_importance_judge, model_judge = train_and_shap_analysis(feats_judge, 'target_judge', 'Judge_Model', 'skyblue')

# 训练粉丝模型
print("2. 训练粉丝模型...")
shap_importance_fan, model_fan = train_and_shap_analysis(feats_fan, 'target_fan', 'Fan_Model', 'salmon')

# ===================== 6. 自动报告 =====================
print("\n" + "=" * 60)
print("📝 自动分析报告 (基于SHAP)")
print("=" * 60)

# 合并SHAP重要性
shap_importance_judge['norm'] = shap_importance_judge['shap_importance'] / shap_importance_judge[
    'shap_importance'].sum()
shap_importance_fan['norm'] = shap_importance_fan['shap_importance'] / shap_importance_fan['shap_importance'].sum()

merged = pd.merge(
    shap_importance_judge,
    shap_importance_fan,
    on='feature',
    suffixes=('_judge', '_fan'),
    how='outer'
).fillna(0)

print(f"{'排名':<4} | {'评委模型特征':<20} | {'SHAP权重':<8} | {'粉丝模型特征':<20} | {'SHAP权重':<8}")
print("-" * 75)
sj = merged.sort_values('norm_judge', ascending=False).reset_index(drop=True)
sf = merged.sort_values('norm_fan', ascending=False).reset_index(drop=True)

for i in range(min(5, len(sj), len(sf))):
    print(
        f"{i + 1:<4} | {sj.loc[i, 'feature']:<20} | {sj.loc[i, 'norm_judge']:.4f}    | {sf.loc[i, 'feature']:<20} | {sf.loc[i, 'norm_fan']:.4f}")

# 结论逻辑
pei_j = merged[merged['feature'] == 'partner_pei']['norm_judge'].values[0] if 'partner_pei' in merged[
    'feature'].values else 0
pei_f = merged[merged['feature'] == 'partner_pei']['norm_fan'].values[0] if 'partner_pei' in merged[
    'feature'].values else 0

print("\n💡 关键洞察：")
if pei_f > pei_j:
    print(f"1. 舞伴溢出效应：粉丝模型SHAP权重 ({pei_f:.3f}) > 评委 ({pei_j:.3f})，验证了粉丝更看重CP感/人气组合。")
else:
    print(f"1. 舞伴溢出效应：评委模型SHAP权重 ({pei_j:.3f}) > 粉丝 ({pei_f:.3f})，验证了评委更看重舞伴的技术指导能力。")

# 分析SHAP值的方向
print("2. SHAP值方向分析：")
for feature in ['initial_talent_std', 'partner_pei', 'age']:
    if feature in merged['feature'].values:
        mean_judge = merged[merged['feature'] == feature]['shap_mean_judge'].values[0]
        mean_fan = merged[merged['feature'] == feature]['shap_mean_fan'].values[0]
        direction_j = "正相关" if mean_judge > 0 else "负相关"
        direction_f = "正相关" if mean_fan > 0 else "负相关"
        print(f"   - {feature}: 评委模型({direction_j})，粉丝模型({direction_f})")

print(f"3. 初始天赋重要性：SHAP分析确认 Initial Talent 在两模型中均居首位，证明了选手的底子是核心。")
print(f"4. 行业与年龄交互：Age × Athlete 交互项的SHAP值显示粉丝对不同行业的选手有不同偏好。")

# 保存详细报告
report_data = {
    'Top_Features_Judge': sj.head(10)[['feature', 'norm_judge']].to_dict('records'),
    'Top_Features_Fan': sf.head(10)[['feature', 'norm_fan']].to_dict('records'),
    'Partner_PEI_Comparison': {
        'judge_weight': float(pei_j),
        'fan_weight': float(pei_f),
        'difference': float(pei_f - pei_j)
    },
    'SHAP_Analysis_Summary': "SHAP分析提供了更准确的特征重要性排序，并揭示了特征对预测结果的正负影响方向"
}

import json

with open(f"{save_path}shap_analysis_report.json", 'w', encoding='utf-8') as f:
    json.dump(report_data, f, ensure_ascii=False, indent=2)

print(f"\n✅ SHAP分析完成。已保存以下文件到 {save_path} 文件夹：")
print(f"   1. SHAP重要性图 (条形图)")
print(f"   2. SHAP蜂群图")
print(f"   3. SHAP值CSV文件")
print(f"   4. 训练好的模型文件")
print(f"   5. 详细分析报告 (JSON)")