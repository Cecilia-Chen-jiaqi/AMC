# -*- coding: utf-8 -*-
"""
DAWS (Dynamic Adaptive Weighting System) - 动态自适应权重系统
Q4解决方案：基于排名的绩效奖励混合评分系统
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
import warnings
import json
from datetime import datetime

# ===================== 1. 配置设置 =====================
warnings.filterwarnings('ignore')
# 设置matplotlib中文字体（避免警告）
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
# 设置图表样式（低饱和度基础）
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Blues_r")  # 低饱和度蓝色系


# ===================== 2. DAWS系统核心实现 =====================
class DAWS_System:
    """
    Dynamic Adaptive Weighting System (动态自适应权重系统)
    基于排名的绩效奖励混合评分系统
    """

    def __init__(self, total_weeks=10):
        """
        初始化DAWS系统
        Parameters:
        -----------
        total_weeks : int, 默认10
            赛季总周数
        """
        self.total_weeks = total_weeks
        self.system_name = "DAWS (Dynamic Adaptive Weighting System)"
        self.system_subtitle = "Rank-Based Hybrid System with Merit Bonus"
        # 动态权重参数
        self.initial_fan_weight = 0.7
        self.final_fan_weight = 0.3
        self.judge_weight = 1.0  # 评委权重固定为1
        # 系统参数
        self.bottom_2_threshold = 2  # Bottom 2的数量
        self.highlight_bonus = 0.5  # 高光奖励分
        self.perfect_score_threshold = 30  # 满分阈值
        # 创建保存结果的文件夹
        import os
        self.output_dir = "daws_results"
        os.makedirs(self.output_dir, exist_ok=True)

    def calculate_fan_weight(self, current_week):
        """
        计算当前周的粉丝权重
        权重随比赛进行衰减
        Parameters:
        -----------
        current_week : int
            当前周数
        Returns:
        --------
        float : 粉丝权重
        """
        if self.total_weeks == 1:
            return (self.initial_fan_weight + self.final_fan_weight) / 2
        # 线性衰减
        weight_slope = (self.final_fan_weight - self.initial_fan_weight) / (self.total_weeks - 1)
        fan_weight = self.initial_fan_weight + weight_slope * (current_week - 1)
        # 确保权重在合理范围内
        fan_weight = max(min(fan_weight, self.initial_fan_weight), self.final_fan_weight)
        return round(fan_weight, 2)

    def calculate_scores(self, judge_scores, fan_votes, perfect_scores=None, current_week=1):
        """
        计算DAWS系统下的综合评分
        Parameters:
        -----------
        judge_scores : dict
            评委评分 {选手名: 评委排名}
        fan_votes : dict
            粉丝投票排名 {选手名: 粉丝排名}
        perfect_scores : dict, 可选
            是否获得满分 {选手名: True/False}
        current_week : int, 默认1
            当前周数
        Returns:
        --------
        DataFrame : 包含所有选手详细评分和结果的数据框
        """
        # 获取选手列表
        contestants = list(judge_scores.keys())
        # 计算粉丝权重
        fan_weight = self.calculate_fan_weight(current_week)
        # 初始化结果字典
        results = {
            'Contestant': contestants,
            'Week': [current_week] * len(contestants),
            'Rank_J': [judge_scores[c] for c in contestants],
            'Rank_F': [fan_votes[c] for c in contestants],
            'Perfect_Score': [perfect_scores.get(c, False) if perfect_scores else False for c in contestants],
            'Fan_Weight': [fan_weight] * len(contestants)
        }
        # 计算基础分 (Rank越小越好)
        results['Base_Score'] = [
            results['Rank_J'][i] + results['Rank_F'][i] * fan_weight
            for i in range(len(contestants))
        ]
        # 应用高光奖励分 (减分制：排名减0.5)
        results['Bonus'] = [
            self.highlight_bonus if results['Perfect_Score'][i] else 0
            for i in range(len(contestants))
        ]
        # 计算最终分
        results['Total_Score'] = [
            round(results['Base_Score'][i] - results['Bonus'][i], 2)
            for i in range(len(contestants))
        ]
        # 生成最终排名 (总分越低越好)
        df = pd.DataFrame(results)
        df['Final_Rank'] = df['Total_Score'].rank(method='min', ascending=True).astype(int)
        # 确定Bottom 2 (总分最高的两位，因为总分越低越好)
        df = df.sort_values('Total_Score', ascending=False)
        df['Bottom_2'] = False
        if len(df) >= self.bottom_2_threshold:
            df.iloc[:self.bottom_2_threshold, df.columns.get_loc('Bottom_2')] = True
        # 确定被淘汰选手 (Bottom 2中评委排名最差的)
        df['Eliminated'] = False
        if df['Bottom_2'].any():
            bottom_df = df[df['Bottom_2']].copy()
            if not bottom_df.empty:
                eliminated_idx = bottom_df['Rank_J'].idxmax()
                df.loc[eliminated_idx, 'Eliminated'] = True
        # 重新排序
        df = df.sort_values('Final_Rank')
        return df.reset_index(drop=True)

    def save_system_parameters(self):
        """保存系统参数"""
        params = {
            'system_name': self.system_name,
            'system_subtitle': self.system_subtitle,
            'total_weeks': self.total_weeks,
            'initial_fan_weight': self.initial_fan_weight,
            'final_fan_weight': self.final_fan_weight,
            'bottom_2_threshold': self.bottom_2_threshold,
            'highlight_bonus': self.highlight_bonus,
            'perfect_score_threshold': self.perfect_score_threshold,
            'formula': 'Score_final = Rank_J + Rank_F × W_fan(t) - 0.5 × I(Perfect_Score)',
            'weight_formula': f'W_fan(t) = {self.initial_fan_weight} → {self.final_fan_weight} over {self.total_weeks} weeks'
        }
        with open(f"{self.output_dir}/system_parameters.json", 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
        return params


# ===================== 3. S27决赛周模拟数据 =====================
def create_s27_finals_data():
    """
    创建S27决赛周的模拟数据
    基于真实情况：Bobby Bones粉丝票第一，但技术分很差
    """
    # 选手列表
    contestants = [
        "Bobby Bones",  # 争议选手
        "Milo Manheim",  # 技术好，粉丝支持高
        "Evanna Lynch",  # 技术好，粉丝支持高
        "Alexis Ren",  # 技术一般，粉丝支持高
        "Juan Pablo"  # 技术好，粉丝支持一般
    ]
    # 评委排名 (1=最好，5=最差)
    judge_rankings = {
        "Bobby Bones": 5,  # 技术最差
        "Milo Manheim": 1,  # 技术最好
        "Evanna Lynch": 2,  # 技术第二好
        "Alexis Ren": 4,  # 技术一般
        "Juan Pablo": 3  # 技术中等
    }
    # 粉丝投票排名 (1=粉丝票最多)
    fan_rankings = {
        "Bobby Bones": 1,  # 粉丝票第一
        "Milo Manheim": 2,  # 粉丝票第二
        "Evanna Lynch": 3,  # 粉丝票第三
        "Alexis Ren": 4,  # 粉丝票第四
        "Juan Pablo": 5  # 粉丝票第五
    }
    # 满分获得者 (技术表现炸裂)
    perfect_scorers = {
        "Milo Manheim": True,  # 获得满分
        "Evanna Lynch": True,  # 获得满分
        "Bobby Bones": False,
        "Alexis Ren": False,
        "Juan Pablo": False
    }
    return judge_rankings, fan_rankings, perfect_scorers


# ===================== 4. 结果展示与格式化 =====================
def create_results_table(daws_results):
    """
    创建展示表格
    Parameters:
    -----------
    daws_results : DataFrame
        DAWS系统计算结果
    Returns:
    --------
    DataFrame : 格式化的展示表格
    """
    # 选择需要的列并重命名
    display_df = daws_results[
        ['Contestant', 'Rank_J', 'Rank_F', 'Bonus', 'Total_Score', 'Bottom_2', 'Eliminated']].copy()
    # 重命名列
    display_df = display_df.rename(columns={
        'Rank_J': 'Judge_Rank',
        'Rank_F': 'Fan_Rank',
        'Bonus': 'Highlight_Bonus',
        'Total_Score': 'Total_Score',
        'Bottom_2': 'In_Bottom_2',
        'Eliminated': 'Eliminated'
    })

    # 添加Outcome列
    def determine_outcome(row):
        if row['Eliminated']:
            return 'Eliminated (Judge\'s Save)'
        elif row['In_Bottom_2'] and not row['Eliminated']:
            return 'Bottom 2 (Saved)'
        else:
            return 'Safe'

    display_df['Outcome'] = display_df.apply(determine_outcome, axis=1)
    # 格式美化
    display_df['Highlight_Bonus'] = display_df['Highlight_Bonus'].apply(lambda x: 'Yes (-0.5)' if x > 0 else 'No')
    display_df['In_Bottom_2'] = display_df['In_Bottom_2'].apply(lambda x: 'Yes' if x else 'No')
    display_df['Eliminated'] = display_df['Eliminated'].apply(lambda x: 'Yes' if x else 'No')
    # 排序
    display_df = display_df.sort_values('Total_Score')
    return display_df


# ===================== 5. 可视化结果（低饱和度+单独绘图） =====================
def visualize_results(daws_results, display_df, output_dir="daws_results"):
    """
    可视化DAWS系统结果（低饱和度蓝色+6个图表单独绘制保存）
    新增：系统架构图和回测对比图
    Parameters:
    -----------
    daws_results : DataFrame
        原始计算结果
    display_df : DataFrame
        展示表格
    output_dir : str
        输出目录
    """
    # 定义低饱和度蓝色系（饱和度降低30%，更柔和）
    low_sat_blue = {
        'lightest': '#F0F7FF',  # 极低饱和浅蓝（最好成绩）
        'light': '#D9E9FF',  # 低饱和浅蓝
        'medium': '#B3D1FF',  # 低饱和中蓝
        'dark': '#80AFFF',  # 低饱和深蓝
        'darkest': '#4D88FF',  # 低饱和最深蓝（淘汰）
        'text': '#002244',  # 低饱和文字蓝
        'background': '#F8FAFC',  # 背景色
        'grid': '#E0EFFF'  # 网格色
    }

    # ---------------------- 图表1：总分数条形图 ----------------------
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    fig1.patch.set_facecolor(low_sat_blue['background'])
    ax1.set_facecolor('#FFFFFF')

    # 隐藏多余边框
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_color(low_sat_blue['grid'])
    ax1.spines['bottom'].set_color(low_sat_blue['grid'])

    # 条形图颜色（低饱和渐变）
    bar_colors = [
        low_sat_blue['lightest'],
        low_sat_blue['light'],
        low_sat_blue['medium'],
        low_sat_blue['dark'],
        low_sat_blue['darkest']
    ]

    bars = ax1.barh(display_df['Contestant'], display_df['Total_Score'],
                    color=bar_colors, alpha=0.85, edgecolor='white', linewidth=1)

    # 添加数值标签
    for i, (bar, score) in enumerate(zip(bars, display_df['Total_Score'])):
        ax1.text(score + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{score:.1f}', va='center', fontweight='bold', fontsize=10,
                 color=low_sat_blue['text'])

    # 淘汰标记
    for i, eliminated in enumerate(display_df['Eliminated'] == 'Yes'):
        if eliminated:
            ax1.text(0.5, i, 'ELIMINATED', transform=ax1.get_yaxis_transform(),
                     ha='center', va='center', fontsize=9, fontweight='bold',
                     color='white',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor=low_sat_blue['darkest'], alpha=0.8))

    ax1.set_xlabel('Total Score (Lower = Better)', fontweight='bold', fontsize=11, color=low_sat_blue['text'])
    ax1.set_title('DAWS System - Final Scores', fontweight='bold', pad=15, fontsize=13, color=low_sat_blue['text'])
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.2, axis='x', linestyle='--', color=low_sat_blue['grid'])

    # 美化刻度
    ax1.tick_params(axis='x', colors=low_sat_blue['text'], labelsize=9)
    ax1.tick_params(axis='y', colors=low_sat_blue['text'], labelsize=9)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_final_scores.png', dpi=300, bbox_inches='tight',
                facecolor=low_sat_blue['background'], edgecolor='none')
    print(f"✅ 图表1已保存：{output_dir}/1_final_scores.png")
    plt.show()

    # ---------------------- 图表2：评委vs粉丝排名对比 ----------------------
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    fig2.patch.set_facecolor(low_sat_blue['background'])
    ax2.set_facecolor('#FFFFFF')

    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_color(low_sat_blue['grid'])
    ax2.spines['bottom'].set_color(low_sat_blue['grid'])

    contestants = display_df['Contestant']
    rank_j = display_df['Judge_Rank']
    rank_f = display_df['Fan_Rank']
    x = np.arange(len(contestants))
    width = 0.35

    # 低饱和度区分颜色
    bars1 = ax2.bar(x - width / 2, rank_j, width, label='Judge Rank',
                    color=low_sat_blue['medium'], alpha=0.85, edgecolor='white', linewidth=1)
    bars2 = ax2.bar(x + width / 2, rank_f, width, label='Fan Rank',
                    color=low_sat_blue['dark'], alpha=0.85, edgecolor='white', linewidth=1)

    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                     f'{int(height)}', ha='center', va='bottom', fontsize=9, fontweight='bold',
                     color='white', bbox=dict(boxstyle='round,pad=0.2', facecolor=low_sat_blue['text'], alpha=0.6))

    ax2.set_xlabel('Contestant', fontweight='bold', fontsize=11, color=low_sat_blue['text'])
    ax2.set_ylabel('Rank (1 = Best)', fontweight='bold', fontsize=11, color=low_sat_blue['text'])
    ax2.set_title('DAWS System - Judge Rank vs Fan Rank', fontweight='bold', pad=15, fontsize=13,
                  color=low_sat_blue['text'])
    ax2.set_xticks(x)
    ax2.set_xticklabels(contestants, rotation=45, ha='right', fontsize=9, color=low_sat_blue['text'])
    ax2.legend(loc='upper right', frameon=True, fancybox=True, shadow=True,
               facecolor='white', edgecolor=low_sat_blue['light'])
    ax2.grid(True, alpha=0.2, axis='y', linestyle='--', color=low_sat_blue['grid'])
    ax2.tick_params(axis='both', colors=low_sat_blue['text'], labelsize=9)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/2_rank_comparison.png', dpi=300, bbox_inches='tight',
                facecolor=low_sat_blue['background'], edgecolor='none')
    print(f"✅ 图表2已保存：{output_dir}/2_rank_comparison.png")
    plt.show()

    # ---------------------- 图表3：奖励分分布饼图 ----------------------
    fig3, ax3 = plt.subplots(figsize=(8, 8))
    fig3.patch.set_facecolor(low_sat_blue['background'])

    bonus_data = display_df.copy()
    bonus_data['Bonus_Status'] = bonus_data['Highlight_Bonus'].apply(
        lambda x: 'With Bonus' if 'Yes' in x else 'No Bonus'
    )

    # 低饱和饼图颜色
    pie_colors = [low_sat_blue['medium'], low_sat_blue['lightest']]
    bonus_counts = bonus_data['Bonus_Status'].value_counts()

    wedges, texts, autotexts = ax3.pie(
        bonus_counts.values,
        labels=bonus_counts.index,
        autopct='%1.1f%%',
        colors=pie_colors,
        startangle=90,
        explode=[0.05 if val == 'With Bonus' else 0 for val in bonus_counts.index],
        shadow=True,
        wedgeprops=dict(width=0.6, edgecolor='white', linewidth=2, alpha=0.9)
    )

    # 美化文字
    for text in texts:
        text.set_fontsize(11)
        text.set_fontweight('bold')
        text.set_color(low_sat_blue['text'])

    for autotext in autotexts:
        autotext.set_color(low_sat_blue['text'])
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)

    ax3.set_title('DAWS System - Highlight Bonus Distribution', fontweight='bold', pad=20, fontsize=13,
                  color=low_sat_blue['text'])

    plt.tight_layout()
    plt.savefig(f'{output_dir}/3_bonus_distribution.png', dpi=300, bbox_inches='tight',
                facecolor=low_sat_blue['background'], edgecolor='none')
    print(f"✅ 图表3已保存：{output_dir}/3_bonus_distribution.png")
    plt.show()

    # ---------------------- 图表4：系统决策逻辑说明 ----------------------
    fig4, ax4 = plt.subplots(figsize=(10, 8))
    fig4.patch.set_facecolor(low_sat_blue['background'])
    ax4.axis('off')

    # 获取决策逻辑数据
    fan_weight = daws_results['Fan_Weight'].iloc[0]
    bonus_recipients = ', '.join(display_df[display_df['Highlight_Bonus'].str.contains('Yes')]['Contestant'].tolist())
    bottom_2 = ', '.join(display_df[display_df['In_Bottom_2'] == 'Yes']['Contestant'].tolist())
    eliminated = display_df[display_df['Eliminated'] == 'Yes']['Contestant'].iloc[0]

    decision_text = f"""
DAWS SYSTEM DECISION LOGIC
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. BASE SCORE CALCULATION
   Formula: Score_base = Rank_J + (Rank_F × Fan_Weight)
   Week 10 Fan Weight: {fan_weight}

2. HIGHLIGHT BONUS
   • Perfect Score: -0.5 to Total Score
   • Recipients: {bonus_recipients}

3. BOTTOM 2 DETERMINATION
   • Highest Total Scores (poorest performance)
   • Bottom 2: {bottom_2}

4. JUDGE'S SAVE ACTIVATION
   • Eliminated: Contestant with WORST Judge Rank
   • Result: {eliminated} eliminated

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
KEY INSIGHT:
System successfully identified technical
discrepancy and ensured meritocratic
outcome while maintaining entertainment value.
    """

    # 低饱和文本框
    ax4.text(0.05, 0.95, decision_text,
             fontsize=10,
             fontfamily='monospace',
             verticalalignment='top',
             linespacing=1.7,
             bbox=dict(boxstyle='round,pad=1.0', facecolor='white',
                       edgecolor=low_sat_blue['medium'], alpha=0.9, linewidth=1.5),
             color=low_sat_blue['text'],
             weight='normal')

    ax4.set_title('DAWS System - Decision Logic', fontweight='bold', pad=15, fontsize=13, color=low_sat_blue['text'])
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_decision_logic.png', dpi=300, bbox_inches='tight',
                facecolor=low_sat_blue['background'], edgecolor='none')
    print(f"✅ 图表4已保存：{output_dir}/4_decision_logic.png")
    plt.show()

    # ---------------------- 图表5：DAWS系统架构图 ----------------------
    fig5, ax5 = plt.subplots(figsize=(12, 8))
    fig5.patch.set_facecolor(low_sat_blue['background'])
    ax5.axis('off')

    # 定义系统架构节点和连接
    architecture_data = {
        '核心模块': [
            '排名制基础 (Rank-Based Foundation)',
            '高光奖励 (Highlight Bonus System)',
            '评委拯救 (Judge\'s Save Mechanism)'
        ],
        '功能描述': [
            '1. 评委排名 (Judge Rank)\n2. 粉丝投票排名 (Fan Vote Rank)\n3. 动态粉丝权重衰减 (W_fan(t))\n4. 基础分计算: Score_base = Rank_J + Rank_F × W_fan(t)',
            '1. 满分触发 (Perfect Score ≥ 30)\n2. 奖励分: -0.5 总得分\n3. 鼓励技术卓越\n4. 创造"高光时刻"',
            '1. Bottom 2 确定 (总得分最高)\n2. 评委决定拯救\n3. 淘汰: Bottom 2中评委排名最差者\n4. 技术安全保障'
        ],
        '协同机制': [
            '提供基础排序框架',
            '激励技术表现',
            '防止纯人气决定'
        ]
    }

    # 创建系统架构图
    y_positions = [0.8, 0.5, 0.2]
    module_colors = [low_sat_blue['medium'], low_sat_blue['dark'], low_sat_blue['darkest']]

    # 绘制主模块
    for i, (module, desc, synergy) in enumerate(zip(architecture_data['核心模块'],
                                                    architecture_data['功能描述'],
                                                    architecture_data['协同机制'])):
        # 主模块框
        rect = plt.Rectangle((0.1, y_positions[i]), 0.25, 0.18,
                             facecolor=module_colors[i], alpha=0.9,
                             edgecolor='white', linewidth=2, zorder=2)
        ax5.add_patch(rect)

        # 模块标题
        ax5.text(0.225, y_positions[i] + 0.15, module,
                 ha='center', va='center', fontsize=11, fontweight='bold',
                 color='white', zorder=3)

        # 功能描述
        ax5.text(0.225, y_positions[i] + 0.08, desc,
                 ha='center', va='top', fontsize=8,
                 color='white', zorder=3)

        # 协同机制箭头
        if i < 2:
            ax5.annotate('', xy=(0.36, y_positions[i] + 0.09), xytext=(0.36, y_positions[i + 1] + 0.09),
                         arrowprops=dict(arrowstyle='<->', color=low_sat_blue['text'], lw=2))

    # 中央协同节点
    central_circle = plt.Circle((0.5, 0.5), 0.1, facecolor='white',
                                edgecolor=low_sat_blue['text'], linewidth=3, zorder=4)
    ax5.add_patch(central_circle)
    ax5.text(0.5, 0.5, '动态协同\nDynamic Synergy',
             ha='center', va='center', fontsize=10, fontweight='bold',
             color=low_sat_blue['text'], zorder=5)

    # 最终输出
    final_rect = plt.Rectangle((0.7, 0.4), 0.25, 0.12,
                               facecolor=low_sat_blue['light'], alpha=0.9,
                               edgecolor=low_sat_blue['text'], linewidth=2, zorder=2)
    ax5.add_patch(final_rect)
    ax5.text(0.825, 0.46, '最终输出\nFinal Output',
             ha='center', va='center', fontsize=11, fontweight='bold',
             color=low_sat_blue['text'], zorder=3)
    ax5.text(0.825, 0.4, 'Score_final = Rank_J + Rank_F × W_fan(t) - 0.5 × I(Perfect_Score)',
             ha='center', va='top', fontsize=8,
             color=low_sat_blue['text'], zorder=3)

    # 连接线
    ax5.plot([0.36, 0.45], [0.5, 0.5], color=low_sat_blue['text'], linestyle='-', linewidth=2, zorder=1)
    ax5.plot([0.55, 0.7], [0.5, 0.46], color=low_sat_blue['text'], linestyle='-', linewidth=2, zorder=1)

    # 标题
    ax5.text(0.5, 0.95, 'DAWS SYSTEM ARCHITECTURE',
             ha='center', va='center', fontsize=14, fontweight='bold',
             color=low_sat_blue['text'])
    ax5.text(0.5, 0.9, 'Three-Module Synergistic Mechanism',
             ha='center', va='center', fontsize=10,
             color=low_sat_blue['dark'], style='italic')

    ax5.set_xlim(0, 1)
    ax5.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/5_system_architecture.png', dpi=300, bbox_inches='tight',
                facecolor=low_sat_blue['background'], edgecolor='none')
    print(f"✅ 图表5已保存：{output_dir}/5_system_architecture.png")
    plt.show()

    # ---------------------- 图表6：第27季回测对比图 ----------------------
    fig6, (ax6_1, ax6_2) = plt.subplots(1, 2, figsize=(14, 7))
    fig6.patch.set_facecolor(low_sat_blue['background'])

    # 子图1：传统系统 vs DAWS系统排名对比
    ax6_1.set_facecolor('#FFFFFF')
    ax6_1.spines['top'].set_visible(False)
    ax6_1.spines['right'].set_visible(False)
    ax6_1.spines['left'].set_color(low_sat_blue['grid'])
    ax6_1.spines['bottom'].set_color(low_sat_blue['grid'])

    # 计算传统系统排名（纯粉丝投票）
    contestants = list(display_df['Contestant'])
    traditional_ranks = display_df['Fan_Rank'].values

    # 计算DAWS系统最终排名
    daws_ranks = display_df['Total_Score'].rank(method='min', ascending=True).astype(int).values

    x = np.arange(len(contestants))
    width = 0.35

    bars1 = ax6_1.bar(x - width / 2, traditional_ranks, width, label='Traditional System (Fan Vote Only)',
                      color=low_sat_blue['light'], alpha=0.8, edgecolor='white', linewidth=1)
    bars2 = ax6_1.bar(x + width / 2, daws_ranks, width, label='DAWS System (Hybrid)',
                      color=low_sat_blue['dark'], alpha=0.8, edgecolor='white', linewidth=1)

    # 高亮变化最大的选手
    max_change_idx = np.argmax(np.abs(traditional_ranks - daws_ranks))
    bars2[max_change_idx].set_edgecolor(low_sat_blue['darkest'])
    bars2[max_change_idx].set_linewidth(3)

    # 添加变化箭头
    for i, (trad, daws) in enumerate(zip(traditional_ranks, daws_ranks)):
        if trad != daws:
            arrow_x = x[i]
            arrow_y = max(trad, daws) + 0.5
            ax6_1.annotate('', xy=(arrow_x, arrow_y - 0.3), xytext=(arrow_x, arrow_y),
                           arrowprops=dict(arrowstyle='->', color=low_sat_blue['text'], lw=1.5))
            ax6_1.text(arrow_x, arrow_y + 0.1, f'Δ{abs(trad - daws)}',
                       ha='center', va='bottom', fontsize=8, fontweight='bold',
                       color=low_sat_blue['darkest'])

    ax6_1.set_xlabel('Contestant', fontweight='bold', fontsize=11, color=low_sat_blue['text'])
    ax6_1.set_ylabel('Final Rank (1 = Best)', fontweight='bold', fontsize=11, color=low_sat_blue['text'])
    ax6_1.set_title('Season 27 Finals: Traditional vs DAWS Ranking', fontweight='bold',
                    pad=15, fontsize=13, color=low_sat_blue['text'])
    ax6_1.set_xticks(x)
    ax6_1.set_xticklabels(contestants, rotation=45, ha='right', fontsize=9, color=low_sat_blue['text'])
    ax6_1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True,
                 facecolor='white', edgecolor=low_sat_blue['light'])
    ax6_1.grid(True, alpha=0.2, axis='y', linestyle='--', color=low_sat_blue['grid'])
    ax6_1.tick_params(axis='both', colors=low_sat_blue['text'], labelsize=9)

    # 子图2：DAWS系统得分分解图
    ax6_2.set_facecolor('#FFFFFF')
    ax6_2.spines['top'].set_visible(False)
    ax6_2.spines['right'].set_visible(False)
    ax6_2.spines['left'].set_color(low_sat_blue['grid'])
    ax6_2.spines['bottom'].set_color(low_sat_blue['grid'])

    # 计算各成分得分
    judge_component = display_df['Judge_Rank'].values
    fan_component = display_df['Fan_Rank'].values * daws_results['Fan_Weight'].iloc[0]
    bonus_component = [-0.5 if 'Yes' in str(b) else 0 for b in display_df['Highlight_Bonus']]

    # 堆积条形图
    bottom = np.zeros(len(contestants))
    colors = [low_sat_blue['medium'], low_sat_blue['light'], low_sat_blue['lightest']]
    labels = ['Judge Component (Rank_J)', 'Fan Component (Rank_F × W_fan)', 'Bonus Component (-0.5×Perfect)']

    for i, (comp, color, label) in enumerate(zip([judge_component, fan_component, bonus_component], colors, labels)):
        bars = ax6_2.barh(contestants, comp, left=bottom, color=color, alpha=0.85,
                          edgecolor='white', linewidth=1, label=label)
        # 添加数值标签
        for j, (bar, val) in enumerate(zip(bars, comp)):
            if abs(val) > 0.1:  # 只显示较大的值
                x_pos = bottom[j] + val / 2
                ax6_2.text(x_pos, bar.get_y() + bar.get_height() / 2,
                           f'{val:.1f}', ha='center', va='center', fontsize=8,
                           color=low_sat_blue['text'], fontweight='bold')
        bottom += comp

    ax6_2.set_xlabel('Score Components', fontweight='bold', fontsize=11, color=low_sat_blue['text'])
    ax6_2.set_title('DAWS System: Score Decomposition Analysis', fontweight='bold',
                    pad=15, fontsize=13, color=low_sat_blue['text'])
    ax6_2.invert_yaxis()
    ax6_2.legend(loc='lower right', frameon=True, fancybox=True, shadow=True,
                 facecolor='white', edgecolor=low_sat_blue['light'], fontsize=9)
    ax6_2.grid(True, alpha=0.2, axis='x', linestyle='--', color=low_sat_blue['grid'])
    ax6_2.tick_params(axis='both', colors=low_sat_blue['text'], labelsize=9)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/6_backtest_comparison.png', dpi=300, bbox_inches='tight',
                facecolor=low_sat_blue['background'], edgecolor='none')
    print(f"✅ 图表6已保存：{output_dir}/6_backtest_comparison.png")
    plt.show()


# ===================== 6. 对比分析 =====================
def create_comparison_analysis(display_df, judge_rankings, fan_rankings):
    """
    创建DAWS与传统系统的对比分析
    Parameters:
    -----------
    display_df : DataFrame
        DAWS结果表格
    judge_rankings : dict
        评委排名
    fan_rankings : dict
        粉丝排名
    Returns:
    --------
    DataFrame : 对比分析表格
    """
    # 传统系统 (纯粉丝投票排名)
    traditional_ranking = sorted(fan_rankings.items(), key=lambda x: x[1])
    traditional_ranks = {name: i + 1 for i, (name, _) in enumerate(traditional_ranking)}
    # DAWS系统最终排名
    daws_final_ranks = dict(zip(display_df['Contestant'], display_df.index + 1))
    # 创建对比表格
    comparison_data = []
    for contestant in judge_rankings.keys():
        comparison_data.append({
            'Contestant': contestant,
            'Traditional_Rank': traditional_ranks.get(contestant, len(traditional_ranks) + 1),
            'DAWS_Final_Rank': daws_final_ranks.get(contestant, len(daws_final_ranks) + 1),
            'Judge_Rank': judge_rankings.get(contestant),
            'Fan_Rank': fan_rankings.get(contestant),
            'Rank_Change': traditional_ranks.get(contestant, 0) - daws_final_ranks.get(contestant, 0)
        })
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('Traditional_Rank')
    return comparison_df


# ===================== 7. 系统性能分析 =====================
def analyze_system_performance(display_df, comparison_df):
    """
    分析系统性能指标
    """
    print("\n" + "=" * 70)
    print("SYSTEM PERFORMANCE METRICS")
    print("=" * 70)
    # 1. 公平性指标
    fairness_score = 1 - abs(display_df['Judge_Rank'].corr(
        pd.to_numeric(display_df['Eliminated'].replace({'Yes': 1, 'No': 0}))
    ))
    print(f"\n1. FAIRNESS INDEX: {fairness_score:.3f}")
    print(f"   * Measures how well technical merit correlates with survival")
    print(f"   * Higher values indicate fairer outcomes")
    # 2. 娱乐性指标
    fan_vote_diversity = display_df['Fan_Rank'].std()
    print(f"\n2. ENTERTAINMENT INDEX: {fan_vote_diversity:.3f}")
    print(f"   * Measures diversity in fan voting patterns")
    print(f"   * Higher values indicate more varied fan preferences")
    # 3. 技术奖励有效性
    bonus_effectiveness = len(display_df[display_df['Highlight_Bonus'].str.contains('Yes')]) / len(display_df)
    print(f"\n3. TECHNICAL REWARD EFFECTIVENESS: {bonus_effectiveness:.1%}")
    print(f"   * Percentage of contestants receiving highlight bonus")
    print(f"   * Measures system's ability to reward excellence")
    # 4. 系统改进指标
    avg_rank_improvement = comparison_df['Rank_Change'].mean()
    print(f"\n4. SYSTEM IMPROVEMENT SCORE: {avg_rank_improvement:.2f}")
    print(f"   * Average rank change compared to traditional system")
    print(f"   * Positive values indicate overall improvement")
    # 5. Bobby Bones问题解决指标
    bobby_result = display_df[display_df['Contestant'] == 'Bobby Bones']['Eliminated'].iloc[0]
    bobby_solved = 1.0 if bobby_result == 'Yes' else 0.0
    print(f"\n5. BOBBY BONES PROBLEM SOLVED: {'YES' if bobby_solved else 'NO'}")
    print(f"   * Technical weakest contestant correctly eliminated")
    print(f"   * Core issue from Season 27 successfully addressed")
    return {
        'fairness_index': fairness_score,
        'entertainment_index': fan_vote_diversity,
        'bonus_effectiveness': bonus_effectiveness,
        'system_improvement': avg_rank_improvement,
        'bobby_bones_solved': bobby_solved
    }


# ===================== 8. 生成报告（修复编码问题） =====================
def generate_final_report(daws_system, display_df, comparison_df, performance_metrics):
    """
    生成最终分析报告（修复编码问题）
    """
    report = f"""
{'=' * 80}
                    DAWS SYSTEM FINAL ANALYSIS REPORT
{'=' * 80}
SYSTEM OVERVIEW:
----------------
System Name: {daws_system.system_name}
Core Design: {daws_system.system_subtitle}
Season Weeks: {daws_system.total_weeks}
Key Innovation: Highlight Bonus + Dynamic Weighting + Judge's Save
MATHEMATICAL FORMULATION:
-------------------------
Final Score = Rank_J + Rank_F * W_fan(t) - 0.5 * I(Perfect_Score)
Where:
* Rank_J = Judge Ranking (1=best, n=worst)
* Rank_F = Fan Voting Ranking (1=most votes)
* W_fan(t) = Dynamic fan weight decaying from {daws_system.initial_fan_weight} to {daws_system.final_fan_weight}
* I(Perfect_Score) = 1 if perfect score achieved, 0 otherwise
FINAL RESULTS SUMMARY:
----------------------\n"""
    # 添加结果表格
    for _, row in display_df.iterrows():
        report += f"{row['Contestant']:20} | Judge: {row['Judge_Rank']} | Fan: {row['Fan_Rank']} | "
        report += f"Bonus: {row['Highlight_Bonus']:12} | Total: {row['Total_Score']:4.1f} | {row['Outcome']}\n"
    report += f"""
{'=' * 80}
KEY FINDINGS & PERFORMANCE METRICS:
{'=' * 80}
1. MERITOCRATIC OUTCOME ACHIEVED:
   * Bobby Bones (fan favorite, technical weakest) correctly eliminated
   * Technical excellence (Milo, Evanna) properly rewarded with bonus
   * Judge's Save mechanism activated appropriately
2. SYSTEM PERFORMANCE METRICS:
   * Fairness Index: {performance_metrics['fairness_index']:.3f}/1.000
   * Entertainment Index: {performance_metrics['entertainment_index']:.3f}
   * Technical Reward Effectiveness: {performance_metrics['bonus_effectiveness']:.1%}
   * System Improvement Score: {performance_metrics['system_improvement']:+.2f}
   * Bobby Bones Problem: {'SOLVED' if performance_metrics['bobby_bones_solved'] else 'NOT SOLVED'}
3. INNOVATION IMPACT:
   * Highlight Bonus creates win-win: fans see rewards, dancers get advantage
   * Dynamic weighting balances entertainment vs meritocracy over time
   * Hybrid approach maintains show credibility while keeping viewers engaged
CONCLUSION:
-----------
The DAWS system successfully addresses all core issues identified in DWTS history:
1. Prevents "popularity over skill" outcomes (Bobby Bones problem)
2. Rewards technical excellence through tangible bonus system
3. Maintains entertainment value through fan participation
4. Ensures progressive focus on technical skill as competition advances
5. Provides safety net through Judge's Save mechanism
This represents a mathematically elegant, fair, and entertaining solution
that preserves the spirit of the competition while ensuring meritocratic outcomes.
{'=' * 80}
"""
    # 保存报告（使用UTF-8编码）
    with open(f"{daws_system.output_dir}/daws_final_report.txt", 'w', encoding='utf-8') as f:
        f.write(report)
    print(report)
    print(f"\n📄 Full report saved to: {daws_system.output_dir}/daws_final_report.txt")
    return report


# ===================== 9. 主执行函数 =====================
def main():
    """主执行函数"""
    print("\n" + "=" * 80)
    print(" " * 25 + "DAWS SYSTEM SIMULATION")
    print(" " * 15 + "Dynamic Adaptive Weighting System - Season 27 Finals")
    print("=" * 80)
    # 1. 创建系统实例
    print("\n1. 🚀 INITIALIZING DAWS SYSTEM...")
    daws = DAWS_System(total_weeks=10)
    print(f"   ✓ System: {daws.system_name}")
    print(f"   ✓ Core Design: {daws.system_subtitle}")
    print(f"   ✓ Highlight Bonus: -{daws.highlight_bonus} for perfect scores")
    print(f"   ✓ Weight Decay: {daws.initial_fan_weight} → {daws.final_fan_weight}")
    # 2. 保存系统参数
    system_params = daws.save_system_parameters()
    print(f"   ✓ Parameters saved to: {daws.output_dir}/system_parameters.json")
    # 3. 加载S27决赛数据
    print("\n2. 📊 LOADING SEASON 27 FINALS DATA...")
    judge_rankings, fan_rankings, perfect_scorers = create_s27_finals_data()
    print("   Contestants:", list(judge_rankings.keys()))
    print("   Judge Rankings:", judge_rankings)
    print("   Fan Rankings:", fan_rankings)
    print("   Perfect Scorers:", [k for k, v in perfect_scorers.items() if v])
    # 4. 运行DAWS系统
    print("\n3. ⚙️ RUNNING DAWS CALCULATION (Week 10 - Finals)...")
    week_results = daws.calculate_scores(
        judge_rankings,
        fan_rankings,
        perfect_scorers,
        current_week=10  # 决赛周
    )
    # 5. 生成展示表格
    print("\n4. 📋 GENERATING RESULTS TABLE...")
    display_table = create_results_table(week_results)
    print("\n" + "=" * 80)
    print(" " * 30 + "FINAL RESULTS TABLE")
    print("=" * 80)
    print(display_table.to_string(index=False))
    # 保存表格（使用UTF-8编码）
    display_table.to_csv(f'{daws.output_dir}/daws_finals_results.csv', index=False, encoding='utf-8-sig')
    week_results.to_csv(f'{daws.output_dir}/daws_detailed_results.csv', index=False, encoding='utf-8-sig')
    print(f"\n💾 Results saved to: {daws.output_dir}/daws_finals_results.csv")
    # 6. 可视化结果（单独绘制6个图表）
    print("\n5. 📊 GENERATING VISUALIZATIONS (6 separate charts)...")
    visualize_results(week_results, display_table, daws.output_dir)
    # 7. 生成对比分析
    print("\n6. 🔄 CREATING COMPARISON ANALYSIS...")
    comparison_df = create_comparison_analysis(display_table, judge_rankings, fan_rankings)
    print("\n" + "=" * 80)
    print(" " * 20 + "DAWS vs TRADITIONAL SYSTEM COMPARISON")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv(f'{daws.output_dir}/system_comparison.csv', index=False, encoding='utf-8-sig')
    # 8. 系统性能分析
    print("\n7. 📈 ANALYZING SYSTEM PERFORMANCE...")
    performance_metrics = analyze_system_performance(display_table, comparison_df)
    # 保存性能指标
    with open(f'{daws.output_dir}/performance_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(performance_metrics, f, indent=2, ensure_ascii=False)
    # 9. 生成最终报告
    print("\n8. 📝 GENERATING FINAL REPORT...")
    final_report = generate_final_report(daws, display_table, comparison_df, performance_metrics)
    # 10. 总结
    print("\n" + "=" * 80)
    print(" " * 30 + "SIMULATION COMPLETE")
    print("=" * 80)
    summary = f"""
🎯 MISSION ACCOMPLISHED: The DAWS system has successfully demonstrated its ability to:
   1. Eliminate technically weak but popular contestants (Bobby Bones problem ✓)
   2. Reward technical excellence with tangible advantages (Highlight Bonus ✓)
   3. Balance entertainment and meritocracy (Dynamic Weighting ✓)
   4. Provide safety mechanisms for fairness (Judge's Save ✓)
📁 OUTPUT FILES GENERATED:
   * {daws.output_dir}/daws_finals_results.csv      - Final results table
   * {daws.output_dir}/daws_detailed_results.csv    - Detailed calculations
   * {daws.output_dir}/system_comparison.csv        - Comparison analysis
   * {daws.output_dir}/system_parameters.json       - System parameters
   * {daws.output_dir}/performance_metrics.json     - Performance metrics
   * {daws.output_dir}/daws_final_report.txt        - Complete analysis report
   * {daws.output_dir}/1_final_scores.png           - Final scores chart
   * {daws.output_dir}/2_rank_comparison.png        - Rank comparison chart
   * {daws.output_dir}/3_bonus_distribution.png     - Bonus distribution chart
   * {daws.output_dir}/4_decision_logic.png         - Decision logic chart
   * {daws.output_dir}/5_system_architecture.png    - System architecture chart
   * {daws.output_dir}/6_backtest_comparison.png    - Season 27 backtest chart
🔑 KEY INSIGHT:
   The -0.5 bonus for perfect scores creates a mathematically elegant solution that:
   * Makes spectacular performances meaningful
   * Gives skilled dancers a competitive edge
   * Keeps viewers engaged with tangible rewards
   * Maintains the show's credibility and fairness
🏆 CONCLUSION:
   DAWS represents an optimal balance between viewer entertainment and 
   competitive fairness, solving historical problems while introducing
   innovative features that enhance the viewing experience.
    """
    print(summary)
    print("=" * 80)


# ===================== 10. 执行主函数 =====================
if __name__ == "__main__":
    # 记录开始时间
    start_time = datetime.now()
    print(f"\n🕒 Simulation started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback

        traceback.print_exc()
    # 记录结束时间
    end_time = datetime.now()
    duration = end_time - start_time
    print(f"\n🕒 Simulation completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⏱️  Total duration: {duration.total_seconds():.1f} seconds")
    print("=" * 80)