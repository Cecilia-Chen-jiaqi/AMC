import matplotlib.pyplot as plt
import numpy as np

# -------------------------- 1. 基础设置 --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei']    # 解决中文显示
plt.rcParams['axes.unicode_minus'] = False      # 解决负号显示
plt.rcParams['xtick.direction'] = 'in'          # 刻度线向内
plt.rcParams['ytick.direction'] = 'in'

# -------------------------- 2. 数据准备（图片真实数据，按频次降序） --------------------------
problems = [
    '补贴力度不够', '政策宣传不足', '申请流程复杂',
    '配套措施不完善', '政策持续性差', '覆盖范围低', '其他'
]
percent_values = [68.42, 66.67, 63.16, 63.16, 59.65, 35.09, 1.75]
percent_labels = ['68.42%', '66.67%', '63.16%', '63.16%', '59.65%', '35.09%', '1.75%']

# -------------------------- 3. 绘图核心（使用参考图颜色 #87CEEB） --------------------------
fig, ax = plt.subplots(figsize=(12, 7))

# 绘制柱状图：严格使用参考图的天蓝色，黑色细边框
bars = ax.bar(
    problems, percent_values,
    color='#87CEEB',       # 关键：匹配参考图的浅蓝色
    edgecolor='black',     # 关键：黑色边框，与参考图一致
    linewidth=0.8,
    width=0.6,
    alpha=1.0              # 无渐变、无阴影
)

# -------------------------- 4. 坐标轴与样式（严格按要求） --------------------------
# 纵轴：0-70%，间隔10
ax.set_ylim(0, 70)
ax.set_yticks(np.arange(0, 71, 10))
ax.set_yticklabels([f'{x}%' for x in np.arange(0, 71, 10)])

# 标题与标签（论文规范）
ax.set_title('图 4-7 武汉市人才引进政策实施存在问题频次柱状图',
             fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('政策实施存在的问题类型', fontsize=12)
ax.set_ylabel('提及频次占比（%）', fontsize=12)

# 优化细节
plt.xticks(rotation=15, ha='right')  # X轴标签旋转，防重叠
ax.spines['top'].set_visible(False)  # 隐藏顶部边框
ax.spines['right'].set_visible(False)# 隐藏右侧边框
ax.yaxis.grid(True, linestyle='--', alpha=0.7)  # 灰色虚线网格
ax.set_axisbelow(True)               # 网格置于底层

# -------------------------- 5. 数值标注（柱顶居中） --------------------------
for bar, label in zip(bars, percent_labels):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1.2,  # 微调偏移，避免遮挡
        label,
        ha='center', va='bottom',
        fontsize=11, fontweight='500',
        color='black'
    )

# -------------------------- 6. 保存与显示 --------------------------
plt.tight_layout()  # 自动调整布局
# 建议保存为高分辨率PNG，适合论文印刷
# plt.savefig('图4-7 政策实施问题频次柱状图.png', dpi=300, bbox_inches='tight')
plt.show()