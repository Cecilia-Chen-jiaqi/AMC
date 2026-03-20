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
    bins = np.arange(0, 1.1, 0.1)
    results_df['judge_score_bin'] = pd.cut(results_df['judge_score_norm'], bins=bins)

    # 计算每个评委分区间的平均粉丝票
    nonlinear_pattern = results_df.groupby('judge_score_bin').agg({
        'fan_vote_mean': ['mean', 'std'],
        'certainty': 'mean',
        'contestant': 'count'
    }).round(4)

    print("\n评委分与粉丝票的非线性关系:")
    print(nonlinear_pattern.to_string())

    # 转换成分箱中点
    nonlinear_pattern_flat = nonlinear_pattern.reset_index()

    # 计算分箱中点
    nonlinear_pattern_flat['judge_mid'] = nonlinear_pattern_flat['judge_score_bin'].apply(lambda x: x.mid)

    # 转换为数值类型
    nonlinear_pattern_flat['judge_mid_num'] = nonlinear_pattern_flat['judge_mid'].astype(float)
    nonlinear_pattern_flat['fan_vote_mean_val'] = nonlinear_pattern_flat[('fan_vote_mean', 'mean')].astype(float)

    # 排序
    nonlinear_pattern_flat = nonlinear_pattern_flat.sort_values('judge_mid_num')

    # 计算边际效应
    nonlinear_pattern_flat['marginal_effect'] = nonlinear_pattern_flat['fan_vote_mean_val'].diff()
    nonlinear_pattern_flat['judge_diff'] = nonlinear_pattern_flat['judge_mid_num'].diff()

    # 计算边际效应比率
    nonlinear_pattern_flat['marginal_effect_ratio'] = np.where(
        nonlinear_pattern_flat['judge_diff'] != 0,
        nonlinear_pattern_flat['marginal_effect'] / nonlinear_pattern_flat['judge_diff'],
        np.nan
    )

    print("\n边际效应分析:")
    display_cols = ['judge_mid', 'fan_vote_mean_val', 'marginal_effect', 'marginal_effect_ratio']
    print(nonlinear_pattern_flat[display_cols].to_string())

    # 检测饱和点
    saturation_threshold = 0.1  # 边际效应小于此值时认为饱和
    valid_ratios = nonlinear_pattern_flat['marginal_effect_ratio'].dropna()

    if len(valid_ratios) > 0:
        saturation_points = nonlinear_pattern_flat[
            nonlinear_pattern_flat['marginal_effect_ratio'] < saturation_threshold
            ]

        if len(saturation_points) > 0:
            first_saturation = saturation_points.iloc[0]
            print(f"\n检测到投票饱和现象:")
            print(f"  饱和起始点: 评委分 ≈ {first_saturation['judge_mid']:.2f}")
            print(f"  饱和点粉丝票: {first_saturation['fan_vote_mean_val']:.4f}")
            print(f"  边际效应: {first_saturation['marginal_effect_ratio']:.4f}")
        else:
            print("\n未检测到明显的投票饱和现象")
    else:
        print("\n无法计算边际效应（数据不足）")

    # 创建非线性效应可视化
    self.create_nonlinear_effect_visualization(results_df, nonlinear_pattern_flat)

    return nonlinear_pattern_flat