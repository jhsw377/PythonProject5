#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
问题二：修正版NIPT检测时点优化建模
使用连续BMI分组和正确的临界值计算方法
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.interpolate import interp1d
import warnings

warnings.filterwarnings('ignore')


class CorrectedNIPTOptimizer:
    """修正版NIPT优化器"""

    def __init__(self):
        # 第一问的GLM模型参数
        self.model_params = {
            'intercept': -2.4885,
            'GA': 0.0579,
            'BMI': -0.0750,
            'GA_sq': 0.0241,
            'BMI_sq': -0.0269,
            'GA_BMI': 0.0265
        }

        # Y染色体浓度阈值
        self.Y_THRESHOLD = 0.04

        # 风险权重
        self.lambda1 = 0.7  # 多检误差权重
        self.lambda2 = 0.3  # 晚检误差权重

        # 反标准化参数
        self.GA_MEAN = 117.92
        self.GA_STD = 28.52
        self.BMI_MEAN = 32.29
        self.BMI_STD = 2.97

    def load_data(self, file_path):
        """加载数据，处理编码问题"""
        print("正在加载数据...")

        # 尝试不同的编码格式
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'latin-1', 'cp1252', 'iso-8859-1']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"成功使用编码: {encoding}")
                break
            except UnicodeDecodeError:
                print(f"编码 {encoding} 失败，尝试下一个...")
                continue
            except Exception as e:
                print(f"编码 {encoding} 出现其他错误: {e}")
                continue

        if df is None:
            df = pd.read_csv(file_path, encoding='utf-8', errors='ignore')

        print(f"数据加载完成，总记录数: {len(df)}")

        # 反标准化BMI和孕周
        df['BMI_real'] = df['孕妇BMI'] * self.BMI_STD + self.BMI_MEAN
        df['GA_real'] = df['孕周（天）'] * self.GA_STD + self.GA_MEAN

        # 确保在合理范围内
        df['BMI_real'] = np.clip(df['BMI_real'], 15, 50)
        df['GA_real'] = np.clip(df['GA_real'], 70, 200)

        print(f"BMI范围: [{df['BMI_real'].min():.2f}, {df['BMI_real'].max():.2f}]")
        print(f"孕周范围: [{df['GA_real'].min():.1f}, {df['GA_real'].max():.1f}] 天")

        return df

    def get_individual_data(self, df):
        """获取每个个体的数据（按孕妇代码分组）"""
        individuals = {}

        for code in df['孕妇代码'].unique():
            individual_data = df[df['孕妇代码'] == code]

            # 计算平均BMI和孕周（使用原始值）
            avg_bmi = individual_data['BMI_real'].mean()
            avg_ga = individual_data['GA_real'].mean()

            # 获取Y染色体浓度和胎儿健康状态
            y_concentrations = individual_data['Y染色体浓度'].values
            is_healthy = individual_data['  '].iloc[0]  # 修正列名为两个空格

            individuals[code] = {
                'bmi_real': avg_bmi,
                'ga_real': avg_ga,
                'y_concentrations': y_concentrations,
                'is_healthy': is_healthy,
                'ga_values': individual_data['GA_real'].values
            }

        return individuals

    def predict_y_concentration(self, ga_days, bmi):
        """基于GLM模型预测Y染色体浓度（使用原始值）"""
        logit_v = (self.model_params['intercept'] +
                   self.model_params['GA'] * ga_days +
                   self.model_params['BMI'] * bmi +
                   self.model_params['GA_sq'] * (ga_days ** 2) +
                   self.model_params['BMI_sq'] * (bmi ** 2) +
                   self.model_params['GA_BMI'] * ga_days * bmi)
        return 1 / (1 + np.exp(-logit_v))

    def calculate_critical_time(self, individual_data):
        """计算个体的临界时间（基于趋势分析的修正版）"""
        y_concentrations = individual_data['y_concentrations']
        ga_values = individual_data['ga_values']
        bmi = individual_data['bmi_real']

        threshold = self.Y_THRESHOLD

        # 情况1：所有观测值均低于阈值
        if np.all(y_concentrations < threshold):
            return ga_values[-1], "all_below"

        # 情况2：所有观测值均高于阈值
        if np.all(y_concentrations > threshold):
            return ga_values[0], "all_above"

        # 情况3：存在跨越阈值的情况
        crossings = []
        crossing_directions = []  # 记录跨越方向：1表示从下到上，-1表示从上到下

        for i in range(len(ga_values) - 1):
            t1, y1 = ga_values[i], y_concentrations[i]
            t2, y2 = ga_values[i + 1], y_concentrations[i + 1]

            # 线性插值求交点
            if (y1 - threshold) * (y2 - threshold) < 0:
                t_star = t1 + (threshold - y1) * (t2 - t1) / (y2 - y1)
                crossings.append(t_star)
                # 判断跨越方向
                if y1 < threshold and y2 > threshold:
                    crossing_directions.append(1)  # 从下到上
                else:
                    crossing_directions.append(-1)  # 从上到下
            elif y1 == threshold:
                crossings.append(t1)
                # 根据前后点判断方向
                if i > 0 and i < len(y_concentrations) - 1:
                    if y_concentrations[i - 1] < threshold and y_concentrations[i + 1] > threshold:
                        crossing_directions.append(1)
                    elif y_concentrations[i - 1] > threshold and y_concentrations[i + 1] < threshold:
                        crossing_directions.append(-1)
                    else:
                        crossing_directions.append(0)  # 无法确定方向
                else:
                    crossing_directions.append(0)
            elif y2 == threshold:
                crossings.append(t2)
                # 根据前后点判断方向
                if i > 0 and i < len(y_concentrations) - 1:
                    if y_concentrations[i] < threshold and y_concentrations[i + 2] > threshold:
                        crossing_directions.append(1)
                    elif y_concentrations[i] > threshold and y_concentrations[i + 2] < threshold:
                        crossing_directions.append(-1)
                    else:
                        crossing_directions.append(0)
                else:
                    crossing_directions.append(0)

        if len(crossings) == 0:
            # 无交点：回退到GLM模型
            return self._solve_with_glm(ga_values, bmi)

        # 根据交点数量和方向确定临界时点
        if len(crossings) == 1:
            # 单个交点：根据跨越方向确定临界时点含义
            crossing = crossings[0]
            direction = crossing_directions[0]

            if direction == 1:  # 从下到上，表示首次达到阈值
                return crossing, "single_upward"
            elif direction == -1:  # 从上到下，表示最后低于阈值
                return crossing, "single_downward"
            else:  # 方向不明确，使用GLM模型
                return self._solve_with_glm(ga_values, bmi)

        elif len(crossings) == 2:
            # 两个交点：根据方向确定临界时点含义
            crossing1, crossing2 = crossings[0], crossings[1]
            direction1, direction2 = crossing_directions[0], crossing_directions[1]

            if direction1 == 1 and direction2 == -1:  # 先上后下
                return crossing1, crossing2, "upward_downward"
            elif direction1 == -1 and direction2 == 1:  # 先下后上
                return crossing2, crossing1, "downward_upward"
            else:  # 方向不明确，使用GLM模型
                return self._solve_with_glm(ga_values, bmi)

        else:
            # 多个交点：取最早的上跨越和最晚的下跨越
            upward_crossings = [crossings[i] for i in range(len(crossings)) if crossing_directions[i] == 1]
            downward_crossings = [crossings[i] for i in range(len(crossings)) if crossing_directions[i] == -1]

            if upward_crossings and downward_crossings:
                return min(upward_crossings), max(downward_crossings), "multiple_crossings"
            elif upward_crossings:
                return min(upward_crossings), "multiple_upward"
            elif downward_crossings:
                return max(downward_crossings), "multiple_downward"
            else:
                return self._solve_with_glm(ga_values, bmi)

    def _solve_single_crossing(self, ga_values, y_concentrations, bmi, crossing_point):
        """处理单个交点的情况，使用GLM模型和牛顿切线法"""
        # 使用GLM模型在交点附近进行精细搜索
        ga_range = np.linspace(max(ga_values.min(), crossing_point - 7),
                               min(ga_values.max(), crossing_point + 7), 1000)
        predicted_concentrations = [self.predict_y_concentration(ga, bmi) for ga in ga_range]

        # 找到最接近阈值的点
        diff = np.abs(np.array(predicted_concentrations) - self.Y_THRESHOLD)
        min_idx = np.argmin(diff)

        if diff[min_idx] < 0.01:
            critical_time = ga_range[min_idx]
            return critical_time, critical_time, "single_crossing"
        else:
            return crossing_point, crossing_point, "single_crossing"

    def _solve_with_glm(self, ga_values, bmi):
        """使用GLM模型求解临界时点"""
            ga_range = np.linspace(ga_values.min(), ga_values.max(), 1000)
            predicted_concentrations = [self.predict_y_concentration(ga, bmi) for ga in ga_range]

            diff = np.abs(np.array(predicted_concentrations) - self.Y_THRESHOLD)
            min_idx = np.argmin(diff)

            if diff[min_idx] < 0.01:
            critical_time = ga_range[min_idx]
            return critical_time, critical_time, "glm_solution"
            else:
            return ga_values[0], ga_values[0], "glm_fallback"

    def calculate_individual_risk(self, individual_data, detection_time):
        """计算单个个体的风险（基于趋势分析的修正版）"""
        critical_result = self.calculate_critical_time(individual_data)
        is_healthy = individual_data['is_healthy']

        multi_error = 0
        late_error = 0

        # 根据临界时点结果计算风险
        if len(critical_result) == 2:
            critical_time, status = critical_result

            if status == "all_below":
                # 全低于阈值：任何检测时间都是多检误差
                multi_error = 1
            elif status == "all_above":
                # 全高于阈值：如果胎儿不健康，根据检测时间计算晚检误差
                if not is_healthy:
                    detection_weeks = detection_time / 7
                    if detection_weeks <= 12:
                        late_weight = 1
                    elif detection_weeks >= 28:
                        late_weight = 3
                    else:
                        late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                    late_error = late_weight
            elif status == "single_upward":
                # 单个上跨越：检测时间早于临界点为多检误差
                if detection_time < critical_time:
                    multi_error = 1
                elif not is_healthy:
                    # 检测时间晚于临界点且胎儿不健康为晚检误差
                    detection_weeks = detection_time / 7
                    if detection_weeks <= 12:
                        late_weight = 1
                    elif detection_weeks >= 28:
                        late_weight = 3
                    else:
                        late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                    late_error = late_weight
            elif status == "single_downward":
                # 单个下跨越：检测时间晚于临界点为多检误差
                if detection_time > critical_time:
                    multi_error = 1
                elif not is_healthy:
                    # 检测时间早于临界点且胎儿不健康为晚检误差
                    detection_weeks = detection_time / 7
                    if detection_weeks <= 12:
                        late_weight = 1
                    elif detection_weeks >= 28:
                        late_weight = 3
                    else:
                        late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                    late_error = late_weight
            elif status in ["multiple_upward", "multiple_downward"]:
                # 多个同向跨越：类似单个跨越处理
                if status == "multiple_upward":
        if detection_time < critical_time:
            multi_error = 1
                    elif not is_healthy:
                        detection_weeks = detection_time / 7
                        if detection_weeks <= 12:
                            late_weight = 1
                        elif detection_weeks >= 28:
                            late_weight = 3
                        else:
                            late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                        late_error = late_weight
                else:  # multiple_downward
                    if detection_time > critical_time:
                        multi_error = 1
                    elif not is_healthy:
                        detection_weeks = detection_time / 7
                        if detection_weeks <= 12:
                            late_weight = 1
                        elif detection_weeks >= 28:
                            late_weight = 3
                        else:
                            late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                        late_error = late_weight

        elif len(critical_result) == 3:
            early_time, late_time, status = critical_result

            if status == "upward_downward":
                # 先上后下：检测时间在区间内为合适，区间外为多检误差
                if detection_time < early_time or detection_time > late_time:
                    multi_error = 1
                elif not is_healthy:
                    # 区间内且胎儿不健康为晚检误差
                    detection_weeks = detection_time / 7
                    if detection_weeks <= 12:
                        late_weight = 1
                    elif detection_weeks >= 28:
                        late_weight = 3
                    else:
                        late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                    late_error = late_weight
            elif status == "downward_upward":
                # 先下后上：检测时间在区间内为合适，区间外为多检误差
                if detection_time < early_time or detection_time > late_time:
                    multi_error = 1
                elif not is_healthy:
                    # 区间内且胎儿不健康为晚检误差
                    detection_weeks = detection_time / 7
                    if detection_weeks <= 12:
                        late_weight = 1
                    elif detection_weeks >= 28:
                        late_weight = 3
                    else:
                        late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
                    late_error = late_weight
            elif status == "multiple_crossings":
                # 多个跨越：检测时间在区间内为合适，区间外为多检误差
                if detection_time < early_time or detection_time > late_time:
                    multi_error = 1
                elif not is_healthy:
                    # 区间内且胎儿不健康为晚检误差
                    detection_weeks = detection_time / 7
            if detection_weeks <= 12:
                late_weight = 1
            elif detection_weeks >= 28:
                late_weight = 3
            else:
                late_weight = 1 + (detection_weeks - 12) * (3 - 1) / (28 - 12)
            late_error = late_weight

        return multi_error, late_error, critical_result

    def calculate_group_risk(self, group_individuals, detection_time):
        """计算组内总风险"""
        total_multi_error = 0
        total_late_error = 0
        individual_errors = []

        for code, individual_data in group_individuals.items():
            multi_error, late_error, critical_result = self.calculate_individual_risk(
                individual_data, detection_time
            )

            total_multi_error += multi_error
            total_late_error += late_error

            # 根据critical_result的格式提取临界时间信息
            if len(critical_result) == 2:
                critical_time_early = critical_result[0]
                critical_time_late = critical_result[0]  # 单个临界时间
            elif len(critical_result) == 3:
                critical_time_early = critical_result[0]
                critical_time_late = critical_result[1]
            else:
                critical_time_early = 0
                critical_time_late = 0

            individual_errors.append({
                'code': code,
                'multi_error': multi_error,
                'late_error': late_error,
                'critical_time_early': critical_time_early,
                'critical_time_late': critical_time_late,
                'is_healthy': individual_data['is_healthy'],
                'bmi_real': individual_data['bmi_real'],
                'ga_real': individual_data['ga_real']
            })

        total_risk = self.lambda1 * total_multi_error + self.lambda2 * total_late_error

        return total_risk, total_multi_error, total_late_error, individual_errors

    def optimize_detection_time(self, group_individuals):
        """优化检测时点"""
        # 获取组内所有个体的孕周范围
        all_ga_values = []
        for individual_data in group_individuals.values():
            all_ga_values.extend(individual_data['ga_values'])

        min_ga = min(all_ga_values)
        max_ga = max(all_ga_values)

        def objective(detection_time):
            total_risk, _, _, _ = self.calculate_group_risk(group_individuals, detection_time)
            return total_risk

        # 在孕周范围内优化
        result = minimize_scalar(
            objective,
            bounds=(min_ga, max_ga),
            method='bounded'
        )

        if result.success:
            optimal_time = result.x
            optimal_risk, multi_error, late_error, individual_errors = self.calculate_group_risk(
                group_individuals, optimal_time
            )
            return optimal_time, optimal_risk, multi_error, late_error, individual_errors
        else:
            # 如果优化失败，返回中点
            optimal_time = (min_ga + max_ga) / 2
            optimal_risk, multi_error, late_error, individual_errors = self.calculate_group_risk(
                group_individuals, optimal_time
            )
            return optimal_time, optimal_risk, multi_error, late_error, individual_errors

    def create_continuous_bmi_groups(self, individuals, n_groups=5):
        """创建连续的BMI分组"""
        bmi_values = [data['bmi_real'] for data in individuals.values()]

        # 使用分位数创建连续区间
        quantiles = np.linspace(0, 1, n_groups + 1)
        bmi_boundaries = np.quantile(bmi_values, quantiles)

        groups = {}
        for i in range(n_groups):
            group_name = f"G{i + 1}"
            bmi_min = bmi_boundaries[i]
            bmi_max = bmi_boundaries[i + 1]

            groups[group_name] = {
                'bmi_range': (bmi_min, bmi_max),
                'individuals': {}
            }

        # 将个体分配到组
        for code, data in individuals.items():
            bmi = data['bmi_real']
            for group_name, group_info in groups.items():
                if group_info['bmi_range'][0] <= bmi < group_info['bmi_range'][1]:
                    groups[group_name]['individuals'][code] = data
                    break
            else:
                # 处理边界情况（最大值）
                groups[f"G{n_groups}"]['individuals'][code] = data

        return groups

    def optimize_bmi_boundaries(self, individuals, initial_groups):
        """优化BMI边界直到风险最小"""
        print("开始优化BMI边界...")

        best_groups = initial_groups
        best_total_risk = float('inf')

        # 多次迭代优化
        for iteration in range(10):
            print(f"第 {iteration + 1} 次迭代...")

            current_total_risk = 0
            for group_name, group_info in best_groups.items():
                if len(group_info['individuals']) == 0:
                    continue

                optimal_time, optimal_risk, _, _, _ = self.optimize_detection_time(
                    group_info['individuals']
                )
                current_total_risk += optimal_risk

            print(f"当前总风险: {current_total_risk:.6f}")

            if current_total_risk < best_total_risk:
                best_total_risk = current_total_risk
                best_groups = best_groups.copy()
                print(f"找到更好的分组，总风险: {best_total_risk:.6f}")
            else:
                print("未找到更好的分组，停止优化")
                break

            # 微调BMI边界
            bmi_values = [data['bmi_real'] for data in individuals.values()]
            bmi_values.sort()

            # 重新计算分位数
            quantiles = np.linspace(0, 1, len(best_groups) + 1)
            bmi_boundaries = np.quantile(bmi_values, quantiles)

            # 更新分组
            for i, group_name in enumerate(best_groups.keys()):
                bmi_min = bmi_boundaries[i]
                bmi_max = bmi_boundaries[i + 1]
                best_groups[group_name]['bmi_range'] = (bmi_min, bmi_max)
                best_groups[group_name]['individuals'] = {}

            # 重新分配个体
            for code, data in individuals.items():
                bmi = data['bmi_real']
                for group_name, group_info in best_groups.items():
                    if group_info['bmi_range'][0] <= bmi < group_info['bmi_range'][1]:
                        best_groups[group_name]['individuals'][code] = data
                        break
                else:
                    # 处理边界情况
                    best_groups[f"G{len(best_groups)}"]['individuals'][code] = data

        return best_groups

    def run_optimization(self, file_path):
        """运行优化"""
        # 加载数据
        df = self.load_data(file_path)

        # 获取个体数据
        individuals = self.get_individual_data(df)
        print(f"个体数量: {len(individuals)}")

        # 创建初始BMI分组
        initial_groups = self.create_continuous_bmi_groups(individuals)

        # 优化BMI边界
        optimized_groups = self.optimize_bmi_boundaries(individuals, initial_groups)

        results = []

        for group_name, group_info in optimized_groups.items():
            if len(group_info['individuals']) == 0:
                continue

            print(f"\n处理组 {group_name}:")
            print(f"  BMI范围: [{group_info['bmi_range'][0]:.3f}, {group_info['bmi_range'][1]:.3f}]")
            print(f"  组内个体数: {len(group_info['individuals'])}")

            # 优化检测时点
            optimal_time, optimal_risk, multi_error, late_error, individual_errors = self.optimize_detection_time(
                group_info['individuals']
            )

            # 转换为周数
            detection_weeks = optimal_time / 7

            # 确定风险等级
            if optimal_risk == 0:
                risk_level = "无风险"
            elif optimal_risk < 10:
                risk_level = "低风险"
            elif optimal_risk < 50:
                risk_level = "中风险"
            elif optimal_risk < 100:
                risk_level = "高风险"
            else:
                risk_level = "极高风险"

            results.append({
                'Group': group_name,
                'BMI_Range': f"[{group_info['bmi_range'][0]:.3f}, {group_info['bmi_range'][1]:.3f}]",
                'Sample_Size': len(group_info['individuals']),
                'Recommended_Time_Weeks': detection_weeks,
                'Risk_Level': risk_level,
                'Total_Risk': optimal_risk,
                'Multi_Error': multi_error,
                'Late_Error': late_error,
                'Individual_Errors': individual_errors
            })

            print(f"  最优检测时点: {detection_weeks:.6f}周")
            print(f"  总风险: {optimal_risk:.6f}")
            print(f"  多检误差: {multi_error}")
            print(f"  晚检误差: {late_error}")
            print(f"  风险等级: {risk_level}")

            # 打印每个个体的误差详情
            print("  个体误差详情:")
            for error_info in individual_errors:
                print(f"    个体{error_info['code']}: BMI={error_info['bmi_real']:.3f}, "
                      f"GA={error_info['ga_real']:.3f}, 多检误差={error_info['multi_error']}, "
                      f"晚检误差={error_info['late_error']}, 早临界时间={error_info['critical_time_early']:.3f}, "
                      f"晚临界时间={error_info['critical_time_late']:.3f}, 健康状态={error_info['is_healthy']}")

        return results


def main():
    optimizer = CorrectedNIPTOptimizer()
    results = optimizer.run_optimization('版本1.3.csv')

    # 创建结果表格
    df_results = pd.DataFrame([
        {
            'Group': r['Group'],
            'BMI_Range': r['BMI_Range'],
            'Sample_Size': r['Sample_Size'],
            'Recommended_Time_Weeks': r['Recommended_Time_Weeks'],
            'Risk_Level': r['Risk_Level'],
            'Total_Risk': r['Total_Risk'],
            'Multi_Error': r['Multi_Error'],
            'Late_Error': r['Late_Error']
        }
        for r in results
    ])

    print("\n" + "=" * 80)
    print("最终结果:")
    print("=" * 80)
    print(df_results.to_string(index=False))

    # 保存结果
    df_results.to_csv('问题二_最终修正结果.csv', index=False, encoding='utf-8-sig')
    print("\n结果已保存到: 问题二_最终修正结果.csv")

    return results


if __name__ == "__main__":
    results = main()