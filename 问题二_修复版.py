#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
问题二：改进的NIPT检测时点优化建模
修正版本：使用正确的lambda参数和胎儿健康状态条件
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.interpolate import interp1d
from sklearn.cluster import KMeans
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')


class ImprovedNIPTSolver:
    """改进的NIPT求解器"""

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

        # 修正的lambda参数
        self.lambda1 = 0.7  # 多检误差权重（健康胎儿被误判）
        self.lambda2 = 0.3  # 晚检误差权重（不健康胎儿检测过晚）

        # 风险等级阈值
        self.EARLY_WEEKS = 12  # 早期检测周数
        self.MID_WEEKS = 28  # 中期检测周数

        # 反标准化参数
        self.BMI_MEAN = 32.29
        self.BMI_STD = 8.83
        self.GA_MEAN = 117.92
        self.GA_STD = 813.44

    def predict_y_concentration(self, ga_days, bmi):
        """基于第一问GLM模型预测Y染色体浓度"""
        logit_v = (self.model_params['intercept'] +
                   self.model_params['GA'] * ga_days +
                   self.model_params['BMI'] * bmi +
                   self.model_params['GA_sq'] * (ga_days ** 2) +
                   self.model_params['BMI_sq'] * (bmi ** 2) +
                   self.model_params['GA_BMI'] * ga_days * bmi)
        return 1 / (1 + np.exp(-logit_v))

    def load_and_process_data(self, file_path):
        """加载并处理数据"""
        print("正在加载数据...")

        # 尝试不同的编码格式
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'latin-1', 'cp1252']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"成功使用编码: {encoding}")
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                continue

        if df is None:
            df = pd.read_csv(file_path, encoding='utf-8', errors='ignore')

        print(f"数据加载完成，共 {len(df)} 条记录")

        # 反标准化BMI和孕周
        df['BMI_real'] = df['孕妇BMI'] * self.BMI_STD + self.BMI_MEAN
        df['GA_real'] = df['孕周（天）'] * self.GA_STD + self.GA_MEAN

        # 确保在合理范围内
        df['BMI_real'] = np.clip(df['BMI_real'], 15, 50)
        df['GA_real'] = np.clip(df['GA_real'], 70, 200)

        print(f"BMI范围: [{df['BMI_real'].min():.2f}, {df['BMI_real'].max():.2f}]")
        print(f"孕周范围: [{df['GA_real'].min():.1f}, {df['GA_real'].max():.1f}] 天")

        return df

    def construct_individual_data(self, df):
        """构建个体数据"""
        print("正在构建个体数据...")
        individual_data = []

        for pid, group in df.groupby('孕妇代码'):
            group = group.sort_values('GA_real')

            # 获取个体基本信息
            bmi = group['BMI_real'].mean()  # 使用反标准化后的BMI
            is_sick = group['胎儿是否健康'].iloc[0]  # 1表示健康，0表示不健康
            y_concentrations = group['Y染色体浓度'].values
            ga_days = group['GA_real'].values

            # 分析Y染色体浓度模式
            min_conc = y_concentrations.min()
            max_conc = y_concentrations.max()

            if max_conc < self.Y_THRESHOLD:
                conc_pattern = "始终低于0.04"
                critical_ga = None
            elif min_conc >= self.Y_THRESHOLD:
                conc_pattern = "始终高于0.04"
                critical_ga = None
            else:
                conc_pattern = "跨越0.04"
                # 使用插值求解临界值
                critical_ga = self.solve_critical_ga(bmi, ga_days, y_concentrations)

            individual_data.append({
                'ID': pid,
                'BMI': bmi,
                'is_sick': is_sick,
                'min_conc': min_conc,
                'max_conc': max_conc,
                'conc_pattern': conc_pattern,
                'critical_ga': critical_ga,
                'ga_days': ga_days,
                'y_concentrations': y_concentrations
            })

        individual_df = pd.DataFrame(individual_data)
        print(f"个体数据构建完成，共 {len(individual_df)} 个个体")

        # 统计信息
        pattern_counts = individual_df['conc_pattern'].value_counts()
        print("Y染色体浓度模式统计:")
        for pattern, count in pattern_counts.items():
            print(f"  {pattern}: {count}个个体")

        # 健康状态统计
        healthy_count = (individual_df['is_sick'] == 1).sum()
        sick_count = (individual_df['is_sick'] == 0).sum()
        print(f"健康胎儿: {healthy_count}个, 不健康胎儿: {sick_count}个")

        return individual_df

    def solve_critical_ga(self, bmi, ga_days, y_concentrations):
        """求解临界孕周"""
        try:
            # 创建插值函数
            sorted_indices = np.argsort(ga_days)
            ga_sorted = ga_days[sorted_indices]
            y_sorted = y_concentrations[sorted_indices]

            interp_func = interp1d(ga_sorted, y_sorted, kind='cubic',
                                   bounds_error=False, fill_value='extrapolate')

            # 在孕周范围内搜索临界点
            ga_range = np.linspace(ga_sorted.min(), ga_sorted.max(), 1000)
            y_interp = interp_func(ga_range)

            # 找到最接近0.04的点
            diff = np.abs(y_interp - self.Y_THRESHOLD)
            min_idx = np.argmin(diff)

            if diff[min_idx] < 0.01:
                return ga_range[min_idx]
            else:
                return None
        except:
            return None

    def calculate_multi_error(self, group_individuals, detection_time):
        """计算多检误差（健康胎儿被误判需要复检）"""
        multi_error = 0.0
        healthy_individuals = group_individuals[group_individuals['is_sick'] == 1]

        if len(healthy_individuals) == 0:
            return 0.0

        for _, individual in healthy_individuals.iterrows():
            predicted_conc = self.predict_y_concentration(detection_time, individual['BMI'])
            if predicted_conc < self.Y_THRESHOLD:
                multi_error += 1.0

        return multi_error / len(healthy_individuals)

    def calculate_late_error(self, group_individuals, detection_time):
        """计算晚检误差（不健康胎儿检测过晚）"""
        late_error = 0.0
        sick_individuals = group_individuals[group_individuals['is_sick'] == 0]

        if len(sick_individuals) == 0:
            return 0.0

        for _, individual in sick_individuals.iterrows():
            critical_ga = individual['critical_ga']
            if critical_ga is not None and detection_time > critical_ga:
                # 计算权重
                if detection_time <= self.EARLY_WEEKS * 7:
                    weight = 1.0
                elif detection_time <= self.MID_WEEKS * 7:
                    weight = 1.0 + 2.0 * (detection_time - self.EARLY_WEEKS * 7) / (
                            self.MID_WEEKS * 7 - self.EARLY_WEEKS * 7)
                else:
                    weight = 3.0
                late_error += weight

        return late_error / len(sick_individuals)

    def calculate_total_risk(self, group_individuals, detection_time):
        """计算总风险"""
        multi_error = self.calculate_multi_error(group_individuals, detection_time)
        late_error = self.calculate_late_error(group_individuals, detection_time)

        # 使用修正的lambda参数
        total_risk = self.lambda1 * multi_error + self.lambda2 * late_error
        return total_risk, multi_error, late_error

    def optimize_detection_time(self, group_individuals):
        """优化检测时点"""
        if len(group_individuals) < 5:
            return None, float('inf'), 0.0, 0.0

        def risk_func(t):
            total_risk, _, _ = self.calculate_total_risk(group_individuals, t)
            return total_risk

        # 使用有界优化
        result = minimize_scalar(risk_func, bounds=(70, 200), method='bounded')

        if result.success:
            optimal_time = result.x
            total_risk, multi_error, late_error = self.calculate_total_risk(group_individuals, optimal_time)
            return optimal_time, total_risk, multi_error, late_error
        else:
            return None, float('inf'), 0.0, 0.0

    def create_bmi_groups(self, individual_df, n_groups=5):
        """创建BMI分组"""
        print(f"正在创建BMI分组 (n_groups={n_groups})...")

        # 使用分位数分组
        quantiles = np.linspace(0, 1, n_groups + 1)
        bmi_boundaries = np.quantile(individual_df['BMI'], quantiles)

        groups = []
        for i in range(n_groups):
            bmi_min = bmi_boundaries[i]
            bmi_max = bmi_boundaries[i + 1]

            group_individuals = individual_df[
                (individual_df['BMI'] >= bmi_min) &
                (individual_df['BMI'] < bmi_max)
                ]

            if len(group_individuals) >= 5:  # 确保每组至少有5个样本
                groups.append({
                    'group_id': i,
                    'bmi_min': bmi_min,
                    'bmi_max': bmi_max,
                    'bmi_mean': group_individuals['BMI'].mean(),
                    'sample_size': len(group_individuals),
                    'individuals': group_individuals
                })

        print(f"BMI分组完成，共 {len(groups)} 个组")
        for group in groups:
            print(
                f"  组 {group['group_id'] + 1}: BMI范围[{group['bmi_min']:.3f}, {group['bmi_max']:.3f}], 样本量={group['sample_size']}")

        return groups

    def generate_results_table(self, groups):
        """生成结果表格"""
        results = []

        for group in groups:
            group_individuals = group['individuals']
            optimal_time, total_risk, multi_error, late_error = self.optimize_detection_time(group_individuals)

            if optimal_time is not None:
                # 计算统计信息
                healthy_count = (group_individuals['is_sick'] == 1).sum()
                sick_count = (group_individuals['is_sick'] == 0).sum()
                healthy_ratio = healthy_count / len(group_individuals)

                # 风险等级
                if optimal_time <= self.EARLY_WEEKS * 7:
                    risk_level = '低风险'
                elif optimal_time <= self.MID_WEEKS * 7:
                    risk_level = '高风险'
                else:
                    risk_level = '极高风险'

                results.append({
                    'Group': f"G{group['group_id'] + 1}",
                    'BMI_Range': f"[{group['bmi_min']:.3f}, {group['bmi_max']:.3f}]",
                    'BMI_Mean': group['bmi_mean'],
                    'Sample_Size': group['sample_size'],
                    'Healthy_Count': healthy_count,
                    'Sick_Count': sick_count,
                    'Healthy_Ratio': healthy_ratio,
                    'Recommended_Time_Days': optimal_time,
                    'Recommended_Time_Weeks': optimal_time / 7,
                    'Multi_Error': multi_error,
                    'Late_Error': late_error,
                    'Total_Risk': total_risk,
                    'Risk_Level': risk_level
                })

        return pd.DataFrame(results)

    def visualize_results(self, results_df, individual_df):
        """可视化结果"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. BMI分布
        axes[0, 0].hist(individual_df['BMI'], bins=30, alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('BMI')
        axes[0, 0].set_ylabel('频数')
        axes[0, 0].set_title('BMI分布')

        # 2. 推荐检测时点
        axes[0, 1].bar(range(len(results_df)), results_df['Recommended_Time_Weeks'], alpha=0.7)
        axes[0, 1].axhline(y=self.EARLY_WEEKS, color='green', linestyle='--', label='早期边界(12周)')
        axes[0, 1].axhline(y=self.MID_WEEKS, color='orange', linestyle='--', label='中期边界(28周)')
        axes[0, 1].set_xlabel('分组')
        axes[0, 1].set_ylabel('推荐检测时点(周)')
        axes[0, 1].set_title('各分组推荐检测时点')
        axes[0, 1].legend()

        # 3. 风险分解
        x = range(len(results_df))
        width = 0.35
        axes[1, 0].bar([i - width / 2 for i in x], results_df['Multi_Error'], width, label='多检误差', alpha=0.7)
        axes[1, 0].bar([i + width / 2 for i in x], results_df['Late_Error'], width, label='晚检误差', alpha=0.7)
        axes[1, 0].set_xlabel('分组')
        axes[1, 0].set_ylabel('误差值')
        axes[1, 0].set_title('风险分解')
        axes[1, 0].legend()

        # 4. 总风险
        axes[1, 1].bar(range(len(results_df)), results_df['Total_Risk'], alpha=0.7, color='red')
        axes[1, 1].set_xlabel('分组')
        axes[1, 1].set_ylabel('总风险')
        axes[1, 1].set_title('各分组总风险')

        plt.tight_layout()
        plt.savefig('问题二_改进结果.png', dpi=300, bbox_inches='tight')
        plt.show()

    def run_analysis(self):
        """运行完整分析"""
        print("=" * 60)
        print("问题二：改进的NIPT检测时点优化建模")
        print("=" * 60)

        # 加载和处理数据
        df = self.load_and_process_data('版本1.3.csv')

        # 构建个体数据
        individual_df = self.construct_individual_data(df)

        # 保存个体数据
        individual_df.to_csv('问题二_改进个体分析结果.csv', index=False, encoding='utf-8-sig')
        print("个体分析结果已保存到: 问题二_改进个体分析结果.csv")

        # 创建BMI分组
        groups = self.create_bmi_groups(individual_df, n_groups=5)

        # 生成结果表格
        results_df = self.generate_results_table(groups)

        # 保存结果
        results_df.to_csv('问题二_改进最终结果.csv', index=False, encoding='utf-8-sig')
        print("\n改进的最终结果:")
        print(results_df[['Group', 'BMI_Range', 'Sample_Size', 'Recommended_Time_Weeks',
                          'Risk_Level', 'Total_Risk']].to_string(index=False))

        # 可视化结果
        self.visualize_results(results_df, individual_df)

        print("\n" + "=" * 60)
        print("改进建模完成！")
        print("=" * 60)

        return results_df, individual_df


def main():
    """主函数"""
    # 初始化求解器
    solver = ImprovedNIPTSolver()

    # 运行分析
    results_df, individual_df = solver.run_analysis()

    return results_df, individual_df


if __name__ == "__main__":
    main()