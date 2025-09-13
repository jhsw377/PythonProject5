import os
import math
import warnings
from typing import List, Tuple, Dict, Optional, Union
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, minimize
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ================================
# 配置参数（基于你提供的标准化参数）
# ================================
# BMI 反标准化参数
BMI_MEAN = 32.29
BMI_STD = 8.83
BMI_N = 1082

# 孕周（天）反标准化参数  
GA_MEAN = 117.92
GA_STD = 813.44
GA_N = 1082

# 第一问的模型参数（logit(E[V]) = β0 + β1*GA + β2*BMI + β3*GA^2 + β4*BMI^2 + β5*GA*BMI）
MODEL_PARAMS = {
    'intercept': -2.4885,
    'GA': 0.0579,
    'BMI': -0.0750,
    'GA_sq': 0.0241,
    'BMI_sq': -0.0269,
    'GA_BMI': 0.0265
}

# 风险函数参数
Y_THRESHOLD = 0.04
EARLY_BOUNDARY_DAYS = 12 * 7  # 12周 = 84天
MID_BOUNDARY_DAYS = 28 * 7    # 28周 = 196天

# 风险权重（可调整）
W_MISSED_DETECTION = 10.0    # 漏检惩罚（有病没检出）
W_FALSE_POSITIVE = 2.0       # 假阳性惩罚（没病但复检）
W_LATE_DETECTION = 5.0       # 过晚检测惩罚
W_MEASUREMENT_ERROR = 1.0    # 测量误差惩罚

# 分组参数
MIN_GROUP_SIZE = 20
MAX_GROUPS = 6

# 动态规划参数
GRID_STEP_DAYS = 7  # 每周一个决策点
MAX_GA_DAYS = 25 * 7  # 最大25周

class NIPTModeling:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.df = None
        self.individual_models = {}
        self.risk_functions = {}
        self.optimal_groups = None
        self.optimal_times = None
        
    def load_and_preprocess_data(self):
        """加载数据并反标准化"""
        print("加载数据并反标准化...")
        self.df = pd.read_csv(self.data_path)
        
        # 反标准化BMI和孕周
        self.df['BMI_real'] = self.df['孕妇BMI'] * BMI_STD + BMI_MEAN
        self.df['GA_real'] = self.df['孕周（天）'] * GA_STD + GA_MEAN
        
        # 确保在合理范围内
        self.df['BMI_real'] = np.clip(self.df['BMI_real'], 15, 50)
        self.df['GA_real'] = np.clip(self.df['GA_real'], 70, 200)
        
        # 计算Y染色体浓度预测值
        self.df['V_pred'] = self._predict_y_concentration(
            self.df['GA_real'], self.df['BMI_real']
        )
        
        # 达标标记
        self.df['is_achieved'] = (self.df['Y染色体浓度'] >= Y_THRESHOLD).astype(int)
        
        print(f"数据加载完成，样本量: {len(self.df)}")
        print(f"BMI范围: [{self.df['BMI_real'].min():.2f}, {self.df['BMI_real'].max():.2f}]")
        print(f"孕周范围: [{self.df['GA_real'].min():.1f}, {self.df['GA_real'].max():.1f}] 天")
        
    def _predict_y_concentration(self, ga_days: np.ndarray, bmi: np.ndarray) -> np.ndarray:
        """使用第一问的模型预测Y染色体浓度"""
        logit_v = (MODEL_PARAMS['intercept'] + 
                  MODEL_PARAMS['GA'] * ga_days +
                  MODEL_PARAMS['BMI'] * bmi +
                  MODEL_PARAMS['GA_sq'] * (ga_days ** 2) +
                  MODEL_PARAMS['BMI_sq'] * (bmi ** 2) +
                  MODEL_PARAMS['GA_BMI'] * ga_days * bmi)
        
        # 从logit转换回概率
        v_prob = 1 / (1 + np.exp(-logit_v))
        return v_prob
    
    def build_individual_achievement_models(self):
        """为每个个体构建首次达标时间模型"""
        print("构建个体首次达标时间模型...")
        
        # 按孕妇分组
        individual_data = []
        for pid, group in self.df.groupby('孕妇代码'):
            group = group.sort_values('GA_real')
            
            # 找到首次达标时间
            achieved_rows = group[group['is_achieved'] == 1]
            if len(achieved_rows) > 0:
                first_achievement = achieved_rows.iloc[0]['GA_real']
                is_censored = False
            else:
                first_achievement = group['GA_real'].max()
                is_censored = True
            
            individual_data.append({
                'ID': pid,
                'BMI': group['BMI_real'].iloc[0],
                'first_achievement': first_achievement,
                'is_censored': is_censored,
                'max_ga': group['GA_real'].max()
            })
        
        self.individual_df = pd.DataFrame(individual_data)
        print(f"个体数据构建完成，共 {len(self.individual_df)} 个个体")
        
    def construct_risk_function(self, bmi_group: Tuple[float, float], 
                              detection_time: float) -> float:
        """构建风险函数"""
        # 筛选该BMI组的个体
        group_individuals = self.individual_df[
            (self.individual_df['BMI'] >= bmi_group[0]) & 
            (self.individual_df['BMI'] < bmi_group[1])
        ]
        
        if len(group_individuals) < MIN_GROUP_SIZE:
            return float('inf')
        
        total_risk = 0.0
        
        for _, individual in group_individuals.iterrows():
            bmi = individual['BMI']
            first_achievement = individual['first_achievement']
            is_censored = individual['is_censored']
            
            # 1. 漏检风险：有病但检测时点太早，没达到阈值
            if not is_censored and first_achievement > detection_time:
                # 使用模型预测在检测时点的浓度
                predicted_concentration = self._predict_y_concentration(
                    np.array([detection_time]), np.array([bmi])
                )[0]
                
                # 漏检概率（基于模型预测）
                missed_prob = max(0, 1 - predicted_concentration / Y_THRESHOLD)
                total_risk += W_MISSED_DETECTION * missed_prob
            
            # 2. 假阳性风险：没病但检测时点太早，需要复检
            elif is_censored or first_achievement > detection_time:
                # 使用模型预测在检测时点的浓度
                predicted_concentration = self._predict_y_concentration(
                    np.array([detection_time]), np.array([bmi])
                )[0]
                
                # 假阳性概率（预测浓度低于阈值）
                false_positive_prob = max(0, 1 - predicted_concentration / Y_THRESHOLD)
                total_risk += W_FALSE_POSITIVE * false_positive_prob
            
            # 3. 过晚检测风险
            if detection_time > first_achievement:
                if detection_time <= MID_BOUNDARY_DAYS:
                    # 中期检测风险
                    late_penalty = W_LATE_DETECTION * 0.5
                else:
                    # 晚期检测风险
                    late_penalty = W_LATE_DETECTION * 1.0
                total_risk += late_penalty
        
        # 4. 测量误差风险（基于组内变异）
        if len(group_individuals) > 1:
            bmi_std = group_individuals['BMI'].std()
            measurement_error = W_MEASUREMENT_ERROR * bmi_std / 10.0
            total_risk += measurement_error
        
        return total_risk / len(group_individuals)  # 平均风险
    
    def find_optimal_groups_and_times(self):
        """使用动态规划找到最优分组和检测时点"""
        print("使用动态规划求解最优分组和检测时点...")
        
        # 1. 生成候选BMI分组
        bmi_values = sorted(self.individual_df['BMI'].values)
        n_individuals = len(bmi_values)
        
        # 生成所有可能的分组
        candidate_groups = []
        for n_groups in range(2, MAX_GROUPS + 1):
            # 等分位数分组
            quantiles = np.linspace(0, 1, n_groups + 1)
            group_boundaries = np.quantile(bmi_values, quantiles)
            
            groups = []
            for i in range(n_groups):
                if i == n_groups - 1:  # 最后一组包含上界
                    groups.append((group_boundaries[i], group_boundaries[i+1]))
                else:
                    groups.append((group_boundaries[i], group_boundaries[i+1]))
            
            # 检查每组样本量
            valid_groups = []
            for group in groups:
                count = np.sum((bmi_values >= group[0]) & (bmi_values < group[1]))
                if count >= MIN_GROUP_SIZE:
                    valid_groups.append(group)
            
            if len(valid_groups) >= 2:
                candidate_groups.append(valid_groups)
        
        # 2. 对每种分组方案，找到最优检测时点
        best_solution = None
        best_total_risk = float('inf')
        
        for groups in candidate_groups:
            print(f"  评估 {len(groups)} 个分组...")
            
            group_times = []
            total_risk = 0.0
            
            for group in groups:
                # 为每个组找到最优检测时点
                def risk_func(t):
                    return self.construct_risk_function(group, t)
                
                # 在合理范围内搜索最优时点
                result = minimize_scalar(
                    risk_func, 
                    bounds=(70, MAX_GA_DAYS), 
                    method='bounded'
                )
                
                if result.success:
                    optimal_time = result.x
                    group_risk = result.fun
                else:
                    # 如果优化失败，使用启发式方法
                    group_individuals = self.individual_df[
                        (self.individual_df['BMI'] >= group[0]) & 
                        (self.individual_df['BMI'] < group[1])
                    ]
                    
                    if len(group_individuals) > 0:
                        # 使用组内首次达标时间的中位数
                        achievement_times = group_individuals[
                            ~group_individuals['is_censored']
                        ]['first_achievement']
                        
                        if len(achievement_times) > 0:
                            optimal_time = achievement_times.median()
                        else:
                            optimal_time = group_individuals['max_ga'].median()
                        
                        group_risk = risk_func(optimal_time)
                    else:
                        optimal_time = 120  # 默认17周
                        group_risk = float('inf')
                
                group_times.append(optimal_time)
                total_risk += group_risk * len(self.individual_df[
                    (self.individual_df['BMI'] >= group[0]) & 
                    (self.individual_df['BMI'] < group[1])
                ])
            
            if total_risk < best_total_risk:
                best_total_risk = total_risk
                best_solution = {
                    'groups': groups,
                    'times': group_times,
                    'total_risk': total_risk
                }
        
        self.optimal_groups = best_solution['groups']
        self.optimal_times = best_solution['times']
        
        print(f"最优解找到：{len(self.optimal_groups)} 个分组，总风险: {best_total_risk:.4f}")
        
    def analyze_results(self):
        """分析结果并生成报告"""
        print("分析结果...")
        
        results = []
        for i, (group, time) in enumerate(zip(self.optimal_groups, self.optimal_times)):
            # 计算该组的统计信息
            group_individuals = self.individual_df[
                (self.individual_df['BMI'] >= group[0]) & 
                (self.individual_df['BMI'] < group[1])
            ]
            
            # 计算实际达标率
            achieved_individuals = group_individuals[~group_individuals['is_censored']]
            if len(achieved_individuals) > 0:
                achievement_rate = len(achieved_individuals) / len(group_individuals)
                avg_achievement_time = achieved_individuals['first_achievement'].mean()
            else:
                achievement_rate = 0.0
                avg_achievement_time = None
            
            # 使用模型预测在推荐时点的达标概率
            predicted_concentrations = []
            for _, individual in group_individuals.iterrows():
                pred_conc = self._predict_y_concentration(
                    np.array([time]), np.array([individual['BMI']])
                )[0]
                predicted_concentrations.append(pred_conc)
            
            predicted_achievement_rate = np.mean([c >= Y_THRESHOLD for c in predicted_concentrations])
            
            results.append({
                'Group': f'G{i+1}',
                'BMI_Range': f'[{group[0]:.1f}, {group[1]:.1f})',
                'BMI_Mean': group_individuals['BMI'].mean(),
                'Sample_Size': len(group_individuals),
                'Recommended_Time_Days': time,
                'Recommended_Time_Weeks': time / 7,
                'Actual_Achievement_Rate': achievement_rate,
                'Predicted_Achievement_Rate': predicted_achievement_rate,
                'Avg_Achievement_Time': avg_achievement_time,
                'Risk_Level': self._get_risk_level(time)
            })
        
        self.results_df = pd.DataFrame(results)
        return self.results_df
    
    def _get_risk_level(self, time_days: float) -> str:
        """根据检测时点判断风险等级"""
        if time_days <= EARLY_BOUNDARY_DAYS:
            return "低风险"
        elif time_days <= MID_BOUNDARY_DAYS:
            return "高风险"
        else:
            return "极高风险"
    
    def generate_visualizations(self):
        """生成可视化图表"""
        print("生成可视化图表...")
        
        # 创建图表目录
        os.makedirs('figs_problem2', exist_ok=True)
        
        # 1. BMI分布和分组
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.hist(self.individual_df['BMI'], bins=30, alpha=0.7, edgecolor='black')
        for i, group in enumerate(self.optimal_groups):
            plt.axvspan(group[0], group[1], alpha=0.3, 
                       label=f'G{i+1}: [{group[0]:.1f}, {group[1]:.1f})')
        plt.xlabel('BMI')
        plt.ylabel('频数')
        plt.title('BMI分布与最优分组')
        plt.legend()
        
        # 2. 检测时点分布
        plt.subplot(2, 2, 2)
        times_weeks = [t/7 for t in self.optimal_times]
        plt.bar(range(len(times_weeks)), times_weeks, alpha=0.7)
        plt.axhline(y=EARLY_BOUNDARY_DAYS/7, color='green', linestyle='--', label='早期边界(12周)')
        plt.axhline(y=MID_BOUNDARY_DAYS/7, color='orange', linestyle='--', label='中期边界(28周)')
        plt.xlabel('分组')
        plt.ylabel('推荐检测时点(周)')
        plt.title('各分组推荐检测时点')
        plt.legend()
        
        # 3. 风险函数示例
        plt.subplot(2, 2, 3)
        if len(self.optimal_groups) > 0:
            group = self.optimal_groups[0]
            times = np.linspace(70, 200, 50)
            risks = [self.construct_risk_function(group, t) for t in times]
            plt.plot(times/7, risks, 'b-', linewidth=2)
            plt.axvline(x=self.optimal_times[0]/7, color='red', linestyle='--', 
                       label=f'最优时点: {self.optimal_times[0]/7:.1f}周')
            plt.xlabel('检测时点(周)')
            plt.ylabel('风险值')
            plt.title(f'风险函数示例 (G1: BMI {group[0]:.1f}-{group[1]:.1f})')
            plt.legend()
        
        # 4. 预测vs实际达标率
        plt.subplot(2, 2, 4)
        plt.scatter(self.results_df['Actual_Achievement_Rate'], 
                   self.results_df['Predicted_Achievement_Rate'], 
                   s=100, alpha=0.7)
        plt.plot([0, 1], [0, 1], 'r--', label='完美预测线')
        plt.xlabel('实际达标率')
        plt.ylabel('预测达标率')
        plt.title('模型预测准确性')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('figs_problem2/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("图表已保存到 figs_problem2/ 目录")
    
    def export_results(self):
        """导出结果到CSV"""
        output_file = '问题二_完整建模结果.csv'
        self.results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"结果已导出到: {output_file}")
        
        # 生成LaTeX表格
        self.generate_latex_table()
    
    def generate_latex_table(self):
        """生成LaTeX格式的结果表格"""
        latex_content = """
\\begin{table}[h]
\\centering
\\caption{基于风险函数优化的NIPT最佳检测时点}
\\label{tab:optimal_times}
\\begin{tabular}{lccccccc}
\\toprule
分组 & BMI区间 & 样本量 & 推荐时点(周) & 实际达标率 & 预测达标率 & 风险等级 & 平均达标时间(周) \\\\
\\midrule
"""
        
        for _, row in self.results_df.iterrows():
            avg_time_str = f"{row['Avg_Achievement_Time']/7:.1f}" if pd.notna(row['Avg_Achievement_Time']) else "N/A"
            latex_content += f"{row['Group']} & {row['BMI_Range']} & {row['Sample_Size']} & {row['Recommended_Time_Weeks']:.1f} & {row['Actual_Achievement_Rate']:.3f} & {row['Predicted_Achievement_Rate']:.3f} & {row['Risk_Level']} & {avg_time_str} \\\\\n"
        
        latex_content += """\\bottomrule
\\end{tabular}
\\end{table}
"""
        
        with open('问题二_结果表格.tex', 'w', encoding='utf-8') as f:
            f.write(latex_content)
        
        print("LaTeX表格已保存到: 问题二_结果表格.tex")
    
    def run_complete_analysis(self):
        """运行完整分析流程"""
        print("=" * 60)
        print("NIPT最佳检测时点建模分析")
        print("=" * 60)
        
        # 1. 数据预处理
        self.load_and_preprocess_data()
        
        # 2. 构建个体模型
        self.build_individual_achievement_models()
        
        # 3. 优化分组和时点
        self.find_optimal_groups_and_times()
        
        # 4. 分析结果
        results = self.analyze_results()
        
        # 5. 生成可视化
        self.generate_visualizations()
        
        # 6. 导出结果
        self.export_results()
        
        print("\n" + "=" * 60)
        print("分析完成！")
        print("=" * 60)
        
        return results

def main():
    # 创建建模实例
    model = NIPTModeling("版本1.2.csv")
    
    # 运行完整分析
    results = model.run_complete_analysis()
    
    # 打印结果摘要
    print("\n结果摘要:")
    print(results[['Group', 'BMI_Range', 'Recommended_Time_Weeks', 'Risk_Level']].to_string(index=False))

if __name__ == "__main__":
    main()
EOF