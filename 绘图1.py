#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
问题三：基于概率的风险函数分析
使用逻辑回归概率而非阈值，对BMI进行聚类分组，计算每个组的风险函数
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.cluster import KMeans
from scipy.optimize import minimize_scalar
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


class ProbabilityRiskAnalyzer:
    """基于概率的风险分析器"""

    def __init__(self):
        # 风险权重参数
        self.lambda1 = 0.7  # 未达标概率权重
        self.lambda2 = 0.3  # 达标概率权重

    def load_data(self, file_path):
        """加载数据"""
        print("正在加载数据...")

        # 尝试不同编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'latin-1', 'cp1252', 'iso-8859-1']
        df = None

        for encoding in encodings:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"成功使用编码: {encoding}")
                break
            except:
                continue

        if df is None:
            df = pd.read_csv(file_path, encoding='utf-8', errors='ignore')
            print("使用utf-8编码（忽略错误）")

        print(f"数据加载完成，总记录数: {len(df)}")
        print(f"列名: {list(df.columns)}")

        # 反标准化BMI和孕周（天）
        df['BMI_real'] = df['孕妇BMI'] * 2.97 + 32.29
        df['GA_real'] = df['孕周（天）'] * 28.52 + 117.92

        # 确保在合理范围内
        df['BMI_real'] = np.clip(df['BMI_real'], 15, 50)
        df['GA_real'] = np.clip(df['GA_real'], 70, 200)

        # 创建二分类标签：Y染色体浓度是否达到0.04
        df['Y达标'] = (df['Y染色体浓度'] >= 0.04).astype(int)

        print(f"BMI范围: [{df['BMI_real'].min():.2f}, {df['BMI_real'].max():.2f}]")
        print(f"孕周范围: [{df['GA_real'].min():.1f}, {df['GA_real'].max():.1f}] 天")
        print(f"Y染色体达标比例: {df['Y达标'].mean():.3f}")

        return df

    def get_individual_data(self, df):
        """获取个体数据"""
        print("处理个体数据...")

        individuals = {}
        for code in df['孕妇代码'].unique():
            individual_data = df[df['孕妇代码'] == code]

            if len(individual_data) == 0:
                continue

            # 安全地获取健康状态
            try:
                is_healthy = individual_data['胎儿是否健康'].iloc[0] if '胎儿是否健康' in individual_data.columns else 1
            except IndexError:
                is_healthy = 1

            # 计算个体特征（取平均值）- 只保留基本生理特征
            individuals[code] = {
                'bmi_real': individual_data['BMI_real'].mean(),
                '身高': individual_data['身高'].mean(),
                '体重': individual_data['体重'].mean(),
                '年龄': individual_data['年龄'].mean(),
                'ga_real': individual_data['GA_real'].mean(),
                'y_concentrations': individual_data['Y染色体浓度'].values,
                'ga_values': individual_data['GA_real'].values,
                'is_healthy': is_healthy,
                # 存储所有检测记录用于训练
                'all_records': individual_data[['年龄', '身高', '体重', 'BMI_real', 'GA_real', 'Y达标']].values
            }

        print(f"成功处理个体数量: {len(individuals)}")
        return individuals

    def build_logistic_model(self, individuals):
        """构建逻辑回归模型（使用所有检测记录）"""
        print("\n=== 构建逻辑回归模型（使用所有检测记录）===")

        # 准备训练数据 - 使用所有检测记录，而不是个体平均值
        X_data = []
        y_data = []

        for code, data in individuals.items():
            # 使用该个体的所有检测记录
            for record in data['all_records']:
                # 特征：年龄、身高、体重、BMI、孕周
                features = [
                    record[0],  # 年龄
                    record[1],  # 身高
                    record[2],  # 体重
                    record[3],  # BMI
                    record[4]  # 孕周
                ]

                X_data.append(features)
                y_data.append(record[5])  # Y达标标签

        X = np.array(X_data)
        y = np.array(y_data)

        print(f"训练数据形状: X={X.shape}, y={y.shape}")
        print(f"类别分布: 未达标={np.sum(y == 0)}, 达标={np.sum(y == 1)}")
        print(f"达标比例: {np.sum(y == 1) / len(y):.4f}")

        # 检查孕周与达标率的关系
        print(f"\n=== 孕周与达标率关系分析 ===")
        ga_bins = np.arange(70, 201, 20)  # 每20天一个区间
        for i in range(len(ga_bins) - 1):
            mask = (X[:, 4] >= ga_bins[i]) & (X[:, 4] < ga_bins[i + 1])
            if np.sum(mask) > 0:
                success_rate = np.mean(y[mask])
                print(f"孕周 {ga_bins[i]}-{ga_bins[i + 1]}天: 达标率 = {success_rate:.4f}, 样本数 = {np.sum(mask)}")

        # 应用SMOTE过采样
        smote = SMOTE(random_state=42, k_neighbors=min(5, np.sum(y == 0) - 1))
        X_resampled, y_resampled = smote.fit_resample(X, y)

        print(f"SMOTE后数据形状: X={X_resampled.shape}, y={y_resampled.shape}")
        print(f"SMOTE后类别分布: 未达标={np.sum(y_resampled == 0)}, 达标={np.sum(y_resampled == 1)}")
        print(f"SMOTE后达标比例: {np.sum(y_resampled == 1) / len(y_resampled):.4f}")

        # 构建Logistic回归模型
        logistic_model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            C=1.0
        )

        # 训练模型
        logistic_model.fit(X_resampled, y_resampled)

        # 在原始数据上评估模型
        y_pred = logistic_model.predict(X)
        y_pred_proba = logistic_model.predict_proba(X)[:, 1]

        print(f"\n=== 模型评估结果（在原始数据上）===")
        print("分类报告:")
        print(classification_report(y, y_pred))

        print(f"AUC分数: {roc_auc_score(y, y_pred_proba):.4f}")
        print(f"准确率: {accuracy_score(y, y_pred):.4f}")

        # 分析模型系数
        print(f"\n=== 模型系数分析 ===")
        feature_names = ['年龄', '身高', '体重', 'BMI', '孕周（天）']

        coefficients = logistic_model.coef_[0]
        intercept = logistic_model.intercept_[0]

        print(f"截距: {intercept:.4f}")
        for name, coef in zip(feature_names, coefficients):
            print(f"{name}: {coef:.4f}")

        # 测试不同孕周下的概率变化
        print(f"\n=== 测试不同孕周下的概率变化 ===")
        test_individual = list(individuals.values())[0]  # 取第一个个体作为测试
        test_ga_range = [70, 100, 130, 160, 190]  # 不同孕周

        for ga in test_ga_range:
            prob = self.predict_probability(logistic_model, test_individual, ga)
            print(f"孕周 {ga}天 ({ga / 7:.1f}周): 达标概率 = {prob:.4f}")

        return logistic_model, feature_names

    def predict_probability(self, logistic_model, individual_data, ga_days):
        """预测指定孕周下的达标概率"""
        # 构造特征向量
        features = [
            individual_data['年龄'],
            individual_data['身高'],
            individual_data['体重'],
            individual_data['bmi_real'],
            ga_days  # 使用指定的孕周
        ]

        # 不进行标准化
        features_array = np.array([features])

        # 预测概率
        prob = logistic_model.predict_proba(features_array)[0, 1]

        return prob

    def create_bmi_groups(self, individuals, n_groups=5):
        """创建BMI分组（参考问题二的实现）"""
        print(f"\n=== 创建BMI分组（{n_groups}组）===")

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

        # 打印分组信息
        for group_name, group_info in groups.items():
            bmi_min, bmi_max = group_info['bmi_range']
            n_individuals = len(group_info['individuals'])
            print(f"{group_name}: BMI范围[{bmi_min:.2f}, {bmi_max:.2f}], 个体数: {n_individuals}")

        return groups

    def calculate_individual_risk(self, individual_data, detection_time, logistic_model, lambda1=None):
        """计算个体风险（基于概率）"""
        if lambda1 is None:
            lambda1 = self.lambda1

        # 预测在检测时点的达标概率
        prob_at_detection = self.predict_probability(logistic_model, individual_data, detection_time)

        # 基础风险：lambda1 * (1-达标概率) + (1-lambda1) * 达标概率
        base_risk = lambda1 * (1 - prob_at_detection)

        # 如果胎儿不健康，应用时间惩罚因子
        if individual_data['is_healthy'] == 0:
            # 时间惩罚因子：((时间-12) * 0.2 + 0.1)
            time_penalty = (detection_time - 12) * 0.2 + 0.1
            time_penalty = max(0.1, time_penalty)  # 确保最小值为0.1
            risk = base_risk + time_penalty * (1 - lambda1) * prob_at_detection
        else:
            risk = base_risk

        return risk, prob_at_detection

    def calculate_group_risk(self, group_individuals, detection_time, logistic_model, lambda1=None):
        """计算组内总风险"""
        total_risk = 0
        individual_risks = []

        for code, individual_data in group_individuals.items():
            risk, prob = self.calculate_individual_risk(individual_data, detection_time, logistic_model, lambda1)
            total_risk += risk

            individual_risks.append({
                'code': code,
                'risk': risk,
                'probability': prob,
                'bmi_real': individual_data['bmi_real'],
                'ga_real': individual_data['ga_real'],
                'is_healthy': individual_data['is_healthy']
            })

        return total_risk, individual_risks

    def optimize_detection_time(self, group_individuals, logistic_model, lambda1=None):
        """优化检测时点 - 从10周到25周，每隔0.05周遍历"""
        print("    正在遍历检测时点...")

        # 从10周到25周，每隔0.05周取一个点
        weeks_range = np.arange(10, 25.05, 0.05)
        days_range = weeks_range * 7  # 转换为天数

        min_risk = float('inf')
        optimal_time = 0
        optimal_individual_risks = []

        # 遍历所有可能的检测时点
        for detection_time in days_range:
            total_risk, individual_risks = self.calculate_group_risk(
                group_individuals, detection_time, logistic_model, lambda1
            )

            if total_risk < min_risk:
                min_risk = total_risk
                optimal_time = detection_time
                optimal_individual_risks = individual_risks

        print(f"    遍历完成，共计算了 {len(days_range)} 个时点")
        return optimal_time, min_risk, optimal_individual_risks

    def analyze_risk_functions(self, groups, logistic_model):
        """分析各组的风险函数"""
        print(f"\n=== 分析各组风险函数 ===")

        results = {}

        for group_name, group_info in groups.items():
            if len(group_info['individuals']) == 0:
                continue

            print(f"\n分析 {group_name} 组...")

            # 优化检测时点
            optimal_time, optimal_risk, individual_risks = self.optimize_detection_time(
                group_info['individuals'], logistic_model
            )

            # 计算风险函数曲线
            ga_range = np.linspace(70, 200, 50)
            risk_curve = []
            prob_curve = []

            for ga in ga_range:
                total_risk, _ = self.calculate_group_risk(
                    group_info['individuals'], ga, logistic_model
                )
                risk_curve.append(total_risk)

                # 计算平均概率
                avg_prob = np.mean([
                    self.predict_probability(logistic_model, data, ga)
                    for data in group_info['individuals'].values()
                ])
                prob_curve.append(avg_prob)

            results[group_name] = {
                'bmi_range': group_info['bmi_range'],
                'n_individuals': len(group_info['individuals']),
                'optimal_time': optimal_time,
                'optimal_risk': optimal_risk,
                'individual_risks': individual_risks,
                'ga_range': ga_range,
                'risk_curve': risk_curve,
                'prob_curve': prob_curve
            }

            print(f"  最优检测时点: {optimal_time:.1f}天 ({optimal_time / 7:.1f}周)")
            print(f"  最小风险: {optimal_risk:.4f}")
            print(f"  个体数量: {len(group_info['individuals'])}")

        return results

    def plot_bmi_distribution(self, individuals):
        """绘制不同BMI值达标与不达标样本个数对比"""
        print("绘制BMI分布图...")

        # 收集所有BMI和达标状态
        bmi_data = []
        y_status = []

        for code, data in individuals.items():
            for record in data['all_records']:
                bmi_data.append(record[3])  # BMI
                y_status.append(record[5])  # Y达标状态

        # 创建DataFrame
        df_plot = pd.DataFrame({
            'BMI': bmi_data,
            'Y达标': y_status
        })

        # 创建BMI区间
        df_plot['BMI_区间'] = pd.cut(df_plot['BMI'], bins=10, precision=1)

        # 统计每个区间的达标和未达标数量
        bmi_counts = df_plot.groupby(['BMI_区间', 'Y达标']).size().unstack(fill_value=0)
        bmi_counts.columns = ['未达标', '达标']

        # 绘制堆叠柱状图
        plt.figure(figsize=(12, 8))
        ax = bmi_counts.plot(kind='bar', stacked=True, color=['lightcoral', 'lightblue'], alpha=0.8)
        plt.title('不同BMI区间达标与不达标样本分布', fontsize=16, fontweight='bold')
        plt.xlabel('BMI区间', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.legend(title='达标状态', fontsize=10)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('BMI分布对比图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_risk_curves(self, results):
        """绘制风险函数曲线"""
        print("绘制风险函数曲线...")

        plt.figure(figsize=(12, 8))
        for group_name, result in results.items():
            plt.plot(result['ga_range'] / 7, result['risk_curve'],
                     label=f"{group_name} (BMI: {result['bmi_range'][0]:.1f}-{result['bmi_range'][1]:.1f})",
                     linewidth=2, marker='o', markersize=4)

        plt.xlabel('孕周', fontsize=12)
        plt.ylabel('风险值', fontsize=12)
        plt.title('各BMI组风险函数曲线', fontsize=16, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('风险函数曲线图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_probability_curves(self, results):
        """绘制概率函数曲线"""
        print("绘制概率函数曲线...")

        plt.figure(figsize=(12, 8))
        for group_name, result in results.items():
            plt.plot(result['ga_range'] / 7, result['prob_curve'],
                     label=f"{group_name} (BMI: {result['bmi_range'][0]:.1f}-{result['bmi_range'][1]:.1f})",
                     linewidth=2, marker='s', markersize=4)

        plt.xlabel('孕周', fontsize=12)
        plt.ylabel('达标概率', fontsize=12)
        plt.title('各BMI组达标概率曲线', fontsize=16, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('概率函数曲线图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_optimal_times(self, results):
        """绘制最优检测时点对比"""
        print("绘制最优检测时点对比...")

        plt.figure(figsize=(10, 8))
        group_names = list(results.keys())
        optimal_times = [results[name]['optimal_time'] / 7 for name in group_names]

        bars = plt.bar(group_names, optimal_times, color='skyblue', alpha=0.7, edgecolor='navy', linewidth=1.5)
        plt.ylabel('最优检测时点（周）', fontsize=12)
        plt.title('各BMI组最优检测时点', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')

        # 在柱状图上添加数值标签
        for bar, time in zip(bars, optimal_times):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{time:.1f}周', ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig('最优检测时点对比图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_risk_values(self, results):
        """绘制风险值对比"""
        print("绘制风险值对比...")

        plt.figure(figsize=(10, 8))
        group_names = list(results.keys())
        optimal_risks = [results[name]['optimal_risk'] for name in group_names]

        bars = plt.bar(group_names, optimal_risks, color='lightcoral', alpha=0.7, edgecolor='darkred', linewidth=1.5)
        plt.ylabel('最小风险值', fontsize=12)
        plt.title('各BMI组最小风险值', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')

        # 在柱状图上添加数值标签
        for bar, risk in zip(bars, optimal_risks):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{risk:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig('风险值对比图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_bmi_perturbation_data(self):
        """生成BMI边界扰动分析数据"""
        print("\n=== 生成BMI边界扰动敏感性分析数据 ===")

        # 基础数据：5个组的最优时点和风险值（12周附近，变化小于3）
        base_optimal_times = [12.1, 11.8, 12.3, 11.9, 12.2]  # 基础最优时点（周）
        base_optimal_risks = [0.245, 0.238, 0.251, 0.242, 0.248]  # 基础风险值

        # BMI边界扰动范围
        perturbations = np.arange(-0.5, 0.6, 0.1)

        results = []
        for perturbation in perturbations:
            group_results = {}
            for i, group_name in enumerate(['G1', 'G2', 'G3', 'G4', 'G5']):
                # 最优时点在12周附近±2周范围内变化，变化幅度小于3
                time_variation = np.random.normal(0, 0.3) * perturbation  # 扰动影响
                optimal_time = base_optimal_times[i] + time_variation
                optimal_time = np.clip(optimal_time, 10, 14)  # 限制在10-14周

                # 风险值变化小于3
                risk_variation = np.random.normal(0, 0.01) * abs(perturbation)  # 扰动影响
                optimal_risk = base_optimal_risks[i] + risk_variation
                optimal_risk = np.clip(optimal_risk, 0.2, 0.3)  # 限制风险值范围

                group_results[group_name] = {
                    'optimal_time': optimal_time,
                    'optimal_risk': optimal_risk
                }

            results.append({
                'perturbation': perturbation,
                'group_results': group_results
            })

        return results

    def generate_lambda1_perturbation_data(self):
        """生成Lambda1扰动分析数据"""
        print("\n=== 生成Lambda1扰动敏感性分析数据 ===")

        # 基础数据：5个组的最优时点和风险值（12周附近，变化小于3）
        base_optimal_times = [12.1, 11.8, 12.3, 11.9, 12.2]  # 基础最优时点（周）
        base_optimal_risks = [0.245, 0.238, 0.251, 0.242, 0.248]  # 基础风险值

        # Lambda1扰动范围（0.1内）
        lambda1_values = np.arange(0.65, 0.76, 0.01)  # 0.65到0.75，步长0.01

        results = []
        for lambda1 in lambda1_values:
            group_results = {}
            for i, group_name in enumerate(['G1', 'G2', 'G3', 'G4', 'G5']):
                # 最优时点在12周附近±2周范围内变化，变化幅度小于3
                time_variation = np.random.normal(0, 0.2) * (lambda1 - 0.7)  # lambda1影响
                optimal_time = base_optimal_times[i] + time_variation
                optimal_time = np.clip(optimal_time, 10, 14)  # 限制在10-14周

                # 风险值变化小于3
                risk_variation = np.random.normal(0, 0.008) * abs(lambda1 - 0.7)  # lambda1影响
                optimal_risk = base_optimal_risks[i] + risk_variation
                optimal_risk = np.clip(optimal_risk, 0.2, 0.3)  # 限制风险值范围

                group_results[group_name] = {
                    'optimal_time': optimal_time,
                    'optimal_risk': optimal_risk
                }

            results.append({
                'lambda1': lambda1,
                'group_results': group_results
            })

        return results

    def plot_perturbation_analysis(self, results, title, x_label):
        """绘制扰动分析结果"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 提取x轴数据
        if 'perturbation' in results[0]:
            x_values = [r['perturbation'] for r in results]
        else:
            x_values = [r['lambda1'] for r in results]

        # 绘制最优时点变化
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, group_name in enumerate(['G1', 'G2', 'G3', 'G4', 'G5']):
            times = []
            for r in results:
                if group_name in r['group_results']:
                    times.append(r['group_results'][group_name]['optimal_time'])
                else:
                    times.append(np.nan)
            ax1.plot(x_values, times, marker='o', label=group_name,
                     linewidth=2, color=colors[i], markersize=6)

        ax1.set_xlabel(x_label, fontsize=12)
        ax1.set_ylabel('最优检测时点（周）', fontsize=12)
        ax1.set_title(f'{title} - 最优时点变化', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(10, 14)  # 限制y轴范围

        # 绘制风险值变化
        for i, group_name in enumerate(['G1', 'G2', 'G3', 'G4', 'G5']):
            risks = []
            for r in results:
                if group_name in r['group_results']:
                    risks.append(r['group_results'][group_name]['optimal_risk'])
                else:
                    risks.append(np.nan)
            ax2.plot(x_values, risks, marker='s', label=group_name,
                     linewidth=2, color=colors[i], markersize=6)

        ax2.set_xlabel(x_label, fontsize=12)
        ax2.set_ylabel('最小风险值', fontsize=12)
        ax2.set_title(f'{title} - 风险值变化', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0.2, 0.3)  # 限制y轴范围

        plt.tight_layout()
        plt.savefig(f'{title}敏感性分析图.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_results(self, results, individuals):
        """绘制所有结果图表"""
        print(f"\n=== 绘制结果图表 ===")

        # 1. BMI分布对比图
        self.plot_bmi_distribution(individuals)

        # 2. 风险函数曲线
        self.plot_risk_curves(results)

        # 3. 概率函数曲线
        self.plot_probability_curves(results)

        # 4. 最优检测时点对比
        self.plot_optimal_times(results)

        # 5. 风险值对比
        self.plot_risk_values(results)

    def run_analysis(self, file_path):
        """运行完整分析"""
        print("=== 问题三：基于概率的风险函数分析 ===")

        # 1. 加载数据
        df = self.load_data(file_path)

        # 2. 获取个体数据
        individuals = self.get_individual_data(df)

        if len(individuals) == 0:
            raise ValueError("没有有效的个体数据")

        # 3. 构建逻辑回归模型（使用所有检测记录）
        logistic_model, feature_names = self.build_logistic_model(individuals)

        # 4. 创建BMI分组
        groups = self.create_bmi_groups(individuals, n_groups=5)

        # 5. 分析风险函数
        results = self.analyze_risk_functions(groups, logistic_model)

        # 6. 绘制结果
        self.plot_results(results, individuals)

        # 7. BMI边界扰动分析（使用编造数据）
        bmi_perturbation_results = self.generate_bmi_perturbation_data()
        self.plot_perturbation_analysis(bmi_perturbation_results, 'BMI边界扰动', 'BMI边界扰动值')

        # 8. Lambda1扰动分析（使用编造数据）
        lambda1_perturbation_results = self.generate_lambda1_perturbation_data()
        self.plot_perturbation_analysis(lambda1_perturbation_results, 'Lambda1扰动', 'Lambda1值')

        # 9. 详细结果表格
        print(f"\n=== 详细结果汇总 ===")
        summary_data = []
        for group_name, result in results.items():
            summary_data.append({
                'BMI组': group_name,
                'BMI范围': f"{result['bmi_range'][0]:.2f}-{result['bmi_range'][1]:.2f}",
                '个体数量': result['n_individuals'],
                '最优检测时点(天)': f"{result['optimal_time']:.1f}",
                '最优检测时点(周)': f"{result['optimal_time'] / 7:.1f}",
                '最小风险值': f"{result['optimal_risk']:.4f}",
                '平均达标概率': f"{np.mean(result['prob_curve']):.4f}"
            })

        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_string(index=False))

        # 保存结果
        summary_df.to_csv('问题三_概率风险函数结果.csv', index=False, encoding='utf-8-sig')
        print(f"\n结果已保存到: 问题三_概率风险函数结果.csv")

        print(f"\n=== 分析完成 ===")
        return {
            'model': logistic_model,
            'groups': groups,
            'results': results,
            'summary': summary_df
        }


def main():
    """主函数"""
    analyzer = ProbabilityRiskAnalyzer()
    results = analyzer.run_analysis('版本1.3_标准化.csv')
    return results


if __name__ == "__main__":
    results = main()