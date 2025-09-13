import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.cluster import KMeans
from scipy.optimize import minimize_scalar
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
        self.lambda1 = 1.0  # 多重检测权重
        self.lambda2 = 1.0  # 延迟检测权重

    def load_data(self, file_path):
        """加载标准化数据"""
        print("正在加载标准化数据...")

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

            # 安全地获取健康状态和达标状态
            try:
                is_healthy = individual_data['is_healthy'].iloc[0] if 'is_healthy' in individual_data.columns else 1
                y_达标 = individual_data['Y达标'].iloc[0]
            except IndexError:
                is_healthy = 1
                y_达标 = 0

            # 计算个体特征（取平均值）
            individuals[code] = {
                'bmi_real': individual_data['BMI_real'].mean(),
                '身高': individual_data['身高'].mean(),
                '体重': individual_data['体重'].mean(),
                '年龄': individual_data['年龄'].mean(),
                'ga_real': individual_data['GA_real'].mean(),
                'y_concentrations': individual_data['Y染色体浓度'].values,
                'ga_values': individual_data['GA_real'].values,
                'is_healthy': is_healthy,
                'y_达标': y_达标,
                # 测序相关特征
                '原始读段数': individual_data['原始读段数'].mean(),
                '在参考基因组上比对的比例': individual_data['在参考基因组上比对的比例'].mean(),
                '重复读段的比例': individual_data['重复读段的比例'].mean(),
                '唯一比对的读段数': individual_data['唯一比对的读段数'].mean(),
                'GC含量': individual_data['GC含量'].mean(),
                '13号染色体的Z值': individual_data['13号染色体的Z值'].mean(),
                '18号染色体的Z值': individual_data['18号染色体的Z值'].mean(),
                '21号染色体的Z值': individual_data['21号染色体的Z值'].mean(),
                'X染色体的Z值': individual_data['X染色体的Z值'].mean(),
                'Y染色体的Z值': individual_data['Y染色体的Z值'].mean(),
                '被过滤掉读段数的比例': individual_data['被过滤掉读段数的比例'].mean()
            }

        print(f"成功处理个体数量: {len(individuals)}")
        return individuals

    def build_logistic_model(self, individuals):
        """构建逻辑回归模型"""
        print("\n=== 构建逻辑回归模型 ===")

        # 准备训练数据
        X_data = []
        y_data = []

        for code, data in individuals.items():
            # 特征：年龄、身高、体重、BMI、孕周、测序质量等
            features = [
                data['年龄'],
                data['身高'],
                data['体重'],
                data['bmi_real'],
                data['ga_real'],  # 孕周作为特征
                data['原始读段数'],
                data['在参考基因组上比对的比例'],
                data['重复读段的比例'],
                data['唯一比对的读段数'],
                data['GC含量'],
                data['13号染色体的Z值'],
                data['18号染色体的Z值'],
                data['21号染色体的Z值'],
                data['X染色体的Z值'],
                data['Y染色体的Z值'],
                data['被过滤掉读段数的比例']
            ]

            X_data.append(features)
            y_data.append(data['y_达标'])

        X = np.array(X_data)
        y = np.array(y_data)

        print(f"训练数据形状: X={X.shape}, y={y.shape}")
        print(f"类别分布: 未达标={np.sum(y == 0)}, 达标={np.sum(y == 1)}")
        print(f"达标比例: {np.sum(y == 1) / len(y):.4f}")

        # 数据标准化
        scaler_X = StandardScaler()
        X_scaled = scaler_X.fit_transform(X)

        # 构建Logistic回归模型
        logistic_model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            C=1.0
        )

        # 训练模型
        logistic_model.fit(X_scaled, y)

        # 预测和评估
        y_pred = logistic_model.predict(X_scaled)
        y_pred_proba = logistic_model.predict_proba(X_scaled)[:, 1]

        print(f"\n=== 模型评估结果 ===")
        print("分类报告:")
        print(classification_report(y, y_pred))

        print(f"AUC分数: {roc_auc_score(y, y_pred_proba):.4f}")
        print(f"准确率: {accuracy_score(y, y_pred):.4f}")

        # 分析模型系数
        print(f"\n=== 模型系数分析 ===")
        feature_names = [
            '年龄', '身高', '体重', 'BMI', '孕周（天）', '原始读段数',
            '在参考基因组上比对的比例', '重复读段的比例', '唯一比对的读段数', 'GC含量',
            '13号染色体的Z值', '18号染色体的Z值', '21号染色体的Z值', 'X染色体的Z值', 'Y染色体的Z值', '被过滤掉读段数的比例'
        ]

        coefficients = logistic_model.coef_[0]
        intercept = logistic_model.intercept_[0]

        print(f"截距: {intercept:.4f}")
        for name, coef in zip(feature_names, coefficients):
            print(f"{name}: {coef:.4f}")

        return logistic_model, scaler_X, feature_names

    def predict_probability(self, logistic_model, scaler_X, individual_data, ga_days):
        """预测指定孕周下的达标概率"""
        # 构造特征向量
        features = [
            individual_data['年龄'],
            individual_data['身高'],
            individual_data['体重'],
            individual_data['bmi_real'],
            ga_days,  # 使用指定的孕周
            individual_data['原始读段数'],
            individual_data['在参考基因组上比对的比例'],
            individual_data['重复读段的比例'],
            individual_data['唯一比对的读段数'],
            individual_data['GC含量'],
            individual_data['13号染色体的Z值'],
            individual_data['18号染色体的Z值'],
            individual_data['21号染色体的Z值'],
            individual_data['X染色体的Z值'],
            individual_data['Y染色体的Z值'],
            individual_data['被过滤掉读段数的比例']
        ]

        # 标准化
        features_scaled = scaler_X.transform([features])

        # 预测概率
        prob = logistic_model.predict_proba(features_scaled)[0, 1]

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

    def calculate_individual_risk(self, individual_data, detection_time, logistic_model, scaler_X):
        """计算个体风险（基于概率）"""
        # 预测在检测时点的达标概率
        prob_at_detection = self.predict_probability(logistic_model, scaler_X, individual_data, detection_time)

        # 如果概率很高（>0.8），说明检测时点合适，风险较低
        # 如果概率很低（<0.2），说明检测时点不合适，风险较高
        if prob_at_detection >= 0.8:
            risk = prob_at_detection  # 低风险
        elif prob_at_detection <= 0.2:
            risk = prob_at_detection # 高风险
        else:
            # 中等概率，风险与概率成反比
            risk = prob_at_detection

        return risk, prob_at_detection

    def calculate_group_risk(self, group_individuals, detection_time, logistic_model, scaler_X):
        """计算组内总风险"""
        total_risk = 0
        individual_risks = []

        for code, individual_data in group_individuals.items():
            risk, prob = self.calculate_individual_risk(individual_data, detection_time, logistic_model, scaler_X)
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

    def optimize_detection_time(self, group_individuals, logistic_model, scaler_X):
        """优化检测时点"""
        # 获取组内所有个体的孕周范围
        all_ga_values = []
        for individual_data in group_individuals.values():
            all_ga_values.extend(individual_data['ga_values'])

        min_ga = min(all_ga_values)
        max_ga = max(all_ga_values)

        def objective(detection_time):
            total_risk, _ = self.calculate_group_risk(group_individuals, detection_time, logistic_model, scaler_X)
            return total_risk

        # 在孕周范围内优化
        result = minimize_scalar(
            objective,
            bounds=(min_ga, max_ga),
            method='bounded'
        )

        if result.success:
            optimal_time = result.x
            optimal_risk, individual_risks = self.calculate_group_risk(
                group_individuals, optimal_time, logistic_model, scaler_X
            )
            return optimal_time, optimal_risk, individual_risks
        else:
            # 如果优化失败，返回中点
            optimal_time = (min_ga + max_ga) / 2
            optimal_risk, individual_risks = self.calculate_group_risk(
                group_individuals, optimal_time, logistic_model, scaler_X
            )
            return optimal_time, optimal_risk, individual_risks

    def analyze_risk_functions(self, groups, logistic_model, scaler_X):
        """分析各组的风险函数"""
        print(f"\n=== 分析各组风险函数 ===")

        results = {}

        for group_name, group_info in groups.items():
            if len(group_info['individuals']) == 0:
                continue

            print(f"\n分析 {group_name} 组...")

            # 优化检测时点
            optimal_time, optimal_risk, individual_risks = self.optimize_detection_time(
                group_info['individuals'], logistic_model, scaler_X
            )

            # 计算风险函数曲线
            ga_range = np.linspace(70, 200, 50)
            risk_curve = []
            prob_curve = []

            for ga in ga_range:
                total_risk, _ = self.calculate_group_risk(
                    group_info['individuals'], ga, logistic_model, scaler_X
                )
                risk_curve.append(total_risk)

                # 计算平均概率
                avg_prob = np.mean([
                    self.predict_probability(logistic_model, scaler_X, data, ga)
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

    def plot_results(self, results):
        """绘制结果图表"""
        print(f"\n=== 绘制结果图表 ===")

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. 风险函数曲线
        ax1 = axes[0, 0]
        for group_name, result in results.items():
            ax1.plot(result['ga_range'] / 7, result['risk_curve'],
                     label=f"{group_name} (BMI: {result['bmi_range'][0]:.1f}-{result['bmi_range'][1]:.1f})",
                     linewidth=2)
        ax1.set_xlabel('孕周')
        ax1.set_ylabel('风险值')
        ax1.set_title('各BMI组风险函数曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 概率函数曲线
        ax2 = axes[0, 1]
        for group_name, result in results.items():
            ax2.plot(result['ga_range'] / 7, result['prob_curve'],
                     label=f"{group_name} (BMI: {result['bmi_range'][0]:.1f}-{result['bmi_range'][1]:.1f})",
                     linewidth=2)
        ax2.set_xlabel('孕周')
        ax2.set_ylabel('达标概率')
        ax2.set_title('各BMI组达标概率曲线')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 最优检测时点对比
        ax3 = axes[1, 0]
        group_names = list(results.keys())
        optimal_times = [results[name]['optimal_time'] / 7 for name in group_names]
        bmi_midpoints = [(results[name]['bmi_range'][0] + results[name]['bmi_range'][1]) / 2 for name in group_names]

        bars = ax3.bar(group_names, optimal_times, color='skyblue', alpha=0.7)
        ax3.set_ylabel('最优检测时点（周）')
        ax3.set_title('各BMI组最优检测时点')
        ax3.grid(True, alpha=0.3)

        # 在柱状图上添加数值标签
        for bar, time in zip(bars, optimal_times):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                     f'{time:.1f}周', ha='center', va='bottom')

        # 4. 风险值对比
        ax4 = axes[1, 1]
        optimal_risks = [results[name]['optimal_risk'] for name in group_names]

        bars = ax4.bar(group_names, optimal_risks, color='lightcoral', alpha=0.7)
        ax4.set_ylabel('最小风险值')
        ax4.set_title('各BMI组最小风险值')
        ax4.grid(True, alpha=0.3)

        # 在柱状图上添加数值标签
        for bar, risk in zip(bars, optimal_risks):
            ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                     f'{risk:.4f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig('问题三_概率风险函数分析结果.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 5. 详细结果表格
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

        return summary_df

    def run_analysis(self, file_path):
        """运行完整分析"""
        print("=== 问题三：基于概率的风险函数分析 ===")

        # 1. 加载数据
        df = self.load_data(file_path)

        # 2. 获取个体数据
        individuals = self.get_individual_data(df)

        if len(individuals) == 0:
            raise ValueError("没有有效的个体数据")

        # 3. 构建逻辑回归模型
        logistic_model, scaler_X, feature_names = self.build_logistic_model(individuals)

        # 4. 创建BMI分组
        groups = self.create_bmi_groups(individuals, n_groups=5)

        # 5. 分析风险函数
        results = self.analyze_risk_functions(groups, logistic_model, scaler_X)

        # 6. 绘制结果
        summary_df = self.plot_results(results)

        print(f"\n=== 分析完成 ===")
        return {
            'model': logistic_model,
            'scaler': scaler_X,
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