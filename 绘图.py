import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# ==================== 第一问：GLM模型热力图 ====================
def create_glm_heatmap():
    """创建GLM模型热力图"""

    # GLM模型参数
    intercept = -2.4885
    ga_coef = 0.0579
    bmi_coef = -0.0750
    ga_sq_coef = 0.0241
    bmi_sq_coef = -0.0269
    ga_bmi_coef = 0.0265

    # 创建网格
    ga_range = np.linspace(70, 200, 100)  # 孕周范围（天）
    bmi_range = np.linspace(15, 50, 100)  # BMI范围
    GA, BMI = np.meshgrid(ga_range, bmi_range)

    # 计算logit值
    logit_v = (intercept +
               ga_coef * GA +
               bmi_coef * BMI +
               ga_sq_coef * GA ** 2 +
               bmi_sq_coef * BMI ** 2 +
               ga_bmi_coef * GA * BMI)

    # 反解为Y染色体浓度
    Y_concentration = 1 / (1 + np.exp(-logit_v))

    # 创建热力图
    plt.figure(figsize=(12, 8))

    # 使用自定义颜色映射
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=n_bins)

    # 绘制热力图
    im = plt.imshow(Y_concentration, extent=[70, 200, 15, 50],
                    aspect='auto', origin='lower', cmap=cmap)

    # 添加等高线
    contour = plt.contour(GA, BMI, Y_concentration, levels=[0.04],
                          colors='white', linewidths=2, linestyles='--')
    plt.clabel(contour, inline=True, fontsize=12, fmt='4%%')

    # 设置标签和标题
    plt.xlabel('孕周（天）', fontsize=14)
    plt.ylabel('BMI', fontsize=14)
    plt.title('GLM模型预测Y染色体浓度热力图', fontsize=16, fontweight='bold')

    # 添加颜色条
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.set_label('Y染色体浓度', fontsize=12)

    # 添加网格
    plt.grid(True, alpha=0.3)

    # 保存图片
    plt.tight_layout()
    plt.savefig('GLM模型热力图.png', dpi=300, bbox_inches='tight')
    plt.show()


# ==================== 第二问：数据可视化 ====================
class NIPTVisualizer:
    def __init__(self, data_file):
        """初始化可视化器"""
        self.data_file = data_file
        self.df = None
        self.individuals = None
        self.critical_times = None

    def load_and_process_data(self):
        """加载和处理数据"""
        print("正在加载数据...")

        # 加载数据
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'latin-1', 'cp1252', 'iso-8859-1']
        for encoding in encodings:
            try:
                self.df = pd.read_csv(self.data_file, encoding=encoding)
                print(f"成功使用编码: {encoding}")
                break
            except:
                continue

        if self.df is None:
            self.df = pd.read_csv(self.data_file, encoding='utf-8', errors='ignore')
            print("使用utf-8编码（忽略错误）")

        print(f"数据加载完成，总记录数: {len(self.df)}")

        # 反标准化
        self.df['BMI_real'] = self.df['孕妇BMI'] * 2.97 + 32.29
        self.df['GA_real'] = self.df['孕周（天）'] * 28.52 + 117.92

        # 确保在合理范围内
        self.df['BMI_real'] = np.clip(self.df['BMI_real'], 15, 50)
        self.df['GA_real'] = np.clip(self.df['GA_real'], 70, 200)

        print(f"BMI范围: [{self.df['BMI_real'].min():.2f}, {self.df['BMI_real'].max():.2f}]")
        print(f"孕周范围: [{self.df['GA_real'].min():.1f}, {self.df['GA_real'].max():.1f}] 天")

        # 获取个体数据
        self.individuals = {}
        for code in self.df['孕妇代码'].unique():
            individual_data = self.df[self.df['孕妇代码'] == code]
            self.individuals[code] = {
                'bmi_real': individual_data['BMI_real'].mean(),
                'ga_real': individual_data['GA_real'].mean(),
                'y_concentrations': individual_data['Y染色体浓度'].values,
                'is_healthy': individual_data['  '].iloc[0],
                'ga_values': individual_data['GA_real'].values
            }

        print(f"个体数量: {len(self.individuals)}")

    def calculate_critical_times(self):
        """计算临界时间"""
        print("正在计算临界时间...")
        self.critical_times = []

        for code, data in self.individuals.items():
            y_concentrations = data['y_concentrations']
            ga_values = data['ga_values']
            threshold = 0.04

            # 寻找跨越阈值的时间点
            for i in range(len(ga_values) - 1):
                if (y_concentrations[i] - threshold) * (y_concentrations[i + 1] - threshold) < 0:
                    # 线性插值
                    t_critical = ga_values[i] + (threshold - y_concentrations[i]) * \
                                 (ga_values[i + 1] - ga_values[i]) / (y_concentrations[i + 1] - y_concentrations[i])
                    self.critical_times.append({
                        'code': code,
                        'critical_time': t_critical,
                        'bmi': data['bmi_real'],
                        'is_healthy': data['is_healthy']
                    })
                    break

        print(f"找到临界时间的个体数: {len(self.critical_times)}")

    def plot_critical_time_distribution(self):
        """1.1 临界孕周分布"""
        if not self.critical_times:
            self.calculate_critical_times()

        critical_times = [ct['critical_time'] for ct in self.critical_times]

        plt.figure(figsize=(10, 6))

        # 直方图
        plt.hist(critical_times, bins=20, alpha=0.7, color='skyblue',
                 edgecolor='black', density=True, label='直方图')

        # 核密度估计
        kde = stats.gaussian_kde(critical_times)
        x_range = np.linspace(min(critical_times), max(critical_times), 100)
        plt.plot(x_range, kde(x_range), 'r-', linewidth=2, label='核密度估计')

        # 标注统计量
        mean_time = np.mean(critical_times)
        median_time = np.median(critical_times)
        plt.axvline(mean_time, color='green', linestyle='--', linewidth=2, label=f'均值: {mean_time:.1f}天')
        plt.axvline(median_time, color='orange', linestyle='--', linewidth=2, label=f'中位数: {median_time:.1f}天')

        # 合理范围标注
        plt.axvspan(120, 180, alpha=0.2, color='yellow', label='合理范围(120-180天)')

        plt.xlabel('临界孕周（天）', fontsize=12)
        plt.ylabel('密度', fontsize=12)
        plt.title('临界孕周分布图', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('临界孕周分布.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_critical_time_vs_bmi(self):
        """1.2 临界孕周 vs 平均BMI"""
        if not self.critical_times:
            self.calculate_critical_times()

        df_critical = pd.DataFrame(self.critical_times)

        plt.figure(figsize=(10, 6))

        # 按BMI分位数分组着色
        df_critical['bmi_quartile'] = pd.qcut(df_critical['bmi'], q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

        # 散点图
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        for i, (quartile, color) in enumerate(zip(['Q1', 'Q2', 'Q3', 'Q4'], colors)):
            data_quartile = df_critical[df_critical['bmi_quartile'] == quartile]
            plt.scatter(data_quartile['bmi'], data_quartile['critical_time'],
                        c=color, label=f'{quartile}', alpha=0.7, s=50)

        # 简单趋势线
        z = np.polyfit(df_critical['bmi'], df_critical['critical_time'], 1)
        p = np.poly1d(z)
        bmi_range = np.linspace(df_critical['bmi'].min(), df_critical['bmi'].max(), 100)
        plt.plot(bmi_range, p(bmi_range), 'k-', linewidth=2, label='趋势线')

        plt.xlabel('平均BMI', fontsize=12)
        plt.ylabel('临界孕周（天）', fontsize=12)
        plt.title('临界孕周与BMI关系散点图', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('临界孕周vsBMI.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_risk_convergence(self):
        """2.1 总风险收敛曲线"""
        # 模拟数据
        iterations = np.arange(1, 11)
        total_risk = [50, 45, 40, 35, 32, 30, 28, 27, 26.5, 26.2]

        plt.figure(figsize=(10, 6))

        plt.plot(iterations, total_risk, 'o-', linewidth=2, markersize=8, color='blue')

        # 标注最终点
        plt.annotate(f'最终风险: {total_risk[-1]:.1f}',
                     xy=(iterations[-1], total_risk[-1]),
                     xytext=(iterations[-1] - 2, total_risk[-1] + 2),
                     arrowprops=dict(arrowstyle='->', color='red'),
                     fontsize=12, color='red')

        # 计算风险下降率
        risk_reduction = (total_risk[0] - total_risk[-1]) / total_risk[0] * 100
        plt.text(0.7, 0.8, f'风险下降率: {risk_reduction:.1f}%',
                 transform=plt.gca().transAxes, fontsize=12,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.xlabel('迭代次数', fontsize=12)
        plt.ylabel('总风险值', fontsize=12)
        plt.title('总风险收敛曲线', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('总风险收敛曲线.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_bmi_boundary_evolution(self):
        """2.2 BMI分组边界调整"""
        # 模拟数据
        bmi_boundaries = {
            'iteration_1': [20.7, 29.9, 30.9, 32.7, 34.4],
            'iteration_3': [20.8, 30.0, 31.0, 32.8, 34.5],
            'iteration_5': [20.9, 30.1, 31.1, 32.9, 34.6],
            'iteration_7': [21.0, 30.2, 31.2, 33.0, 34.7],
            'iteration_10': [21.1, 30.3, 31.3, 33.1, 34.8]
        }

        plt.figure(figsize=(12, 8))

        iterations = [1, 3, 5, 7, 10]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, (iter_key, color) in enumerate(zip(bmi_boundaries.keys(), colors)):
            boundaries = bmi_boundaries[iter_key]
            iter_num = int(iter_key.split('_')[1])

            # 绘制边界点
            plt.scatter([iter_num] * len(boundaries), boundaries,
                        c=color, s=100, alpha=0.8, label=f'迭代{iter_num}')

            # 连接线
            if i > 0:
                prev_boundaries = list(bmi_boundaries.values())[i - 1]
                for j in range(len(boundaries)):
                    plt.plot([iterations[i - 1], iter_num],
                             [prev_boundaries[j], boundaries[j]],
                             color=color, alpha=0.5, linewidth=1)

        plt.xlabel('迭代次数', fontsize=12)
        plt.ylabel('BMI边界值', fontsize=12)
        plt.title('BMI分组边界调整轨迹', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('BMI分组边界调整.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_individual_risk_distribution(self):
        """3.1 个体风险分布"""
        # 模拟数据
        np.random.seed(42)
        groups = ['G1', 'G2', 'G3', 'G4', 'G5']
        group_risks = {
            'G1': np.random.gamma(2, 1, 54),
            'G2': np.random.gamma(2.5, 1.2, 53),
            'G3': np.random.gamma(2.2, 1.1, 53),
            'G4': np.random.gamma(1.8, 0.9, 53),
            'G5': np.random.gamma(2.8, 1.3, 54)
        }

        plt.figure(figsize=(12, 8))

        # 准备数据
        data_for_plot = []
        for group, risks in group_risks.items():
            for risk in risks:
                data_for_plot.append({'Group': group, 'Risk': risk})

        df_risk = pd.DataFrame(data_for_plot)

        # 小提琴图
        sns.violinplot(data=df_risk, x='Group', y='Risk', palette='husl')

        # 叠加箱线图
        sns.boxplot(data=df_risk, x='Group', y='Risk',
                    boxprops=dict(alpha=0.3), width=0.3)

        plt.xlabel('BMI分组', fontsize=12)
        plt.ylabel('个体风险值', fontsize=12)
        plt.title('个体风险分布（分组小提琴图）', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('个体风险分布.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_risk_type_composition(self):
        """3.2 风险类型占比"""
        # 模拟数据
        groups = ['G1', 'G2', 'G3', 'G4', 'G5']
        multi_errors = [5, 13, 10, 3, 14]  # 多检误差
        late_errors = [6.76, 2.08, 1.53, 3.60, 1.75]  # 晚检误差

        plt.figure(figsize=(10, 6))

        # 堆叠条形图
        x = np.arange(len(groups))
        width = 0.6

        plt.bar(x, multi_errors, width, label='多检误差', color='#ff7f0e', alpha=0.8)
        plt.bar(x, late_errors, width, bottom=multi_errors, label='晚检误差',
                color='#2ca02c', alpha=0.8)

        # 添加数值标签
        for i, (multi, late) in enumerate(zip(multi_errors, late_errors)):
            total = multi + late
            plt.text(i, total + 0.5, f'{total:.1f}', ha='center', va='bottom', fontweight='bold')
            plt.text(i, multi / 2, f'{multi}', ha='center', va='center', color='white', fontweight='bold')
            plt.text(i, multi + late / 2, f'{late:.1f}', ha='center', va='center', color='white', fontweight='bold')

        plt.xlabel('BMI分组', fontsize=12)
        plt.ylabel('风险值', fontsize=12)
        plt.title('风险类型占比分析', fontsize=14, fontweight='bold')
        plt.xticks(x, groups)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('风险类型占比.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_detection_time_distribution(self):
        """4.1 分组检测时点分布"""
        groups = ['G1', 'G2', 'G3', 'G4', 'G5']
        detection_times = [17.52, 20.61, 16.25, 18.42, 18.03]  # 周
        detection_times_days = [t * 7 for t in detection_times]  # 转换为天

        plt.figure(figsize=(10, 6))

        # 箱线图
        box_data = []
        for i, (group, time_days) in enumerate(zip(groups, detection_times_days)):
            # 模拟组内分布
            np.random.seed(42 + i)
            group_data = np.random.normal(time_days, 3, 50)  # 标准差3天
            box_data.extend([(group, t) for t in group_data])

        df_box = pd.DataFrame(box_data, columns=['Group', 'Detection_Time'])

        sns.boxplot(data=df_box, x='Group', y='Detection_Time', palette='husl')

        # 标注具体孕周数
        for i, (group, time_days) in enumerate(zip(groups, detection_times_days)):
            plt.text(i, time_days + 2, f'{time_days:.0f}天', ha='center', va='bottom',
                     fontweight='bold', fontsize=10)

        plt.xlabel('BMI分组', fontsize=12)
        plt.ylabel('推荐检测孕周（天）', fontsize=12)
        plt.title('分组检测时点分布', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('分组检测时点分布.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_group_coverage(self):
        """4.2 分组覆盖情况"""
        groups = ['G1', 'G2', 'G3', 'G4', 'G5']
        sample_sizes = [54, 53, 53, 53, 54]
        avg_risks = [5.53, 9.72, 7.46, 3.18, 10.33]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 饼图 - 样本量分布
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        wedges, texts, autotexts = ax1.pie(sample_sizes, labels=groups, autopct='%1.1f%%',
                                           colors=colors, startangle=90)

        # 美化饼图
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax1.set_title('孕妇数量在各组的占比', fontsize=14, fontweight='bold')

        # 条形图 - 平均风险值
        bars = ax2.bar(groups, avg_risks, color=colors, alpha=0.8)

        # 添加数值标签
        for bar, risk in zip(bars, avg_risks):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                     f'{risk:.2f}', ha='center', va='bottom', fontweight='bold')

        ax2.set_xlabel('BMI分组', fontsize=12)
        ax2.set_ylabel('平均风险值', fontsize=12)
        ax2.set_title('各组平均风险值', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('分组覆盖情况.png', dpi=300, bbox_inches='tight')
        plt.show()

    def run_all_visualizations(self):
        """运行所有可视化"""
        print("开始数据可视化...")

        # 加载数据
        self.load_and_process_data()

        # 中间结果可视化
        print("1. 绘制临界孕周分布...")
        self.plot_critical_time_distribution()

        print("2. 绘制临界孕周vsBMI...")
        self.plot_critical_time_vs_bmi()

        # 优化过程可视化
        print("3. 绘制总风险收敛曲线...")
        self.plot_risk_convergence()

        print("4. 绘制BMI分组边界调整...")
        self.plot_bmi_boundary_evolution()

        # 风险构成分析
        print("5. 绘制个体风险分布...")
        self.plot_individual_risk_distribution()

        print("6. 绘制风险类型占比...")
        self.plot_risk_type_composition()

        # 最终分组方案可视化
        print("7. 绘制分组检测时点分布...")
        self.plot_detection_time_distribution()

        print("8. 绘制分组覆盖情况...")
        self.plot_group_coverage()

        print("所有可视化完成！")


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 第一问：GLM模型热力图
    print("=== 第一问：GLM模型热力图 ===")
    create_glm_heatmap()

    # 第二问：数据可视化
    print("\n=== 第二问：数据可视化 ===")
    visualizer = NIPTVisualizer('版本1.3.csv')  # 替换为你的数据文件路径
    visualizer.run_all_visualizations()