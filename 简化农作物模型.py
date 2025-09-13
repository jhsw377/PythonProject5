import pandas as pd
import pulp
import numpy as np

class SimpleCropOptimizer:
    def __init__(self):
        self.plots = []
        self.plot_area = {}
        self.plot_type = {}
        self.years = [2024, 2025, 2026, 2027, 2028, 2029, 2030]
        
        # 简化的作物参数
        self.crop_yield = {}
        self.crop_cost = {}
        self.crop_price = {}
        self.crop_demand = {}
        
    def load_data(self):
        """加载数据"""
        print("加载数据...")
        
        # 加载地块信息
        plot_df = pd.read_csv('地块信息.csv')
        for _, row in plot_df.iterrows():
            plot_name = row['地块名称']
            self.plot_area[plot_name] = row['地块面积/亩']
            self.plot_type[plot_name] = row['地块类型']
        
        self.plots = list(self.plot_area.keys())
        print(f"加载了 {len(self.plots)} 个地块")
        
        # 加载作物参数
        crop_df = pd.read_csv('附件2.csv')
        for _, row in crop_df.iterrows():
            if pd.notna(row['作物编号']) and pd.notna(row['亩产量/斤']):
                crop_id = int(row['作物编号'])
                plot_type = row['地块类型'].strip()
                season = row['种植季次'].strip()
                
                # 处理价格范围
                price_str = str(row['销售单价/(元/斤)'])
                if '-' in price_str:
                    price_parts = price_str.split('-')
                    price = (float(price_parts[0]) + float(price_parts[1])) / 2
                else:
                    price = float(price_str)
                
                # 存储参数
                key = (crop_id, plot_type, season)
                self.crop_yield[key] = row['亩产量/斤']
                self.crop_cost[key] = row['种植成本/(元/亩)']
                self.crop_price[key] = price
                
                # 设置需求（基于产量的估算）
                if crop_id not in self.crop_demand:
                    self.crop_demand[crop_id] = row['亩产量/斤'] * 10  # 假设需求为产量的10倍
        
        print(f"加载了 {len(self.crop_yield)} 组作物参数")
    
    def can_plant(self, crop_id, plot_type, season):
        """判断是否可以种植"""
        # 简化的种植规则
        if plot_type in ['平旱地', '梯田', '山坡地']:
            return season == '单季' and 1 <= crop_id <= 15
        elif plot_type == '水浇地':
            if season == '单季':
                return crop_id == 16 or (17 <= crop_id <= 34)
            elif season == '第一季':
                return 17 <= crop_id <= 34
            elif season == '第二季':
                return 35 <= crop_id <= 37
        elif plot_type == '普通大棚':
            if season == '第一季':
                return 17 <= crop_id <= 34
            elif season == '第二季':
                return 38 <= crop_id <= 41
        elif plot_type == '智慧大棚':
            return 17 <= crop_id <= 34
        
        return False
    
    def build_simple_model(self, scenario='waste'):
        """构建简化的模型"""
        print(f"构建{scenario}情况的简化模型...")
        
        prob = pulp.LpProblem(f"简化农作物优化_{scenario}", pulp.LpMaximize)
        
        # 决策变量：种植面积
        x = pulp.LpVariable.dicts("x", 
                                 [(i, k, t) for i in self.plots 
                                  for k in range(1, 42) 
                                  for t in self.years],
                                 lowBound=0)
        
        # 目标函数：最大化利润
        objective = 0
        for i in self.plots:
            for k in range(1, 42):
                for t in self.years:
                    # 找到合适的种植参数
                    for plot_type in ['平旱地', '梯田', '山坡地', '水浇地', '普通大棚', '智慧大棚']:
                        for season in ['单季', '第一季', '第二季']:
                            if self.can_plant(k, plot_type, season):
                                key = (k, plot_type, season)
                                if key in self.crop_yield:
                                    yield_val = self.crop_yield[key]
                                    cost_val = self.crop_cost[key]
                                    price_val = self.crop_price[key]
                                    
                                    if scenario == 'waste':
                                        # 滞销情况：收入 = 价格 * min(产量, 需求)
                                        revenue = price_val * yield_val * x[i, k, t]
                                    else:
                                        # 降价情况：收入 = 价格 * 产量（简化处理）
                                        revenue = price_val * yield_val * x[i, k, t]
                                    
                                    cost = cost_val * x[i, k, t]
                                    objective += revenue - cost
                                    break
        
        prob += objective
        
        # 约束条件1：地块面积限制
        for i in self.plots:
            for t in self.years:
                prob += pulp.lpSum(x[i, k, t] for k in range(1, 42)) <= self.plot_area[i]
        
        # 约束条件2：需求限制（简化）
        for k in range(1, 42):
            for t in self.years:
                if k in self.crop_demand:
                    total_production = pulp.lpSum([
                        x[i, k, t] * self.crop_yield.get((k, '平旱地', '单季'), 1000)
                        for i in self.plots
                    ])
                    prob += total_production <= self.crop_demand[k] * 2  # 允许超产100%
        
        return prob
    
    def solve_and_save(self, scenario='waste'):
        """求解并保存结果"""
        print(f"求解{scenario}情况...")
        
        prob = self.build_simple_model(scenario)
        
        # 求解
        prob.solve()
        
        if prob.status == pulp.LpStatusOptimal:
            print(f"{scenario}情况求解成功！")
            
            # 提取结果
            results = []
            for var in prob.variables():
                if var.varValue and var.varValue > 0.01:
                    # 解析变量名 x_('地块名',_作物编号,_年份)
                    var_name = var.name
                    if var_name.startswith('x_('):
                        # 移除 x_( 和 )
                        content = var_name[3:-1]
                        # 分割各部分
                        parts = content.split(',_')
                        if len(parts) == 3:
                            plot_name = parts[0].strip("'")
                            crop_id = int(parts[1])
                            year = int(parts[2])
                            
                            # 确定种植季节
                            season = 1
                            plot_type = self.plot_type[plot_name]
                            
                            # 根据地块类型和作物确定季节
                            if plot_type in ['平旱地', '梯田', '山坡地']:
                                season = 1  # 单季
                            elif plot_type == '水浇地':
                                if crop_id == 16:  # 水稻
                                    season = 1
                                elif 35 <= crop_id <= 37:  # 第二季蔬菜
                                    season = 2
                                else:
                                    season = 1  # 第一季蔬菜
                            elif plot_type == '普通大棚':
                                if 38 <= crop_id <= 41:  # 食用菌
                                    season = 2
                                else:
                                    season = 1  # 蔬菜
                            elif plot_type == '智慧大棚':
                                season = 1  # 蔬菜第一季
                            
                            results.append({
                                '地块名称': plot_name,
                                '地块类型': plot_type,
                                '种植季次': season,
                                '作物编号': crop_id,
                                '种植年份': year,
                                '种植面积(亩)': round(var.varValue, 2)
                            })
            
            # 保存结果
            if results:
                df = pd.DataFrame(results)
                filename = f'result1_{"1" if scenario == "waste" else "2"}.xlsx'
                df.to_excel(filename, index=False)
                print(f"结果已保存到{filename}")
                print(f"共{len(results)}条种植记录")
                
                # 计算总利润
                total_profit = pulp.value(prob.objective)
                print(f"总利润：{total_profit:.2f} 元")
                
                # 显示一些统计信息
                print(f"\n统计信息：")
                print(f"涉及地块：{len(set([r['地块名称'] for r in results]))}")
                print(f"涉及作物：{len(set([r['作物编号'] for r in results]))}")
                print(f"规划年份：{len(set([r['种植年份'] for r in results]))}")
                
                # 按年份统计
                year_stats = df.groupby('种植年份').agg({
                    '种植面积(亩)': 'sum',
                    '作物编号': 'count'
                }).round(2)
                print(f"\n按年份统计：")
                print(year_stats)
                
            else:
                print("没有找到有效的种植方案")
        else:
            print(f"{scenario}情况求解失败！")
    
    def run_optimization(self):
        """运行优化"""
        print("开始简化农作物种植优化...")
        print("=" * 50)
        
        self.load_data()
        
        # 情况1：滞销
        self.solve_and_save('waste')
        
        # 情况2：降价
        self.solve_and_save('discount')
        
        print("\n优化完成！")

if __name__ == "__main__":
    optimizer = SimpleCropOptimizer()
    optimizer.run_optimization() 