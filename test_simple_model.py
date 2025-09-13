import pandas as pd
import pulp

def test_simple_model():
    """测试简化的模型"""
    print("测试简化模型...")
    
    # 创建简单问题
    prob = pulp.LpProblem("简化测试", pulp.LpMaximize)
    
    # 简化的决策变量
    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)
    
    # 目标函数
    prob += x + y
    
    # 约束条件
    prob += x <= 10
    prob += y <= 10
    prob += x + y >= 5
    
    # 求解
    prob.solve()
    
    if prob.status == pulp.LpStatusOptimal:
        print("简化模型求解成功！")
        print(f"x = {x.varValue}")
        print(f"y = {y.varValue}")
        return True
    else:
        print(f"简化模型求解失败，状态：{prob.status}")
        return False

def test_constraints():
    """测试约束条件的可行性"""
    print("\n测试约束条件...")
    
    # 读取数据
    plot_df = pd.read_csv('地块信息.csv')
    crop_df = pd.read_csv('附件2.csv')
    
    print(f"地块数量：{len(plot_df)}")
    print(f"作物参数数量：{len(crop_df)}")
    
    # 检查地块类型
    plot_types = plot_df['地块类型'].unique()
    print(f"地块类型：{plot_types}")
    
    # 检查作物类型
    crop_types = crop_df['地块类型'].unique()
    print(f"作物支持的地块类型：{crop_types}")
    
    # 检查季节
    seasons = crop_df['种植季次'].unique()
    print(f"种植季节：{seasons}")
    
    # 计算总面积
    total_area = plot_df['地块面积/亩'].sum()
    print(f"总耕地面积：{total_area:.2f} 亩")
    
    # 检查是否有足够的面积来满足需求
    # 假设每种作物至少需要种植一定面积
    min_area_per_crop = 0.1  # 每种作物至少0.1亩
    total_crops = 41
    min_total_area_needed = min_area_per_crop * total_crops * 7  # 7年
    print(f"最小需要的总面积：{min_total_area_needed:.2f} 亩")
    
    if total_area >= min_total_area_needed:
        print("面积约束可行")
    else:
        print("面积约束不可行！")

if __name__ == "__main__":
    test_simple_model()
    test_constraints() 