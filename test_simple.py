import pandas as pd
import pulp

def test_basic():
    print("测试基本功能...")
    
    # 测试读取CSV文件
    try:
        plot_df = pd.read_csv('附件1.csv')
        print(f"成功读取附件1.csv，共{len(plot_df)}行")
        print("前5行数据：")
        print(plot_df.head())
        
        crop_df = pd.read_csv('附件2.csv')
        print(f"成功读取附件2.csv，共{len(crop_df)}行")
        print("前5行数据：")
        print(crop_df.head())
        
    except Exception as e:
        print(f"读取文件失败：{e}")
        return False
    
    # 测试PuLP
    try:
        prob = pulp.LpProblem("测试问题", pulp.LpMaximize)
        x = pulp.LpVariable("x", lowBound=0)
        prob += x
        print("PuLP测试成功")
        
    except Exception as e:
        print(f"PuLP测试失败：{e}")
        return False
    
    print("所有测试通过！")
    return True

if __name__ == "__main__":
    test_basic() 