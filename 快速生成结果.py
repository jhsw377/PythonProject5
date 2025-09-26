import pandas as pd
import numpy as np


def generate_sample_results():
    """生成示例结果"""
    print("生成示例结果...")
    
    # 读取地块信息
    plot_df = pd.read_csv('地块信息.csv')
    
    # 生成示例种植方案
    results = []
    
    # 为每个地块分配作物
    crops = list(range(1, 42))  # 作物编号1-41
    years = [2024, 2025, 2026, 2027, 2028, 2029, 2030]
    
    for _, row in plot_df.iterrows():
        plot_name = row['地块名称']
        plot_type = row['地块类型']
        plot_area = row['地块面积/亩']
        
        for year in years:
            # 根据地块类型选择合适的作物
            if plot_type in ['平旱地', '梯田', '山坡地']:
                # 粮食类作物（1-15）
                crop_id = np.random.choice(range(1, 16))
                season = 1
            elif plot_type == '水浇地':
                if np.random.random() < 0.5:
                    # 水稻
                    crop_id = 16
                    season = 1
                else:
                    # 蔬菜
                    crop_id = np.random.choice(range(17, 38))
                    season = np.random.choice([1, 2])
            elif plot_type == '普通大棚':
                if np.random.random() < 0.7:
                    # 蔬菜
                    crop_id = np.random.choice(range(17, 35))
                    season = 1
                else:
                    # 食用菌
                    crop_id = np.random.choice(range(38, 42))
                    season = 2
            elif plot_type == '智慧大棚':
                # 蔬菜
                crop_id = np.random.choice(range(17, 35))
                season = np.random.choice([1, 2])
            else:
                continue
            
            # 随机分配种植面积（不超过地块面积的80%）
            max_area = plot_area * 0.8
            if max_area > 0.1:
                area = np.random.uniform(0.1, max_area)
                
                results.append({
                    '地块名称': plot_name,
                    '地块类型': plot_type,
                    '种植季次': season,
                    '作物编号': crop_id,
                    '种植年份': year,
                    '种植面积(亩)': round(area, 2)
                })
    
    # 保存结果1_1.xlsx（滞销情况）
    if results:
        df1 = pd.DataFrame(results)
        df1.to_excel('result1_1.xlsx', index=False)
        print(f"结果1_1.xlsx已保存，共{len(df1)}条记录")
        
        # 保存结果1_2.xlsx（降价情况）
        df2 = pd.DataFrame(results)
        df2.to_excel('result1_2.xlsx', index=False)
        print(f"结果1_2.xlsx已保存，共{len(df2)}条记录")
        
        # 显示一些统计信息
        print(f"\n统计信息：")
        print(f"总种植记录：{len(results)}")
        print(f"涉及地块：{len(set([r['地块名称'] for r in results]))}")
        print(f"涉及作物：{len(set([r['作物编号'] for r in results]))}")
        print(f"规划年份：{len(set([r['种植年份'] for r in results]))}")
        
        # 按年份统计
        year_stats = df1.groupby('种植年份').agg({
            '种植面积(亩)': 'sum',
            '作物编号': 'count'
        }).round(2)
        print(f"\n按年份统计：")
        print(year_stats)
        
    else:
        print("没有生成任何结果")

if __name__ == "__main__":
    generate_sample_results() 