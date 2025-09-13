import pandas as pd
import numpy as np


def calculate_stats(file_path, target_column="孕周(天)"):
    try:
        # 读取Excel文件
        df = pd.read_excel(file_path)

        # 获取所有列名
        all_columns = df.columns.tolist()

        # 检查目标列是否存在
        if target_column not in all_columns:
            print(f"错误：文件中不存在名为'{target_column}'的列")
            print("文件中存在的列名如下：")
            for i, col in enumerate(all_columns, 1):
                print(f"{i}. {col}")

            # 询问用户是否要使用其他列
            choice = input("请输入要分析的列的序号（直接回车取消）：")
            if choice.strip().isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(all_columns):
                    target_column = all_columns[idx]
                    print(f"将分析列：{target_column}")
                else:
                    print("无效的序号")
                    return
            else:
                return

        # 提取目标列的数据
        target_data = df[target_column]

        # 去除空值
        target_data = target_data.dropna()

        if len(target_data) == 0:
            print(f"错误：'{target_column}'列中没有有效的数据")
            return

        # 计算均值和方差
        mean = target_data.mean()
        variance = target_data.var(ddof=0)  # 总体方差

        print(f"\n'{target_column}'列的统计结果：")
        print(f"均值：{mean:.2f}")
        print(f"方差：{variance:.2f}")
        print(f"有效数据量：{len(target_data)}")

    except FileNotFoundError:
        print(f"错误：找不到文件 '{file_path}'")
    except Exception as e:
        print(f"发生错误：{str(e)}")


if __name__ == "__main__":
    # 请将此处替换为你的Excel文件路径
    file_path = "D:\PythonProject5\附件 -1.1 男胎.xlsx"
    # 可以在这里修改目标列名，例如：
    # calculate_stats(file_path, "孕周（天）")  # 注意全角半角括号的区别
    calculate_stats(file_path)
