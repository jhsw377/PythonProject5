import pandas as pd
import re


def convert_week_to_days(week_str):
    """
    将孕周字符串转换为总天数，支持两种格式：
    1. "11w+6" 表示11周加6天
    2. "13w" 表示13周（即13周加0天）
    1周 = 7天
    """
    if pd.isna(week_str):  # 处理空值
        return None

    # 先尝试匹配"Xw+Y"格式
    match = re.match(r'(\d+)w\+(\d+)', str(week_str))
    if match:
        weeks = int(match.group(1))
        days = int(match.group(2))
        return weeks * 7 + days

    # 再尝试匹配"Xw"格式（只有整数周）
    match = re.match(r'(\d+)w', str(week_str))
    if match:
        weeks = int(match.group(1))
        return weeks * 7  # 整数周，天数为0

    # 如果格式不符合，返回None
    return None


def process_pregnancy_weeks(file_path, output_path):
    """
    处理Excel文件中的孕周数据，转换为天数
    """
    try:
        # 读取Excel文件
        df = pd.read_excel(file_path)

        # 检查是否存在"检测孕周"列
        if "检测孕周" not in df.columns:
            print("错误：文件中未找到'检测孕周'列")
            return

        # 转换孕周为天数
        df["孕周（天）"] = df["检测孕周"].apply(convert_week_to_days)

        # 保存结果到新的Excel文件
        df.to_excel(output_path, index=False)
        print(f"转换完成，结果已保存到 {output_path}")

    except Exception as e:
        print(f"处理过程中发生错误：{str(e)}")


if __name__ == "__main__":
    # 输入文件路径
    input_file = "D:\PythonProject5\附件 -1 男胎.xlsx"  # 替换为你的输入文件路径
    # 输出文件路径
    output_file = "D:\PythonProject5\附件 -1.1 男胎.xlsx"  # 替换为你的输出文件路径

    process_pregnancy_weeks(input_file, output_file)
