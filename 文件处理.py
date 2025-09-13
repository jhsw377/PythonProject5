#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据标准化处理脚本
对版本1.3.csv中除了孕周（天）和BMI的所有数值型变量进行标准化
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')


def standardize_data(input_file, output_file):
    """标准化数据并保存到新文件"""
    print("=== 数据标准化处理 ===")

    # 1. 加载数据
    print("正在加载数据...")
    encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'latin-1', 'cp1252', 'iso-8859-1']
    df = None

    for encoding in encodings:
        try:
            df = pd.read_csv(input_file, encoding=encoding)
            print(f"成功使用编码: {encoding}")
            break
        except:
            continue

    if df is None:
        df = pd.read_csv(input_file, encoding='utf-8', errors='ignore')
        print("使用utf-8编码（忽略错误）")

    print(f"原始数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")

    # 2. 检查缺失值
    print(f"\n=== 缺失值检查 ===")
    missing_info = df.isnull().sum()
    missing_columns = missing_info[missing_info > 0]

    if len(missing_columns) > 0:
        print("发现缺失值的列:")
        for col, count in missing_columns.items():
            print(f"  {col}: {count} 个缺失值")

        # 处理缺失值
        print("\n处理缺失值...")
        for col in missing_columns.index:
            if df[col].dtype in ['int64', 'float64']:
                # 数值型变量用中位数填充
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                print(f"  {col}: 用中位数 {median_val:.4f} 填充")
            else:
                # 非数值型变量用众数填充
                mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
                df[col] = df[col].fillna(mode_val)
                print(f"  {col}: 用众数 '{mode_val}' 填充")
    else:
        print("没有发现缺失值")

    # 3. 识别需要标准化的数值型列
    print(f"\n=== 识别数值型列 ===")

    # 不需要标准化的列
    exclude_columns = ['序号', '孕妇代码', '末次月经', 'IVF妊娠', '检测日期', '检测抽血次数',
                       '检测孕周', '孕妇BMI', '孕周（天）', '染色体的非整倍体', '胎儿是否健康','Y染色体浓度','Y染色体浓度（二值化）']

    # 获取数值型列
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    # 需要标准化的列（数值型且不在排除列表中）
    columns_to_standardize = [col for col in numeric_columns if col not in exclude_columns]

    print(f"数值型列总数: {len(numeric_columns)}")
    print(f"需要标准化的列: {len(columns_to_standardize)}")
    print("需要标准化的列:")
    for col in columns_to_standardize:
        print(f"  {col}")

    print(f"\n不需要标准化的列:")
    for col in exclude_columns:
        if col in df.columns:
            print(f"  {col}")

    # 4. 标准化处理
    print(f"\n=== 标准化处理 ===")

    # 创建标准化器
    scaler = StandardScaler()

    # 保存原始数据用于对比
    df_original = df.copy()

    # 标准化指定列
    df[columns_to_standardize] = scaler.fit_transform(df[columns_to_standardize])

    # 5. 显示标准化前后的对比
    print("标准化前后对比（前5行）:")
    print("\n原始数据:")
    print(df_original[columns_to_standardize[:5]].head())
    print("\n标准化后数据:")
    print(df[columns_to_standardize[:5]].head())

    # 6. 显示标准化统计信息
    print(f"\n=== 标准化统计信息 ===")
    for col in columns_to_standardize:
        original_mean = df_original[col].mean()
        original_std = df_original[col].std()
        standardized_mean = df[col].mean()
        standardized_std = df[col].std()

        print(f"{col}:")
        print(f"  原始: 均值={original_mean:.4f}, 标准差={original_std:.4f}")
        print(f"  标准化后: 均值={standardized_mean:.4f}, 标准差={standardized_std:.4f}")

    # 7. 保存标准化后的数据
    print(f"\n=== 保存数据 ===")
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"标准化后的数据已保存到: {output_file}")
    print(f"新数据形状: {df.shape}")

    # 8. 验证保存的文件
    print(f"\n=== 验证保存的文件 ===")
    try:
        df_verify = pd.read_csv(output_file, encoding='utf-8-sig')
        print(f"验证成功: 读取到 {df_verify.shape[0]} 行, {df_verify.shape[1]} 列")

        # 检查是否还有缺失值
        missing_after = df_verify.isnull().sum().sum()
        print(f"缺失值检查: {missing_after} 个缺失值")

        if missing_after == 0:
            print("✓ 无缺失值")
        else:
            print("✗ 仍有缺失值")

    except Exception as e:
        print(f"验证失败: {e}")

    return df, scaler, columns_to_standardize


def main():
    input_file = '版本1.3.csv'
    output_file = '版本1.3_标准化.csv'

    # 执行标准化
    df_standardized, scaler, standardized_columns = standardize_data(input_file, output_file)

    print(f"\n=== 处理完成 ===")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"标准化列数: {len(standardized_columns)}")
    print(f"总列数: {df_standardized.shape[1]}")
    print(f"总行数: {df_standardized.shape[0]}")

    return df_standardized, scaler, standardized_columns


if __name__ == "__main__":
    df, scaler, columns = main()