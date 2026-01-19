# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
from pathlib import Path

# --- 路径配置 ---
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
FILE_PATH = RAW_DIR / "metadata.xlsx"


def generate_demo_data(n_samples=200):
    print(f"🧪 正在生成 {n_samples} 条演示数据...")

    np.random.seed(42)

    # 1. 生成基础列 (保留完整，不缺失)
    data = {
        'Name': [f'Patient_{i:03d}' for i in range(n_samples)],
        'Sex': np.random.randint(0, 2, n_samples),
        'Age': [f"{np.random.randint(18, 90)}岁" for _ in range(n_samples)],
        'blood culture': np.random.randint(0, 2, n_samples)
    }

    # 2. 生成标签 (组别)
    groups = ['bacterial'] * int(n_samples * 0.4) + \
             ['rickettsial'] * int(n_samples * 0.3) + \
             ['noninfectious'] * (n_samples - int(n_samples * 0.4) - int(n_samples * 0.3))
    np.random.shuffle(groups)
    data['group'] = groups

    # 3. 生成临床指标 (模拟真实范围)
    columns_params = {
        'CRP': (10, 200), 'WBC': (4, 20), 'RBC': (3, 6), 'PLT': (100, 300),
        'N': (40, 90), 'L': (10, 50), 'MCV': (80, 100), 'MCH': (27, 34),
        'ESR': (0, 100), 'PCT': (0.1, 10), 'PT': (11, 15), 'D-DIMER': (0, 5),
        'ALT': (10, 100), 'AST': (10, 100), 'ALB': (35, 55), 'GLO': (20, 40),
        'BUN': (2, 8), 'CR': (50, 120), 'UA': (200, 500), 'LDH': (100, 300),
        'CK': (20, 200), 'CKMB': (0, 25), 'NA+': (135, 145), 'TG': (0.5, 2.5),
        'BS': (4, 10), 'SF': (10, 300), 'Lac': (0.5, 2.5), 'duration': (1, 30)
    }

    for col, (min_val, max_val) in columns_params.items():
        data[col] = np.random.uniform(min_val, max_val, n_samples).round(2)

    df = pd.DataFrame(data)

    # 4. === 关键：引入缺失值 (Simulation of Missing Data) ===
    print(" 正在随机引入缺失值 (模拟真实临床数据的脏乱差)...")

    # 排除关键列，其他列都可能缺失
    cols_to_nan = [c for c in df.columns if c not in ['Name', 'group', 'blood culture']]

    for col in cols_to_nan:
        # 为每一列随机设定一个缺失率 (5% 到 20% 之间)
        nan_rate = np.random.uniform(0.05, 0.20)

        # 生成掩码：True 代表要变成空值
        mask = np.random.choice([True, False], size=n_samples, p=[nan_rate, 1 - nan_rate])

        # 将选中位置设为 NaN
        df.loc[mask, col] = np.nan

    # 5. 保存
    df.to_excel(FILE_PATH, index=False)
    print(f" 演示数据已保存至: {FILE_PATH}")



if __name__ == "__main__":
    generate_demo_data()