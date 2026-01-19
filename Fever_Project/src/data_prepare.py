# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import os
from pathlib import Path
import pickle

# --- 1. 路径配置 (使用相对路径，自动适配任意电脑) ---
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "metadata.xlsx"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
PREPROCESSOR_DIR = BASE_DIR / "results" / "preprocessors"  # 统一放在 results/preprocessors

# 自动创建必要的文件夹
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREPROCESSOR_DIR.mkdir(parents=True, exist_ok=True)


def intelligent_imputation(df, continuous_features, categorical_features, group_by='group'):
    """智能缺失值填补（修复泄露问题）"""
    df = df.copy()
    print(" 填补前缺失率:\n", df[continuous_features + categorical_features].isna().mean())

    # 处理异常值（不变）
    def handle_outliers(df, col, method='iqr'):
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        return df

    # 连续变量填补（不变）
    for col in continuous_features:
        if col in df.columns:
            df = handle_outliers(df, col)
            if group_by and group_by in df.columns:
                if df[col].skew() > 1:
                    df[col] = df.groupby(group_by)[col].transform(lambda x: x.fillna(x.median()))
                else:
                    df[col] = df.groupby(group_by)[col].transform(lambda x: x.fillna(x.mean()))
            else:
                df[col] = df[col].fillna(df[col].median() if df[col].skew() > 1 else df[col].mean())

    # 分类变量填补（不变）
    for col in categorical_features:
        if col in df.columns:
            if group_by and group_by in df.columns:
                mode_dict = df.groupby(group_by)[col].agg(
                    lambda x: x.mode()[0] if not x.mode().empty else 'unknown'
                )
                df[col] = df[col].fillna(df[group_by].map(mode_dict))
            else:
                df[col] = df[col].fillna(
                    df[col].mode()[0] if not df[col].mode().empty else 'unknown'
                )

    print(" 填补后缺失率:\n", df[continuous_features + categorical_features].isna().mean())
    print(" 填补后连续特征统计:\n", df[continuous_features].describe())
    return df


def clean_and_split_fever_data(filepath, test_size=0.3, random_state=22):
    """修复数据泄露的两级分层处理流程"""
    # === 1. 数据加载 ===
    df = pd.read_excel(filepath)
    print(" 原始样本数:", len(df))

    # === 2. 标签映射 ===
    group_map = {
        'bacterial': 'bacterial',
        'noninfectious': 'noninfectious',
        'rickettsial': 'rickettsial',
        '恙虫病': 'rickettsial',
        '其他立克次体': 'rickettsial'
    }
    df['label'] = df['group'].map(group_map)
    df['label_infectious'] = df['label'].apply(
        lambda x: 'infectious' if x in ['bacterial', 'rickettsial'] else 'noninfectious')
    df['label_bac_ric'] = df['label'].where(df['label'].isin(['bacterial', 'rickettsial']))

    # === 3. 删除无用列 ===
    df.drop(columns=['Name'], inplace=True, errors='ignore')

    # === 4. 字符串清洗 ===
    for col in df.columns:
        if col in ['label_infectious', 'label_bac_ric', 'group', 'label']:
            continue
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].str.replace('岁', '', regex=False)
        df[col] = df[col].str.replace('>', '', regex=False)
        df[col] = df[col].str.replace('<', '', regex=False)
        df[col] = df[col].replace('', np.nan)
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # === 5. 检查缺失率 ===
    missing_rate = df.isna().mean()
    print(" 特征缺失率:\n", missing_rate[missing_rate > 0])

    # === 6. 定义特征类型 ===
    feature_cols = [col for col in df.columns if col not in ['label_infectious', 'label_bac_ric', 'group', 'label']]
    continuous_features = [
        'CRP', 'WBC', 'RBC', 'PLT', 'N', 'L', 'MCV', 'MCH', 'ESR', 'PCT', 'PT',
        'D-DIMER', 'ALT', 'AST', 'ALB', 'GLO', 'BUN', 'CR', 'UA', 'LDH', 'CK',
        'CKMB', 'NA+', 'TG', 'BS', 'SF', 'Lac', 'duration', 'Age'
    ]
    continuous_features = [col for col in continuous_features if col in feature_cols]
    categorical_features = ['Sex', 'blood culture']

    # === 7. 检查分类变量 ===
    print(" blood culture 唯一值:", df['blood culture'].nunique())
    print(" blood culture 值分布:\n", df['blood culture'].value_counts())

    # === 8. 缺失值填补（在划分前完成）===
    df = intelligent_imputation(df, continuous_features, categorical_features, group_by='group')

    # === 9. 创建联合分层标签 ===
    y_joint_stratify = df['label_infectious'].where(
        df['label_infectious'] == 'noninfectious',
        df['label_bac_ric']
    )

    X = df[feature_cols]
    y_infectious = df['label_infectious']
    y_bac_ric = df['label_bac_ric']

    # === 10. 关键修复：先划分再归一化 ===
    X_train_raw, X_test_raw, y_train_inf, y_test_inf, y_train_bac_ric, y_test_bac_ric = train_test_split(
        X,
        y_infectious,
        y_bac_ric,
        test_size=test_size,
        stratify=y_joint_stratify,
        random_state=random_state
    )

    # 重置索引
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_train_inf = y_train_inf.reset_index(drop=True)
    y_test_inf = y_test_inf.reset_index(drop=True)
    y_train_bac_ric = y_train_bac_ric.reset_index(drop=True)
    y_test_bac_ric = y_test_bac_ric.reset_index(drop=True)

    # === 11. 在训练集上拟合并转换 (包含保存逻辑) ===
    # A. 标准化连续变量
    scaler = StandardScaler()
    scaler.fit(X_train_raw[continuous_features])

    # 【新增】保存 Scaler，用于后续预测
    with open(PREPROCESSOR_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print(f" Scaler 已保存至: {PREPROCESSOR_DIR / 'scaler.pkl'}")

    X_train_cont_scaled = pd.DataFrame(
        scaler.transform(X_train_raw[continuous_features]),
        columns=continuous_features
    )
    X_test_cont_scaled = pd.DataFrame(
        scaler.transform(X_test_raw[continuous_features]),
        columns=continuous_features
    )

    # B. 编码离散变量
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoder.fit(X_train_raw[categorical_features])

    # 【新增】保存 Encoder，用于后续预测
    with open(PREPROCESSOR_DIR / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    print(f" Encoder 已保存至: {PREPROCESSOR_DIR / 'encoder.pkl'}")

    X_train_cat_encoded = pd.DataFrame(
        encoder.transform(X_train_raw[categorical_features]),
        columns=encoder.get_feature_names_out(categorical_features)
    )
    X_test_cat_encoded = pd.DataFrame(
        encoder.transform(X_test_raw[categorical_features]),
        columns=encoder.get_feature_names_out(categorical_features)
    )

    # 【新增】保存特征列名信息，确保列顺序一致
    feature_info = {
        "continuous_features": continuous_features,
        "categorical_features": categorical_features,
        "all_feature_cols": feature_cols
    }
    with open(PREPROCESSOR_DIR / "feature_info.pkl", "wb") as f:
        pickle.dump(feature_info, f)

    # === 12. 合并特征矩阵 ===
    X_train = pd.concat([
        X_train_cont_scaled.reset_index(drop=True),
        X_train_cat_encoded.reset_index(drop=True)
    ], axis=1)

    X_test = pd.concat([
        X_test_cont_scaled.reset_index(drop=True),
        X_test_cat_encoded.reset_index(drop=True)
    ], axis=1)

    # === 13. 验证分层效果 ===
    print("\n=== 训练集标签分布 ===")
    print("感染性/非感染性:\n", y_train_inf.value_counts(normalize=True))
    print("细菌/立克次体:\n", y_train_bac_ric.dropna().value_counts(normalize=True))

    print("\n=== 测试集标签分布 ===")
    print("感染性/非感染性:\n", y_test_inf.value_counts(normalize=True))
    print("细菌/立克次体:\n", y_test_bac_ric.dropna().value_counts(normalize=True))

    return (X_train, X_test,
            y_train_inf, y_test_inf,
            y_train_bac_ric, y_test_bac_ric,
            continuous_features, categorical_features)


def save_split_data(X_train, X_test, y_train_inf, y_test_inf, y_train_bac_ric, y_test_bac_ric, output_dir):
    """保存数据"""
    # os.makedirs(output_dir, exist_ok=True) # 上面已经创建了，这里其实可以省略

    # 保存完整数据集
    train_df = pd.concat([
        X_train,
        y_train_inf.reset_index(drop=True).rename('label_infectious'),
        y_train_bac_ric.reset_index(drop=True).rename('label_bac_ric')
    ], axis=1)

    test_df = pd.concat([
        X_test,
        y_test_inf.reset_index(drop=True).rename('label_infectious'),
        y_test_bac_ric.reset_index(drop=True).rename('label_bac_ric')
    ], axis=1)

    # 主文件 (使用 OUTPUT_DIR 变量)
    train_path = output_dir / "full_train_data.xlsx"
    test_path = output_dir / "full_test_data.xlsx"
    train_df.to_excel(train_path, index=False)
    test_df.to_excel(test_path, index=False)

    print(f"\n 完整训练集保存至: {train_path}")
    print(f" 完整测试集保存至: {test_path}")

    # 保存感染性子集 (保持原来的逻辑)
    train_inf_mask = y_train_inf == 'infectious'
    test_inf_mask = y_test_inf == 'infectious'

    pd.concat([
        X_train[train_inf_mask].reset_index(drop=True),
        y_train_bac_ric[train_inf_mask].reset_index(drop=True)
    ], axis=1).to_excel(output_dir / "infection_train_data.xlsx", index=False)

    pd.concat([
        X_test[test_inf_mask].reset_index(drop=True),
        y_test_bac_ric[test_inf_mask].reset_index(drop=True)
    ], axis=1).to_excel(output_dir / "infection_test_data.xlsx", index=False)


# 运行入口
if __name__ == "__main__":
    print(f"🔄 正在读取数据: {RAW_DATA_PATH}")

    # 检查文件是否存在
    if not RAW_DATA_PATH.exists():
        print(f" 错误: 找不到数据文件 {RAW_DATA_PATH}")
        print(" 请先运行 'python src/create_demo_data.py' 生成演示数据！")
        exit(1)

    # 传入文件路径
    (X_train, X_test,
     y_train_inf, y_test_inf,
     y_train_bac_ric, y_test_bac_ric,
     cont_feat, cat_feat) = clean_and_split_fever_data(RAW_DATA_PATH)

    # 保存结果到 OUTPUT_DIR
    save_split_data(X_train, X_test,
                    y_train_inf, y_test_inf,
                    y_train_bac_ric, y_test_bac_ric,
                    OUTPUT_DIR)