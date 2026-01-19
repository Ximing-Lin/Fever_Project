# -*- coding: utf-8 -*-
import os
from tabnanny import verbose
import time
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier, \
    GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder, label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle
import json
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from scipy.stats import randint, uniform
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_curve
from catboost import CatBoostClassifier

# --- 新增引用 (来自 31.py) ---
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import TruncatedSVD
from pathlib import Path
import pickle
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False
# --- 统一路径配置 ---
BASE_DIR = Path(__file__).resolve().parent.parent

# 1. 定义数据在哪里 (Input)
TRAIN_DATA_PATH = BASE_DIR / "data" / "processed" / "full_train_data.xlsx"
TEST_DATA_PATH = BASE_DIR / "data" / "processed" / "full_test_data.xlsx"

# 2. 定义结果存哪里 (Output)
OUTPUT_DIR = BASE_DIR / "results"  # 结果应该存 results，不是 processed
MODELS_DIR = OUTPUT_DIR / "models_results"
TUNING_DIR = OUTPUT_DIR / "hyperparameter_tuning"

# 自动创建文件夹
for path in [OUTPUT_DIR, MODELS_DIR, TUNING_DIR]:
    path.mkdir(parents=True, exist_ok=True)


def calculate_infection_probability(y_pred_proba, class_names):
    """
    计算样本为感染（bacterial + rickettsial）的概率

    参数:
    y_pred_proba: 模型预测的三分类概率 [noninfectious, bacterial, rickettsial]
    class_names: 类别名称列表

    返回:
    感染概率（bacterial + rickettsial的概率之和）
    """
    # 找到感染相关类别的索引
    bacterial_idx = None
    rickettsial_idx = None

    for i, class_name in enumerate(class_names):
        if 'bacterial' in str(class_name).lower():
            bacterial_idx = i
        elif 'rickettsial' in str(class_name).lower():
            rickettsial_idx = i

    # 计算感染概率
    infection_prob = np.zeros(y_pred_proba.shape[0])

    if bacterial_idx is not None:
        infection_prob += y_pred_proba[:, bacterial_idx]
    if rickettsial_idx is not None:
        infection_prob += y_pred_proba[:, rickettsial_idx]

    return infection_prob


def calculate_binary_labels(y_true, class_names):
    """
    将三分类标签转换为二分类标签（感染 vs 非感染）
    """
    binary_labels = []
    for label in y_true:
        if 'noninfectious' in str(label).lower():
            binary_labels.append(0)  # 非感染
        else:
            binary_labels.append(1)  # 感染

    return np.array(binary_labels)


def find_optimal_threshold_youden(y_true_binary, infection_prob):
    """
    使用Youden指数找到最优阈值
    Youden指数 = Sensitivity + Specificity - 1
    """
    fpr, tpr, thresholds = roc_curve(y_true_binary, infection_prob)

    # 计算Youden指数
    youden_scores = tpr - fpr
    optimal_idx = np.argmax(youden_scores)

    optimal_threshold = thresholds[optimal_idx]
    optimal_youden = youden_scores[optimal_idx]
    optimal_sensitivity = tpr[optimal_idx]
    optimal_specificity = 1 - fpr[optimal_idx]

    return {
        'threshold': optimal_threshold,
        'youden_index': optimal_youden,
        'sensitivity': optimal_sensitivity,
        'specificity': optimal_specificity,
        'fpr': fpr[optimal_idx],
        'tpr': tpr[optimal_idx]
    }


def find_optimal_threshold_f1(y_true_binary, infection_prob):
    """
    使用F1分数找到最优阈值
    """
    from sklearn.metrics import f1_score

    thresholds = np.arange(0.1, 1.0, 0.01)
    f1_scores = []

    for threshold in thresholds:
        y_pred_binary = (infection_prob >= threshold).astype(int)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)
        f1_scores.append(f1)

    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_f1 = f1_scores[optimal_idx]

    # 计算其他指标
    y_pred_optimal = (infection_prob >= optimal_threshold).astype(int)
    from sklearn.metrics import precision_score, recall_score

    precision = precision_score(y_true_binary, y_pred_optimal, zero_division=0)
    recall = recall_score(y_true_binary, y_pred_optimal, zero_division=0)

    return {
        'threshold': optimal_threshold,
        'f1_score': optimal_f1,
        'precision': precision,
        'recall': recall
    }


def find_optimal_threshold_cost_sensitive(y_true_binary, infection_prob,
                                          cost_fp=1, cost_fn=10):
    """
    基于成本敏感学习找到最优阈值

    参数:
    cost_fp: 假阳性成本（误诊为感染的成本）
    cost_fn: 假阴性成本（漏诊感染的成本）

    在医疗场景中，通常漏诊的成本远高于误诊
    """
    from sklearn.metrics import precision_score, recall_score

    thresholds = np.arange(0.05, 0.95, 0.01)
    costs = []

    for threshold in thresholds:
        y_pred_binary = (infection_prob >= threshold).astype(int)

        # 计算混淆矩阵
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))

        # 计算总成本
        total_cost = fp * cost_fp + fn * cost_fn
        costs.append(total_cost)

    optimal_idx = np.argmin(costs)
    optimal_threshold = thresholds[optimal_idx]
    optimal_cost = costs[optimal_idx]

    # 计算最优阈值下的性能指标
    y_pred_optimal = (infection_prob >= optimal_threshold).astype(int)
    precision = precision_score(y_true_binary, y_pred_optimal, zero_division=0)
    recall = recall_score(y_true_binary, y_pred_optimal, zero_division=0)

    return {
        'threshold': optimal_threshold,
        'total_cost': optimal_cost,
        'precision': precision,
        'recall': recall,
        'cost_fp': cost_fp,
        'cost_fn': cost_fn
    }


def find_optimal_threshold_precision_recall(y_true_binary, infection_prob,
                                            min_precision=0.8, min_recall=0.9):
    """
    基于最小精确率和召回率要求找到阈值

    在医疗场景中，通常要求较高的召回率（不能漏诊）
    """
    precision, recall, thresholds = precision_recall_curve(y_true_binary, infection_prob)

    # 找到满足最小召回率要求的阈值
    valid_recall_idx = recall >= min_recall
    if not np.any(valid_recall_idx):
        print(f"警告: 没有阈值能满足最小召回率要求 {min_recall}")
        # 选择召回率最高的阈值
        optimal_idx = np.argmax(recall[:-1])  # 排除最后一个点
    else:
        # 在满足召回率要求的阈值中，选择精确率最高的
        valid_precision = precision[valid_recall_idx]
        valid_thresholds = thresholds[valid_recall_idx[:-1]]  # precision_recall_curve返回的threshold比precision少一个

        if len(valid_precision) > len(valid_thresholds):
            valid_precision = valid_precision[:-1]

        if len(valid_precision) == 0:
            optimal_idx = np.argmax(recall[:-1])
        else:
            # 在满足召回率的前提下找到最大精确率
            best_precision_idx = np.argmax(valid_precision)
            optimal_threshold = valid_thresholds[best_precision_idx]

            # 找到这个阈值在原数组中的位置
            threshold_diffs = np.abs(thresholds - optimal_threshold)
            optimal_idx = np.argmin(threshold_diffs)

    optimal_threshold = thresholds[optimal_idx]
    optimal_precision = precision[optimal_idx]
    optimal_recall = recall[optimal_idx]

    return {
        'threshold': optimal_threshold,
        'precision': optimal_precision,
        'recall': optimal_recall,
        'meets_min_precision': optimal_precision >= min_precision,
        'meets_min_recall': optimal_recall >= min_recall
    }


def comprehensive_threshold_analysis(model_results, X_test, y_test_three, class_names, output_dir):
    """
    对所有模型进行综合阈值分析
    """
    print(f"\n{'=' * 80}")
    print(" 开始感染检测阈值优化分析")
    print(f"{'=' * 80}")

    # 转换为二分类标签
    y_test_binary = calculate_binary_labels(y_test_three, class_names)
    print(f"二分类标签分布: 非感染={np.sum(y_test_binary == 0)}, 感染={np.sum(y_test_binary == 1)}")

    threshold_results = {}

    for model_name, results in model_results.items():
        print(f"\n--- 分析模型: {model_name} ---")

        # 计算感染概率
        infection_prob = calculate_infection_probability(results['probabilities'], class_names)

        # 方法1: Youden指数
        youden_result = find_optimal_threshold_youden(y_test_binary, infection_prob)

        # 方法2: F1分数
        f1_result = find_optimal_threshold_f1(y_test_binary, infection_prob)

        # 方法3: 成本敏感（假设漏诊成本是误诊成本的10倍）
        cost_result = find_optimal_threshold_cost_sensitive(y_test_binary, infection_prob,
                                                            cost_fp=1, cost_fn=10)

        # 方法4: 精确率-召回率平衡（医疗场景通常要求高召回率）
        pr_result = find_optimal_threshold_precision_recall(y_test_binary, infection_prob,
                                                            min_precision=0.7, min_recall=0.9)

        threshold_results[model_name] = {
            'infection_prob': infection_prob,
            'youden': youden_result,
            'f1': f1_result,
            'cost_sensitive': cost_result,
            'precision_recall': pr_result
        }

        # 输出结果
        print(f"  Youden指数最优阈值: {youden_result['threshold']:.3f}")
        print(f"    - 敏感性: {youden_result['sensitivity']:.3f}")
        print(f"    - 特异性: {youden_result['specificity']:.3f}")
        print(f"    - Youden指数: {youden_result['youden_index']:.3f}")

        print(f"  F1分数最优阈值: {f1_result['threshold']:.3f}")
        print(f"    - F1分数: {f1_result['f1_score']:.3f}")
        print(f"    - 精确率: {f1_result['precision']:.3f}")
        print(f"    - 召回率: {f1_result['recall']:.3f}")

        print(f"  成本敏感最优阈值: {cost_result['threshold']:.3f}")
        print(f"    - 总成本: {cost_result['total_cost']:.0f}")
        print(f"    - 精确率: {cost_result['precision']:.3f}")
        print(f"    - 召回率: {cost_result['recall']:.3f}")

        print(f"  精确率-召回率平衡阈值: {pr_result['threshold']:.3f}")
        print(f"    - 精确率: {pr_result['precision']:.3f}")
        print(f"    - 召回率: {pr_result['recall']:.3f}")
        print(f"    - 满足最小精确率要求: {pr_result['meets_min_precision']}")
        print(f"    - 满足最小召回率要求: {pr_result['meets_min_recall']}")

    return threshold_results


def plot_threshold_analysis(threshold_results, y_test_binary, class_names, output_dir):
    """
    绘制阈值分析图表
    """
    print("\n 绘制阈值分析图表...")

    n_models = len(threshold_results)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 图1: ROC曲线和Youden最优点
    ax1 = axes[0, 0]
    colors = plt.cm.tab10(np.linspace(0, 1, n_models))

    for i, (model_name, results) in enumerate(threshold_results.items()):
        infection_prob = results['infection_prob']
        fpr, tpr, _ = roc_curve(y_test_binary, infection_prob)
        auc = roc_auc_score(y_test_binary, infection_prob)

        ax1.plot(fpr, tpr, color=colors[i], lw=2,
                 label=f'{model_name} (AUC={auc:.3f})')

        # 标记Youden最优点
        youden_result = results['youden']
        ax1.plot(youden_result['fpr'], youden_result['tpr'],
                 marker='o', markersize=8, color=colors[i])

    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC曲线和Youden最优点')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 图2: Precision-Recall曲线
    ax2 = axes[0, 1]

    for i, (model_name, results) in enumerate(threshold_results.items()):
        infection_prob = results['infection_prob']
        precision, recall, _ = precision_recall_curve(y_test_binary, infection_prob)

        ax2.plot(recall, precision, color=colors[i], lw=2, label=model_name)

    ax2.set_xlabel('Recall (Sensitivity)')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall曲线')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 图3: 不同阈值方法的对比
    ax3 = axes[1, 0]

    methods = ['youden', 'f1', 'cost_sensitive', 'precision_recall']
    method_names = ['Youden指数', 'F1分数', '成本敏感', '精确率-召回率']

    thresholds_by_method = {method: [] for method in methods}
    model_names_list = list(threshold_results.keys())

    for model_name in model_names_list:
        for method in methods:
            thresholds_by_method[method].append(threshold_results[model_name][method]['threshold'])

    x = np.arange(len(model_names_list))
    width = 0.2

    for i, (method, method_name) in enumerate(zip(methods, method_names)):
        ax3.bar(x + i * width, thresholds_by_method[method], width,
                label=method_name, alpha=0.8)

    ax3.set_xlabel('模型')
    ax3.set_ylabel('最优阈值')
    ax3.set_title('不同方法的最优阈值对比')
    ax3.set_xticks(x + width * 1.5)
    ax3.set_xticklabels(model_names_list, rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 图4: 敏感性vs特异性权衡
    ax4 = axes[1, 1]

    for i, (model_name, results) in enumerate(threshold_results.items()):
        youden_result = results['youden']
        ax4.scatter(youden_result['specificity'], youden_result['sensitivity'],
                    s=100, color=colors[i], label=model_name, alpha=0.7)

    ax4.set_xlabel('Specificity')
    ax4.set_ylabel('Sensitivity')
    ax4.set_title('敏感性 vs 特异性权衡')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/Threshold_Analysis_Overview.png", bbox_inches='tight', dpi=300)
    plt.close()


def create_threshold_recommendation_table(threshold_results, output_dir):
    """
    创建阈值推荐表格
    """
    print("\n 创建阈值推荐表格...")

    recommendations = []

    for model_name, results in threshold_results.items():
        # Youden指数方法
        youden = results['youden']
        recommendations.append({
            'Model': model_name,
            'Method': 'Youden指数',
            'Threshold': youden['threshold'],
            'Sensitivity': youden['sensitivity'],
            'Specificity': youden['specificity'],
            'Precision': None,
            'Recall': youden['sensitivity'],
            'F1_Score': None,
            'Youden_Index': youden['youden_index'],
            'Clinical_Interpretation': '平衡敏感性和特异性'
        })

        # F1分数方法
        f1 = results['f1']
        recommendations.append({
            'Model': model_name,
            'Method': 'F1分数',
            'Threshold': f1['threshold'],
            'Sensitivity': f1['recall'],
            'Specificity': None,
            'Precision': f1['precision'],
            'Recall': f1['recall'],
            'F1_Score': f1['f1_score'],
            'Youden_Index': None,
            'Clinical_Interpretation': '平衡精确率和召回率'
        })

        # 成本敏感方法
        cost = results['cost_sensitive']
        recommendations.append({
            'Model': model_name,
            'Method': '成本敏感',
            'Threshold': cost['threshold'],
            'Sensitivity': cost['recall'],
            'Specificity': None,
            'Precision': cost['precision'],
            'Recall': cost['recall'],
            'F1_Score': None,
            'Youden_Index': None,
            'Clinical_Interpretation': '最小化误诊和漏诊成本'
        })

        # 高召回率方法
        pr = results['precision_recall']
        recommendations.append({
            'Model': model_name,
            'Method': '高召回率',
            'Threshold': pr['threshold'],
            'Sensitivity': pr['recall'],
            'Specificity': None,
            'Precision': pr['precision'],
            'Recall': pr['recall'],
            'F1_Score': None,
            'Youden_Index': None,
            'Clinical_Interpretation': '优先避免漏诊'
        })

    recommendations_df = pd.DataFrame(recommendations)
    recommendations_df.to_csv(f"{output_dir}/Threshold_Recommendations.csv", index=False)

    return recommendations_df


def get_hyperparameter_spaces():
    """定义每个模型的超参数搜索空间"""
    param_spaces = {
        'Logistic_Regression': {
            'grid': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga'],
                'max_iter': [1000, 2000],
                'multi_class': ['ovr', 'multinomial']
            },
            'random': {
                'C': uniform(0.001, 100),
                'penalty': ['l1', 'l2', 'elasticnet'],
                'solver': ['liblinear', 'saga'],
                'max_iter': [1000, 2000, 3000],
                'multi_class': ['ovr', 'multinomial']
            }
        },
        'Random_Forest': {
            'grid': {
                'n_estimators': [100, 200, 300],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            },
            'random': {
                'n_estimators': randint(50, 500),
                'max_depth': randint(3, 20),
                'min_samples_split': randint(2, 20),
                'min_samples_leaf': randint(1, 10),
                'max_features': ['sqrt', 'log2', None]
            }
        },
        'XGBoost': {
            'grid': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'objective': ['multi:softprob']
            },
            'random': {
                'n_estimators': randint(50, 500),
                'max_depth': randint(3, 15),
                'learning_rate': uniform(0.01, 0.3),
                'subsample': uniform(0.6, 0.4),
                'colsample_bytree': uniform(0.6, 0.4),
                'objective': ['multi:softprob']
            }
        },
        'SVM_RBF': {
            'grid': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'kernel': ['rbf'],
                'decision_function_shape': ['ovr', 'ovo']
            },
            'random': {
                'C': uniform(0.1, 1000),
                'gamma': uniform(0.001, 1),
                'kernel': ['rbf'],
                'decision_function_shape': ['ovr', 'ovo']
            }
        },
        'LightGBM': {
            'grid': {
                'n_estimators': [100, 200, 300],
                'num_leaves': [10, 20, 30],
                'learning_rate': [0.01, 0.1, 0.2],
                'feature_fraction': [0.8, 0.9, 1.0],
                'bagging_fraction': [0.8, 0.9, 1.0],
                'objective': ['multiclass']
            },
            'random': {
                'n_estimators': randint(50, 500),
                'num_leaves': randint(10, 50),
                'learning_rate': uniform(0.01, 0.3),
                'feature_fraction': uniform(0.6, 0.4),
                'bagging_fraction': uniform(0.6, 0.4),
                'objective': ['multiclass']
            }
        },
        'MLP': {
            'grid': {
                'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
                'alpha': [0.0001, 0.001, 0.01, 0.1],
                'learning_rate_init': [0.001, 0.01, 0.1],
                'max_iter': [200, 300, 500]
            },
            'random': {
                'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64), (128, 64, 32), (256,), (256, 128)],
                'alpha': uniform(0.0001, 0.1),
                'learning_rate_init': uniform(0.001, 0.1),
                'max_iter': randint(200, 1000)
            }
        },
        'ExtraTrees': {
            'grid': {
                'n_estimators': [100, 200, 300],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            },
            'random': {
                'n_estimators': randint(50, 500),
                'max_depth': randint(3, 20),
                'min_samples_split': randint(2, 20),
                'min_samples_leaf': randint(1, 10),
                'max_features': ['sqrt', 'log2', None]
            }
        },
        'CatBoost': {
            'iterations': randint(100, 300),
            'depth': randint(3, 7),  # 限制深度
            'learning_rate': uniform(0.01, 0.15),
            'l2_leaf_reg': uniform(3, 10),  # 增加L2正则化
            'border_count': randint(32, 128),  # 减少边界数量
            'bagging_temperature': uniform(0, 0.5)  # 增加bagging随机性
        },
        'Gradient_Boosting': {
            'grid': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            },
            'random': {
                'n_estimators': randint(50, 500),
                'max_depth': randint(3, 15),
                'learning_rate': uniform(0.01, 0.3),
                'subsample': uniform(0.6, 0.4)  # (范围 0.6 到 1.0)
            }
        },

        'AdaBoost': {
            'grid': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 1.0],
                'algorithm': ['SAMME', 'SAMME.R']
            },
            'random': {
                'n_estimators': randint(50, 500),
                'learning_rate': uniform(0.01, 2.0),
                'algorithm': ['SAMME', 'SAMME.R']
            }
        }
    }
    return param_spaces


def create_base_models():
    """创建基础模型实例（三分类版本）"""
    models = {
        'Logistic_Regression': LogisticRegression(random_state=42, class_weight='balanced', multi_class='ovr'),
        'Random_Forest': RandomForestClassifier(random_state=42, class_weight='balanced'),
        'XGBoost': XGBClassifier(random_state=42, objective='multi:softprob', eval_metric='mlogloss'),
        'SVM_RBF': SVC(random_state=42, class_weight='balanced', probability=True, decision_function_shape='ovr'),
        'LightGBM': LGBMClassifier(random_state=42, class_weight='balanced', objective='multiclass', verbose=-1),
        'MLP': MLPClassifier(random_state=42, early_stopping=True),
        'ExtraTrees': ExtraTreesClassifier(random_state=42, class_weight='balanced'),
        'Gradient_Boosting': GradientBoostingClassifier(random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
        'CatBoost': CatBoostClassifier(random_state=42, verbose=False, loss_function='MultiClass',
                                       auto_class_weights='Balanced', iterations=200, depth=6, thread_count=-1)
    }
    return models


def check_model_multiclass_compatibility(model_name, n_classes):
    """检查模型是否支持多分类"""
    # 所有sklearn模型都支持多分类，这里主要是预留检查接口
    if n_classes < 3:
        return False, f"类别数量不足以进行多分类: {n_classes}"
    return True, "支持多分类"


def perform_hyperparameter_tuning(X_train, y_train, model_name, base_model, param_spaces,
                                  cv=5, scoring='f1_weighted', n_iter_random=50,
                                  use_grid_search=True, use_random_search=True):
    """执行超参数调优"""
    print(f"\n{'=' * 60}")
    print(f"开始 {model_name} 超参数调优")
    print(f"{'=' * 60}")

    results = {}

    # 网格搜索
    if use_grid_search and model_name in param_spaces:
        print(f"执行网格搜索...")
        start_time = time.time()

        try:
            grid_search = GridSearchCV(
                base_model,
                param_spaces[model_name]['grid'],
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)

            results['grid_search'] = {
                'best_score': grid_search.best_score_,
                'best_params': grid_search.best_params_,
                'best_estimator': grid_search.best_estimator_,
                'cv_results': grid_search.cv_results_,
                'time_elapsed': time.time() - start_time
            }

            print(f"网格搜索最佳分数: {grid_search.best_score_:.4f}")
            print(f"网格搜索最佳参数: {grid_search.best_params_}")
            print(f"网格搜索耗时: {time.time() - start_time:.2f}秒")

        except Exception as e:
            print(f"网格搜索失败: {e}")
            results['grid_search'] = None

    # 随机搜索
    if use_random_search and model_name in param_spaces:
        print(f"执行随机搜索...")
        start_time = time.time()

        try:
            random_search = RandomizedSearchCV(
                base_model,
                param_spaces[model_name]['random'],
                n_iter=n_iter_random,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                random_state=42,
                verbose=1
            )
            random_search.fit(X_train, y_train)

            results['random_search'] = {
                'best_score': random_search.best_score_,
                'best_params': random_search.best_params_,
                'best_estimator': random_search.best_estimator_,
                'cv_results': random_search.cv_results_,
                'time_elapsed': time.time() - start_time
            }

            print(f"随机搜索最佳分数: {random_search.best_score_:.4f}")
            print(f"随机搜索最佳参数: {random_search.best_params_}")
            print(f"随机搜索耗时: {time.time() - start_time:.2f}秒")

        except Exception as e:
            print(f"随机搜索失败: {e}")
            results['random_search'] = None

    # 选择最佳模型
    best_model = None
    best_score = -np.inf
    best_method = None

    if results.get('grid_search') and results['grid_search']['best_score'] > best_score:
        best_score = results['grid_search']['best_score']
        best_model = results['grid_search']['best_estimator']
        best_method = 'grid_search'

    if results.get('random_search') and results['random_search']['best_score'] > best_score:
        best_score = results['random_search']['best_score']
        best_model = results['random_search']['best_estimator']
        best_method = 'random_search'

    results['best_model'] = best_model
    results['best_score'] = best_score
    results['best_method'] = best_method

    print(f"\n{model_name} 最佳模型来自: {best_method}")
    print(f"最佳交叉验证分数: {best_score:.4f}")

    return results


def save_tuning_results(tuning_results, model_name, output_dir):
    """保存超参数调优结果"""
    # 创建结果摘要
    summary = {
        'model': model_name,
        'grid_search_best_score': None,
        'random_search_best_score': None,
        'best_method': tuning_results.get('best_method'),
        'best_score': tuning_results.get('best_score'),
        'grid_search_time': None,
        'random_search_time': None
    }

    # 保存网格搜索结果
    if tuning_results.get('grid_search'):
        grid_results = tuning_results['grid_search']
        summary['grid_search_best_score'] = grid_results['best_score']
        summary['grid_search_time'] = grid_results['time_elapsed']

        # 保存网格搜索详细结果
        grid_df = pd.DataFrame(grid_results['cv_results'])
        grid_df.to_csv(f"{output_dir}/{model_name}_grid_search_results.csv", index=False)

        # 保存最佳参数
        best_params_df = pd.DataFrame([grid_results['best_params']])
        best_params_df.to_csv(f"{output_dir}/{model_name}_grid_search_best_params.csv", index=False)

    # 保存随机搜索结果
    if tuning_results.get('random_search'):
        random_results = tuning_results['random_search']
        summary['random_search_best_score'] = random_results['best_score']
        summary['random_search_time'] = random_results['time_elapsed']

        # 保存随机搜索详细结果
        random_df = pd.DataFrame(random_results['cv_results'])
        random_df.to_csv(f"{output_dir}/{model_name}_random_search_results.csv", index=False)

        # 保存最佳参数
        best_params_df = pd.DataFrame([random_results['best_params']])
        best_params_df.to_csv(f"{output_dir}/{model_name}_random_search_best_params.csv", index=False)

    return summary


def get_model_importances(model, X, y, feature_names):
    """通用特征重要性计算（支持所有模型类型）"""
    try:
        # 线性模型系数
        if hasattr(model, 'coef_'):
            # 对于多分类，取所有类别系数的平均绝对值
            if model.coef_.ndim > 1:
                return pd.Series(np.mean(np.abs(model.coef_), axis=0), index=feature_names, name='Coefficient')
            else:
                return pd.Series(np.abs(model.coef_), index=feature_names, name='Coefficient')

        # 树模型特征重要性
        elif hasattr(model, 'feature_importances_'):
            return pd.Series(model.feature_importances_, index=feature_names, name='Importance')

        # 神经网络（MLP）使用权重第一层的绝对值均值
        elif isinstance(model, MLPClassifier):
            if hasattr(model, 'coefs_'):
                first_layer_weights = np.abs(model.coefs_[0])
                return pd.Series(np.mean(first_layer_weights, axis=1), index=feature_names, name='MLP_Weight')

        # 其他模型使用置换重要性
        else:
            perm_result = permutation_importance(model, X, y, n_repeats=5, random_state=42)
            return pd.Series(perm_result.importances_mean, index=feature_names, name='Permutation_Importance')
    except Exception as e:
        print(f"特征重要性计算失败: {e}")
        return None


def save_importance_plots_and_tables(importances, model_name, X_train, output_dir):
    """保存特征重要性图和表格"""
    if importances is not None:
        # 保存CSV
        imp_df = pd.DataFrame({
            'Feature': importances.index,
            'Importance': importances.values,
            'Model': model_name
        })
        imp_df.to_csv(f"{output_dir}/{model_name}_feature_importance.csv", index=False)

        # 绘制Top20特征
        plt.figure(figsize=(10, 6))
        importances.sort_values().tail(20).plot.barh(color='skyblue')
        plt.title(f"{model_name} - Top 20 重要特征")
        plt.xlabel("重要性分数")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{model_name}_feature_importance.png", bbox_inches='tight')
        plt.close()

        return imp_df
    return None


def calculate_multiclass_auc(y_true, y_pred_proba, class_names):
    """计算多分类AUC（One-vs-Rest）"""
    try:
        # 将标签二值化
        y_true_bin = label_binarize(y_true, classes=class_names)

        # 如果只有两个类别，label_binarize会返回一维数组
        if len(class_names) == 2:
            y_true_bin = np.column_stack([1 - y_true_bin, y_true_bin])

        # 计算每个类别的AUC
        auc_scores = {}
        for i, class_name in enumerate(class_names):
            if len(np.unique(y_true_bin[:, i])) == 2:  # 确保有两个类别
                auc_scores[class_name] = roc_auc_score(y_true_bin[:, i], y_pred_proba[:, i])
            else:
                auc_scores[class_name] = 0.0

        # 计算宏平均AUC
        macro_auc = np.mean(list(auc_scores.values()))

        return auc_scores, macro_auc
    except Exception as e:
        print(f"计算多分类AUC失败: {e}")
        return {}, 0.0


def plot_multiclass_roc_curve(y_true, y_pred_proba, class_names, model_name, output_dir):
    """绘制多分类ROC曲线"""
    try:
        # 将标签二值化
        y_true_bin = label_binarize(y_true, classes=class_names)

        # 如果只有两个类别，label_binarize会返回一维数组
        if len(class_names) == 2:
            y_true_bin = np.column_stack([1 - y_true_bin, y_true_bin])

        plt.figure(figsize=(10, 8))
        colors = ['blue', 'red', 'green', 'orange', 'purple']

        for i, (class_name, color) in enumerate(zip(class_names, colors)):
            if len(np.unique(y_true_bin[:, i])) == 2:
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
                auc_score = roc_auc_score(y_true_bin[:, i], y_pred_proba[:, i])
                plt.plot(fpr, tpr, color=color, lw=2,
                         label=f'{class_name} (AUC = {auc_score:.3f})')

        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name} - Multi-class ROC Curve')
        plt.legend(loc="lower right")
        plt.savefig(f"{output_dir}/{model_name}_multiclass_ROC.png", bbox_inches='tight')
        plt.close()

    except Exception as e:
        print(f"绘制多分类ROC曲线失败: {e}")


def train_and_evaluate_three_class_models(X_train, y_train, X_test, y_test,
                                          output_dir="",
                                          use_hyperparameter_tuning=True,
                                          use_grid_search=True,
                                          use_random_search=True,
                                          n_iter_random=50):
    """训练并评估三分类模型"""

    # 获取类别名称
    class_names = sorted(y_train.unique())
    n_classes = len(class_names)

    print(f"类别数量: {n_classes}")
    print(f"类别名称: {class_names}")
    print(f"训练集标签分布:\n{y_train.value_counts()}")
    print(f"测试集标签分布:\n{y_test.value_counts()}")

    # 标签编码
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)

    feature_names = X_train.columns.tolist()

    # 获取基础模型和超参数空间
    base_models = create_base_models()
    param_spaces = get_hyperparameter_spaces()

    results = {}
    all_importances = []
    tuning_summaries = []

    # 准备多分类ROC对比图
    plt.figure(figsize=(15, 10))

    for name, base_model in base_models.items():
        print(f"\n{'=' * 60}")
        print(f"处理三分类模型 - {name}")
        print(f"{'=' * 60}")

        # 检查模型兼容性
        is_compatible, message = check_model_multiclass_compatibility(name, n_classes)
        if not is_compatible:
            print(f"跳过模型 {name}: {message}")
            continue

        try:
            # 选择标签格式（一些模型需要编码标签）
            if name in ['XGBoost', 'LightGBM']:
                y_train_model = y_train_encoded
                y_test_model = y_test_encoded
            else:
                y_train_model = y_train
                y_test_model = y_test

            # 超参数调优
            if use_hyperparameter_tuning:
                tuning_results = perform_hyperparameter_tuning(
                    X_train, y_train_model, name, base_model, param_spaces,
                    use_grid_search=use_grid_search,
                    use_random_search=use_random_search,
                    n_iter_random=n_iter_random
                )

                # 保存调优结果
                tuning_summary = save_tuning_results(tuning_results, name, TUNING_DIR)
                tuning_summaries.append(tuning_summary)

                # 使用调优后的最佳模型
                if tuning_results['best_model'] is not None:
                    model = tuning_results['best_model']
                    print(f"使用调优后的模型")
                else:
                    model = base_model
                    model.fit(X_train, y_train_model)
                    print(f"调优失败，使用默认参数")
            else:
                model = base_model
                model.fit(X_train, y_train_model)
                print(f"使用默认参数")

            # 交叉验证
            cv_scores = cross_val_score(
                model, X_train, y_train_model, cv=5, scoring='f1_weighted'
            )

            # 预测
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)

            # 处理预测标签（转换回原始标签）
            if name in ['XGBoost', 'LightGBM']:
                y_pred = le.inverse_transform(y_pred)

            # 计算指标
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

            # 计算多分类AUC
            auc_scores, macro_auc = calculate_multiclass_auc(y_test, y_pred_proba, class_names)

            # 存储结果
            results[name] = {
                'cv_f1': cv_scores.mean(),
                'cv_f1_std': cv_scores.std(),
                'test_f1': report['weighted avg']['f1-score'],
                'accuracy': accuracy,
                'macro_auc': macro_auc,
                'auc_scores': auc_scores,
                'model': model,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'classification_report': report
            }

            # 打印结果
            print(f"5折交叉验证 F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
            print(f"测试集 准确率: {accuracy:.3f}")
            print(f"测试集 宏平均AUC: {macro_auc:.3f}")
            print(f"各类别AUC: {auc_scores}")
            print(f"分类报告:\n{classification_report(y_test, y_pred, zero_division=0)}")

            # 绘制单模型多分类ROC曲线
            plot_multiclass_roc_curve(y_test, y_pred_proba, class_names, name, output_dir)

            # 特征重要性计算
            imp = get_model_importances(model, X_train, y_train_model, feature_names)
            imp_df = save_importance_plots_and_tables(imp, name, X_train, output_dir)
            if imp_df is not None:
                all_importances.append(imp_df)

            # 绘制混淆矩阵
            cm = confusion_matrix(y_test, y_pred, labels=class_names)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names)
            plt.title(f'{name} - 混淆矩阵')
            plt.ylabel('真实标签')
            plt.xlabel('预测标签')
            plt.savefig(f"{output_dir}/{name}_confusion_matrix.png", bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"模型 {name} 训练失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 保存超参数调优摘要
    if tuning_summaries:
        tuning_summary_df = pd.DataFrame(tuning_summaries)
        tuning_summary_df.to_csv(f"{output_dir}/Hyperparameter_Tuning_Summary.csv", index=False)

    # 合并所有特征重要性
    if all_importances:
        combined_importance = pd.concat(all_importances)
        combined_importance.to_csv(f"{output_dir}/Combined_Feature_Importances.csv", index=False)

        # 生成Top10特征汇总
        top10_features = (combined_importance
                          .groupby('Feature')['Importance']
                          .mean()
                          .sort_values(ascending=False)
                          .head(10)
                          .reset_index())
        top10_features.to_csv(f"{output_dir}/Top10_Features_Summary.csv", index=False)
        print(f"\n已保存Top10特征汇总表到: {output_dir}")

    return results, tuning_summaries


def compare_three_class_models(results, output_dir):
    """比较三分类模型性能"""
    print(f"\n{'=' * 80}")
    print("三分类模型性能对比")
    print(f"{'=' * 80}")
    print(f"{'模型':<25} {'CV F1':<15} {'测试F1':<10} {'准确率':<10} {'宏平均AUC':<12}")
    print("-" * 80)

    # 保存性能对比表格
    performance_df = pd.DataFrame([
        {
            'Model': name,
            'CV_F1_Mean': res['cv_f1'],
            'CV_F1_Std': res['cv_f1_std'],
            'Test_F1': res['test_f1'],
            'Accuracy': res['accuracy'],
            'Macro_AUC': res['macro_auc']
        }
        for name, res in results.items()
    ])
    performance_df.to_csv(f"{output_dir}/Model_Performance_Comparison.csv", index=False)

    # 输出性能对比
    for name, res in results.items():
        print(f"{name:<25} {res['cv_f1']:.3f}±{res['cv_f1_std']:.3f}    "
              f"{res['test_f1']:.3f}    {res['accuracy']:.3f}    {res['macro_auc']:.3f}")

    # 绘制性能对比图
    model_names = list(results.keys())
    f1_scores = [results[name]['test_f1'] for name in model_names]
    auc_scores = [results[name]['macro_auc'] for name in model_names]
    acc_scores = [results[name]['accuracy'] for name in model_names]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    # F1分数对比
    ax1.barh(model_names, f1_scores, color='lightblue')
    ax1.set_xlabel('F1 Score')
    ax1.set_title('模型F1分数对比')
    ax1.set_xlim(0, 1)

    # AUC分数对比
    ax2.barh(model_names, auc_scores, color='salmon')
    ax2.set_xlabel('Macro AUC Score')
    ax2.set_title('模型宏平均AUC对比')
    ax2.set_xlim(0, 1)

    # 准确率对比
    ax3.barh(model_names, acc_scores, color='lightgreen')
    ax3.set_xlabel('Accuracy Score')
    ax3.set_title('模型准确率对比')
    ax3.set_xlim(0, 1)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/Model_Performance_Comparison.png", bbox_inches='tight')
    plt.close()

    # 找到最佳模型
    best_model_idx = performance_df['Macro_AUC'].idxmax()
    best_model = performance_df.loc[best_model_idx, 'Model']
    print(f"\n最佳模型: {best_model} (宏平均AUC: {performance_df.loc[best_model_idx, 'Macro_AUC']:.3f})")

    return performance_df, best_model


def create_ensemble_model(results, X_train, y_train, class_names, output_dir):
    """创建集成模型"""
    print(f"\n{'=' * 80}")
    print("创建集成模型")
    print(f"{'=' * 80}")

    # 选择性能最好的几个模型作为基学习器
    performance_df = pd.DataFrame([
        {
            'Model': name,
            'Macro_AUC': res['macro_auc'],
            'Test_F1': res['test_f1'],
            'Accuracy': res['accuracy']
        }
        for name, res in results.items()
    ])

    # 按AUC排序，选择前5个模型
    top_models = performance_df.nlargest(5, 'Macro_AUC')
    print(f"选择的基学习器:")
    for _, row in top_models.iterrows():
        print(f"  {row['Model']}: AUC={row['Macro_AUC']:.3f}")

    # 创建基学习器列表
    estimators = []
    for model_name in top_models['Model'].tolist():
        if model_name in results:
            estimators.append((model_name, results[model_name]['model']))

    # 创建Stacking集成模型
    stacking_classifier = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(random_state=42, class_weight='balanced'),
        cv=5,
        n_jobs=-1
    )

    # 训练集成模型
    print("训练集成模型...")
    stacking_classifier.fit(X_train, y_train)

    # 交叉验证评估
    cv_scores = cross_val_score(stacking_classifier, X_train, y_train, cv=5, scoring='f1_weighted')
    print(f"集成模型5折交叉验证F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    return stacking_classifier


def evaluate_ensemble_model(ensemble_model, X_test, y_test, class_names, output_dir):
    """评估集成模型"""
    print(f"\n{'=' * 80}")
    print("评估集成模型")
    print(f"{'=' * 80}")

    # 预测
    y_pred = ensemble_model.predict(X_test)
    y_pred_proba = ensemble_model.predict_proba(X_test)

    # 计算指标
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # 计算多分类AUC
    auc_scores, macro_auc = calculate_multiclass_auc(y_test, y_pred_proba, class_names)

    print(f"集成模型准确率: {accuracy:.3f}")
    print(f"集成模型宏平均AUC: {macro_auc:.3f}")
    print(f"各类别AUC: {auc_scores}")
    print(f"详细分类报告:\n{classification_report(y_test, y_pred, zero_division=0)}")

    # 绘制ROC曲线
    plot_multiclass_roc_curve(y_test, y_pred_proba, class_names, "Ensemble", output_dir)

    # 绘制混淆矩阵
    cm = confusion_matrix(y_test, y_pred, labels=class_names)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('集成模型混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.savefig(f"{output_dir}/Ensemble_confusion_matrix.png", bbox_inches='tight')
    plt.close()

    ensemble_results = {
        'accuracy': accuracy,
        'macro_auc': macro_auc,
        'auc_scores': auc_scores,
        'test_f1': report['weighted avg']['f1-score'],
        'classification_report': report,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

    return ensemble_results


def save_final_results(results, ensemble_results, best_model, output_dir):
    """保存最终结果摘要"""
    print(f"\n{'=' * 80}")
    print("保存最终结果摘要")
    print(f"{'=' * 80}")

    # 创建完整的结果摘要
    final_summary = []

    # 添加各个单模型结果
    for name, res in results.items():
        final_summary.append({
            'Model': name,
            'Type': 'Single',
            'Accuracy': res['accuracy'],
            'Test_F1': res['test_f1'],
            'Macro_AUC': res['macro_auc'],
            'CV_F1_Mean': res['cv_f1'],
            'CV_F1_Std': res['cv_f1_std']
        })

    # 添加集成模型结果
    if ensemble_results:
        final_summary.append({
            'Model': 'Ensemble',
            'Type': 'Ensemble',
            'Accuracy': ensemble_results['accuracy'],
            'Test_F1': ensemble_results['test_f1'],
            'Macro_AUC': ensemble_results['macro_auc'],
            'CV_F1_Mean': None,
            'CV_F1_Std': None
        })

    # 保存摘要
    summary_df = pd.DataFrame(final_summary)
    summary_df.to_csv(f"{output_dir}/Final_Results_Summary.csv", index=False)

    # 找到整体最佳模型
    best_overall_idx = summary_df['Macro_AUC'].idxmax()
    best_overall_model = summary_df.loc[best_overall_idx, 'Model']
    best_overall_auc = summary_df.loc[best_overall_idx, 'Macro_AUC']

    print(f"整体最佳模型: {best_overall_model} (宏平均AUC: {best_overall_auc:.3f})")

    # 输出Top5模型
    print(f"\nTop 5 模型 (按宏平均AUC排序):")
    top5 = summary_df.nlargest(5, 'Macro_AUC')
    for idx, row in top5.iterrows():
        print(f"  {row['Model']}: AUC={row['Macro_AUC']:.3f}, F1={row['Test_F1']:.3f}, ACC={row['Accuracy']:.3f}")

    return summary_df, best_overall_model


def plot_model_comparison_radar(results, ensemble_results, output_dir):
    """绘制模型性能雷达图"""
    print("绘制模型性能雷达图...")

    # 准备数据
    models = list(results.keys())
    if ensemble_results:
        models.append('Ensemble')

    metrics = ['Accuracy', 'Test_F1', 'Macro_AUC']

    # 创建数据矩阵
    data = []
    for model in models:
        if model == 'Ensemble':
            row = [ensemble_results['accuracy'], ensemble_results['test_f1'], ensemble_results['macro_auc']]
        else:
            row = [results[model]['accuracy'], results[model]['test_f1'], results[model]['macro_auc']]
        data.append(row)

    # 绘制雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for i, (model, color) in enumerate(zip(models, colors)):
        values = data[i] + data[i][:1]  # 闭合
        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=color)
        ax.fill(angles, values, alpha=0.25, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_title('模型性能雷达图', y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

    plt.tight_layout()
    plt.savefig(f"{output_dir}/Model_Performance_Radar.png", bbox_inches='tight')
    plt.close()


def analyze_class_performance(results, class_names, output_dir):
    """分析各类别的性能表现"""
    print(f"\n{'=' * 80}")
    print("分析各类别性能表现")
    print(f"{'=' * 80}")

    # 收集各模型各类别的性能
    class_performance = []

    for model_name, res in results.items():
        report = res['classification_report']
        auc_scores = res['auc_scores']

        for class_name in class_names:
            if class_name in report:
                class_performance.append({
                    'Model': model_name,
                    'Class': class_name,
                    'Precision': report[class_name]['precision'],
                    'Recall': report[class_name]['recall'],
                    'F1_Score': report[class_name]['f1-score'],
                    'AUC': auc_scores.get(class_name, 0.0)
                })

    class_perf_df = pd.DataFrame(class_performance)
    class_perf_df.to_csv(f"{output_dir}/Class_Performance_Analysis.csv", index=False)

    # 绘制各类别性能对比图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    metrics = ['Precision', 'Recall', 'F1_Score', 'AUC']

    for i, metric in enumerate(metrics):
        ax = axes[i // 2, i % 2]

        # 创建透视表
        pivot_data = class_perf_df.pivot(index='Model', columns='Class', values=metric)

        # 绘制热力图
        sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax)
        ax.set_title(f'{metric} by Class and Model')
        ax.set_xlabel('Class')
        ax.set_ylabel('Model')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/Class_Performance_Heatmap.png", bbox_inches='tight')
    plt.close()

    # 输出各类别最佳模型
    print("\n各类别最佳模型:")
    for class_name in class_names:
        class_data = class_perf_df[class_perf_df['Class'] == class_name]
        best_f1_idx = class_data['F1_Score'].idxmax()
        best_auc_idx = class_data['AUC'].idxmax()

        print(f"  {class_name}:")
        print(f"    最佳F1: {class_data.loc[best_f1_idx, 'Model']} (F1={class_data.loc[best_f1_idx, 'F1_Score']:.3f})")
        print(f"    最佳AUC: {class_data.loc[best_auc_idx, 'Model']} (AUC={class_data.loc[best_auc_idx, 'AUC']:.3f})")

    return class_perf_df


def create_three_class_labels_corrected(infectious_labels, bacterial_labels):
    """
    创建三分类标签的修正版本

    参数:
    infectious_labels: 感染性标签列 (例如: 'infectious', 'noninfectious' 或 1, 0)
    bacterial_labels: 细菌/立克次体标签列 (例如: 'bacterial', 'rickettsial', 非感染样本为 NaN)

    返回:
    三分类标签: ['noninfectious', 'bacterial', 'rickettsial']
    """
    import pandas as pd

    three_class_labels = []

    for inf_label, bac_label in zip(infectious_labels, bacterial_labels):
        # 首先检查是否为非感染
        # 这里需要根据你的实际数据调整判断条件
        if (inf_label == 'noninfectious' or inf_label == 0 or
                inf_label == '非感染' or str(inf_label).lower() == 'noninfectious'):
            three_class_labels.append('noninfectious')

        # 如果是感染，则根据细菌/立克次体标签分类
        elif pd.isna(bac_label):
            # 如果细菌标签是空值，但感染标签显示感染，可能是数据问题
            # 这种情况下可以标记为unknown或根据实际情况处理
            three_class_labels.append('unknown')
        else:
            # 根据细菌/立克次体标签分类
            if (bac_label == 'bacterial' or bac_label == '细菌' or
                    str(bac_label).lower() == 'bacterial'):
                three_class_labels.append('bacterial')
            elif (bac_label == 'rickettsial' or bac_label == '立克次' or
                  str(bac_label).lower() == 'rickettsial'):
                three_class_labels.append('rickettsial')
            else:
                three_class_labels.append('unknown')

    return three_class_labels


# 使用示例和数据检查
def check_and_create_labels(train_data, test_data):
    """检查数据并创建标签"""

    # 首先检查数据的实际内容
    print("=== 数据检查 ===")
    print(f"训练数据形状: {train_data.shape}")
    print(f"测试数据形状: {test_data.shape}")

    # 检查标签列的唯一值
    print(f"\n感染性标签列 (label_infectious) 的唯一值:")
    print(f"训练集: {train_data['label_infectious'].unique()}")
    print(f"测试集: {test_data['label_infectious'].unique()}")

    print(f"\n细菌/立克次体标签列 (label_bac_ric) 的唯一值:")
    print(f"训练集: {train_data['label_bac_ric'].unique()}")
    print(f"测试集: {test_data['label_bac_ric'].unique()}")

    # 检查空值情况
    print(f"\n空值检查:")
    print(f"训练集 label_infectious 空值数: {train_data['label_infectious'].isna().sum()}")
    print(f"训练集 label_bac_ric 空值数: {train_data['label_bac_ric'].isna().sum()}")
    print(f"测试集 label_infectious 空值数: {test_data['label_infectious'].isna().sum()}")
    print(f"测试集 label_bac_ric 空值数: {test_data['label_bac_ric'].isna().sum()}")

    # 检查标签组合
    print(f"\n标签组合情况:")
    train_combinations = train_data.groupby(['label_infectious', 'label_bac_ric']).size()
    print(f"训练集标签组合:\n{train_combinations}")

    test_combinations = test_data.groupby(['label_infectious', 'label_bac_ric']).size()
    print(f"测试集标签组合:\n{test_combinations}")

    # 创建三分类标签
    print(f"\n=== 创建三分类标签 ===")
    y_train_three = create_three_class_labels_corrected(
        train_data['label_infectious'],
        train_data['label_bac_ric']
    )
    y_test_three = create_three_class_labels_corrected(
        test_data['label_infectious'],
        test_data['label_bac_ric']
    )

    # 转换为Series
    y_train_three = pd.Series(y_train_three)
    y_test_three = pd.Series(y_test_three)

    print(f"三分类训练标签分布:\n{y_train_three.value_counts()}")
    print(f"三分类测试标签分布:\n{y_test_three.value_counts()}")

    # 检查是否有unknown标签
    if 'unknown' in y_train_three.values or 'unknown' in y_test_three.values:
        print(f"\n 警告: 发现 'unknown' 标签，请检查数据！")
        print(f"训练集 unknown 数量: {(y_train_three == 'unknown').sum()}")
        print(f"测试集 unknown 数量: {(y_test_three == 'unknown').sum()}")

    return y_train_three, y_test_three


def save_models_for_deployment(three_class_results, ensemble_model,
                               best_model_name, best_overall_model,
                               threshold_results, output_dir):
    """
    保存所有模型和配置用于部署
    (新版本：保存所有单模型，而不仅仅是最佳模型)
    """
    print(f"\n{'=' * 80}")
    print(" 保存所有模型和配置用于部署")
    print(f"{'=' * 80}")

    # 创建部署目录
    deploy_dir = Path(output_dir) / "deployment"
    deploy_dir.mkdir(exist_ok=True)

    saved_models_list = []

    # 1. 保存所有单模型 (已修改)
    print("--- 1. 保存所有单模型 ---")
    for model_name, res in three_class_results.items():
        try:
            model = res['model']
            model_path = deploy_dir / f"{model_name}_model.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f" {model_name}_model.pkl 已保存")
            saved_models_list.append(f"{model_name}_model.pkl")
        except Exception as e:
            print(f" 保存 {model_name} 失败: {e}")

    # 2. 保存集成模型 (已修改：添加
    print("\n--- 2. 保存集成模型 ---")
    if ensemble_model is not None:
        ensemble_path = deploy_dir / "Ensemble_model.pkl"
        with open(ensemble_path, 'wb') as f:
            pickle.dump(ensemble_model, f)
        print(f" Ensemble_model.pkl 已保存")
        saved_models_list.append("Ensemble_model.pkl")
    else:
        print("ℹ 未创建集成模型，跳过保存。")

    # 3. 保存阈值配置 (保持不变)
    print("\n--- 3. 保存阈值配置 ---")
    threshold_config = {}
    if best_overall_model in threshold_results:
        thresholds = threshold_results[best_overall_model]
        threshold_config = {
            'model_name': best_overall_model,
            'youden_threshold': float(thresholds['youden']['threshold']),
            'f1_threshold': float(thresholds['f1']['threshold']),
            'cost_sensitive_threshold': float(thresholds['cost_sensitive']['threshold']),
            'high_recall_threshold': float(thresholds['precision_recall']['threshold']),
            'youden_sensitivity': float(thresholds['youden']['sensitivity']),
            'youden_specificity': float(thresholds['youden']['specificity']),
            'f1_score': float(thresholds['f1']['f1_score']),
            'f1_precision': float(thresholds['f1']['precision']),
            'f1_recall': float(thresholds['f1']['recall'])
        }

    config_path = deploy_dir / "threshold_config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(threshold_config, f, indent=4, ensure_ascii=False)
    print(f"阈值配置已保存: {config_path}")


# 在主函数中使用修正后的函数
if __name__ == "__main__":
    try:
        print("开始三分类模型训练流程...")

        # 加载数据
        print("=== 加载数据 ===")
        if not TRAIN_DATA_PATH.exists():
            print(f" 错误: 找不到训练数据 {TRAIN_DATA_PATH}")
            print(" 请先运行 'python src/data_prepare.py'")
            exit(1)

        train_data = pd.read_excel(TRAIN_DATA_PATH)
        test_data = pd.read_excel(TEST_DATA_PATH)
        print(f"数据加载成功 - 训练集: {train_data.shape}, 测试集: {test_data.shape}")

        # 检查数据并创建标签
        print("\n=== 检查数据并创建三分类标签 ===")
        y_train_three, y_test_three = check_and_create_labels(train_data, test_data)

        # 检查是否有unknown标签，如果有则退出
        if 'unknown' in y_train_three.values or 'unknown' in y_test_three.values:
            print(f"\n 错误: 发现 'unknown' 标签！")
            print("请检查数据质量或调整标签创建逻辑后重新运行")
            print(f"训练集 unknown 数量: {(y_train_three == 'unknown').sum()}")
            print(f"测试集 unknown 数量: {(y_test_three == 'unknown').sum()}")
            exit(1)

        print(" 三分类标签创建成功")
        print(f"三分类训练标签分布:\n{y_train_three.value_counts()}")
        print(f"三分类测试标签分布:\n{y_test_three.value_counts()}")

        # 提取特征
        print("\n=== 提取特征 ===")
        feature_columns = [col for col in train_data.columns if col not in ['label_infectious', 'label_bac_ric']]
        X_train = train_data[feature_columns]
        X_test = test_data[feature_columns]

        print(f"特征维度: {len(feature_columns)}")
        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

        # 检查特征中是否有缺失值
        print(f"训练集缺失值数量: {X_train.isnull().sum().sum()}")
        print(f"测试集缺失值数量: {X_test.isnull().sum().sum()}")

        # === 插入 31.py 的多项式特征逻辑 (开始) ===
        print("\n=== 生成多项式特征 (来自 31.py) ===")
        try:
            # 1. 准备数据和标签
            X_train_array = X_train.values
            X_test_array = X_test.values

            # 为了 SelectKBest 需要对标签进行临时编码
            le_tmp = LabelEncoder()
            y_train_tmp = le_tmp.fit_transform(y_train_three)

            # 2. 特征筛选 (SelectKBest) - 选出最好的 15 个作为基础
            print("正在进行特征筛选...")
            selector_poly = SelectKBest(f_classif, k=min(15, X_train.shape[1]))
            X_train_poly_base = selector_poly.fit_transform(X_train_array, y_train_tmp)
            X_test_poly_base = selector_poly.transform(X_test_array)

            # 3. 生成多项式特征 (Interaction Only)
            print("正在构造交互特征...")
            poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
            X_train_poly = poly.fit_transform(X_train_poly_base)
            X_test_poly = poly.transform(X_test_poly_base)

            # 4. SVD 降维
            print("正在进行SVD降维...")
            n_components = min(50, X_train_poly.shape[1] - 1, X_train_poly.shape[0] - 1)
            if n_components > 5:
                svd = TruncatedSVD(n_components=n_components, random_state=42)
                X_train_poly_reduced = svd.fit_transform(X_train_poly)
                X_test_poly_reduced = svd.transform(X_test_poly)

                # 生成新特征名称
                poly_feat_names = [f"poly_svd_{i}" for i in range(n_components)]

                # 转换为 DataFrame
                X_train_poly_df = pd.DataFrame(X_train_poly_reduced, columns=poly_feat_names, index=X_train.index)
                X_test_poly_df = pd.DataFrame(X_test_poly_reduced, columns=poly_feat_names, index=X_test.index)

                # 合并到原始数据
                X_train = pd.concat([X_train, X_train_poly_df], axis=1)
                X_test = pd.concat([X_test, X_test_poly_df], axis=1)

                print(f"成功添加 {n_components} 个多项式SVD特征")
                print(f"新的特征维度: {X_train.shape[1]}")
            else:
                print("生成的特征数量太少，跳过SVD合并")

        except Exception as e:
            print(f"多项式特征生成失败: {e}")
        # === 插入 31.py 的多项式特征逻辑 (结束) ===

        # ========== 训练和评估三分类模型 ==========
        print(f"\n{'#' * 80}")
        print("开始三分类模型训练和评估")
        print(f"{'#' * 80}")

        three_class_results, tuning_summaries = train_and_evaluate_three_class_models(
            X_train, y_train_three, X_test, y_test_three,
            output_dir=MODELS_DIR,
            use_hyperparameter_tuning=True,
            use_grid_search=True,
            use_random_search=True,
            n_iter_random=30  # 减少随机搜索次数以节省时间
        )

        # 检查是否有成功训练的模型
        if not three_class_results:
            print(" 错误: 没有成功训练的模型！")
            exit(1)

        print(f" 成功训练了 {len(three_class_results)} 个模型")

        # ========== 模型性能对比 ==========
        print("\n=== 模型性能对比 ===")
        # best_model 是最佳单模型的名称
        performance_df, best_model = compare_three_class_models(three_class_results, MODELS_DIR)

        # ========== 感染检测阈值优化分析 (新增部分) ==========
        print("\n=== 感染检测阈值优化分析 ===")
        class_names = sorted(y_train_three.unique())
        threshold_results = comprehensive_threshold_analysis(
            three_class_results, X_test, y_test_three, class_names, OUTPUT_DIR
        )

        # 绘制阈值分析图表
        y_test_binary = calculate_binary_labels(y_test_three, class_names)
        plot_threshold_analysis(threshold_results, y_test_binary, class_names, OUTPUT_DIR)

        # 创建阈值推荐表格
        threshold_recommendations = create_threshold_recommendation_table(threshold_results, OUTPUT_DIR)
        print(f" 阈值优化分析完成，结果保存到: {OUTPUT_DIR}")

        # ========== 创建集成模型 ==========
        print("\n=== 创建集成模型 ===")
        ensemble_model = create_ensemble_model(three_class_results, X_train, y_train_three, class_names, MODELS_DIR)

        # ========== 评估集成模型 ==========
        print("\n=== 评估集成模型 ===")
        ensemble_results = evaluate_ensemble_model(ensemble_model, X_test, y_test_three, class_names, MODELS_DIR)

        # ========== 集成模型的阈值分析 (新增部分) ==========
        print("\n=== 集成模型阈值分析 ===")
        ensemble_threshold_results = {}
        ensemble_threshold_results['Ensemble'] = {
            'probabilities': ensemble_results['probabilities']
        }

        ensemble_threshold_analysis = comprehensive_threshold_analysis(
            ensemble_threshold_results, X_test, y_test_three, class_names, OUTPUT_DIR
        )

        # 合并集成模型的阈值结果到主结果中
        threshold_results.update(ensemble_threshold_analysis)

        # 重新绘制包含集成模型的阈值分析图
        plot_threshold_analysis(threshold_results, y_test_binary, class_names, OUTPUT_DIR)

        # 更新阈值推荐表格（包含集成模型）
        threshold_recommendations = create_threshold_recommendation_table(threshold_results, OUTPUT_DIR)

        # ========== 保存最终结果 ==========
        print("\n=== 保存最终结果 ===")
        # best_overall_model 是包含集成模型在内的最佳模型名称
        final_summary, best_overall_model = save_final_results(
            three_class_results, ensemble_results, best_model, OUTPUT_DIR
        )

        # ========== 绘制性能对比图 ==========
        print("\n=== 绘制性能对比图 ===")
        plot_model_comparison_radar(three_class_results, ensemble_results, OUTPUT_DIR)

        # ========== 分析各类别性能 ==========
        print("\n=== 分析各类别性能 ===")
        class_performance = analyze_class_performance(three_class_results, class_names, OUTPUT_DIR)

        # ========== 保存最终的模型预测结果 ==========
        print("\n=== 保存预测结果 ===")
        final_predictions = pd.DataFrame({
            'True_Labels': np.array(y_test_three).ravel(),
            'Best_Model_Predictions': np.array(three_class_results[best_model]['predictions']).ravel(),
            'Ensemble_Predictions': np.array(ensemble_results['predictions']).ravel()
        })
        final_predictions.to_csv(f"{OUTPUT_DIR}/Final_Predictions.csv", index=False)

        # ========== (这是第3步) 调用保存模型函数 ==========
        print("\n=== 保存模型用于部署 ===")
        save_models_for_deployment(
            three_class_results,  # 包含所有单模型结果的字典
            ensemble_model,  # 训练好的集成模型
            best_model,  # 最佳单模型的名称 (来自 compare_three_class_models)
            best_overall_model,  # 最佳整体模型的名称 (来自 save_final_results)
            threshold_results,  # 包含所有模型阈值分析的字典
            OUTPUT_DIR  # 根输出目录
        )
        # ==================================================

        # ========== 输出最终总结 ==========
        print(f"\n{'=' * 80}")
        print(" 三分类任务完成总结")
        print(f"{'=' * 80}")
        print(f" 数据集信息:")
        print(f"   - 训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
        print(f"   - 测试集: {X_test.shape[0]} 样本, {X_test.shape[1]} 特征")
        print(f"   - 类别: {class_names}")
        print(f"\n 最佳性能:")
        print(f"   - 最佳单模型: {best_model}")
        print(f"   - 最佳整体模型: {best_overall_model}")
        print(
            f"   - 集成模型性能: AUC={ensemble_results['macro_auc']:.3f}, F1={ensemble_results['test_f1']:.3f}, ACC={ensemble_results['accuracy']:.3f}")

        # ========== 输出阈值优化建议 (新增部分) ==========
        print(f"\n 感染检测阈值优化建议:")
        print(f"   - 推荐查看文件: {OUTPUT_DIR}/Threshold_Recommendations.csv")
        print(f"   - 阈值分析图表: {OUTPUT_DIR}/Threshold_Analysis_Overview.png")

        # 输出最佳阈值建议
        best_model_thresholds = threshold_results.get(best_overall_model, {})
        if best_model_thresholds:
            print(f"   - {best_overall_model} 推荐阈值:")
            if 'youden' in best_model_thresholds:
                youden = best_model_thresholds['youden']
                print(
                    f"     * Youden指数法: {youden['threshold']:.3f} (敏感性: {youden['sensitivity']:.3f}, 特异性: {youden['specificity']:.3f})")
            if 'cost_sensitive' in best_model_thresholds:
                cost = best_model_thresholds['cost_sensitive']
                print(f"     * 成本敏感法: {cost['threshold']:.3f} (假设漏诊成本10倍于误诊)")

        print(f"\n 输出目录: {OUTPUT_DIR}")
        print(f"   - 模型结果: {MODELS_DIR}")
        print(f"   - 超参数调优: {TUNING_DIR}")

        print(f"\n 任务完成！详细结果请查看输出目录")


    except FileNotFoundError as e:
        print(f" 文件未找到错误: {e}")
        print("请检查数据文件路径是否正确")
    except KeyError as e:
        print(f" 数据列错误: {e}")
        print("请检查数据文件是否包含必要的列: 'label_infectious', 'label_bac_ric'")
    except Exception as e:
        print(f" 程序执行失败: {e}")
        import traceback

        traceback.print_exc()
    finally:
        print("\n程序执行结束")