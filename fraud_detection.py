"""
互联网支付反欺诈 · 真实数据案例（PyCharm 可直接运行）
============================================================
数据源：ULB 信用卡欺诈数据集（经 TensorFlow 公开镜像下载）
        284,807 笔欧洲持卡人 2013 年 9 月真实交易，492 笔欺诈（0.1727%）
字段：Time（距首笔的秒数）、V1-V28（PCA 脱敏特征）、Amount（金额）、Class（1=欺诈）
目标：判断一笔交易是否为欺诈（二分类）
运行：在 PyCharm 里右键本文件 → Run 'fraud_detection'
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

# 用脚本自身位置定位数据：不管 PyCharm 的工作目录设成什么都能找到
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"


# ---------- 第 1 段：读取真实数据 ----------
def load_data():
    df = pd.read_csv(DATA_PATH)
    print("数据规模:", df.shape)
    print("欺诈占比: %.4f%%" % (df["Class"].mean() * 100))
    print("\n金额对比（正常 vs 欺诈）:")
    print(df.groupby("Class")["Amount"].agg(["mean", "median", "max"]).round(2))
    return df


# ---------- 第 2 段：特征工程 —— 从 Time 造出"小时" ----------
def add_hour_feature(df):
    # Time 是距首笔交易的秒数（0~172792，约两天）。取模 86400 得当天秒数，再除以 3600 得小时。
    df["hour"] = (df["Time"] % 86400) // 3600
    print("\n各时段欺诈率（看是否存在凌晨高发）:")
    hourly = df.groupby("hour")["Class"].agg(["mean", "count"])
    print((hourly[hourly["count"] > 100]["mean"] * 100).round(3).to_string())
    return df


# ---------- 第 3 段：准备特征与标签 ----------
def build_features(df):
    # V1-V28 已是 PCA 后的量纲，Amount 和 hour 需要单独标准化
    df["Amount_scaled"] = StandardScaler().fit_transform(df[["Amount"]])
    df["hour_scaled"] = StandardScaler().fit_transform(df[["hour"]])
    features = ["Amount_scaled", "hour_scaled"] + [f"V{i}" for i in range(1, 29)]
    X = df[features]
    y = df["Class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    print("\n训练集欺诈数:", int(y_train.sum()), " 测试集欺诈数:", int(y_test.sum()))
    return X_train, X_test, y_train, y_test


# ---------- 第 4 段：训练两个模型 ----------
def train_models(X_train, y_train):
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    print("两个模型训练完成")
    return lr, rf


# ---------- 第 5 段：评估（真实数据上准确率陷阱更明显） ----------
def evaluate(models, X_test, y_test):
    print("\n=== 模型区分能力 ===")
    for name, model in models:
        proba = model.predict_proba(X_test)[:, 1]
        print(
            f"{name}: ROC-AUC = {roc_auc_score(y_test, proba):.4f} | "
            f"PR-AUC = {average_precision_score(y_test, proba):.4f}"
        )

    # 准确率陷阱：全判正常也有多高准确率？
    print("\n全判为正常的准确率: %.4f" % (1 - y_test.mean()))
    print("\n=== 逻辑回归分类报告（阈值 0.5）===")
    print(classification_report(y_test, models[0][1].predict(X_test), digits=3))


# ---------- 第 6 段：阈值权衡（业务决策表） ----------
def threshold_analysis(model, X_test, y_test):
    print("\n=== 不同阈值下的业务影响（逻辑回归）===")
    proba = model.predict_proba(X_test)[:, 1]
    y_true = y_test.values
    print(f"{'阈值':>6} {'拦截欺诈(召回)':>14} {'误杀正常':>10} {'抓中率(精确)':>12}")
    for t in [0.3, 0.5, 0.7, 0.9, 0.95]:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        recall = tp / (tp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        fpr = fp / (fp + tn)
        print(f"{t:>6.2f} {recall:>14.1%} {fpr:>10.3%} {precision:>12.1%}")


def main():
    df = load_data()
    df = add_hour_feature(df)
    X_train, X_test, y_train, y_test = build_features(df)
    lr, rf = train_models(X_train, y_train)
    evaluate([("逻辑回归", lr), ("随机森林", rf)], X_test, y_test)
    threshold_analysis(lr, X_test, y_test)


if __name__ == "__main__":
    main()
