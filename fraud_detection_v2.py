"""
互联网支付反欺诈 · 真实数据案例 v2（优化版，不改动原 fraud_detection.py）
============================================================
相对 v1 的改动：
1. 重复行处理：标记 is_dup 后去重，避免同一条记录跨训练/测试泄漏
2. 验证方式：按 Time 排序做时间切分（前 70% 训练，后 30% 测试）
3. 特征工程：log 金额、0 金额标记、小时 sin/cos、天序号、
   5 分钟窗口全局笔数/金额、V 幅值特征
4. 模型与指标：LR / RF / HistGradientBoosting；
   新增 recall@FPR 0.1%/0.5%/1% 与 bootstrap 置信区间
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
V_COLS = [f"V{i}" for i in range(1, 29)]


# ---------- 第 1 段：读取 + 处理重复行 ----------
def load_and_clean(path):
    df = pd.read_csv(path)
    print("原始规模:", df.shape, "| 欺诈 %d 笔" % int(df["Class"].sum()))

    # 内容完全相同的记录：既可能是信号，也会造成训练/测试泄漏
    df["is_dup"] = df.duplicated(keep=False).astype(int)
    dup_rows = df[df["is_dup"] == 1]
    print(
        "重复记录涉及 %d 行（多余 %d 条），其中欺诈 %d 笔，重复行内欺诈率 %.2f%%（全量 %.4f%%）"
        % (
            len(dup_rows),
            int(df.duplicated().sum()),
            int(dup_rows["Class"].sum()),
            dup_rows["Class"].mean() * 100,
            df["Class"].mean() * 100,
        )
    )

    # 去重但保留 is_dup 标记：既不丢“这条曾被重复提交”的信息，也不让同一记录进两边
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    print(
        "去重后规模: %s | 欺诈 %d 笔 (%.4f%%)"
        % (df.shape, int(df["Class"].sum()), df["Class"].mean() * 100)
    )
    return df


# ---------- 第 2 段：特征工程 ----------
def add_features(df):
    df["hour"] = (df["Time"] % 86400) // 3600
    df["day"] = (df["Time"] // 86400).astype(int)

    # 金额类
    df["is_zero_amount"] = (df["Amount"] == 0).astype(int)
    df["log_amount"] = np.log1p(df["Amount"])

    # 时间周期性编码
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 5 分钟窗口内的全局交易笔数/金额（同一窗口内已知，不算看未来）
    bucket = (df["Time"] // 300).astype(int)
    g = df.groupby(bucket)["Amount"].agg(["size", "sum"])
    df["bucket_cnt"] = bucket.map(g["size"]).astype(float)
    df["bucket_amt"] = bucket.map(g["sum"]).astype(float)

    # V 列幅值特征（匿名特征只能从统计形态里挖）
    v = df[V_COLS].values
    df["v_abs_max"] = np.abs(v).max(axis=1)
    df["v_l2"] = np.sqrt((v ** 2).sum(axis=1))
    return df


# ---------- 第 3 段：时间切分（核心修正） ----------
def split_time(df, train_ratio=0.7):
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    cut = int(len(df) * train_ratio)
    train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    print(
        "时间切分: 训练 %d 笔（欺诈 %d）| 测试 %d 笔（欺诈 %d）"
        % (len(train), int(train["Class"].sum()), len(test), int(test["Class"].sum()))
    )
    print(
        "各天欺诈率:\n"
        + (df.assign(d=df["day"]).groupby("d")["Class"].agg(["size", "sum", "mean"]) * [1, 1, 100]).round(3).to_string()
    )
    return train, test


def make_xy(train, test, feats):
    scaler = StandardScaler().fit(train[feats])
    return (
        scaler.transform(train[feats]),
        scaler.transform(test[feats]),
        train["Class"].values,
        test["Class"].values,
    )


# ---------- 第 4 段：指标 ----------
def recall_at_fpr(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= target].max())


def report(tag, y, p):
    auc = roc_auc_score(y, p)
    ap = average_precision_score(y, p)
    r1, r5, r10 = (recall_at_fpr(y, p, t) for t in (0.001, 0.005, 0.01))
    print(
        f"{tag:<28s} ROC-AUC {auc:.4f} | PR-AUC {ap:.4f} | "
        f"recall@FPR 0.1% {r1:.1%} · 0.5% {r5:.1%} · 1% {r10:.1%}"
    )
    return ap


def threshold_table(y, p, t_grid=(0.30, 0.50, 0.70, 0.90, 0.95)):
    print("\n=== 阈值决策表 ===")
    print(f"{'阈值':>6} {'拦截欺诈(召回)':>14} {'误杀正常':>10} {'抓中率(精确)':>12}")
    for t in t_grid:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        recall = tp / (tp + fn)
        fpr = fp / (fp + tn)
        prec = tp / (tp + fp) if (tp + fp) else 0
        print(f"{t:>6.2f} {recall:>13.1%} {fpr:>9.3%} {prec:>11.1%}")


def bootstrap_recall_ci(y, p, target=0.005, B=300, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if y[idx].sum() < 3:
            continue
        vals.append(recall_at_fpr(y[idx], p[idx], target))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return lo, hi


# ---------- 第 5 段：训练 ----------
def models():
    return [
        ("逻辑回归", LogisticRegression(max_iter=1000, class_weight="balanced")),
        (
            "随机森林",
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
        ),
        (
            "HistGBDT",
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=31,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]


def main():
    df = load_and_clean(DATA_PATH)
    df = add_features(df)
    train, test = split_time(df)

    base_feats = ["Amount", "hour"] + V_COLS
    v2_feats = base_feats + [
        "is_dup", "is_zero_amount", "log_amount",
        "hour_sin", "hour_cos", "day",
        "bucket_cnt", "bucket_amt", "v_abs_max", "v_l2",
    ]

    print("\n=== A. 时间切分 + 原始特征 ===")
    Xtr, Xte, ytr, yte = make_xy(train, test, base_feats)
    for name, model in models()[:2]:
        model.fit(Xtr, ytr)
        report(name + "（原特征）", yte, model.predict_proba(Xte)[:, 1])

    print("\n=== B. 时间切分 + v2 新特征 ===")
    Xtr2, Xte2, _, _ = make_xy(train, test, v2_feats)
    best = None
    for name, model in models():
        model.fit(Xtr2, ytr)
        proba = model.predict_proba(Xte2)[:, 1]
        ap = report(name + "（v2特征）", yte, proba)
        if best is None or ap > best[0]:
            best = (ap, name, proba)

    # 最佳模型做阈值表和 bootstrap 置信区间
    _, best_name, proba = best
    print(f"\n最佳模型（按 PR-AUC）: {best_name}")
    threshold_table(yte, proba)
    lo, hi = bootstrap_recall_ci(yte, proba, target=0.005)
    print(f"\n{best_name} recall@FPR0.5% 的 95% bootstrap 区间: [{lo:.1%}, {hi:.1%}]")
    print("\n对照 v1（随机切分、原特征）: 逻辑回归 ROC-AUC 0.9710 / PR-AUC 0.7009；随机森林 0.9376 / 0.8171")


if __name__ == "__main__":
    main()
