# 互联网支付反欺诈案例（F 卡 / 反欺诈评分）

用真实数据（ULB 信用卡欺诈数据集）做二分类：判断一笔交易是不是欺诈。

- 数据：284,807 笔交易，492 笔欺诈（0.17%），极度不平衡
- 字段：`Time`、`V1-V28`（PCA 脱敏）、`Amount`、`Class`（1=欺诈）
- 两个脚本：
  - `fraud_detection.py`（v1 基线）：数据探查 → 特征工程（从 Time 造"小时"）→ 逻辑回归 / 随机森林 → 评估 → 阈值权衡
  - `fraud_detection_v2.py`（v2 优化版）：去重 + 按时间切分 + 10 个手工特征 + 多模型对比 + 低误杀区间指标 + bootstrap 置信区间

## 数据准备（首次运行前必须做，数据文件不入库）

`data/creditcard.csv` 约 144MB，超过 GitHub 单文件 100MB 限制，**未随仓库上传**。先下载再运行：

```bash
mkdir -p data
curl -L -o data/creditcard.csv "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
```

Windows PowerShell：

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -L -o data/creditcard.csv "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
```

下载后 `data/creditcard.csv` 应约 144MB、284,807 行数据（不含表头）。

## 运行

```bash
pip install -r requirements.txt
python fraud_detection.py        # v1 基线
python fraud_detection_v2.py     # v2 优化版
```

在 PyCharm 里：`File → Open` 选本文件夹 → 配置 Python 解释器 → 打开 `requirements.txt` 点 `Install requirements` → 右键脚本 `Run`。

## 目录结构

```
fraud_detection/
├── fraud_detection.py        v1 基线脚本
├── fraud_detection_v2.py     v2 优化版脚本
├── requirements.txt          依赖（pandas / numpy / scikit-learn）
├── .gitignore
├── README.md
└── data/
    └── creditcard.csv        需自行下载（144MB，未入库）
```

## 结果速览

### v1（随机分层切分 70/30）

| 模型 | ROC-AUC | PR-AUC |
|---|---|---|
| 逻辑回归 | 0.9710 | 0.7009 |
| 随机森林 | 0.9376 | 0.8171 |

全判"正常"的准确率 = 0.9983（准确率陷阱）。阈值 0.5 时召回约 87.8%、误杀约 2.24%、精确率约 6.4%；阈值 0.9 时召回 83.1%、误杀 0.38%、精确率 27.7%。

### v2（去重 + 按 Time 时间切分）

- 去重后 283,726 行、473 笔欺诈（0.1667%）；前 70% 训练（198,608 笔 / 366 欺诈），后 30% 测试（85,118 笔 / 107 欺诈）。
- 同一时间切分下，逻辑回归加 v2 特征：PR-AUC 0.7758 → 0.8027，recall@FPR 0.1% 从 80.4% → 81.3%；随机森林 PR-AUC 0.8083 → 0.8062（基本没动）；HistGBDT PR-AUC 0.7605。
- 最佳模型 recall@FPR 0.5% 的 95% bootstrap 区间约为 [76.7%, 91.1%]（测试集只有 107 笔欺诈，区间很宽，别过度解读小数点）。

## 看结果时注意的点

1. **准确率 99.8% 是假象**：全判"正常"就有这个数，意味着一个欺诈都没拦到。要看欺诈类的 recall、PR-AUC 和低误杀区间（recall@FPR 0.1%/0.5%）。
2. **模型对比不绝对**：v1 随机切分下逻辑回归 ROC-AUC 更高（0.971 vs 0.938），但随机森林 PR-AUC 更高（0.817 vs 0.701）——这份数据极度不平衡，PR-AUC 比 ROC-AUC 更诚实。
3. **阈值是业务旋钮**：降阈值多抓欺诈但多误伤好人，升阈值反之；阈值取决于漏一笔的损失和误拦一个人的成本对比。
4. **已知局限**：V1–V28 是 PCA 脱敏特征，没有业务含义（不能做成"收入每档加减几分"的评分卡）；v2 的 5 分钟窗口活跃度用的是全量交易统计，存在轻微未来信息；公开数据只有两天，时间漂移不明显，按时间切分的检验效果有限。

## 数据来源

ULB（比利时布鲁塞尔自由大学）信用卡欺诈数据集，2013 年 9 月欧洲持卡人真实脱敏交易。
官方镜像：https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
