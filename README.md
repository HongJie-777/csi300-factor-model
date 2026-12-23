# 沪深 300 多因子选股

使用 PyTorch 对沪深 300 股票做日频截面排序。收盘后用当时可见的量价、财报、宏观数据和衍生特征打分，选取有效股票中排名前 10% 的股票，次日开盘等权调仓。基准为沪深 300 价格指数。

[模型代码](model/sequence.py) · [训练与损失](train/run.py) · [回测账户](eval/account.py) · [数据口径与局限](数据说明.md) · [论文综述](references/CSI300-papers.pdf) · [12 篇论文来源](references/README.md)

## 第一版基线

第一版对应 Git 标签 `v1.0.0`。四个独立分支分别使用 7、14、30、100 个交易日的窗口，按每个历史日可见的财报回看最多 9 个季度位置。模型通过字段注意力、量价与财报双向交互和 GRU 更新个股表示，再做同日跨股注意力、尺度融合和非线性评分。

| 环节 | 研究设置 |
|---|---|
| 训练 | 2021–2024 年，严格按时间顺序处理完整截面，默认每 5 个信号日更新一次 |
| 目标 | 将下一交易日开盘到再下一交易日开盘的复权收益映射到截面分位，使用 RankMSE。基线的换手惩罚系数为 0 |
| 验证 | 2025 年。按 RankIC、ICIR、扣费年化夏普和扣费年化超额的百分位等权选模 |
| 样本外 | 2026 年，冻结权重，模拟前 10% 组合与十组独立多头账户 |
| 对照 | 结构、损失、换手和时间切分共 28 组。每组仅跑一轮，与主模型第 1 轮比较 |

固定当前成分股回溯存在幸存者偏差。财报按披露日对齐，历史数值仍可能包含后续更正。重新拉取的股票池和数据可能与最初的快照不同。

## 代码和本地文件

| 路径 | 用途 |
|---|---|
| [scripts/](scripts/) | 拉取数据、核查披露、构造特征及调度实验 |
| [model/](model/) | 多尺度时序编码、跨股交互与评分 |
| [train/](train/) | 数据读取、输入视图、分块计算和训练 |
| [eval/](eval/) | 早停、验证、交易模拟、十组分层、归因和报告工具 |
| [references/](references/) | 文献综述和原始论文来源 |

`data/`、`output/`、`references/papers/` 仅保存在本机。公开仓库不包含数据快照、训练输入、模型权重、实验输出、Word 研究报告或第三方论文全文。`raw_v4`、`basic_v1`、`filings_v5` 分别标记原始面板、基础特征和财报修订审计的数据格式。模型版本由 Git 管理。

## 环境与快速检查

原实验使用 Python 3.12.12、PyTorch 2.6.0 和 CUDA 11.8。完整训练需要支持 BF16 的 CUDA 显卡。若已有 `minimind` 环境，先激活即可。新建环境时可按下列命令安装，其他 CUDA 版本请按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)选择对应发行包。

```powershell
conda create -n minimind python=3.12
conda activate minimind
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

在仓库根目录执行以下测试，无需下载市场数据或模型权重。

```powershell
python -B -m unittest -v eval.test_early eval.test_model.TestModel.test_rank eval.test_model.TestModel.test_causal eval.test_model.TestModel.test_permutation eval.test_model.TestModel.test_turn eval.test_model.TestModel.test_account eval.test_model.TestModel.test_limits scripts.test_basic.FormulaTests
```

## 生成数据与运行实验

在新的工作目录中准备数据。以下命令会访问第三方数据源，需遵守各自的使用条款。结束日期对应第一版研究快照。成分股取自采集时的名单，结束日期不会还原历史成分股。供应商接口、报表字段和网页结构变动时需要重新核查。

```powershell
conda activate minimind
python -B -m scripts.fetch_price_index --start 20200101 --end 20261218
python -B -m scripts.fetch_financials --stage statements
python -B -m scripts.fetch_financials --stage dividend
python -B -m scripts.fetch_disclosures
python -B -m scripts.pit_statements
python -B -m scripts.fetch_macro
python -B -m scripts.raw_panel_v4
python -B -m scripts.fetch_market_value
python -B -m scripts.build_basic
```

已有同口径面板时可以直接从 [输入构建](train/panel.py) 开始。以下命令会写入 `output/research/`。同一目录存在冻结记录时，[实验调度](scripts/study.py)会拒绝重复启动。

```powershell
python -B -m train.panel
python -B -m eval.audit --splits
python -B -m unittest -v eval.test_model eval.test_early
python -u -B -m scripts.study --early-stop --epochs 30 --screen 1
python -B -m eval.audit --gpu
```

[验证与回测](eval/study.py)记录选模结果并回放样本外账户，[分层程序](eval/deciles.py)按相同分数分成十组。主要结果位于本机 `output/research/` 下的 `selection.csv`、`decision.json`、`comparison.csv` 和 `holdout/`。报告脚本依赖额外的文档脚注工具和特定研究结果，训练与回测无需调用它。

## 后续实验

`main` 保留已验证的稳定版本。每次实验都从稳定版本创建独立分支，记录配置和验证结论后再决定是否合并。代码文件名保持稳定。下面的示例用独立工作目录隔离本地输出。

```powershell
git worktree add -b experiment/scale-fusion ../csi300-scale-fusion v1.0.0
```

新工作目录需要另行准备同一口径的 `data/`。Git 不会复制或回滚被忽略的数据、权重和回测文件。
