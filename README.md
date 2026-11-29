# 五只 ETF 日频轮动 · Five-ETF Daily Rotation

用同一组每日预测，比较两种持仓规则。模型每月用扩展窗口训练一次 Ridge 回归，每天收盘预测五只场内 ETF 从次日开盘起的 5 日收益，再于次日开盘全仓持有一只 ETF 或持有现金。数据快照、训练代码、成交记录和核验程序均随仓库提供。

| 实验 | 次日持仓规则 | 年化收益 | 最大回撤幅度 | 年均双边换手 | 空仓天数 |
|---|---|---:|---:|---:|---:|
| [baseline](results/baseline/) | 最高合格预测超过 0.02% 就持仓 | 16.19% | 60.28% | 154.87 倍 | 3 |
| [ma20_cash](results/ma20_cash/) | 第一名还须收在自身 20 日均线上方，否则持有现金 | 13.52% | 34.89% | 102.42 倍 | 1,207 |

回测覆盖 **2014-01-02 至 2026-11-27**，共 3,137 个交易日。两版均按单边万一计佣，免最低收费，滑点为零，忽略现金分红。被动基准为五只 ETF 各投入 20% 后持有，年化收益 10.10%。一次全仓换仓约计 2 倍双边换手。

![原策略和 MA20 空仓策略的扣佣净值与回撤](results/comparison.png)

## 快速复现

在仓库根目录使用 Python 3.12。下列命令创建环境、安装固定版本依赖，用仓库中的数据训练一次模型并回测两版，最后从原始行情、模型评分及成交流水独立复核。

```powershell
git clone https://github.com/ericxuzhesheng/Five-ETF-Daily-Rotation.git
cd Five-ETF-Daily-Rotation
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe backtest.py
.\.venv\Scripts\python.exe verify.py
```

在 macOS 或 Linux，将上面的 `.\.venv\Scripts\python.exe` 换为 `.venv/bin/python`。激活环境后可以直接使用下列命令。

| 操作 | 命令 |
|---|---|
| 单独训练并回测原策略 | `python backtest.py --variant baseline` |
| 单独训练并回测 MA20 版 | `python backtest.py --variant ma20_cash` |
| 使用相同评分重跑两版并更新对比图 | `python backtest.py --variant both` |
| 复核已保存的两版结果 | `python verify.py` |
| 通过 AKShare 重新获取指定日期的快照 | `python download.py --end 2026-11-27` |

单版运行会更新共享评分和所选版本的结果。更换数据快照后请运行 `--variant both`，以便比较同一时段。安装完依赖后，训练、回测和核验均可离线运行。

## 数据与训练

| 纳斯达克100 | 黄金 | 沪深300 | 5 年期国债 | 创业板 |
|---|---|---|---|---|
| 513100 | 518880 | 510300 | 511010 | 159915 |

六个特征为动量、短期反转、趋势、RSI、乖离率及月初交易日。五个价格特征按 ETF 在当期训练样本内标准化。五只 ETF 共用 Ridge 斜率，各有独立截距。首次拟合在 2013-12-31 收盘完成，仅使用当时 5 日收益已兑现的 1,007 条样本。两版均使用买入前一交易日的 ATR(14)，在买入时固定 2 倍 ATR 止损和 3 倍 ATR 止盈，收盘触发、次日开盘执行。[数据来源、特征公式与成交细节](docs/methodology.md)

2015 年原策略每天满仓，7 次 ATR 止损后都于同一开盘换入了另一只 ETF。MA20 规则在原策略最大回撤的 72 个交易日中有 44 天收盘空仓。该规则是在观察到 2015 年回撤后提出的，两版业绩均为历史模拟。[2015 年评分、成交与回撤分析](docs/2015-drawdown.md)

## 目录与产物

| 路径 | 内容 |
|---|---|
| [data/](data/) | 未复权日线和境内交易日历 |
| [rotation/settings.py](rotation/settings.py) | 标的、上市日期、已知全天停牌、费率、门槛与回测起点 |
| [rotation/features.py](rotation/features.py) | 行情校验、特征、份额拆分和未来收益标签 |
| [rotation/model.py](rotation/model.py) | 月度扩展窗口训练与逐日评分 |
| [rotation/portfolio.py](rotation/portfolio.py) | 两版共用的成交、ATR、资金核算和绩效指标 |
| [results/shared/](results/shared/) | 每日预测 scores.csv 和月度训练边界 fits.csv |
| [results/baseline/](results/baseline/) · [results/ma20_cash/](results/ma20_cash/) | 各自的指标 summary.json、每日持仓与净值 nav.csv、逐笔成交 trades.csv |
| [verify.py](verify.py) | 独立重拟合 155 个月的 Ridge，逐日核对 MA20 判断，逐笔重建现金、份额、净值和换手 |
