# 项目使用指南

[首页](../README.md) · [数据字段与五城输入清单](data.md)

本项目包含选车仿真、访问地点排名统计和车辆调度实验。第一次使用建议先运行合成样例。六条虚构行程即可验证选车和统计之间的文件接口，不需要真实订单、地图服务或 API 密钥。

## 运行示例

使用 Python 3.11，在仓库根目录执行以下命令。示例输出路径应当为空。重新运行时换一个输出文件名，以免覆盖旧结果。

```sh
python -m pip install -r requirements.txt
python tools/check_data.py
python -m unittest discover -s tests -v
python code/simulation/run_choice.py --mode empirical --trips examples/synthetic_trips.csv --ranks examples/synthetic_ranks.csv --output outputs/demo/simulation5.csv
python code/scaling.py --input outputs/demo/simulation5.csv --average-runs --output outputs/demo/visit_share.csv
```

第一张输出表应有 6 行、19 列，含 10 轮模拟车辆编号。第二张输出表给出每个目的地访问名次的平均访问份额。每个名次只对到达该名次的车辆取平均，各行相加未必等于 1。`scaling.py` 使用历史空间参考点和 1 公里网格，合成数据的数值只作接口检查。

## 选车策略和旧文件对照

| 新入口参数 | 旧仓库脚本 | 实验归档脚本 | 规则 |
|---|---|---|---|
| `random` | `simulation_random.py` | `simulation1.py` | 全车队随机抽取 |
| `spatial` | `simulation_random_spatial.py` | `simulation2.py` | 从起点附近随机抽取 |
| `newest` | `simulation_newest.py` | `simulation33.py` | 在使用次数最少的前十辆中随机抽取 |
| `top10` | `simulation_zipf.py` | `simulation44.py` | 按使用次数与闲置分钟数的乘积升序排列，从前十辆中随机抽取 |
| `empirical` | 本次新增到 `run_choice.py` | `simulation444.py` | 按同一分数排序，再根据观察到的排名频率抽样 |

`run_choice.py` 统一了文件接口与随机种子。`--seed` 默认为 42，`--repeats` 默认为 10。每轮按车辆首次出发点初始化，选中的车立即移动到终点。历史逻辑没有单独排除仍在骑行中的车辆。时间计算保留每月 30 天的近似，适用于原有短时间窗口。输出未选中车辆时保留空值。

`--radius` 指方形搜索窗的经纬度半宽，单位为度。它与 `--rank-column` 是独立参数。原归档中金华经验排名脚本使用 `rank_300` 及 0.0025° 半宽。新入口保留这两个默认值，跨城市比较时应按实验设置显式指定。经验排名按出现过的名次排序并累计频数，保留了旧代码跳过缺失名次的处理。新旧随机数实现不同，结果不保证逐车一致。

## 使用授权数据

假设预处理表位于仓库外的 `../private`。在 Windows 上建议为包含空格的路径加引号。下例读取金华的前 1,000 行，只用于测试输入与输出。限制行数会改变初始车队，正式实验需去掉 `--limit` 并核实参数。

```sh
python code/simulation/run_choice.py --mode empirical --trips ../private/jinhua-statistic.csv --ranks ../private/jinhua-rank-all.csv --rank-column rank_300 --radius 0.0025 --seed 42 --limit 1000 --output ../private/results/jinhua/simulation5.csv
```

- `scaling.py` 读取 `bikeid_com_t1` 至 `bikeid_com_t10`，可以使用十轮 `empirical` 或 `top10` 输出。为保留旧结果，默认沿用原计算，即每个名次仅保留第一次出现的值再除以十。`--average-runs` 启用十轮求和再除以十，缺失名次按零计算。
- 历史 `simulation_zipf.py` 默认读宁波表。原文件固定写入金华目录，当前分支改为根据输入文件名确定城市并拒绝覆盖。归档里既有的 `simulation4.csv` 应重新确认生成时使用的城市。
- 公开样例覆盖北京、上海、成都、西安、厦门。选车预处理表覆盖金华、丽水、宁波。调度脚本覆盖北京、上海、金华、丽水、宁波。三个集合的用途不同，公开样例无法直接代替完整实验输入。
- 五城调度脚本是历史笔记本导出代码，依赖本地的网格订单、城市边界和排名分布。请先按[输入清单](data.md)核对，另行安装 `requirements-legacy.txt` 中的依赖。旧脚本可能读写相对路径或调用外部服务，建议在单独目录按单元复核。

## 共享范围

公开仓库只需维护代码、合成测试用例、字段说明和可公开的统计结果。原始订单、逐行仿真、私有下载地址和凭据应保存在仓库之外。现有五城样例摘自源订单，扩大使用前需确认权限。`.gitignore` 只能帮助避免误加新文件，不会改变已跟踪文件或历史提交。
