# POI 补充实验接入记录

本目录在独立的 POI 数据流程中运行 SignalingTraj、CoST-Diff 及其可运行基线，不复用信令轨迹的预处理、隐私评估划分或实验结果。

## 数据选择与边界

选用 Marionette V1.0.0 的 Istanbul 24 小时签到序列。该包实际包含 `Istanbul_train.pkl`、`Istanbul_test.pkl`、POI 坐标、POI 类别、日内签到时间和星期条件；来源包未提供持久用户 ID、精确日历日期、时区或停留时长。`arrival_times` 是日内小时数，转换后为分钟。事件间隔只表示相邻签到的时间差。

官方代码以 Git 子模块固定在 `poi_baselines/upstream/Marionette`，版本为 V1.0.0。上游 `evaluations/preprocessing.py` 是面向下游推荐评测的数据转换，会跳过签到数不超过 1 的序列；轨迹生成预处理不调用该脚本。上游仓库未声明单独的软件许可证，因此项目只保存子模块引用，不复制其源码或签到数据到本仓库。拉取后执行 `git submodule update --init -- poi_baselines/upstream/Marionette` 获取上游文件。

将上游两个文件中的轨迹合并为样本池，再按固定随机种子进行轨迹级 80:20 划分；数据没有持久用户 ID，因此该划分单位是轨迹，不是用户。以本次数据池 11,949 条轨迹和默认种子 42 计，训练集为 9,559 条、测试集为 2,390 条。后续不施加地点频次、地理范围或轨迹长度过滤。两个预处理器使用相同划分和训练集 POI 索引、转移边；测试集中训练未见 POI 映射为 `-1`，不进入模型输入。SignalingTraj 的 VGAE 使用 POI 身份 one-hot（以可训练的节点身份表实现）和训练转移图；CoST-Diff 的 VGAE 另外使用标准化坐标、类别 one-hot、训练访问次数及 1 km 网格特征，并单独构造起点位置、星期、起始时刻和逐事件时段条件。两套嵌入分别拟合、保存，不共用权重。每次预处理会在 `manifest.json` 记录实际划分数和测试集未见 POI 数。

原始文件分别包含 7,160 和 4,789 条轨迹；合并后按上述规则重新划分。GeoGen `gw-sto` 也可获得，但按固定日窗切分后平均每个非空窗约 2.41/2.10 次签到，测试窗含训练未见地点事件约 27.1%；改用七日窗则要重定义 CoST-Diff 的日内时间条件。故共用实验选 Istanbul 日窗。窗口固定为 24 小时，不要求签到覆盖全天或每条轨迹的首末签到间隔为 24 小时。

Istanbul 包内没有独立 LICENSE 文件。实验输出和转换数据均不纳入 Git；再次分发原始数据前需核对数据提供方许可。

## 代码和任务适配

- `prepare_signaling_istanbul.py` 与 `prepare_costdiff_istanbul.py` 是两个独立入口，共用底层文件读取和 POI 索引逻辑，分别生成 `data/istanbul_daily/signaling` 与 `data/istanbul_daily/costdiff`。两者保留全部输入轨迹，不去重、不做长度筛选；各自输出 `poi_index_mapping.json`、`poi_transition_edges.csv`、`poi_arrays.npz`、`vgae.pt` 和 train/test JSONL。SignalingTraj 用 POI 身份与转移结构学习空间节点嵌入；CoST-Diff 使用独立的含空间／类别属性节点嵌入，并在记录中提供星期、工作日标记、事件时段、起始时刻和签到事件间隔。单签到记录保留参与 CoST-Diff 训练；由于它没有转移对和事件间隔，其对应的转移约束损失和时间间隔损失取零，不删除该记录。事件间隔不作为停留时长。
- `train_signaling.py` 调用第三章 SignalingTraj 扩散生成核心，输出 POI 访问序列。该核心不生成时间，本流程不伪造生成时间。
- `train_costdiff.py` 调用第四章 CoST-Diff 扩散核心。起点位置、起始分钟、星期和逐事件时段取自对应训练条件记录；条件来源索引随生成样本一并保存。模型的间隔量是签到事件间隔，不是停留时长。
- 第三章基线为 Markov、TimeGeo、MoveSim。TimeGeo 使用 SignalingTraj 仓库的 10 分钟时隙实现；连续未变化时隙合并为位置变化事件。本轮4条烟雾样本压缩后为1–3个位置事件，正式比较时应保留并报告这一输出特征，不强行补长。MoveSim 保留注意力生成器、时间嵌入、转移／空间矩阵和对抗训练；由于 Istanbul 训练轨迹中位长度为 5，POI 适配将判别器卷积核限制为 1–5，并用长度 5 的训练片段，改变了原实现的 48 步上下文尺度。MoveSim 生成的是位置序列；输出时间仅作为其时间条件采样，不能作为其时间生成结果报告。
- 第四章可运行基线为 Markov、TimeGeo、Hawkes、ERTPP、TrajSynVAE 和 MIRAGE。Hawkes 为本分支独立实现，结果应标为对应实现，不称官方代码复现。Istanbul 无持久用户 ID，TrajSynVAE 的烟雾验证将所有记录放在一个共享 cohort token 下，未检验用户偏好差异；MIRAGE 使用训练轨迹索引作为序列条件。
- 第四章另有三种明确标注的 POI 适配：`run_rmtpp_poi.py` 依照仓库 RMTPP 的时点过程似然在 PyTorch 中训练并增加生成采样；它不是原 TensorFlow 实现的复现实验。`run_diff_rntraj_poi.py` 保留仓库扩散去噪网络并将道路段替换为训练集 POI 转移图，仅生成空间序列，对齐表4.2中 Diff-RNTraj 不报告时间指标的口径。`run_cola_poi.py` 使用仓库 Transformer 做单城 POI 序列建模，不包含 COLA 的跨城元学习机制，也仅生成空间序列。三项结果按适配方法报告，不称为原论文设置的复现。

## 环境

当前验证环境：Python 3.10.9、PyTorch 2.2.2、NumPy 1.26.4，CPU。当前环境没有 CUDA、TensorFlow 或 `torch_geometric`。生成数据、模型权重与运行目录被忽略，不会提交到仓库。

## 可复现实跑命令

分别准备两套数据（`--source` 指向本地 Marionette V1.0.0 `data/Istanbul` 目录或 ZIP）：

```bash
git submodule update --init -- poi_baselines/upstream/Marionette
python poi_experiments/prepare_signaling_istanbul.py \
  --source poi_baselines/upstream/Marionette/data/Istanbul \
  --trust-pickle-source \
  --split-seed 42 --train-fraction 0.8 \
  --vgae-epochs 10 --embedding-dim 64 \
  --output poi_experiments/data/istanbul_daily/signaling
python poi_experiments/prepare_costdiff_istanbul.py \
  --source poi_baselines/upstream/Marionette/data/Istanbul \
  --trust-pickle-source \
  --split-seed 42 --train-fraction 0.8 \
  --vgae-epochs 10 --embedding-dim 64 \
  --output poi_experiments/data/istanbul_daily/costdiff
```

两个主模型的最小烟雾训练和生成：

```bash
python poi_experiments/train_signaling.py --data poi_experiments/data/istanbul_daily/signaling --epochs 1 --batch-size 4 --max-train 8 --generate 4 --diffusion-steps 4 --device cpu
python poi_experiments/train_costdiff.py --data poi_experiments/data/istanbul_daily/costdiff --epochs 1 --batch-size 2 --max-train 4 --generate 2 --diffusion-steps 4 --device cpu
```

第三章基线：

```bash
python poi_experiments/run_classic_baseline.py --chapter 3 --baseline markov --generate 4
python poi_experiments/run_classic_baseline.py --chapter 3 --baseline timegeo --generate 4
python poi_experiments/run_movesim.py --epochs 1 --batch-size 2 --max-batches 2 --generate 3 --window 5 --device cpu
```

第四章可运行基线：

```bash
python poi_experiments/run_classic_baseline.py --chapter 4 --baseline markov --generate 4
python poi_experiments/run_classic_baseline.py --chapter 4 --baseline timegeo --generate 4
python poi_experiments/run_classic_baseline.py --chapter 4 --baseline hawkes --generate 4
python poi_experiments/run_ertpp.py --epochs 1 --batch-size 4 --max-train 16 --generate 3 --device cpu
python poi_experiments/run_trajsynvae.py --epochs 1 --batch-size 4 --max-train 4 --generate 2 --latent-size 8 --device cpu
python poi_experiments/run_mirage.py --epochs 1 --vae-epochs 1 --batch-size 4 --max-train 8 --generate 2 --device cpu
```

以上命令是接口烟雾验证，不是论文正式训练。主模型的 `--max-train 0`、ERTPP／TrajSynVAE／MIRAGE 的 `--max-train 0` 表示使用全部训练记录；MoveSim 需根据算力提高 `--max-batches`，并对 5 步上下文适配作单独说明。正式实验前还应统一随机种子、训练轮数、输出样本数和效用／隐私评估设置，并另行验证 OOV 测试轨迹的指标处理规则。

## 双 GPU 服务器运行

先在 CPU 上分别准备数据，避免两套 VGAE 预处理占用训练卡：

```bash
git submodule update --init -- poi_baselines/upstream/Marionette
python poi_experiments/prepare_signaling_istanbul.py \
  --source poi_baselines/upstream/Marionette/data/Istanbul \
  --trust-pickle-source --split-seed 42 --train-fraction 0.8 \
  --vgae-epochs 10 --embedding-dim 64 --device cpu \
  --output poi_experiments/data/istanbul_daily/signaling
python poi_experiments/prepare_costdiff_istanbul.py \
  --source poi_baselines/upstream/Marionette/data/Istanbul \
  --trust-pickle-source --split-seed 42 --train-fraction 0.8 \
  --vgae-epochs 10 --embedding-dim 64 --device cpu \
  --output poi_experiments/data/istanbul_daily/costdiff
```

GPU 0 终端运行 SignalingTraj 与 MoveSim。`CUDA_VISIBLE_DEVICES=0` 后，物理 GPU 0 在进程内编号为 `cuda:0`：

```bash
export CUDA_VISIBLE_DEVICES=0
python poi_experiments/train_signaling.py --data poi_experiments/data/istanbul_daily/signaling --epochs 1 --batch-size 4 --max-train 8 --generate 4 --diffusion-steps 4 --device cuda:0
python poi_experiments/run_movesim.py --epochs 1 --batch-size 2 --max-batches 2 --generate 3 --window 5 --device cuda:0
```

GPU 1 终端运行 CoST-Diff、ERTPP、TrajSynVAE 和 MIRAGE。单卡可见时物理 GPU 1 同样映射为进程内的 `cuda:0`：

```bash
export CUDA_VISIBLE_DEVICES=1
python poi_experiments/train_costdiff.py --data poi_experiments/data/istanbul_daily/costdiff --epochs 1 --batch-size 2 --max-train 4 --generate 2 --diffusion-steps 4 --device cuda:0
python poi_experiments/run_ertpp.py --epochs 1 --batch-size 4 --max-train 16 --generate 3 --device cuda:0
python poi_experiments/run_trajsynvae.py --epochs 1 --batch-size 4 --max-train 4 --generate 2 --latent-size 8 --device cuda:0
python poi_experiments/run_mirage.py --epochs 1 --vae-epochs 1 --batch-size 4 --max-train 8 --generate 2 --device cuda:0
```

Markov、TimeGeo 和 Hawkes 是本适配中的 NumPy 统计模型，不使用 GPU；它们可在任一终端运行，但计算仍在 CPU。若不设置 `CUDA_VISIBLE_DEVICES`，可直接向主模型和深度基线传入 `--device cuda:0` 或 `--device cuda:1`。本机验证环境没有 CUDA，以上 GPU 分配命令尚未在双卡硬件上实跑；已验证的是相同脚本的 CPU 训练／生成路径。

## 当前实跑记录

各成功运行的 `run.json`、`training.json`、生成 JSONL 和权重保存在 `poi_experiments/runs/`，数据和输出目录已由 `.gitignore` 排除。成功运行均检查了生成 POI 是否在训练词表、时间是否位于 24 小时窗内、轨迹与时间长度是否一致。

## 统一训练、生成与指标入口

`run_poi_suite.py` 会按章节选择相应的数据目录：第3章使用 `data/istanbul_daily/signaling`，第4章使用 `data/istanbul_daily/costdiff`。每个方法完成拟合／训练和生成后，分别计算论文对应的生成质量指标与隐私风险指标，两类结果写入独立目录和 CSV。套件状态写入 `summary.json`。失败的方法会记录失败原因，其他方法仍继续执行。手动指定 `--data` 时，应传入该章节对应的目录。

第4章运行 Diff-RNTraj 或 COLA 前，需初始化对应的上游代码子模块。若未初始化，统一入口会在启动训练前报告缺少的源码和对应命令：

```bash
git submodule update --init --recursive -- CoST-Diff_exp/baselines/diff_rntraj CoST-Diff_exp/baselines/cola
```

生成质量结果按章节写入 `SignalingTraj_exp/SignalingTraj/results/metric_result.csv` 或 `CoST-Diff_exp/CoST-Diff/results/metric_result.csv`。汇总 CSV 只保留“模型/方法”列和该章的指标列：第三章为 DailyLoc、G-rank、I-rank、Arealoc；第四章为 DailyLoc、G-rank、Areacode、Duration、Move、Stay。每次运行会更新该模型／方法的一行，详细运行信息仍保存在各次运行目录的 `utility_evaluation/metrics.json` 和 `metrics.csv`。

隐私评估复用 `privacy_eval` 中的成员推断、近重复、时间暴露评估函数和 `summarize_privacy_tables.py` 汇总格式。POI 适配器只负责读取 POI 轨迹及条件来源，并把结果转成既有汇总器可识别的报告结构。结果写入原有位置：`SignalingTraj_exp/SignalingTraj_privacy_table.csv` 和 `CoST-Diff_exp/CoST-Diff_privacy_table.csv`；POI 数据作为 `Marionette Istanbul` 分组追加到既有运营商分组中。每次评估的完整隐私指标仍保存在运行目录的 `privacy_evaluation/metrics.json` 和 `metrics.csv`。生成质量与隐私风险分别汇总，不合并成一个分数。

本地 CPU 小规模测试：

```bash
python poi_experiments/run_poi_suite.py --chapter 3 --profile smoke --device cpu
python poi_experiments/run_poi_suite.py --chapter 4 --profile smoke --device cpu
```

双 GPU 服务器小规模测试：

```bash
# GPU 0：SignalingTraj、Markov、MoveSim、TimeGeo
CUDA_VISIBLE_DEVICES=0 python poi_experiments/run_poi_suite.py --chapter 3 --profile smoke --device cuda:0

# GPU 1：CoST-Diff、ERTPP、TrajSynVAE、MIRAGE、Markov、TimeGeo、Hawkes
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_poi_suite.py --chapter 4 --profile smoke --device cuda:0
```

其中 Markov、TimeGeo、Hawkes 为 CPU 统计模型，但由相同套件调用。主模型和深度基线使用所选 GPU。`--device cuda:0` 指当前进程可见设备中的 0 号卡；设置 `CUDA_VISIBLE_DEVICES=1` 后，它对应物理 GPU 1。

正式全量运行入口在烟雾测试通过后使用。它默认生成与测试集等量的轨迹，并要求显式给出训练轮数；本命令示例中的轮数需按最终实验设置确认：

```bash
CUDA_VISIBLE_DEVICES=0 python poi_experiments/run_poi_suite.py --chapter 3 --profile full --epochs 25 --batch-size 64 --device cuda:0
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_poi_suite.py --chapter 4 --profile full --epochs 25 --batch-size 64 --device cuda:0
```

若只需运行某些方法，可添加 `--methods signaling markov`（第三章）或 `--methods costdiff ertpp`（第四章）。所有结果都写入 `poi_experiments/runs/suite_*`，每个模型的生成物及指标位于其独立运行子目录。`--list` 可查看当前分支适用方法和未适配方法及原因。

## 生成结果和指标适配

所有适配器写出相同的 POI 事件记录：`poi_indices` 是训练集词表中的连续索引，`original_poi_ids` 是原始 POI ID；可用时，`arrival_minutes` 是 24 小时窗口起点后的分钟数，`inter_event_gaps_minutes` 是相邻签到事件的间隔。事件间隔不代表停留时长。

`evaluate_poi_quality.py` 计算第三章的 DailyLoc、G-rank、I-rank、Arealoc，以及第四章的 DailyLoc、G-rank、Areacode、Duration、Move、Stay。Istanbul没有持久用户ID，因此I-rank按轨迹记录计算；空间区域指标使用由POI坐标构造的1 km网格。第四章三项时间指标沿用CoST-Diff评价实现：每个事件的Duration由下一次到达时间减去当前到达时间得到，轨迹末事件Duration记为0；Move按10分钟时隙统计到达时刻分布并计算JSD；Stay按到达时刻所属的10分钟时隙，比较平均Duration并计算MSE。该Duration是CoST-Diff评价中的事件间隔口径。COLA和Diff-RNTraj不生成时间，故三项时间指标均为N/A，其空间指标仍正常计算。越过24小时边界时，保留边界内事件，并同步截断对应的POI后缀，不压缩签到间隔。真实参照使用留出测试集，含训练词表外POI的测试轨迹不参与计算。

`evaluate_poi_release.py` 独立计算精确重复、成员推断、空间近重复、稀有转移、时间暴露和条件来源关联。时间暴露仅在方法生成模型时间时计算；条件来源关联仅在输出保留实际条件轨迹索引时计算。

SignalingTraj 只生成地点序列，因此其时间暴露为不适用。MoveSim 的 POI 适配器从训练数据抽样时间作为生成器输入条件，不把它当作模型生成的时间，因此时间暴露也为不适用。无条件基线没有真实条件来源配对，条件来源关联为不适用。MIA ROC-AUC 由训练成员和留出非成员的分数共同计算，不单独归属于留出集。

## POI 实验环境与基线状态

本机已验证的共用环境为 Python 3.10.9、NumPy 1.26.4、PyTorch 2.2.2。GPU 服务器需按已安装 CUDA 版本从 PyTorch 官方渠道安装对应的 2.2.2 wheel，再安装 `requirements-poi-runtime.txt`。各适配方法依赖如下：

Marionette 数据包使用 Python pickle 序列化。预处理器要求显式传入 `--trust-pickle-source`；只对从数据提供方取得并已核实来源的压缩包或解压目录使用该选项。

| 方法 | 主要运行依赖 | 执行设备 |
| --- | --- | --- |
| SignalingTraj、CoST-Diff | PyTorch 2.2.2、NumPy | GPU |
| MoveSim、ERTPP、TrajSynVAE、MIRAGE | PyTorch 2.2.2、NumPy；TrajSynVAE 另需 pandas、matplotlib、tqdm；MoveSim 需 SciPy | GPU |
| Markov、TimeGeo、Hawkes | NumPy | CPU |
| POI 预处理与统一指标 | PyTorch、NumPy；指标脚本只需要 NumPy | 预处理可 CPU；指标建议 CPU |

当前已接入第三章 SignalingTraj、Markov、MoveSim、TimeGeo，以及第四章 CoST-Diff、ERTPP、TrajSynVAE、MIRAGE、Markov、TimeGeo、Hawkes、RMTPP（PyTorch采样适配）、Diff-RNTraj（POI图空间生成适配）和COLA（单城空间序列适配）。Diff-RNTraj未使用道路段和道路专属约束，COLA不进行跨城元学习；两者不生成时间。运行报告及论文分析应使用这些适配名称与边界。

服务器环境检查和逐方法小规模训练／生成／指标计算尚需在拉取本提交后执行。本 README 中的正式运行命令是后续运行入口，不代表全量实验已经完成。

## POI 消融、分布图与超参数分析

`run_poi_ablation.py` 按论文 3.5.2 和 4.5.2 的组件设置逐个训练、生成并计算对应章节的生成质量指标。它不运行隐私攻击，也不会更新正式 `metric_result.csv`。逐次日志、检查点和原始生成序列写入 `poi_experiments/runs/ablation_*/`；便于下载的指标CSV和汇总JSON写入对应章节的 `results/` 目录。完整档使用论文设定的章节参数：第三章扩散步数默认500，第四章使用10层RDCL和800个扩散步；smoke档使用较小参数验证接口。

第三章包含完整模型、直接 POI one-hot（移除 VGAE）、移除转移约束、Node2Vec 替换 VGAE 四项。第四章包含完整模型、Node2Vec 替换 VGAE、LSTM 替换 RDCL、Transformer 替换 RDCL、移除上下文编码、移除空间频率 KL 项六项。LSTM/Transformer 消融会接收与完整模型相同的扩散步和上下文条件。

在服务器激活 `st_new` 并完成依赖安装后，先用 smoke 档检查：

```bash
CUDA_VISIBLE_DEVICES=0 python poi_experiments/run_poi_ablation.py --chapter 3 --profile smoke --device cuda:0
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_poi_ablation.py --chapter 4 --profile smoke --device cuda:0
```

小规模通过后运行完整 POI 消融：

```bash
CUDA_VISIBLE_DEVICES=0 python poi_experiments/run_poi_ablation.py --chapter 3 --profile full --epochs 25 --batch-size 64 --max-train 0 --device cuda:0
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_poi_ablation.py --chapter 4 --profile full --epochs 25 --batch-size 64 --max-train 0 --device cuda:0
```

第四章的分布图与超参数敏感性单独运行。超参数脚本分别改变一个参数，并固定另一个为论文基准值 `R=10,T=800`；完整档考察 `R={6,8,10,12,15}` 与 `T={300,500,800,1000}`，去重后共训练和生成8组模型。结果曲线按图4.9的字体、双纵轴、绿圆/红三角、图例和网格样式绘制。由于伊斯坦布尔是一个新增数据集，图采用上下两幅子图展示RDCL层数和扩散步数，不复用论文中三个运营商数据集的SP0/SP1/SP2标签。

```bash
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_costdiff_hyperparams.py --profile smoke --device cuda:0
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_costdiff_hyperparams.py --profile full --device cuda:0
python poi_experiments/plot_poi_distributions.py --data poi_experiments/data/istanbul_daily/costdiff --run-dir <CoST-Diff生成run目录>
```

若只需绘制真实测试集、CoST-Diff、MIRAGE和ERTPP的空间热力图及小时分布，不需要完整十方法套件摘要。脚本会从各模型的独立运行目录中选择与当前训练／测试规模相符的完整生成结果，空间图按论文第四章的四宫格形式呈现，小时图比较真实测试集和三种生成结果。

```bash
python poi_experiments/plot_poi_selected_visualizations.py \
  --data poi_experiments/data/istanbul_daily/costdiff \
  --runs-dir poi_experiments/runs \
  --output-dir CoST-Diff_exp/CoST-Diff/results
```

首次运行前在当前环境安装绘图依赖和Chromium。服务器系统为Ubuntu 18.04，Playwright从1.42开始不再支持该系统，因此使用仍支持旧系统浏览器构建的1.41.2；不要升级到最新版Playwright。

```bash
python -m pip install -r poi_experiments/requirements-poi-visualization.txt
python -m playwright install chromium
```

空间图直接沿用压缩包中`paper_work/vis_traj/real_data/vis_traj.py`的Folium热力图流程：将相同POI坐标（保留5位小数）聚合为访问次数，按共同的第99百分位上限裁剪显示权重，再作0.6次幂拉伸并使用相同渐变色。由于Istanbul数据是离散POI签到，图中不使用运营商ROI、基站网格、基站参照点或点数截断；四个面板的共同视窗仅根据真实测试轨迹坐标的第2至第98百分位确定，并在四边留2%边距，再将同一视窗用于CoST-Diff、MIRAGE和ERTPP。少数边缘点可能不在画面内，但原轨迹数据和评估不受影响。热力核半径与模糊范围沿用原图参数14和12像素。底图采用OpenStreetMap，并保留署名。空间结果同时保存为可交互HTML和单页PDF；PDF由浏览器在确认可见底图瓦片加载后截图，再以约360 dpi置入A4横向页面，避免浏览器打印时丢失地图瓦片。小时分布图按截图形式比较真实测试轨迹与CoST-Diff生成轨迹，使用归一化小时点数的蓝橙并列柱，并保存为内嵌矢量SVG的HTML和矢量PDF，不再输出PNG。

小时图以各自数据集的轨迹点总数归一化，统计0至23时各小时点数占比；它只比较真实测试集和CoST-Diff生成结果，图例、坐标轴、颜色、并列柱与`(c) SP3`子图标注按用户提供的第四章样图设置。输出包括`poi_istanbul_ch4_spatial_heatmaps_selected.pdf`、可交互的`poi_istanbul_ch4_spatial_heatmaps_selected.html`、`poi_istanbul_ch4_hourly_distribution_selected.pdf`、内嵌矢量图的`poi_istanbul_ch4_hourly_distribution_selected.html`和`poi_istanbul_ch4_selected_visualizations_summary.json`；单图地图HTML保存在`poi_istanbul_spatial_maps/`子目录。

消融指标、超参数指标和图分别写入 `poi_istanbul_ch3_ablation_<profile>.csv`、`poi_istanbul_ch4_ablation_<profile>.csv`、`poi_istanbul_ch4_hyperparameters_<profile>.csv` 及其汇总JSON和PNG文件。

新上传的 `paper_work (1).zip` 中，`downstream/signalingtraj/downstream_task.ipynb` 将全部生成轨迹与不同数量的真实轨迹合并训练；`downstream/real_data/downstream_task.ipynb` 则提供只用相同比例真实轨迹训练的对照。POI版适配器按该设计比较合成增广与真实数据基线，使用本项目训练集派生固定验证集，测试集保持独立；POI词表只取训练集，未知POI输入映射到UNK且未知目标不计分。指标是下一地点预测Top-1、Top-5和Top-10准确率。对某个CoST-Diff或基线生成结果运行：

```bash
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_poi_downstream.py \
  --data poi_experiments/data/istanbul_daily/costdiff \
  --run-dir <CoST-Diff或基线生成run目录> --profile full --device cuda:0
```

结果写入该生成目录下的 `downstream/next_poi_metrics.csv`、`next_poi_accuracy.png` 和 `summary.json`。该压缩包未包含超参数分析实现，因此 `run_costdiff_hyperparams.py` 按论文参数表和图4.9重新实现；完整超参数或下游结果需在已有 `costdiff` 数据目录的GPU服务器上运行。本机当前没有PyTorch或对应的80:20数据目录，尚不能报告正式模型训练结果。

## 按论文章节运行伊斯坦布尔补充实验

`run_poi_chapter_experiments.py` 是两个章节的统一入口。第三章运行论文3.5.2中的完整模型和三个消融变体；第四章运行论文4.5.2中的完整模型和五个消融变体、RDCL层数与扩散步数敏感性、十种论文对比方法的下一POI预测，以及空间热力图、小时分布图和代表性轨迹图。第四章会复用同一数据目录下已有的完整十方法生成结果；没有完整结果时才训练生成一次，并只计算生成质量指标，不额外重跑隐私攻击。

在服务器 `st_new` 中按下面两条命令分别启动；两条命令可在不同终端同时运行，逻辑GPU 0会分别映射到物理GPU 0和物理GPU 1：

```bash
CUDA_VISIBLE_DEVICES=0 python poi_experiments/run_poi_chapter_experiments.py --chapter 3 --profile full --epochs 25 --batch-size 64 --device cuda:0
CUDA_VISIBLE_DEVICES=1 python poi_experiments/run_poi_chapter_experiments.py --chapter 4 --profile full --epochs 25 --batch-size 64 --device cuda:0
```

两章的新增CSV、图片和汇总JSON分别集中在 `SignalingTraj_exp/SignalingTraj/results/` 与 `CoST-Diff_exp/CoST-Diff/results/`。第4章结果包括 `poi_istanbul_ch4_ablation_full.csv`、`poi_istanbul_ch4_hyperparameters_full.csv`、`poi_istanbul_ch4_downstream_full.csv`、下游准确率热力图、三类轨迹可视化图及总汇总JSON；已有的 `metric_result.csv` 保持为生成质量总表。训练日志、检查点和原始生成序列仍保存在 `poi_experiments/runs/`，中央 `results/` 目录保存可直接审阅和下载的汇总结果与图片。
