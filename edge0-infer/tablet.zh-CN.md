# v0.3.14 平板单会话推理与实测

## 长文预填充和复读检测

解压[通用 ARM64 包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/download/v0.3.14/edge0-gsq-linux-aarch64.tar.gz)，在已有 Debian 环境进入包目录。将 `MODEL` 指向已组装的模型。使用 Q8_0 PLE 时指向转换后的目录。首次使用 W4 先运行 `bash tablet.sh pack-w4`。可沿用 v0.3.12 或 v0.3.13 生成的同模型 W4 文件。

| 目的 | 直接运行 |
|---|---|
| 校验分块点积、反量化和尾块 | `bash tablet.sh panel-check` |
| 本地题库的 A001、B001 合并为一次请求 | `bash tablet.sh full-long --rapid --bank /storage/testbank.jsonl --max-tokens 1536` |
| 同一份材料，完整 8 专家 W4 | `bash tablet.sh full-long --w4 --bank /storage/testbank.jsonl --max-tokens 1536` |
| 再加第三份材料 | `bash tablet.sh full-long --rapid --bank /storage/testbank.jsonl --cases A001 B001 C001 --max-tokens 1024` |
| 读取自己的 UTF-8 文本和任务 | `bash tablet.sh full-long --rapid --prompt-file /storage/long.txt` |
| 使用旧预填充做对照 | `bash tablet.sh full-long --rapid --no-panel --prompt-file /storage/long.txt` |
| 拆分算子耗时 | `bash tablet.sh full-long --rapid --op-profile --prompt-file /storage/long.txt` |

`--bank` 也接受本地导出题目目录。脚本保留材料、替换原子题为联合评审任务。不同数量材料的任务要求有区别。比较速度和质量时保持输入、输出上限和模式一致。每次调用启动独立进程，禁用跨请求前缀复用。使用真实结束符，不忽略 EOS，不加重复惩罚。默认上限 768 个 token。触及上限会提示检查漏答。生成 ID 单独写入本机 stderr 日志，避免保存全部 logits。原文、日志和答案均可能包含敏感数据，不要上传。

### 如何读 long.csv

* `input_tokens / prefill_s` 是预填充吞吐。首词前计时不含模型加载。解码吞吐按生成后续词的全部时间计算，和短测预热后计时口径不同。`stop=length` 表示达到输出上限，`end_of_generation` 表示自然结束。请同时检查 answer.txt 的内容和完整性。
* 文字采用 Unicode NFKC，忽略大小写、标点和空白，保留字母、汉字和数字。`rep12` 统计输出内滑动的连续 12 字窗口，首次之后再次出现的次数除以全部窗口数。另有 4 字和 32 字对照。`token_rep4` 对实际生成的 token ID 做相同统计，排除末尾结束符。窗口不足时留空。
* `loop_rate` 检查长度 1～128 字的片段连续重复至少三次，且整段至少 24 字。首次出现不算复读，后续重复位置按并集计数，再除以输出总字数。`loop_hit` 是该条是否命中，`longest_loop` 是含首份的最长连续循环长度。`duplicate_sentences` 为长度至少 12 字的重复整句数。
* 同一个术语或表格标题会提高短窗口重复率。零连续循环仅表示在已生成范围内未触发该规则。语义绕圈、换说法重复、事实错误和漏答仍需看原文。不要把一个样本的重复字符占比当成整套题的异常样本比例。

### 预填充变化

ARM64 的批量路径让多个位置共享展开后的 IQ 专家矩阵，分块处理 IQ、Q4_K、Q5_K 和 Q8_0 稠密投影，按通道并行拼接卷积历史。批量不足时回退。保留输入阶段全部 8 个专家和权重格式。累加顺序不同，浮点舍入可能改变路由和后续文本。原有单步解码选项不变。`--w4`、`--rapid` 和 `full-long` 默认打开批量路径，`--no-panel` 关闭。与原始 F16 自动对照时参考组始终关闭。

## 先选模式

默认模型目录是 `/storage/models/gsq`。也可在下列运行命令中加 `--model` 指定其他模型目录。

| 需求 | 命令 | 解码行为 |
|---|---|---|
| 原始稠密矩阵 | `bash tablet.sh full-run` | 每层执行 8 个专家，全维投影。若要原始 PLE，请指向 F16 目录 |
| 保留专家数和全维打分 | `bash tablet.sh full-run --w4` | 每层执行 8 个，路由 F32，稠密投影 W4 |
| 优先速度，允许质量变化 | `bash tablet.sh full-run --rapid` | Q8 路由，执行 2～4 个，词表近似打分 |
| 快速测速 / 三轮中位数 | `bash tablet.sh full --rapid --runs 1` / `bash tablet.sh full --rapid` | 每轮输入 627，预热 10 步，计时 100 步 |
| 图和路由正确性 | `bash tablet.sh full-check --rapid` | 分段与复用图对比全部输出分数、选中和执行的专家 |
| 线程等待与算子 | `bash tablet.sh full-profile --rapid --perf` | 系统 perf 不可用时继续内置采样 |
| 关闭词表粗筛和路由量化 | `bash tablet.sh full --rapid --no-screen --f32-router --runs 1` | 仍执行 2～4 个专家，可以分别关掉两项 |
| 恢复旧状态写回 | `bash tablet.sh full --w4 --no-delta --runs 1` | 与 W4 原位更新对比 |
| 与 F16 比较首选词 | `bash tablet.sh full-quality --rapid --reference /storage/models/gsq` | 使用原版前缀，另存自由生成 |
| 对照两道子题 | `bash tablet.sh full-bank --rapid --reference /storage/models/gsq --bank /storage/testbank.jsonl --cases A001 B001` | 按下文量表复核两组回答 |

对照两行命令假定 `MODEL` 指向 Q8_0 目录且与原版共用同一主权重。参考组自动关闭 W4 和相关近似。结果目录含原文，请保存在本机。正式测速不带 profiler，先看 answer.txt 是否连贯。预填充另记，不能将解码吞吐当作整次请求速度。

**精度代价**　v0.3.13 在骁龙 8 至尊版、Q8_0 PLE 下三轮短测解码中位数 20.02 tok/s。长输入与专业问答请优先对照完整专家模式。平板数字不能推算双 N2 吞吐。

* 两种 W4 模式都按行原位更新单步递归状态，省去每步约 60 MiB 的中间状态复制。预填充沿用原图。PLE 仍按实际 token 查表。
* rapid 在每层对 256 个路由分数选前 8 个，保留原来的八项归一化分母。按从 0 开始的层号，0、1、2、39 层执行 4 个，4～34 的偶数层执行 2 个，其他层执行 3 个。选用的路由权重乘 1.08，40 层合计执行 108 个路由专家，原版为 320 个。共享专家保留。路由权重按 32 个元素一组量化成 8 位，不使用预测头。
* 词表粗筛给全部 248,320 项计算前 512 维，每 8 个词一组，每 256 组按最高分选前 1/16（含并列），对入选组重算全部 2,048 维。未入选组保留粗分，可能改变候选顺序。此模式适用于贪心解码，不能据此评估原模型概率。粗筛和路由缓存总计约 94 MB，记入内存账本。
* 若更看重输出质量，可去掉 `--rapid` 改用 `--w4` 或不加这两个选项。开关仅作用于本次推理。所有模型文件均可保留。

## W4 稠密投影与 v0.3.12 参考结果

目标是平板单会话 20 tok/s，即每步 50 毫秒。开发构建在骁龙 8 至尊版上用 Q8_0 PLE 和 W4 稠密投影测得单轮 13.56 tok/s，预填充 44.21 秒，未达标。实际吞吐随缓存、温控和输入变化。双 N2 另测。

先解压通用 aarch64 发行包，进入包目录，使用有 DOTPROD 和 FP16 的 Linux ARM64 CPU。沿用下文准备的 PLE 目录。模型为默认路径时直接运行表中命令，其他路径可设置环境变量 `MODEL` 或加 `--model`。需要 8 核、16 GB 内存的设备、可写的临时目录及约 1.5 GB 额外磁盘空间。Q8_0 PLE 另占约 21.76 GB。

| 操作 | 现成入口 |
|---|---|
| 首次生成稠密 W4 文件 | `bash tablet.sh pack-w4` |
| W4 点积与标量计算的 2,560 行对照 | `bash tablet.sh w4-check` |
| 内存顺序读取及整数点积带宽，固定 CPU 0 至 7 | `bash tablet.sh bandwidth` |
| 真实对话 | `bash tablet.sh full-run --w4` |
| 627 输入，预热 10 步，计时 100 步 | `bash tablet.sh full --w4 --runs 1` |
| 分段与复用图的全量 logits 和路由核对 | `bash tablet.sh full-check --w4` |
| 算子、线程、同步、可用时采集 perf | `bash tablet.sh full-profile --w4 --perf` |
| 相同前缀，原始 F16 与 Q8_0 加 W4 | `bash tablet.sh full-quality --w4 --model /storage/models/gsq-ple-q8 --reference /storage/models/gsq` |
| 本地题库快速对照 | `bash tablet.sh full-bank --w4 --model /storage/models/gsq-ple-q8 --reference /storage/models/gsq --bank /storage/testbank.jsonl --cases A001 B001` |

如选择 Q8_0 PLE，准备和运行时都要指定同一个模型目录。新文件默认在该目录旁边，名字为目录名加 `-dense.w4`。自定义时，生成用 `--dest`，运行用 `--w4-file`。已有文件不会覆盖。文件表头核对清单中的主模型标识、偏移、大小和矩阵形状，不验证整个文件内容。请使用本机原始 GGUF 生成。去掉 W4 选项即可回到原来的稠密矩阵。

W4 只用于单步解码。预填充仍使用原格式。连续 32 个权重共用一个浮点缩放系数，8 个输出行交错存储，激活动态量化成 8 位后做 NEON 整数点积。词表投影也作近似，仍计算全部 248,320 个分数。每层从 256 个候选实际选 8 个专家，40 层、共享专家和路由器都保留。专家的权重精度和存储方式不变。卷积历史拼接按通道并行。W4 文件按完整映射字节计入预算。此路径不适用于混合设备、NUMA 分片、槽池、LoRA 或批量 MTP 核验。

`ops.csv` 中的 `W4_DENSE` 是重排后的稠密矩阵，`MUL_MAT_ID` 是专家投影。屏障 CPU 占比包含等待其他线程工作和读盘的时间，不能直接从单步墙钟时间中扣除。8 核下 W4 默认给 CPU 6、7 各 23 份，其余各 10 份，可用 `--w4-prime` 单独调节。题库对照的参考组自动禁用 W4。选词一致率与任务评分分开记录。

## 开始

骁龙平板的 Linux 环境使用上方 ARM64 离线包。解压后从含有 `tablet.sh` 的目录运行。需要 glibc 2.35+、Bash、Python 3.10+ 标准库和支持 FP16、DOTPROD 的 ARMv8.2-A CPU。原生 Android 的 Bionic 环境无法直接运行该包。在已有的 Debian 环境中使用普通用户即可。

默认模型目录为 `/storage/models/gsq`，也可设置 `MODEL` 或直接加 `--model 已组装目录`。目录内需要 `assets.tsv`、`base.gguf` 和真实的 `ple.gguf`，装配与校验见 README。平板临时目录默认 `/var/tmp`，可用 `EDGE0_TMPDIR` 指定已有的可写绝对目录。

## 保留 8 专家和完整词表

| 一条命令 | 用途 |
|---|---|
| `bash tablet.sh full-run` | 直接中文问答，支持 `--user` 和 `--max-tokens` |
| `bash tablet.sh full` | 标准报告跑三轮，校验输入、生成 ID、结束标记和重复片段。快速看一轮可加 `--runs 1` |
| `bash tablet.sh full-check` | 同一模型分段图和复用图的 8 份全词表 logits、词元及 7 步逐层专家编号对照 |
| `bash tablet.sh full-profile --perf` | 逐算子、屏障、逐线程、频率和读取量。没有 perf 权限时保留内置计时 |
| `bash tablet.sh neon` | 比对 Q8_0 四行内核和三种量化点积，另测 IQ3_S、IQ4_XS、Q5_K |
| `bash tablet.sh ple-q8` | 仅转换 PLE。默认生成相邻的 `gsq-ple-q8` 目录，拒绝覆盖 |
| `bash tablet.sh full-quality --model /storage/models/gsq-ple-q8 --reference /storage/models/gsq` | F16 输出作前缀回放，检查首选一致率、掩码和自由生成 |
| `bash tablet.sh full-bank --model /storage/models/gsq-ple-q8 --reference /storage/models/gsq --bank /storage/testbank.jsonl` | 使用本地题库的三道子题，分别保存两组输出及计时 |

转换只需做一次。后续把 `MODEL` 设为新目录或给测速、问答加 `--model /storage/models/gsq-ple-q8`。不转换可直接用 F16。转换器按 32 个数一组计算对称比例，保留 160,003,584 行及每行 128 个分量，重新写入 GGUF 头和清单。需要约 22 GB 可用空间和同分区硬链接，两个目录的主模型不要原地修改。实测 PLE 从 40,960,920,448 字节降至 21,760,490,368 字节，等距抽查 1,024 行的相对 L2 误差 0.537%。每步只读取 16 行，容量降幅不能当作推理加速比。量化可能改变路由和答案。需要复现原输出时选 F16。

### 执行和测量

v0.3.11 在通用 ARM 包的单词元路径上增加了 Q8_K 激活量化的 NEON 实现。它与可选的 PLE 表量化相互独立。每 256 个激活按带符号绝对峰值确定缩放，按最近偶数取整，同时计算 16 项分组和。异号峰值并列、全零或非有限值回退到原实现。用 `bash tablet.sh neon` 可运行 1,024 组量化验证与并列回退检查。

- `full` 使用文件映射访问专家。16 GB 预算计入整个映射，实际驻留量由系统页缓存决定。优先将主权重置于平板内部原生文件系统。嵌套磁盘镜像、存储拥塞和应用占用会影响缺页延迟。内存不足可退回原来的 `run` 槽模式。
- 确定真实路由后并行提示读取 gate、up、down，系统可忽略提示。前 2,051 个位置内的单词元解码复用整图，按当前位置写索引与 KV 并更新有效长度。进入稀疏索引区间、双 NUMA、调试观察和不支持的配置退回分段执行。提示词预填充仍单独运行。
- 八核默认按 CPU 0 至 7 分配 10、10、10、10、10、10、24、24 份矩阵行。支持 `--shares equal`、`--no-hint`、`--no-plan` 分别对照均分、关闭预读、关闭整图复用。其它核心布局用 `--cpus` 和 `--shares` 指定。执行脚本不改频率或温控。
- `full` 关闭探针，单请求 627 个输入，首个输出后预热 10 步、计时 100 步。核实全部 111 个生成 ID。预填充、模型加载另计。看 `bench.csv`、`freq.csv` 和 `answer.txt`。诊断看 `phases.csv`、`ops.csv`、`sync.csv`、`workers.csv`。屏障占比以全线程累计 CPU 时间为分母，不能直接当作可节省的墙钟时间。
- 所有日志按单次运行保存在本机独立目录。原始日志、回放和输出可能包含问题、词元和回答，请勿直接公开。新版本结果见 [发布说明](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/tag/v0.3.11)。

### 本地小样本对照

不附带题库。JSONL 每行含 `id` 和 `prompt`，按材料结束标志保留全文，替换末尾要求为固定子题，限定 180 字、最多生成 320 个词元。两边都用相同系统提示、温度 0、关闭思考。对照目录须共用主模型，参考组用 F16 分段路径。可用 `tools/validation/tablet_subset.py` 离线导出三题。逐项人工核实原文，部分满足可给半分，记录错误事实。脚本不调用外部评委。

| 子题 | 4 分 | 3 分 | 3 分 |
|---|---|---|---|
| A001 | 两个根因的合理性和机理，各 2 分 | 批次、设备、证据缺口各 1 分 | 控制变量、可执行试验、判定各 1 分 |
| B001 | 两条真实物料风险及后果，各 2 分 | 两行 S/O/D 合理且 RPN 正确，各 1.5 分 | 两组预防与探测措施具体匹配，各 1.5 分 |
| C001 | 三项数值各 1 分，单位和出处一致 1 分 | 三项规范与合格判断各 1 分 | 是否接受、理由、待补证据各 1 分 |

比较两组总分之比。参考总分为零时不作判断。这只是快速回归，无法替代全题库。相同前缀选词一致率、向量误差和子题得分分别报告。

## 旧版近似解码（会减少专家和词表）

| 一条命令 | 用途 |
|---|---|
| `bash tablet.sh turbo-run` | 直接中文推理，支持 `--user` 和 `--max-tokens` |
| `bash tablet.sh turbo` | 默认三轮，每轮独立进程。统计中位数、范围、预填充和专家命中，显示摘要 |
| `bash tablet.sh turbo --pause 30` | 轮次之间间隔 30 秒，和连续测试分别记录 |
| `bash tablet.sh turbo-compare --runs 1` | 比较均分和按核加权，核对输入与生成 ID。增加轮数时交替先后顺序 |
| `bash tablet.sh turbo-profile --perf` | 逐线程耗时、图内屏障、算子分解、实际路由、频率和可用的 perf stat |
| `bash tablet.sh turbo-quality` | 完整 8 专家自由生成、相同前缀下近似回放、近似自由生成。可传 `--user` 和 `--max-tokens 32` |
| `bash tablet.sh turbo --vocab full` | 保留完整词表，仍限制路由 |
| `bash tablet.sh turbo --top 3` | 更激进的 3 专家试验，质量风险更高 |
| `bash tablet.sh turbo --parallel-ple` | 用权重读取线程并行读 16 个真实 PLE 行，默认关闭 |
| `bash tablet.sh turbo --dry-run` | 无模型预览参数 |

### 速度和质量如何取舍

开发构建用 8 核骁龙平板、IQ2_S 基座和真实 F16 PLE 测试。固定 627 个输入，首个输出后预热 10 步，再计时 100 步。4 专家、96 槽、中文词表、按核加权的前三次完整测试分别为 10.51、10.66、6.84 tok/s，中位数 10.51。预填充约 58~59 秒。三个进程生成的 111 个 ID 一致。不同轮次的频率上限和缓存状态有变化，不能据此承诺稳定速度。完整词表单轮 9.75 tok/s。发布包数据见 [Release 说明](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/tag/v0.3.9)。

近似配置改变模型输出。实测中文摘要仍能提取部分要点，短问答出现过虚构名称和参数量。以默认自我介绍问题做一次强制回放，47 个解码位置中只有 28 个首选一致，另有 3 个参考目标落在词表范围外（已计入不一致）。英文、代码、数字和少见词容易受词表限制。需要完整能力时用 `bash tablet.sh run`。质量对照只衡量参考生成路径上的贪心一致性，不能当作事实正确率。

* 预填充仍在 256 个专家中选 8 个，词表完整。各层分别累计提示词路由排名，第一名加 8 分，末名加 1 分，同分取编号小的专家。每层预装排名最高的 96 个专家。短提示覆盖不足时会含零分候选。命中率反映候选池内的缓存访问，无法说明原版路由的覆盖率。
* 单步解码仍执行全部 40 层和共享专家。路由器屏蔽候选外的专家，从候选中选前 4 名，重新归一化。可用 `--top 1..8` 和 `--slots 8..256` 调整。槽数过高可能超过默认 100 亿字节预算。即使设成 8，候选池仍可能影响结果。
* `--vocab zh` 只投影 ID 区间 [0,16384)、[90112,155648)、[247808,248320)，其余分数置为 -10000。合计 82432 行，保留字节、部分拉丁词片、主要中文词片和特殊区间。中文仍有词片在区间外。仅适用于本项目的 GSQ 词表和贪心测试。
* 默认 `--cpus 0-7`，针对前六核较慢、末两核较快的设备，按 CPU 升序分配矩阵行权重 `10,10,10,10,10,10,21,21`。可用 `--shares equal` 均分或自定义逗号分隔权重。其他 CPU 列表默认均分。图工作区按页取整复用，仍受预算约束。脚本不调整系统性能模式。
* `turbo` 测速关闭探针、思考与 MTP，使用真实自回归输出。除常规长测口径外，还检查 110 步专家需求和全命中、重复 8 元组及不同输出 ID 数。重复检测只能拦截明显循环，请结合 `answer.txt` 判断内容。质量回放和探针测试均不计入正式速度。
* `workers.csv` 的 `cpu_requested` 是请求绑定的 CPU，耗时单位为毫秒，按线程累计，时间可重叠。`quality.csv` 排除预填充，`masked` 是词表剔除的参考目标数，`mean_nll_unmasked` 是其余参考词的平均负对数概率。质量回放会把原始 logits 保存在本地，每个输出每份约 1 MB。近似统计包额外包含可选的 `perf.txt`，不含提示词、答案、路由或 logits。

## 完整路由与词表

| 一条命令 | 用途 |
|---|---|
| `bash tablet.sh` | 同一组 CPU 跑基线和优化，校验结果并统计屏障 |
| `bash tablet.sh run` | 直接用优化配置生成中文，支持 `--user` 和 `--max-tokens` |
| `bash tablet.sh bench` | 短测校验后关掉探针，优化组正式测速三轮 |
| `bash tablet.sh compare` | 同口径正式测速，每组各三轮，交替先后顺序 |
| `bash tablet.sh detail --slots 64` | 64 槽长窗口分项计时，输出中位数、P95、最大值 |
| `bash tablet.sh ops` | 逐项加入小算子合并、专家直算、稠密直算及 NEON，最后试长等待休眠 |
| `bash tablet.sh sweep` | 依次比较可用 CPU 中前 2、4、6、8 核 |
| `bash tablet.sh check --cpus 2-7 --no-pin` | 固定进程 CPU 范围，允许线程迁移。去掉 `--no-pin` 可对照逐核绑定 |
| `bash tablet.sh neon` | 通用 ARM64 包的点积校验及微基准，重复三次可看波动 |
| `bash tablet.sh perf` | 统计进程任务时钟、上下文切换与缺页，缺少 perf 或权限时保留内置统计 |
| `bash tablet.sh --dry-run` | 预览计划，无需权重 |

短测和分项默认一轮。加 `--runs 2` 可按正序、逆序重跑。每轮单独启动进程，默认每进程超时 1800 秒。脚本不改系统调频、调度策略、全局亲和性或页缓存。后台活动、功耗限制、文件缓存和温度都会影响速度，请比较频率和读盘情况接近的多轮结果。满速模式也可能降频。

### 完整路由的测试口径

默认选择允许列表的前六核，按核数设置推理线程数。可用 `--cpus 0-5` 明确指定。默认内存账本上限为 100 亿字节，每层 32 个专家槽。高槽数会挤占文件缓存，先比较 `--slots 32` 与 `--slots 64`。脚本保持真实 top-8 路由、贪心采样、关闭思考和 MTP，平板使用单节点。测试组名 `fast` 始终使用 `EDGE0_QWEN4_FUSION=exact`，不启用近似 sigmoid。

短测使用固定中文提问，核对 8 个输出、全部 8 × 248320 个 logits 的 SHA-256、7 个解码步中 40 层的真实专家路由及内存账本。任一不一致就停止。长测采用固定报告提示词，核对 627 个输入、首个输出后预热 10 步、计时 100 步、共 111 个生成 ID、无终止符且无 MTP 校验。正式吞吐为 100 除以计时秒数。脚本要求至少三轮并取中位数。短测、微基准和 detail 不用于宣布达标。

## 报告与排查

每次诊断创建独立目录，终端打印中文报告和 `results.tar.gz` 路径。统计包仅含报告和统计 CSV。原始 stderr、stdout、路由、ID、logits 和可选的 perf 输出保留在本地。脚本不联网也不上传结果。perf 覆盖启动、预填充与解码。失败时查看对应测试名的 stderr。

| 文件 | 如何解释 |
|---|---|
| `sync.csv` | `barrier_pct` 为所有参与图执行的线程在 GGML 屏障等待区间的线程 CPU 时间之和除以图内线程 CPU 时间之和。包含主线程、内部屏障和计时探针开销。不能用该比例直接预测端到端加速倍数 |
| `sync.csv` | `barrier_wall_ms` 为各线程等待区间的墙钟时间之和，可重叠。包括等待调度、休眠和负载不均。与 CPU 计数的取样边界略有差异。`waits` 数的是非最后到达者，`parks` 是 futex 等待尝试次数 |
| `ops.csv` | `wait_ms` 仅表示主线程在算子外部屏障的等待。内部屏障包含在算子的 `leader_ms`。工作线程最大耗时可能来自计算或被抢占 |
| `phases.csv` | 分开看图执行、专家装入、PLE、其他耗时、缺页和读盘。主调线程排队计数不覆盖全部线程 |
| `freq.csv` | 内核公开的各策略当前频率与上限。短测约每 250 毫秒一次，可按已完成解码步筛选。长测约每秒一次，包含加载和预填充。内核不可读时可能无该文件 |
| `bench.csv` | 每轮 100 步计时结果。专家命中率和装入字节包含预热，装入量包含从页缓存拷贝的权重。请求读盘量还包含预填充 |
| `detail.csv` | 长测的分项分布。submit_seconds 包含图内执行与同步，wait_seconds 是权重等待。各项中位数不能直接相加 |

## 实现和适用范围

Linux 发行包在独立构建副本上应用补丁，保留原始 GGML 源码。以下开关由脚本按测试组设置，裸二进制默认保留原路径。

* `EDGE0_GSQ_PROFILE=3` 增加各线程屏障的 CPU 时间和墙钟统计，图与图之间的轮询由 `EDGE0_GGML_POLL` 控制。仅在 `park` 组设 `EDGE0_GSQ_WAIT=4096`，短暂自旋后按屏障代次等待唤醒。
* `EDGE0_GSQ_SMALL_OPS=1` 让主线程连续执行白名单内的小算子，同一串只在末尾同步。保留 RMSNorm 与 MUL 的融合。遇到内部需要屏障的算子、参考计算或中止回调时避免该合并。
* `EDGE0_GSQ_FAST_ID=1` 按路由与输出行直接划分单 token 专家的计算。各线程在本地量化所需输入，免去共享分组表和内部等待。`EDGE0_GSQ_MATVEC=1` 对适用的短矩阵向量乘做同类处理，大词表仍动态分块。
* `EDGE0_GSQ_NEON=1` 在通用 ARM64 包中启用 Q5_K、IQ3_S 整数分通道累加，减少块内水平求和。N2 包保留其专属内核。`EDGE0_MAP_COLD=1` 仅在单 CPU、槽模式下按需映射词嵌入与辅助层的大权重。完整大小仍计入账本。
* `EDGE0_GSQ_PIN=1` 在进程可用核数正好等于线程数时为 GGML 分配独立核，图结束恢复调用线程的掩码。系统最终允许的亲和性和运行频率由操作系统决定。
