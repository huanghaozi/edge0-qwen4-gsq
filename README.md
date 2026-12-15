# Edge0 Qwen4 GSQ-RCO | 离线 CPU 推理

独立社区移植，基于 [Edge0](https://github.com/Edge0-AI/edge0)。目标为 Linux 双 NUMA ARMv9 服务器。支持真实 PLE、按需专家槽、可选预测头、MTP 核验及按行切分的词表和稠密投影。**实验版，无实机双 N2 速度保证**。不是上游官方发行版。

[编译好的 Linux 发行包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases) · [可选预测头](https://huggingface.co/huanghaozi/edge0-qwen4-gsq-prerouter) · [上游主模型](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [配置参考](edge0-infer/docs/configuration.md)

## v0.3.15 GPU 评测预览

[Windows Vulkan 显卡评测工具和中文说明](gpu-eval/README.md) · [下载带程序的预览包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/tag/v0.3.15-gpu-eval)

对比 Rapid 与原版 GSQ-RCO IQ2_S 的 GPQA-Diamond、AIME25 和 LiveCodeBench v6。每组 403 道题，共 1,419 份回答。完整长推理分数待测，现有 Linux ARM 安装与测速入口不变。

## v0.3.14 平板长文预填充和复读检查

[通用 ARM64 发行包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/download/v0.3.14/edge0-gsq-linux-aarch64.tar.gz)新增批量矩阵乘和卷积历史并行拼接。准备 W4 文件后，运行 `bash tablet.sh full-long --rapid --prompt-file /storage/long.txt`，自动记录预填充时间、连续循环、重复字串与 token 窗口、截断及完整回答。加 `--no-panel` 对照旧路径。详见[中文说明](edge0-infer/tablet.zh-CN.md)。

## v0.3.13 平板近似解码

使用 [通用 aarch64 包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/download/v0.3.13/edge0-gsq-linux-aarch64.tar.gz)。在模型目录已配置的前提下，首次运行 `bash tablet.sh pack-w4`，随后用 `bash tablet.sh full-run --rapid` 问答，或 `bash tablet.sh full --rapid` 进行三轮测速。该模式每层选 8 个路由专家，执行 2～4 个，并采用 Q8 路由、词表粗筛和 W4 稠密投影。会改变输出。保留 8 个专家和全维词表投影可用 `bash tablet.sh full-run --w4`。[中文指南与质量对照](edge0-infer/tablet.zh-CN.md)

## v0.3.12 平板 W4 稠密矩阵

使用 [通用 aarch64 包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/download/v0.3.12/edge0-gsq-linux-aarch64.tar.gz)。进入包目录后，先运行 `bash tablet.sh pack-w4`，再用 `bash tablet.sh full-run --w4` 问答。原始 GGUF 保留。每层维持 8 个专家和完整词表。Q8_0 PLE 搭配 W4 的开发构建单轮解码 13.56 tok/s，平板 20 tok/s 仍待实现。使用方法和评测脚本见[平板中文指南](edge0-infer/tablet.zh-CN.md)。

## v0.3.11 平板完整路由

使用 [通用 aarch64 发行包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/download/v0.3.11/edge0-gsq-linux-aarch64.tar.gz)，在已有的 Debian 环境中用 **`bash tablet.sh full-run`** 问答，**`bash tablet.sh full`** 三轮测速。保留每层 8 个路由专家和完整词表。默认模型目录为 `/storage/models/gsq`。可选 **`bash tablet.sh ple-q8`** 单独量化 PLE，保留原模型。详见[平板中文指南](edge0-infer/tablet.zh-CN.md)中的质量对照、同步分析与 perf 脚本。

## v0.3.9 旧版平板中文近似解码

使用 [通用 aarch64 发行包](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/download/v0.3.9/edge0-gsq-linux-aarch64.tar.gz)，在 Debian 等 Linux 环境中执行 **`bash tablet.sh turbo-run`** 推理，**`bash tablet.sh turbo`** 做三轮单会话测速。默认模型目录为 `/storage/models/gsq`，可以传 `--model`。开发构建在 8 核骁龙平板上的三轮解码中位数为 10.51 tok/s，范围 6.84~10.66。预填充约一分钟，另行计时。双 N2 的 20 tok/s 仍待实测。

加速版按提示词预装专家，解码时每层从 96 个候选中选 4 个，并限制输出词表。可能遗漏词片、重复或回答错误。用 `bash tablet.sh turbo-quality` 对照相同前缀下的选词和自由生成。保留完整路由和词表可用 `bash tablet.sh run` 与 `bash tablet.sh bench`。详见[平板中文指南](edge0-infer/tablet.zh-CN.md)。

## 已经有模型，直接测试双 NUMA

优先用 **`bash n2.sh sync`** 对照原图、精确融合和新的单 token 路径。它按线程记录图内屏障等待消耗的 CPU 时间。层间切分按顺序执行，单条普通自回归请求需要先采出下一枚 token 才能开始它的前层。要看同一层内的并行收益，运行下面的 parallel 对照。

`bash n2.sh parallel` 对比 16 线程、32 槽原图，绑核与传输复用，8 线程，精确融合，词表切分，以及同一层的专家 gate 和 up 跨节点并行。看报告中的 `head8` 和 `experts8` 可单独判断专家投影并行的收益。完整长测用 `bash n2.sh fusion --dual`，自动先做上述一致性检查。

从 [GitHub Release](https://github.com/huanghaozi/edge0-qwen4-gsq/releases/latest) 下载并解压 N2 包，在解压目录里运行 **`bash n2.sh`**。默认读取 `/storage/models/gsq`，要求 `/storage/tmp` 可写。脚本串行完成内核检查、矩阵扫描、中文推理、算子分析、TP 及线程对照、可用的 Linux perf 采样和融合一致性与速度验证。只跑原来四组用 `bash n2.sh cases`。每次运行都会打印本轮中文报告和本地统计包路径。

用 `bash n2.sh --dry-run` 查看计划。详见包内 `N2.zh-CN.md` 或[在线中文测试指南](https://github.com/huanghaozi/edge0-qwen4-gsq/blob/main/edge0-infer/N2.zh-CN.md)。单节点设备请使用下文的单节点测试，双节点脚本会拒绝单节点推理结果。

## 1. 在联网电脑下载

下载对应的 `edge0-gsq-linux-*.tar.gz` 和 `SHA256SUMS`。双 N2 选 `neoverse-n2`（ARMv9、SVE2、I8MM、BF16、DOTPROD），其他兼容 ARM64 选 `aarch64`（ARMv8.2、FP16、DOTPROD），x86-64 选 `x86_64`（v3）。Linux glibc 2.35+，Bash，Python 3.10+ 标准库；不需要联网安装 NumPy、PyTorch、numactl 或 Hugging Face CLI。源码压缩包不包含二进制。

模型文件放在同一块支持大文件和硬链接的磁盘，预留至少 40 GB 可用空间。前两个文件必需，第三个仅供 learned 路由使用。下方链接固定到已核对的版本，下载后按右列命名。

| 文件 | 字节 | 本地名 |
|---|---:|---|
| [GSQ-RCO IQ2_S 主分片](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf?download=true) | 13386391840 | `base.gguf` |
| [ngram Q8_0 PLE 第二分片](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf?download=true) | 21760487616 | `ple.gguf` |
| [独立训练的 V2 预测头](https://huggingface.co/huanghaozi/edge0-qwen4-gsq-prerouter/resolve/7791894820b635bcb170481c700ab0a8f14951a7/qwen4-gsq-domain-v2.gguf?download=true) | 138419520 | `prerouter.gguf` |

也可在联网电脑解压发行包后运行 `python3 tools/fetch_gsq.py incoming --prerouter`（Windows 用 `python`）。使用 curl 断点续传并验证 SHA-256。仅此下载步骤联网。不要把其他系列主分片、占位 PLE、未验证的 BF16 表或预测头当成完整语言模型。请遵守各模型的许可条款。

## 2. 人工传入无网服务器

将压缩包和 `SHA256SUMS` 传到 `/storage/edge0/`，把 `incoming` 内的 GGUF 传到 `/storage/models/incoming/`。若本机已有完整 `assets.tsv` 模型目录，直接传整个目录到 `/storage/models/gsq/`，跳过 assemble。不要把原始文件和组装目录一起传两遍。

```bash
mkdir -p /storage/tmp /storage/edge0 /storage/models/incoming
cd /storage/edge0
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf edge0-gsq-linux-neoverse-n2.tar.gz
cd edge0-gsq-linux-neoverse-n2
bash tools/gsq.sh info --verbose --probe
python3 -B tools/fetch_gsq.py /storage/models/incoming --verify-only --prerouter
bash tools/gsq.sh assemble /storage/models/incoming/base.gguf /storage/models/incoming/ple.gguf /storage/models/gsq --prerouter /storage/models/incoming/prerouter.gguf
bash tools/gsq.sh verify /storage/models/gsq
```

不用预测头时去掉检查命令的 `--prerouter` 以及组装命令末尾的 `--prerouter 路径`。组装目录必须不存在，使用同盘硬链接，不会再复制几十 GB。资产目录含 `assets.tsv`、`model.json`、`chat_template.jinja`、`provenance.json`、`base.gguf`、`ple.gguf` 和可选的 `prerouter.gguf`。不要修改硬链接中的权重，也不要往资产目录写日志。

## 3. 不使用 numactl 的推理与验收

```bash
model=/storage/models/gsq
bash tools/gsq.sh benchmark "$model" --smoke --slots 32 --budget 6000000000
bash tools/gsq.sh benchmark "$model" --length-627 --tp compare --runs 3
bash tools/gsq.sh benchmark "$model" --length-627 --slots 32 --scan --learned --recent-bias 100 --budget 6000000000
bash tools/gsq.sh benchmark "$model" --length-627 --batch audit
```

默认读取允许使用的 CPU 与内存节点，双节点按层放置，节点编号不必为 0、1。在 `.stderr` 检查实际选择。若容器限制 `mbind`、`set_mempolicy` 或 `move_pages`，严格放置会报错；不要把回退成单节点当作双路结果。`SPLIT=off` 显式关闭，`SPLIT=0:1:20` 手工指定。`THREADS=16` 是每个张量并行组的上限，不是全机总数。`--tp compare` 依次测试单节点、分层、词表切分、稠密切分，单节点须有足够内存。使用原生 CLI 可传 `--model-option tensor_parallel=head` 或 `dense`。MTP 的 `audit` 重放只看正确性，检查 `mtp_drift` 为零后再单独用 `--batch commit` 测速度，批量模式仅支持驻留专家。`--length-627` 是缩短的报告，不是原始 639-token 输入。

`tools/gsq.sh` 和 `tools/qwen4_n2.sh` 设置 `TMPDIR/TMP/TEMP`，默认 `/storage/tmp`，不可写则停止，不退回系统 `/tmp`。可显式设 `EDGE0_TMPDIR=/other/large-disk`。构建、测试临时文件及每轮 `summary.json` 和原始日志在独立子目录。模型组装的临时目录在目标目录旁，确保原子重命名。日志含 token ID，请勿公开私有输入。

## 4. 逐矩阵测量

### v0.3.4：独立线程与按实测结果选择矩阵

仅使用同一台机器、同一模型的 `matrix --all-dense --threads 16` 结果。可以直接用旧版 `dense.csv`，文件含 `output.weight` 时不必重复加入输出头测量。`--tp-threads 8` 选用双节点各 8 核的等总线程列，`--tp-threads 16` 选用双节点各 16 核列。每个矩阵默认要求中位数加速比至少 1.15 且节省至少 10 微秒。未测矩阵不拆分；若没有合格矩阵则使用 `off`。输出配置文件须为新文件。

```bash
MODEL=/storage/models/gsq
PLAN=/storage/tmp/tp-16-8.json
bash tools/gsq.sh tune /storage/tmp/dense.csv --threads 16 --tp-threads 8 --out "$PLAN"
bash tools/gsq.sh latency "$MODEL" --threads 16 --tp-threads 8 --slots 64 --tp off head auto --profile "$PLAN" --runs 2 --tokens 16
EDGE0_TP_PROFILE="$PLAN" bash tools/gsq.sh run --model "$MODEL" --device cpu --threads 16 --prefill-threads 16 --model-option experts=slots --model-option expert_slots=64 --memory-budget 10000000000 --user '你好' --max-tokens 16 --thinking off --verbose
```

不用 CSV 时可直接添加 `--model-option tensor_parallel=head --model-option tp_threads=8`，与 `--threads` 相互独立。`EDGE0_TP_PROFILE` 只用于 `run` 和 `chat`，不可与手工 TP 参数叠加。若无稳定收益，保持关闭。脚本按名称、形状和量化格式校验选中矩阵，不能替代完整模型输出核验。v0.3.3 的等线程列没有单独的误差列，调优后仍应使用 `benchmark --tp auto --profile "$PLAN"` 对比生成 ID。

发行版另有 `bash tools/gsq.sh latency "$MODEL" --ops 2 --runs 1 --tokens 8`。`ops.csv` 按 GGML 操作累计统计，`leader_ms` 包含算子内部同步，`wait_ms` 只计主线程在算子之间的屏障等待，不可当成所有线程的空闲总量。当前源码为 Qwen4 槽池三类图显式标记阶段。其他图仍按张量宽度推断，单位置预填尾和批量核验可能误分类。`--poll 0` 可对照 GGML 在图间直接休眠的效果。正式测速禁用 `--ops`，以 `summary.csv` 为准。

### 实验性单位置融合（v0.3.5 起）

`EDGE0_QWEN4_FUSION` 默认 `off`。`exact` 将 HC 四路门控与求和、残差注入、注意力输出门控和专家加权和分别合并，并使用 GGML 的双输入 SwiGLU。保留全部八个专家和原有累加次序，分别舍入乘法和加法。预填和双行核验仍走原图。另有 `fast` 只在大向量门控上使用七次多项式近似指数。已在真实模型上观察到贪心输出分叉，请勿将其计入等价加速或与 MTP 批量核验组合。

以下命令用于带 `gsq-profile.patch` 的 Linux 包。先确认两节点均可用。每次创建新结果目录，短测对照与正式测速分开记录。默认要求严格双节点，单节点回归才加 `--split off`。

```bash
MODEL=/storage/models/gsq
./bin/fusion-check
bash tools/gsq.sh fusion "$MODEL" --threads 8 --slots 64
bash tools/gsq.sh fusion "$MODEL" --threads 8 --slots 64 --length-627 --runs 3
```

`fusion` 固定实际路由、贪心、关闭 MTP，开启单位置传输缓存。先用中文提示比较输入 ID、8 个输出 ID、全部 logits 字节的 SHA-256 和 7 步逐层路由。短测开启算子统计，`QWEN4_FUSION` 每解码位置应有 241 次，TP 投影仍计入 `CUSTOM`。短测的 `phases.csv` 与 `ops.csv` 分别记录阶段和算子明细，原始日志保存在两份 `.stderr`。加 `--length-627` 后，短测通过才继续无算子插桩的 627 输入、预热 10、计时 100 对照。每次启动独立进程，逐轮反序，不清缓存。程序逐轮核对全部 111 个输出 ID、EOS 和内存账本，结果写入 `summary.json`。

可用 `--tp head --tp-threads 8` 或 `--tp auto --tp-threads 8 --profile "$PLAN"` 固定两组相同的 TP 策略。两节点均有足够可用内存时，可将 `--slots 64` 换成 `--resident`，单独判断消除按需补载的效果。默认账本上限为 16,000,000,000 字节，操作系统页缓存和进程开销另计。日志、logits 和路由仅保留在本机。

### 低 CPU 利用率与专家等待

v0.3.3 起，`run --verbose` 额外输出 `GSQ_PROFILE`。`inputs_ple_s` 含输入准备和 PLE 查询，`expert_load_s` 含专家准备和等待（预填还含临时专家池构建），`graph_execute_s` 含计算和同步，`other_forward_s` 含建图、绑定和其他前向工作。Linux 以首次输出回调为近似分界，`avg_cpu_cores` 为进程 CPU 时间除以墙钟时间，`storage_read_bytes` 取自 `/proc/self/io`，不是专家逻辑加载量。最终吞吐以 `request_summary` 为准。

```bash
python3 -B tools/validation/slot_latency.py /storage/models/gsq --tokens 32 --runs 2
# Compare two and four readers per active node; reverse order on the second pass.
python3 -B tools/validation/slot_latency.py /storage/models/gsq --readers 2 4 --tokens 32 --runs 2
```

脚本不清缓存，每次启动新进程，默认启用 `EDGE0_QWEN4_SLOT_TRANSFERS=1` 复用单位置中间缓冲。原生 `run` 可用此变量选择启用。严格 NUMA 模式的 `EDGE0_NUMA_READERS_PER_NODE` 默认 4，范围 1 到 8。若专家等待占主导，可比较 `--slots 32 64`；若主要是计算，可比较 `--tp off head dense`。测试输出保存在独立目录，不要公开私有输入和回答。

从 v0.3.1 起，N2 包默认 `GSQ_SVE=iq3 GSQ_PAIR=3`。128 位 SVE2 仅用于单位置 IQ3_S，其他向量长度回退。单位置 IQ2 和 Q5_K 保持原版；双位置专家用 I8MM，词表用共享解包 SDOT。N2 三轮热缓存微测中 IQ3_S 的 512/2048 行宽中位吞吐比分别为 1.229/1.254；不是整个模型的加速比。`dot-check` 仍比较所有候选，不代表全部启用。源码对照可用 `GSQ_SVE=0 GSQ_PAIR=3` 复现原派发，`GSQ_SVE=1` 强制全部 IQ 候选仅供实验。

```bash
./bin/policy-check  # N2 v0.3.1 only: 128-bit VL selects IQ3_S (8192 calls); other types 0
base=/storage/models/gsq/base.gguf
bash tools/gsq.sh matrix --model "$base" --list
bash tools/gsq.sh matrix --model "$base" --tensor output.weight --tensor blk.0.attn_qkv_gate.weight --threads 16 --warmup 3 --iters 20 > /storage/tmp/matrix.csv
bash tools/gsq.sh matrix --model "$base" --all-dense --threads 16 --iters 20 > /storage/tmp/dense.csv
```

先验证数值，再看每行耗时和加速比。`speedup > 1` 表示双节点更快。热缓存下的逻辑权重 GB/s **不是**内存控制器实测带宽；小矩阵可能受同步延时限制。用 `--tp compare` 确认整模型收益。N2 包还提供 `bin/dot-check 500`，与原版 ARM 点积逐项对照。

## 5. 从源码复现

在 `edge0-infer` 下，`bash tools/qwen4_n2.sh /storage/models/gsq --smoke` 使用本地 GCC、CMake 3.21+、patch 或 Git 和内置 GGML，不下载依赖。`GSQ_PAIR=3` 开启双位置内核，`GSQ_PAIR_STATS=1` 记录逻辑复用量。`tools/release_linux.sh` 需要 Ninja 和完整源码仓库。`tests/` 含 GGML 行并行、槽池、加载、MTP 等 CTest；`tools/validation/` 含 llama.cpp 对照、教师激活和领域生成验证（部分需 NumPy、外部模型或轨迹）。测试基准不等同于生产质量验收。
