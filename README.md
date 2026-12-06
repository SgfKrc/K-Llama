<p align="center">
  <img src="docs/assets/banner.svg" alt="K-Llama — Llama.cpp for Kircheis" width="100%">
</p>

# K-Llama v3

**面向非整模加载 · 基于定制化 llama.cpp 引擎 · 轻量化大模型分布式边缘推理优化系统**

**中文** | [English](docs/README.en.md)

> 状态：**v3 设计阶段**（面向 **Qwen4** 架构）；v2.2 冻结为 Qwen3.5 线，仅保留可追溯
> 更新日期：2026-12-04
> 上游基底：llama.cpp `59b716523`（2026-12-04）
> 适用范围：分段链的对外入口——定位、能力、快速开始、关键约束、实测口径与文档索引。机制归
> [`docs/design/ARCHITECTURE.md`](docs/design/ARCHITECTURE.md)，**v3 重构计划归
> [`docs/design/V3-PLAN.md`](docs/design/V3-PLAN.md)**，与 Strata 的性能对照归
> [`docs/design/ENGINE-COMPARISON.md`](docs/design/ENGINE-COMPARISON.md)，
> [4070 Laptop 的 512K 案例](docs/design/STRATA-4070-CASE.md) 与
> [KVMem 上游差距](docs/design/KVMEM-GAP.md) 归第三、四篇，边界代价归
> [`docs/limits/SEGMENTED-LIMITS.md`](docs/limits/SEGMENTED-LIMITS.md)，补丁构成归
> [`docs/deploy/PATCHES.md`](docs/deploy/PATCHES.md)。

> **v3 的一句话**：Qwen4 把残差流从一路改成四路（`n_embd_out = 4 × n_embd`）、把稠密注意力
> 换成「线性注意力 + 稀疏注意力」、还多塞了一张 10.7 GB 的 n-gram 表。v2.2 那套「每层一个
> hidden、KV 各段自管」的假设在它上面不成立，所以 v3 重做跨段状态模型——**不为 Qwen3.5
> 保留双轨**（用户决定 2026-12-04：不再进一步维护 Qwen3.5，旧版本可追溯）。

K-Llama 让 llama.cpp 按层分段运行：每台机器映射同一份 GGUF，只创建并读取自己那几层的张量，
段间只传 `n_embd` 个 float 的隐藏态（`src/llama-context.cpp` 的 `ctx_tail`）。改造下沉在
`llama_context` 里，`llama-server` 自己就是链的驱动者：`/completion`、`/chat/completions`、
slot、prompt cache 全部走原生实现，客户端不需要知道段在哪台机器上。

分工：v2 是 Python 驱动链（`chain_client.py`、`stage_worker.py`、`stream.py`，TUI 入口
`koakuma`），解决「模型怎么分到多台机器」；v2.1 把这条链下沉进 `llama_context`，解决「分段
之后能力与整模对齐」。

**v2 已退场**（归档在 `slimarc/prototype`）；v2.1 是结题版本、已冻结（本仓 tag `v2.1`），v2.2 是现行
开发版。v2 的吞吐数据归 [MEASUREMENTS]，本代（v2.1 / v2.2 共用）的判据归 [SPLIT-MEASUREMENTS]，不可混用。

## 上游与版本

**v3 面向 Qwen4**，基底是上游 llama.cpp `2ed8d0971`（2026-12-06）。v2.x 那条线是围绕 Qwen3.5
长出来的，现已冻结为**归档线**——不再进一步维护 Qwen3.5 相关内容，也不保证 v3 接入 Qwen4 后
对旧架构仍然兼容（双轨会让数据流分叉，见 `docs/design/V3-PLAN.md` §3）。

| 版本 | 基底 | 状态与口径 |
| --- | --- | --- |
| v2.1 | `09338b85e` | **结题、冻结**：tag `v2.1`（树 `548c3dfb0`）、`v2.1-kvmem`（`3f930466d`，树 `192b2a3d0`） |
| v2.2 | `5676dfbe0` → `59b716523` | **Qwen3.5 归档线**：能力与判据见下文「能力」「实测」，模型一律是 Qwen3.5 / Qwen3.6；分支 `slimarc/v2.2` 保持可编译，不再跟进上游 |
| **v3** | **`2ed8d0971`** | **现行设计阶段**：面向 Qwen4（`qwen4exp`），跨段状态模型重做，见 [`V3-PLAN.md`](docs/design/V3-PLAN.md) |

**v3 为什么不是「加个 arch 分支」**：Qwen4 把残差流从一路改成四路（`n_embd_out = 4 × n_embd`，
40 层里每层 10 个 `hc_*` 张量）、把稠密注意力换成「3 层线性 + 1 层稀疏」（稀疏层的 indexer 有独立
KV 和 4:1 池化）、还多一张 10.7 GB 的 n-gram 表压在 layer 1。v2.2 那套「每层一个 hidden、KV 各段
自管」的假设在其中三条上不成立。

**v3 已经确定的三个跨段通道**（详见 V3-PLAN §2）：

| 通道 | 内容 | 量级 |
| --- | --- | --- |
| 跨段隐态 | 完整 `res_hc`（**8192**，不是折叠后的 2048） | 32 KB/token |
| indexer 前缀 KV | pooled key + 尾部未池化 raw key | ~16 B/token |
| recurrent 状态 | 每层**两套**（attn + conv 历史） | 小，形状待定 |

## 能力

> **以下为 v2.2（Qwen3.5 线）的实测**，保留作归档与对照。Qwen4 的对应数据要等 v3 验收装置
> 重建后才有（见 V3-PLAN §4 M3）。表中「2B 链」= `qwen35-2b-Q4_K_M`，「35B」= Qwen3.6-35B-A3B。

| 能力 | 结论与判据 | 详细版 |
| --- | --- | --- |
| 本地分段 | `--split-layer-range` + `--split-tail-range` 同进程出 token；`-np 4` 四并发输出与串行逐字节相同 | `verify/verify.sh` 组 5；[SPLIT-MEASUREMENTS] §4 |
| 前缀复用 | 3103 token 历史整段重算 19847 ms，第二轮只解 38 个新 token 用 714 ms（2B 链，`-c 8192 -np 1`） | [SPLIT-MEASUREMENTS] §1 |
| 远程链 | `llama_split_attach_remote()` 建链；KV 广播、checkpoint 覆盖全链、120 s 读超时、链死而进程活 | `verify/verify_chain_death.py`；[SEGMENTED-LIMITS] §2.7 |
| 远程链投机 | DFlash / DSpark 的 `layer_inp` tap 随 decode 回复跨进程（协议 v9/v10），接受率与整模逐 prompt 相同 | 下表；[SPLIT-MEASUREMENTS] §14 |
| MTP 投机 | tail 的 NextN 头即 draft，k 步递归在 stage 内跑 | `verify/verify.sh` 组 8；[SPECULATION] §4 |
| grammar / reasoning budget | 候选逐 token 自检、被拒整帧回退；预算耗尽只收紧不放宽 | `common_sampler_grammar_rejects()`；[PATCHES] 第四代 |
| 段的内存 | logits 与 pp 图缓冲按实际输出行数分配：tail 1710.76 → 3.79 MiB（1806-token ubatch，2B 链，`-c 8192 -np 4 -b 2048`），远程 20:24 段 2052.10 → 240.09 MiB（2B，`-c 4096 -b 2048`，词表 248320） | [SPLIT-MEASUREMENTS] §5 |
| 段级 offload | `-ngl N` 数的是「本段最后 N 块」，不是整模层号（`src/llama-model.cpp` 的 `i_gpu_start` 按 `layer_range_active()` 分叉）；整模路径逐位不变，tail `32:40` 全量上卡段内 tg 35.7 → 1754.2 | [SEGMENT-OFFLOAD] §2、§3 |
| MoE 缓存 | `--moe-cache-mib 1024` 命中率 82.2%，tg 18.05 → 31.99（纯 CPU 16.37） | [SEGMENT-OFFLOAD] §5 |
| 显存预算 | 加载前预检 `VMEM: need ~X free Y`，ctx 建好后按 nvidia-smi 前后差后检；WDDM 的静默溢出变成一行日志 | [SEGMENT-OFFLOAD] §10 |
| `seq_rm` | 失败返回 `bool`，五个调用点各自降级，链路停摆不杀进程 | [SEGMENTED-LIMITS] §2.9 |

表中 2B 链指 `qwen35-2b-Q4_K_M`（head `0:20` + tail `20:24`，`build-split` 纯 CPU 构建），口径
全文见 [SPLIT-MEASUREMENTS] §0。

## 做了什么、换来了什么

**一句话**：把模型按层拆到多台机器上，换到的是**容量**，不是速度。速度要靠投机与缓存去补，而它们在
某些形态上补得回来、在另一些形态上补不回来。

**容量**：35B 整模 21.11 GiB，16 GiB 的笔记本装不下；拆成 head `0:32` 15.69 GiB + tail `32:40` 4.90 GiB，
每台都装得下，其中 tail 那 4.90 GiB 能压进一台 15.6 GB 的安卓平板（[CROSS-MACHINE] §6）。三段的极端形态
（本机 + Surface + 安卓）也跑通了（§7）。

**速度**：拆开本身是负的——2B 本机双进程 22.56 → 28.33 ms/token（**慢 26%**，[SPECULATION-DATA] §1.3），
因为没有跨机往返可省，两个进程还抢同一套 CPU 与带宽。跨机才有意义，但收益随负载翻号。

| 你想要的 | 代价 | 实测 |
| --- | --- | --- |
| 单台装不下的模型能跑 | 拆开不变快 | 2B 本机双进程 **−26%** |
| 借另一台机器的算力 | 每轮一次往返 | 35B 跨机 6.34–8.71 tok/s；整模纯 CPU 10.54（**有背景负载**，空闲时单 prompt 到 13.99–16.86，这一对只有当天记录、未落盘），而 16 GiB 的机器装不下整模 |
| 三段：再多装一段 | hidden 过网 2 次 → **4 次** | 6.53–6.94 vs 两段 7.42–8.71（**−12% ~ −20%**） |
| 跨机开投机 | 整行 logits **993 KB/轮**（不投机 48 B） | 长 prompt + DSpark **+12% ~ +17%**；短 prompt **−35%** |
| 段上卡 | 显存装不下就溢出 | `-ngl 6` 是拐点，`32/32` 是陷阱（段更快、整链更慢） |
| 边缘弱机入链 | 它只能扛几层 | 安卓平板扛 8 层 4.90 GiB，35B 跨机 6.3–8.7 tok/s |

**换来这些的技术**：链下沉进 `llama_context`（slot / prompt cache / grammar / 投机全走原生路径，客户端
无感）；段间只传 `n_embd` 个 float 的 pre-norm 隐藏态（8 KB，不传 logits）；协议 v9 的候选通道（48 B/轮）
与 `layer_inp` tap；投机（MTP catch-up 追平整模 0.9098，DFlash / DSpark 跨机零损失）；logits 缓冲按实际
输出行数分配（1710.76 → 3.79 MiB）；段级 offload 与 MoE 专家缓存（命中 82.2%，tg +77%）；前缀复用
（19847 → 714 ms）。

**判据**：以上全部在「与整模逐位 / 逐字节相同」的前提下量到——分段不改变数值，只改变它在哪台机器上算
（[SEGMENTED-LIMITS]、[report/04-验证](docs/report/04-验证.md)）。

## 快速开始

```bash
# 本地两段：tail 在同一进程里
llama-server -m model.gguf --split-layer-range 0:32 --split-tail-range 32:40 -c 8192 -np 4
```

```bash
# 远程链：每台起一个 split-stage，head 用 --split-remote 按链序列出
split-stage -m model.gguf --layer-range 24:32 --role relay --rs-seq 8 -c 8192 --host 0.0.0.0 --port 9331
split-stage -m model.gguf --layer-range 32:40 --role tail  --rs-seq 8 -c 8192 --host 0.0.0.0 --port 9332
llama-server -m model.gguf --split-layer-range 0:24 -c 8192 \
  --split-remote 10.0.0.2:9331 --split-remote 10.0.0.3:9332
```

```bash
# 远程链 + DFlash k=2：产品路径就是 -md 加 --spec-type
llama-server -m model.gguf --split-layer-range 0:32 -c 4096 \
  --split-remote 10.0.0.3:9332 -md dflash.gguf --spec-type draft-dflash --spec-draft-n-max 2
```

- `--split-layer-range` 是本进程加载的层（链首必然是它）；`--split-tail-range` 是同机尾段，与
  `--split-remote` 互斥；`--split-remote` 可重复、按链序。
- `split-stage` 的 `--role` 与 `--rs-seq` 必填：角色不由加载器推断，推错时得到的是通顺而错误的
  输出。
- 开投机时抬高 `--split-rs-seq`（一轮要回滚 `n_max` 个位置）；tail 必须在 `OP_HELLO` 里报
  `has_nextn`，报不出时 server 打 WARN 并把 draft-MTP 摘掉。
- 弱机器上显式给 `-t 8`：它同时设 `n_threads` 与 `n_threads_batch`，两者默认都是 4。
- k 的现行拼写是 `--spec-draft-n-max`。上游已移除 `--draft-max` / `--draft-n`，旧名会让进程直接
  报错退出。
- 远程链的命令不必手敲：`control/qlhctl.py` 读一份拓扑（`control/topology.example.toml`）负责起停
  与探活，部署细节见 [DEPLOYMENT]。

## 关键约束

1. **架构**：链首必须导出 `output_norm` 之前的隐藏态。`split_arch_exports_pre_norm()`
   （`src/llama-context.cpp`）在 v2.2 只认 `qwen35` / `qwen35moe`；**v3 要换成 `qwen4exp`**，并且
   白名单里的每个 arch 都必须验证「最后一层导出的是哪种 hidden」——Qwen4 导出的是
   `hc_stream_mean()` 折叠后的 2048 宽版本，而跨段要传的是未折叠的 8192（V3-PLAN §2.1）。
   tail 段只出 logits，不受此限。
2. **多模态位置**：4 个 M-RoPE section 能跨段传（`src/llama-context.cpp` 的
   `split_expand_pos()`），端到端未跑，见 [SPLIT-MEASUREMENTS] §7。
3. **远程链单序列**：`llama_split_attach_remote()` 拒绝 `n_seq_max > 1`。并发在 head 那台起多个
   server、各走自己的链；单机内用本地链（v2.2 目标推翻此限）。见 [SEGMENTED-LIMITS] §2.4。
4. **链上投机源按通道挑**：DFlash / DSpark 走 `layer_inp` tap（协议 v9/v10），远程链零损失；MTP 走
   nextn 通道，链上接受率低于整模，成因见「实测」一节。见 [SEGMENTED-LIMITS] §2.2。
5. **`--split-layer-range` 的合法性**：范围从 0 起；在模型中间结束时必须给 `--split-tail-range`
   或 `--split-remote`。两道检查都在 `common_init_from_params()`（`common/common.cpp`），读的是
   模型里读回的范围（`llama_model_layer_range()`），`LLAMA_LAYER_RANGE` 入口一并覆盖。残留边界
   见 [SEGMENTED-LIMITS] §2.6。
6. **核显按整段 offload**：`-ngl 99` 各段全上；中间档一律更差，交叉点随 prompt 长度移动，35B
   装不进共享堆，主线走纯 CPU。见 [IGPU-SLOWDOWN]。
7. **hybrid 的 partial `seq_rm`**：上游在默认 `n_rs_seq = 0` 下永远失败、attention KV 一行不删
   （上游 #28007 / #31656）；本仓返回 `bool`、五个调用点各自降级。见 [SEGMENTED-LIMITS] §2.9。

## 实测：开投机 vs 不开投机

口径：35B `Qwen3.6-35B-A3B-UD-Q4_K_M`（21.11 GiB），贪心，k=2，T=0。tok/s 取
`predicted_per_second`（decode 阶段），除标注 `ms/tok` 的行外都是 tok/s（越高越好）；`相对` 列
正数 = 更快。

**只能行内比**：每行 prompt 长度与设备都不同。

| 形态 | 不投机 | 开投机 | 相对（正=更快） | accept |
| --- | ---: | ---: | ---: | ---: |
| 跨机 head 本机 `0:32` + tail Y700，1522 token，64 token（两轮） | 7.42 / 8.71 | DFlash **7.41 / 8.29** | −0.1% ~ −4.8% | 0.692 |
| 同上 | 7.42 / 8.71 | **DSpark 8.70 / 9.79** | **+12.4% ~ +17.2%** | 0.740 |
| 跨机，39–46 token 短 prompt | 8.00–8.63 | DFlash 5.62 | **−35%** | 0.39 |
| 本机两段 2B，`-np 1`，192 token | 22.56 ms/tok | MTP 28.33 ms/tok | **−26%** | — |
| 跨机 ROG LAN，旧蒸馏版，五类 prompt | 8.18 | MTP 8.47 | +3.6%（中位 +6%） | — |

**跨机投机的收益由「接受率能不能赚回带宽」决定**：远程链开投机就走 whole-logits（248320 × 4 B
≈ 993 KB/轮），不投机是 top-20 候选（48 B/轮）。

短 prompt 上是负的（draft ctx 固定建仓 2.1 s，摊在 64 token 上 −25%）；长 prompt + DSpark 才转正
（tap 更少：5 个里 1 个在 head，DFlash 是 8 个里 2 个）。

**本机拆开是纯负收益**（2B 慢 26%）：没有跨机往返可省，两个进程还抢同一套 CPU 与带宽。机制见
[SPECULATION-DATA] §4。

链上接受率（本地两段，`n_predict 64`，3 prompt，[MODEL-SWAP] §11.4）：keep-KV **0.78767**
（115/146）、catch-up mode 2 **0.9098**（121/133，与整模逐位相同）；DFlash / DSpark 在跨机上与整模
逐 prompt 相同（117/141、117/140）。

**同一个 `--spec-type draft-mtp` 在整模与链上是两套路径。**

口径坑：accept 跨 `n_predict` 比较会翻号（同一对草稿源 n=64 差 +0.59 点、n=256 差 −0.94 点）；
`mean_len = 1 + accept × k`，跨 k 不可比；DSpark-6L 的 base 是 NVFP4 而非官方 BF16，比较只在
「这份文件 vs 那份文件」这一层成立。

## 代码与验收

**v3 当前状态**（2026-12-05）：

| 项 | 值 |
| --- | --- |
| fork | `H:\llamacpp-c`，分支 `rebase/onto-20261115` @ `d8b155e68`（13 提交，基 `59b716523`） |
| 本仓分支 | `slimarc/v3` |
| 能跑 | **Qwen4-35B-A3B 整模**（UD-Q4_K_M 32.76 GiB，含 10.7 GB lazy n-gram 表），CPU 5.3 t/s |
| 切机 | **未测**（v2.2 的协议不能直接用在 Qwen4 上，见 V3-PLAN §2） |
| 补丁 | 三补丁仍按 v2.2 / Qwen3.5 口径（[PATCHES]），**v3 不沿用** |
| 验收 | 现有 `verify.sh` 全是 Qwen3.5 的，**v3 要重建**（V3-PLAN §4 M3） |
| 性能差距 | 同模型下 llama.cpp 比 Strata 慢 1.5–2×，主因是**每层主机↔设备往返**（`llama-moe-cache.cpp:1078-1080` 的 D2H + `ggml_backend_synchronize`），不是 kernel；可抄的清单见 [`ENGINE-COMPARISON.md`](docs/design/ENGINE-COMPARISON.md) §4 |

**v3 的验收原则不变**：判据仍是逐位 / 逐字节的 logits 与 hidden，不比生成的文字。但**装置要重做**——
旧 95 项的每一组都绑死了 Qwen3.5-2B 或 Qwen3.6-35B 的路径、层号、tap 列表，Qwen4 上是另一套：

| 旧（v2.2） | 新（v3） |
| --- | --- |
| 2B 链 `qwen35-2b`（head `0:20` + tail `20:24`） | Qwen4 小尺寸（4B 发布后）；在那之前用 35B + 短上下文 |
| 35B 整模 21.11 GiB | Qwen4 整模 32.76 GiB（含 10.7 GB lazy 表） |
| DFlash 8 tap `[2,7,12,17,23,28] + [33,38]` | **Dflash2 5 tap `[19,23,27,31,35]`**，跨段 1 路 |
| 跨段传 2048 | 跨段传 **8192** |

**v2.2 的验收记录（归档）**：`verify.sh` 曾跑到 `PASS=95 FAIL=0 SKIP=0`（2026-12-04，基底
`d4adfb478`）；纯分段版 `52/0/0` + `verify_chain_death.py 36/0`。这些数字只对 Qwen3.5 成立，
**不能移植到 Qwen4**，保留是为了说明「这套装置曾经全绿」而不是「Qwen4 也绿」。

## 文档地图

`docs/` 按主题分目录，根下只留入口文档：

| 目录 | 装什么 |
| --- | --- |
| `docs/` | 入口：`QUICKSTART.md`（从零跑通一条链）、`REPORT.md`（结题总纲）、`OPEN-ISSUES.md`（遗留问题）、`README.en.md`（英文镜像） |
| `docs/report/` | 结题六章：`01-背景与目标.md` … `06-局限与结论.md` |
| `docs/design/` | 机制、协议与规范：ARCHITECTURE / PROTOCOL-V9 / STYLE / TESTING / DESIGN / DECISIONS / SLIM-ARC 接入（计划与障碍）/ LILICORR-轻量头 / EXLLAMAV3-GPU段候选 / MOE-搬运与计算优化（+ 验证） |
| `docs/deploy/` | 构建、部署与交付：BUILD / DEPLOYMENT / CROSS-MACHINE / THREE-SEGMENT / PACKAGING / PATCHES / PATCHES-DETAIL / ANDROID-SURFACE-段接入评估 |
| `docs/measure/` | 实测：SPLIT-MEASUREMENTS / MODEL-SWAP / SPECULATION / SPECULATION-DATA / SPECULATION-MATRIX / SEGMENT-OFFLOAD / MEASUREMENT-PITFALLS / IGPU-SLOWDOWN / INDEX |
| `docs/limits/` | 边界与代价：SEGMENTED-LIMITS / KV-CACHE / MOE-SPECULATION-ECONOMICS |
| `docs/issues/` | 缺陷：`ISSUE-*.md` 四篇（定位、根因、修复判据）与 `FIXES.md`（已修复登记） |
| `docs/legacy/` | 已退场或已归档：ANTI-ROT / INVENTORY / PRIMA-ANALYSIS / PRIMA-LESSONS / TUI / CHAT-ENGINE / AUTO-ASSIGN-PLAN / BASELINE / PROGRESS / CUT-TOOL / RESPONSES-API / SAMPLING / DELIVERY / MEMORY-LIMITS / MEASUREMENTS / ISSUE-recurrent-snapshot-rollback |

最常查的几篇：

| 文件 | 管什么 |
| --- | --- |
| [ARCHITECTURE] | 层范围加载的三个机制、接力点、硬约束、什么算证据、与原生 RPC 的分界 |
| [PATCHES] | 四代补丁的构成与代际差异、rebase 到上游的记录、补丁全文 |
| [BUILD] | 从补丁到可执行文件：实测命令、开关矩阵、CPU 变体与公平基线、MSVC 坑、产物清单 |
| [SEGMENTED-LIMITS] | 每条边界的根因、影响范围、修的时候要付的代价 |
| [SPLIT-MEASUREMENTS] | v2.1 实测（v2.2 沿用）：checkpoint、MTP、DFlash、协议 v9、选型矩阵、跨机零损失 |
| [SPECULATION-DATA] · [MODEL-SWAP] | 投机实测明细（逐 prompt、k 扫描、DFlash、选型矩阵、未落盘数字）· 35B 换模型的两份权重、接受率基线、链上 13% 折扣 |
| [PROTOCOL-V9] | 协议 v5/v7/v8/v9：候选通道、验证行、远程 draft、tap、`seq_rm` 探针 |
| [CROSS-MACHINE] | 跨机实测：ROG、Surface、回环、Tailscale → Surface |
| [PATCHES-DETAIL] | 补丁细节：第四代机制表、device-buffer 修复、与上游重合明细 |
| [MEASUREMENTS] · [SPECULATION] | v2 驱动链实测（工具链已退场，归档在 `slimarc/prototype`；引用须注明口径）· 投机判定、成本模型、k 扫描、接入实测 |
| [DEPLOYMENT] | 每台放什么、拓扑怎么写、起停与观察、段挂了怎么处置、跨机要配什么 |
| [TESTING] | 判据与测试通道：测什么、怎么跑、什么算过 |
| [MEASUREMENT-PITFALLS] · [MEMORY-LIMITS] | 段内计时为什么骗人·怎么量才有效 · 内存与显存的账、校准常数、绑核纪律 |
| [IGPU-SLOWDOWN] · [SEGMENT-OFFLOAD] | 核显为什么拖慢、`-ngl` 扫描与交叉点 · 分段下 `-ngl` 的语义、段级与端到端实测、MoE 缓存、显存预算 |
| [SAMPLING] · [TUI] · [RESPONSES-API] | 采样映射 · TUI 页面与命令 · `/v1/responses` 翻译层 |
| [SLIM-ARC-接入计划] | prefetch 之外的缺页优化在什么条件下才启用 |

其余专题（`LILICORR-轻量头.md`、`ANDROID-SURFACE-段接入评估.md`、`ISSUE-*.md` 等）按上表落在对应
子目录，已退场的 v2 文档在 `docs/legacy/`。

## 许可

MIT，见 [`LICENSE`](LICENSE)。上游 llama.cpp 同为 MIT，本仓库的补丁按同一许可分发；模型权重等
第三方产物随其各自来源。

[ARCHITECTURE]: docs/design/ARCHITECTURE.md
[PATCHES]: docs/deploy/PATCHES.md
[BUILD]: docs/deploy/BUILD.md
[SEGMENTED-LIMITS]: docs/limits/SEGMENTED-LIMITS.md
[SPLIT-MEASUREMENTS]: docs/measure/SPLIT-MEASUREMENTS.md
[SPECULATION-DATA]: docs/measure/SPECULATION-DATA.md
[MODEL-SWAP]: docs/measure/MODEL-SWAP.md
[PROTOCOL-V9]: docs/design/PROTOCOL-V9.md
[CROSS-MACHINE]: docs/deploy/CROSS-MACHINE.md
[PATCHES-DETAIL]: docs/deploy/PATCHES-DETAIL.md
[MEASUREMENTS]: docs/legacy/MEASUREMENTS.md
[SPECULATION]: docs/measure/SPECULATION.md
[DEPLOYMENT]: docs/deploy/DEPLOYMENT.md
[TESTING]: docs/design/TESTING.md
[MEASUREMENT-PITFALLS]: docs/measure/MEASUREMENT-PITFALLS.md
[MEMORY-LIMITS]: docs/legacy/MEMORY-LIMITS.md
[IGPU-SLOWDOWN]: docs/measure/IGPU-SLOWDOWN.md
[SEGMENT-OFFLOAD]: docs/measure/SEGMENT-OFFLOAD.md
[SAMPLING]: docs/legacy/SAMPLING.md
[TUI]: docs/legacy/TUI.md
[RESPONSES-API]: docs/legacy/RESPONSES-API.md
[SLIM-ARC-接入计划]: docs/design/SLIM-ARC-接入计划.md
