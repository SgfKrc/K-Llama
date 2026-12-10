# K-Llama v3 计划：从 Qwen3.5 到 Qwen4 的分段重构

> **面向 Qwen4 架构 · 基于分段链与跨机 hidden 传输 · 产出 v3 引擎与验收装置**
> 状态：设计阶段（未开工） · 上游基底：`2ed8d0971`（llama.cpp 2026-12-06）

配套专题（本文只留结论与链接，详细证据在那三篇）：

| 文档 | 回答什么 |
| --- | --- |
| [`ENGINE-COMPARISON.md`](ENGINE-COMPARISON.md) | 同模型下 llama.cpp 为什么比 Strata 慢 1.5–2× |
| [`STRATA-4070-CASE.md`](STRATA-4070-CASE.md) | 4070 Laptop 8 GiB 上「+92% 预填充」的真实归因 |
| [`KVMEM-GAP.md`](KVMEM-GAP.md) | KVMem 上游差距，以及它的 Qwen4 支持为什么用不上 |

---

## 0. 为什么要有 v3

v2.2 的跨机设计围绕 **Qwen3.5 的架构假设**长出来。Qwen4 在四条里破了三条：

| v2.2 的假设 | Qwen3.5 | Qwen4 |
| --- | --- | --- |
| 每层一个 hidden，宽度 `n_embd` | ✅ 单路残差 | ❌ **四路**（`n_embd_out = 4 × n_embd`） |
| KV 随序列长度线性增长 | 只有 1/4 的层成立：每 4 层里 3 层的线性注意力 cache 恒定，仅第 4 层那次**稠密**全注意力的 KV 随长度增长 | 同样只有第 4 层那次全注意力增长，但它是**稀疏**的（indexer 选 512 个 4-token 块），另有一套 indexer KV 也随长度增长 |
| 词嵌入只有 `token_embd` | ✅ | ❌ 另有一张 **10.7 GB 的 n-gram 表**（layer 1，lazy 读） |
| 层间无跨层共享的选择结果 | ✅ | ❌ indexer 每 4 层共享一次选择 |

v3 不是「加个 arch 分支」，是把隐藏态模型、KV 模型、内存模型重写。

## 1. Qwen4 架构事实（2026-12-04 实测，UD-Q4_K_M）

```
arch = qwen4exp    file type = Q4_K - Medium (4.99 BPW)    file size = 32.76 GiB
n_ctx_train = 1048576   n_embd = 2048   n_embd_out = 8192   n_layer = 40 (n_layer_all = 41)
n_head = 16   n_head_kv = 2   n_rot = 64   n_embd_head_k/v = 256
n_ff = 0（纯 MoE）   n_expert = 256   n_expert_used = 8
```

层布局：`10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`。

每层固定 **10 个 `hc_*` 张量**（`hc_attn_{norm,down,up,inject,down_inject}` + `hc_ffn_*` 同构）——
这是四路残差的物证。**全局也有 HC**（`output_hc_{norm,down,up}`）。

layer 1 独有 `ple_{key,value,norm_key,norm_query,norm_conv,conv1d}`；全局 `per_layer_token_embd.weight`
是 **10 986 MiB** 的 n-gram 表，模型自身声明 `TENSOR_READ_LAZY`（`qwen4exp.cpp:225`）。

## 2. 三个跨机硬问题

### 2.1 跨段必须传完整 `res_hc`（8192），不是折叠后的 2048

`build_hc_combine`（`src/models/qwen4exp.cpp`）的机制：

```cpp
// residual = res_hc [n_embd, hc, T]；block_out = 2048；inject = [hc, T]
w   = 2 * sigmoid(inject);                    // 零注入退化成普通残差加
cur = residual + repeat(block_out, hc) * w;   // 四条路各自累积
```

**每层的 block 读的是四路加权均值（2048），但残差本身是四条独立累积的通道。**
`mean(res_hc)` 丢掉的正是「四路之间差异」，而下一层的 `w_norm`（`[n_embd, hc]` 逐路 gamma）
和 `hc_down`（`[8192, 256]`）恰恰要分开处理它们。

**低秩投影也不成立**：`hc_down` 的 rank-256 是**层内压缩**，不是残差状态的低秩结构。

带宽代价可接受：段边界只有一次，prefill 2048 token 是 64 MiB、decode 1 token 是 32 KiB（8192 × f32）。

**注意区分**：`t_layer_inp`（DFlash tap）是折叠成 2048 的，**那是给 draft 用的，不是跨段状态**。
v3 里这两条通道要分开。

### 2.2 线性注意力：cache 恒定，但每层两套 recurrent 状态

`qwen4exp.cpp:1420` 的注释直说：

> Read a conv history out of its own recurrent row and write the new tail back. The shared
> `build_conv_state` cannot do this: **qwen4exp has two such rows per layer.**

v2.2 的 `llama_memory_split` 按「每个 stage 管自己的 KV」设计，Qwen4 上要改成按 recurrent 状态，
且**每层两套**（attention 侧 + conv 侧）。

### 2.3 Indexer：独立 KV + 4:1 池化

读 `build_qsa_sel` 后的真实机制（与「选 2048 个 token」的说法有出入）：

- **indexer 有自己的 KV**（`llama_memory_hybrid_idx`），和 attention KV 是两套
- 每 token 写两行：`raw key`（不池化/不 norm/不 rope）+ `pooled key`（每 `kpool=4` 个 raw key 平均后 norm+rope）
- `n_top_pool = indexer_top_k / kpool = 2048 / 4 = **512**`，选中的 512 个 block 全部 4 个 cell 一起保留
- **稀疏粒度是 block（4 token），不是 token**

**跨段解法**：段边界对齐到 `kpool` 的倍数（`0:32` 天然满足），head 段把 pooled key + 尾部未池化
raw key 传给 tail。传输量约 **16 B/token**，对比跨段隐态的 32 KB/token 可忽略。

`dsv4_compress_ratios[il]` 是 per-layer 数组，某段若没有 QSA 层（如 `0:3`）就完全不需要 indexer。

## 3. 兼容性策略：抛弃 Qwen3.5

**不再进一步维护 Qwen3.5 相关内容**，**不保证 v3 接入 Qwen4 后对旧架构
兼容**（双轨会让数据流分叉），旧版本可追溯。

| 项 | 处置 |
| --- | --- |
| `split_arch_exports_pre_norm()` | `{qwen35, qwen35moe}` → `{qwen4exp}` |
| `verify.sh` 各组 | 模型从 Qwen3.5-2B 换成 Qwen4 小尺寸（4B 发布后）；之前用 35B + 短上下文 |
| `tests/dflash-taps.cpp` | 保留逻辑，模型与 tap 列表换成 Qwen4 的 `[19,23,27,31,35]` |
| v2.2 三补丁 | 冻结，不再随 v3 重导 |
| `docs/` 的 Qwen3.5 实测 | 标 `[v2.2 归档]`，不删 |

## 4. 里程碑

**M0 摸清 Qwen4**（进行中）

- [x] 模型下载（35.48 GB，`D:\qwen4`）与整模 CPU 推理（5.3 t/s）
- [x] n-gram 表 lazy 机制确认（`TENSOR_READ_LAZY` + `llama_prefetch_rows`）
- [x] 三个跨机问题的代码结论（§2）
- [x] 宽度/白名单/warmup 三处改动（qwen35 smoke 22 项全过，Qwen4 服务能起）
- [ ] **state 通道**：tail 段的图装不下 8192（见 §7 已知阻塞）

**M1 跨段状态模型** — 三条通道的协议设计（8192 隐态 + indexer 前缀 KV + recurrent 两套）

**M2 协议 v11** — 按 M1 改 `llama-split-proto.h`，`body_layout` 加 scope section

**M3 验收装置** — 等 Qwen4 4B/27B，或先用 35B；`verify.sh` 全组换模型

**M4 文档与收尾** — README、v2.2 归档说明

## 5. 对照基线

切机的定位是「让烂设备也能参与」，不是「让大模型跑起来」——后者社区已用低精度单机解决。
但**对单个设备而言装一段和装整模都是单机**，所以能提升整模的优化大部分也能提升单段。

**必须打过的对手**（RTX 4070 Laptop 8 GiB + AMD Ryzen 7 7745HX + 32 GiB RAM + NVMe，2026-12-04）：

| 输入 | 生成速度 | 配置 |
| --- | ---: | --- |
| 32.7K | **62.0 t/s** | 512K 上下文、INT8 KV、UD-IQ2_XXS、DFlash2 + lookup |
| 131.1K | 58.3 t/s | 同上 |
| 262.1K | 48.9 t/s | 同上 |
| 523.1K | 37.5 t/s | 同上 |

**投机方式对比**（同机同日、Strata 0.1.73、单请求）：无草稿 46.0 / DFlash2 单开 48.3 /
**DFlash2 + lookup 60.1**（短聊口径）/ **MTP 仅 4.0**（低精度小显存下 MTP 是负收益）。

**注意 70.4 t/s 不要与 60.1 并列**：那个数是代理会话后续轮（缓存命中 70.7%），不是 fresh prompt；仓库 `docs/` 里没有这个数，唯一出处是 `.qlh_tmp/sisyph/results/bench-dflash2-lookup/README.md`（2026-12-05）。

**不可替代处**：显卡稀烂或没独显的机器，跑不动哪怕 2-bit 的 12–16 GB，但能扛 head 或 tail 的几层。

**关于 KV 量化不预设必需**：1M 档用 Q4_0 KV 只有 10.2 t/s，但那是 context 长度差 2 倍 + 权重缓存被挤薄，
**不能直接归因于 KV 量化**。先测 F16 KV 在目标 context 下的表现，不够再上 INT8。

## 6. 性能移植清单

**两条教训先记住**（详细证据见 [`STRATA-4070-CASE.md`](STRATA-4070-CASE.md) §0）：

1. **「快路径被静默关掉」比「代码慢」更常见**。那份案例的 +92% 预填充主因是 layer-major
   因一次 `cudaHostAlloc` 失败被关掉（`mlock failed` → `no pinned RAM` → `layer-major off`），
   解开它只有 60 行。**做完任何优化都要先问「它会不会因某个资源拿不到而静默退化」。**
2. **配方不对等会污染归因**。那份案例原档 1280 子块+953 槽，日用档 2048+1000 槽。
   **测 v3 改动时基准必须同配置。**

### 6.1 P0（天级）

| 项 | 内容 | 成本 | 碰 `split_*` |
| --- | --- | --- | --- |
| **P0-1** | **锁页优先、普通内存兜底**：`cudaHostAlloc` / pinned 失败不得关闭快路径 | **0.5–1 天，~60 行** | 否 |
| **P0-2** | **profile 预填**：加载时按离线热专家排名预填缓存槽 | 2–3 天，~200 行 | 否 |
| **P0-3** | **DFlash2 selector 存 Q4_0** | **0.5 天，C++ 零改动** | 否 |

**P0-1 对段尤其重要**：段加载的模型小，pinned 预算更小，更容易碰上「失败 → 快路径关掉」，
而这种现象在本机很难发现——会以为是网络慢。

**P0-2 的方法**：两段式，探索档激进换入（每 2 窗口换 96 个）→ 稳定档（12 换入 / 64 上限 / 衰减 0.90）。
产物格式不必兼容 Strata 的 `STRP`。

**P0-3 的做法**：`src/models/dflash2.cpp` 已有 `dflash_selector_prev/next`，查表走 `ggml_get_rows`，
对任意量化类型可用——**改量化脚本即可，C++ 一行不用改**。收益：显存 416 → 242 MiB，decode gather
带宽降到 28%（每行 256 值 bf16 512 B → Q4_0 144 B）。

### 6.2 P1（周级）

| 项 | 内容 | 成本 | 冲突 |
| --- | --- | --- | --- |
| **P1-1** | **层外循环 prefill（super-chunk）**：`S = k × ubatch`，一个 expert 权重服务 S 个 token | 3–6 周 | 否（改图调度） |
| P1-2 | 去门铃（device 写 ids 到 pinned + 主机 helper 线程轮询） | 2–3 周 | **是**（每 stage 自成图） |
| P1-3 | 跨块 KV 复用判据（给 v3 前缀 KV 用） | 2–3 天 | 部分 |
| P1-4 | 按需拉取 KV 页（稀页直送，源头是 llama.cpp PR #33774） | 1–2 周 | 部分 |
| **P1-5** | **段间流水**：`decode_split` 按 head 的 ubatch 驱动，tail 算第 k 块时 head 算第 k+1 块 | 2–3 周 | 否（改驱动循环） |

**P1-1 是单机收益**：Llama.cpp 的 prefill 是 batch 外循环，每个 ubatch 把所有层用到一次 expert；
改成层外循环后同一个 expert 权重只搬一次。它的价值与是否跨机无关。

**P1-1 也可能解掉 P1-2 的冲突**：Strata 已证明层外循环与按层切机可共存
（`prefill.cpp:8570-8577`），段边界 = super-chunk 边界而非层边界，段间只传 `T×D` 行 residual。
**先做 P1-1 再看要不要 P1-2。**

**P1-5 的代码证据**（2026-12-06 实测于 qwen35-2b，`-ngl 0`）。K-Llama 现在的段间是**串行等**，三条事实：

1. `decode_split`（`src/llama-context.cpp:3876`）第一件事是 `decode_plain(batch_inp)`——整个逻辑批（含它的全部 ubatch，`mctx->next()` 循环）算完才往下走；
2. `split_gather_hidden(split_synced(this), ...)`——`split_synced` 的构造函数就是 `ctx->synchronize()`（`:2870`），头必须完全完成才能取第一行 hidden；
3. `split_drive_local`（`:3843`）逐段 `build hop → decode → split_synced(stage)`，每段之间都有一次同样的硬同步；远端路径是一帧一发一收。

**流水要插在 ubatch 层，不是 decode 层**：head 内部本来就按 `-ub` 分块跑，只是这个循环被关在 `decode_plain` 里。三处改造：`decode_split` 改成按 head 的 ubatch 驱动；`split_synced` 的 `synchronize()` 换成「等 head 第 k 块完成」的 event/semaphore（`ev_layer_inp_written` / `ev_layer_inp_read` 在 `layer_inp_dev` 通道里已存在，可复用）；最后一层的 logits/row 按 ubatch 收集后汇总（`split_logit_plan` 现在假设「一次调用一次回答」）。

**串行是 prefill 的实现选择，不是自回归的必然**：decode 单 token 确实不能流水（token n+1 要等 token n 的全部层），但 prefill 的一个 chunk 里 2048 个 token 是一次矩阵乘法算完的，段 0 算 chunk k+1 时段 1 可以算 chunk k。Strata 就是这么做的（`prefill.cpp:9936` 的 `std::async`），稳态下两段并行、领先一个 chunk。

**黑盒测法为什么测不出来**：`-ngl 0` 下两段共用同一批 CPU 核、总工作量都是同样多的层，所以「流水」与「串行等」的预期吞吐相同（实测三组配置的差异在 8% 噪声内）。**这种测法只在两段跑在不同设备上时才有判别力**——本机只有一块 RTX 4060 Laptop（8 GB），且 `-ngl` 对 head/tail 是同一份参数，无法只给一段。要判定需要造一个「head 在 GPU、tail 在 CPU」的小 harness：串行时 `t(20+4) ≈ t(20) + t(4)`，流水时 `≈ max + 一个 chunk`。

### 6.3 明确不跟

| 项 | 理由 |
| --- | --- |
| GDN chunked | RTX 3060 上 0.73× |
| foresight swap slots | 实测全负 |
| 换量化格式（Strata 的 4.19 bpw pack） | 丢 GGUF 生态 |
| 路由偏置 `STRATA_ROUTE_PRIOR` | 改 logits，不能默认开 |
| 三阶权重池 / 并行 KV staging pool | 架构不同（跨机传 hidden ≠ 本机三层搬运） |

### 6.4 一个反直觉数据

Strata 在 **3×Tesla 32GB 跑 Q8（全常驻、零 miss）** 时仍 **105 vs llama.cpp 51**。即使 expert tier
完全不起作用，它还有约 2×——来自 MTP 投机、每层 launch/sync 数、QSA 在 llama.cpp 里退化成普通 op
（`qwen4exp.cpp:497-502` 明写「the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it
scores with plain ops」）。

### 6.5 v1「资源抽象」留档

v1 提过「让引擎不知道是否分布式，只知道 GPU / RAM / SSD 资源」，膨胀成屎山后放弃。**思想对上
Strata 的流水断裂**，但**不做**：轻量形态可能是「每层问一次某张量在哪、代价多少」，而不是
「全局资源池对象穿在数据流上」——后者正是 v1 失败的原因。

## 6.6 与设备调度线（旧 v3）的关系

`docs/design/` 下另有一条 **2026-11-14 定稿的「设备调度线」**：`V3-GOAL.md`（让设备分配成为显式策略）、
`V3-STAGE-SWITCH.md`（阶段化 graph 切换）、`V3-IGPU-ROLE.md`（核显的算术强度归因）。

**它与本文是两条正交的线**：

| | 设备调度线（旧 v3） | 本文（Qwen4 分段线） |
| --- | --- | --- |
| 切什么 | **同一台机器内**，prefill 与 decode 分给不同设备 | **模型的层**分给不同机器 |
| 判据 | 算术强度（111 FLOP/byte → m≈31） | 段边界宽度（`n_embd_out()`） |
| 现状 | prefill 走核显 / decode 走 CPU **已被 `op_offload` 的 m≥64 阈值隐式实现** | attach 通、`/completion` 500 |

**它值得保留的洞察**：那条线的价值主张是「**把碰巧这样跑变成声明式地这样跑**」——这和 Strata 的
「按资源代价调度」是同一个思想。`ENGINE-COMPARISON.md` 里说的「每层问一次某张量在哪、代价多少」
正是它的轻量形态。

**但 Qwen4 让它的前提部分失效**：10.7 GB 的 n-gram 表与 8192 宽的四路残差让核显的内存预算更紧，
111 FLOP/byte 的判据也要按新层布局重算。**结论保留，参数要重测**——三条文档开头都已标注。

## 7. 风险与未决

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| **state 通道未通**（已知阻塞） | tail 段的图装不下 8192；`/completion` 500 | 复用 MTP 的 `llm_graph_input_embd_h` + `build_inp_embd_state`：`llama_batch_ext_select_n_embd_state` 对宽残差 arch 返回 `n_embd_out()`、hop 补 state 行、qwen4exp 在 `layer_lo > 0` 时用 state 作 `res_hc` 初值 |
| 10.7 GB n-gram 表压在 head | head 内存预算紧张 | 已确认可 lazy 留盘（社区实测代价 1.5–3%），但跨机 I/O 延迟要实测 |
| indexer 状态跨段 | 协议要新增 scope 通道 | 段边界对齐 `kpool`；量小（16 B/token） |
| Qwen4-4B 未发布 | 验收没有小模型 | 用 35B + 短 context 过渡 |
| 上游高速迭代 | rebase 成本 | 每周跟一次（已实测 15 分钟量级） |

## 8. 当前状态（2026-12-06）

| 项 | 值 |
| --- | --- |
| fork 分支 | `rebase/onto-20261115` @ `154db279b`（13 提交，基 `2ed8d0971`，已推 `mine`） |
| 本仓分支 | `slimarc/v3` |
| 能跑 | Qwen4 整模 CPU 5.3 t/s；分段 `split_attach` 通过、服务能起、warmup 不崩 |
| 不能跑 | `/completion` 500（tail 消费不了 8192，§7 第一条） |
| 下一步 | state 通道（M1 的正式开工） |
