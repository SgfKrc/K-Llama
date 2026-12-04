# K-Llama v3 计划：从 Qwen3.5 到 Qwen4 的分段推理重构

> **面向 Qwen4 架构 · 基于分段链与跨机 hidden 传输 · 产出 v3 引擎与 v3 验收装置**
> 状态：**设计阶段**（未开工）
> 更新日期：2026-12-04
> 上游基底：`59b716523`（llama.cpp 2026-12-04）

---

## 0. 为什么要有 v3

v2.2 的跨机设计是围绕 **Qwen3.5 的架构假设**长出来的：

| v2.2 的假设 | Qwen3.5 的事实 | Qwen4 的事实 |
|---|---|---|
| 每层一个 hidden 通道，宽度 `n_embd` | ✅ 单路残差 | ❌ **四路残差流**（`n_embd_out = 4 × n_embd`） |
| KV cache 随序列长度线性增长 | ✅ 稠密注意力（每 4 层一次） | ❌ **线性注意力 + 稀疏注意力**（cache 恒定 / indexer 选 2048） |
| 词嵌入只有 `token_embd` | ✅ 一张表 | ❌ **多一张 10.7 GB 的 n-gram 表**（layer 1，lazy 读） |
| 层间无跨层共享的选择结果 | ✅ 无 | ❌ **Indexer 每 4 层共享一次 2048-token 选择** |

**四条里有三条是硬冲突。** v3 不是「加个 arch 分支」，是把 v2.2 的隐藏态模型、KV 模型、内存模型全部重写。

---

## 1. Qwen4 架构事实（基于 2026-12-04 实测）

```
arch              = qwen4exp
file type         = Q4_K - Medium (4.99 BPW)
file size         = 32.76 GiB
n_ctx_train       = 1048576
n_embd            = 2048
n_embd_out        = 8192         ← 四路残差流
n_layer           = 40   (n_layer_all = 41，含 1 层 MTP)
n_head            = 16   n_head_kv = 2   n_rot = 64
n_embd_head_k/v   = 256
n_ff              = 0            ← 纯 MoE，走 n_ff_exp
n_expert          = 256  n_expert_used = 8 (+1 shared)
```

**层布局**（`Hidden Layout: 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`）：

- 每 4 层一个循环：3 层 **Gated DeltaNet**（线性注意力，KV 恒定）+ 1 层 **Qwen Sparse Attention**（Indexer 选 2048 token）
- 每层后面都跟 MoE
- **每层 10 个 HC 张量**：`hc_attn_{norm,down,up,inject,down_inject}` + `hc_ffn_{...}`（同样 5 个）
- **全局也有 HC**：`output_hc_{norm,down,up}`
- **layer 1 独有**：`ple_key` / `ple_value` / `ple_norm_key` / `ple_norm_query` / `ple_norm_conv` / `ple_conv1d`
- **全局 n-gram 表**：`per_layer_token_embd.weight`（**10,986 MiB**，`TENSOR_READ_LAZY` 硬编码）

---

## 2. 三个跨机硬问题

### 2.1 四路残差：`t_layer_inp` 折叠后是 2048，但**每层内部**要 8192

**好消息（已确认）**：上游 `qwen4exp.cpp:353` 的 `hc_stream_mean` 已经把四路求平均折叠成 `[n_embd, T]`，所以 **DFlash 的 tap 和跨机隐态传输仍然是 2048 宽**，v2.2 的协议**不用改宽度**。

**坏消息**：这意味着一件事——

> **跨机传的 2048 是「四路的均值」，不是「四路本身」。**

对 DFlash 这种「只要一份 hidden 做 draft」的消费者，均值够用（上游就是这么设计的）。但对**真正的分段推理**，这是个问题：

- head 段算完 32 层，四路残差 `res_hc[8192]` 是**层间的完整状态**
- 如果只把 `mean(res_hc) → 2048` 传给 tail 段，**tail 段收到的不是 head 的真实输出**
- Qwen4 的 HC 不是「四份同样的东西」，是 `hc_attn_down`（rank-256 瓶颈）压缩后再 `hc_attn_up` 展开的**四条不同分支**，均值会把它们混掉

**这是 v3 最核心的设计问题：跨段边界到底传什么？**

**答案已由代码确定：必须传完整 `res_hc`（8192），方案 C 不成立。**

读 `build_hc_combine`（`qwen4exp.cpp`）后的机制：

```cpp
// residual = res_hc  [n_embd, hc, nt]   ← 每一路独立累积
// block_out = 2048                       ← attention / ffn 的输出，已经折叠过
// inject   = [hc, nt]                    ← 每路一个标量权重
w   = 2 * sigmoid(inject);               // 零注入时退化成普通残差加
cur = residual + repeat(block_out, hc) * w;
```

拆开看是两件事：

1. **每层的 block（attention/ffn）读到的是「四路加权均值」** — `build_hc_mix` 里的 `ggml_dsv4_hc_pre_gated(xn, gate, 1/hc)`，输出 2048
2. **但残差本身是四条独立累积的通道** — `cur = residual + block_out * w[c]`，每条路的 `w[c]` 不同

**所以均值是有损的**：`mean(res_hc)` 丢掉的是「四条路之间的差异」，而下一个 HC 层恰恰要用 `w_norm`（`[n_embd, hc]` 的逐路 gamma）和 `hc_down`（`[8192, 256]`）分开处理它们。

三个候选的结论：

| 方案 | 传输量 | 正确性 | 判定 |
|---|---|---|---|
| A. 传折叠后的 mean | 2048 | ❌ 数学上不对 | 否决 |
| **B. 传完整 `res_hc`** | **8192** | ✅ 正确 | **采用** |
| C. 传低秩投影 | 256×4 | ❌ 残差没有低秩结构 | 否决 |

**为什么 C 不成立**：`hc_down` 的 rank-256 是**每层内部的**压缩（`xn` → `lo` → 激活 → `up` → gate），不是残差状态本身的低秩结构。残差是 `res[c] += block_out * w[c]` 逐路累积出来的，四条路各自独立演进，任何把它们压到共享子空间的投影都会丢失后续层要用的信息。

**带宽代价可以接受**：

| 场景 | v2.2（2048） | v3（8192） | 倍数 |
|---|---|---|---|
| prefill 2048 token | 16 MB | **64 MB** | 4× |
| decode 1 token | 32 KB | **128 KB** | 4× |

**段边界只有一次**（head 算完 N 层传给 tail），不是每层一次，所以绝对量仍然很小。**瓶颈不在带宽，在协议与内存。**

**另一处必须注意**：`t_layer_inp`（DFlash tap）是 fold 成 2048 的，**那是给 draft 用的，不是跨段状态**。v3 里这两条通道要分开——tap 仍传 2048，跨段隐态传 8192。

### 2.2 线性注意力：cache 恒定，但**跨段的 recurrent 状态要精确同步**

Gated DeltaNet 的 cache 是**固定大小的 recurrent 状态**（不是 KV），这对分段是**好消息**——传输量小、不随长度增长。

但 v2.2 的 `llama_memory_split` 是按「每个 stage 管自己的 KV」设计的。Qwen4 上要变成：

- **每段的 recurrent 状态**独立演进
- 跨段的 `seq_rm` / `seq_cp` 要作用在 **recurrent 状态**上，不是 KV cache
- **checkpoint / state_restore** 要能序列化 recurrent 状态（Qwen4 的 `build_conv_state_at` 就有一个 per-sequence 的 conv 历史）

`qwen4exp.cpp:1420` 的注释说得很直接：

```
// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
```

**每层两套 recurrent 状态**（attention 侧 + conv 侧）——v2.2 的单状态假设不成立。

### 2.3 Indexer：每 4 层共享的 2048-token 选择

Qwen Sparse Attention 的 Indexer 在每 4 层一次的稀疏层里**选出 2048 个 token**（512 blocks），然后这 4 层共用这个选择。

**跨段时的问题**：

- 如果稀疏层在 tail 段，但 indexer 需要看到 head 段所有 token 的 KV → **tail 段看不到**
- indexer 的输入是什么？如果是「最近 N 个 token 的 hidden + 全局 K」，那 head 段的 hidden 要传过来
- **这个选择结果是 per-sequence、per-4-层组的状态**，协议里没有这个概念

**v3 必须新增一个「scope 传输」通道**，或者证明 indexer 可以完全在某一段内独立运行。

---

## 3. 兼容性策略：**抛弃 Qwen3.5**

按用户决定（2026-12-04）：

- **不再进一步维护 Qwen3.5 相关内容**（`qwen35` / `qwen35moe` 的专项修复、验收组、文档）
- **不保证 v3 接入 Qwen4 后对旧架构仍然兼容**（出于代码质量考虑，不为兼容性保留双轨）
- **旧版本可追溯**：v2.2 分支与补丁保持原样，标签/分支历史不删

**具体做法**：

| 项 | 处置 |
|---|---|
| `split_arch_exports_pre_norm()` 白名单 | 从 `{qwen35, qwen35moe}` 换成 `{qwen4exp}` |
| `verify.sh` 组 1–15 | 模型从 Qwen3.5-2B 换成 Qwen4 小尺寸（**4B 发布后**）；在此之前用 35B 但不跑全套 |
| `tests/dflash-taps.cpp` | 保留逻辑，模型与 tap 列表换成 Qwen4（`[19,23,27,31,35]`） |
| v2.2 的三补丁 | **冻结**，不再随 v3 重导 |
| `docs/` 里 Qwen3.5 的实测数据 | 标 `[v2.2 归档]`，不删 |

---

## 4. 里程碑

### M0：摸清 Qwen4（**进行中**）

- [x] 模型下载（35.48 GB，`D:\qwen4`）
- [x] rebase 到 `59b716523`（Qwen4 conversion 支持）
- [x] 整模加载 + CPU 推理（5.3 t/s）
- [x] n-gram 表 lazy 机制确认（`TENSOR_READ_LAZY` + `llama_prefetch_rows`）
- [ ] **读 `build_hc_mix`，判断方案 A/B/C**（2.1 的核心）
- [ ] **读 Indexer 的输入依赖**（2.3）
- [ ] **切 `0:32 / 32:40` 实测**（内存够时）

### M1：跨段状态模型（设计）

- [ ] 决定 `res_hc` 的传输方案（A/B/C）
- [ ] recurrent 状态的分段模型（每层两套状态）
- [ ] Indexer scope 的传输通道（或证明不需要）
- [ ] **放弃** v2.2 的「单路 hidden + 单状态」抽象

### M2：协议 v11

- [ ] 按 M1 的结论改 `llama-split-proto.h`
- [ ] `body_layout` 加 scope section
- [ ] `static_assert` 钉死新布局

### M3：验收装置

- [ ] 等 Qwen4-4B/27B 发布（或先用 35B）
- [ ] `verify.sh` 全组换模型
- [ ] DFlash2 端到端（`RadixArk/Qwen4-35B-A3B-Dflash2` 已训完）

### M4：文档与收尾

- [ ] README 从 v2.2 更新到 v3
- [ ] 根 README 的「适用范围」改 Qwen4
- [ ] v2.2 归档说明

---

## 5. 风险与未决

| 风险 | 影响 | 缓解 |
|---|---|---|
| **四路残差必须全传** | 带宽 ×4，跨机成本上升 | 先验证 `build_hc_mix` 是否有低秩结构 |
| **10.7 GB n-gram 表压在 head** | head 内存预算紧张 | 已确认可 lazy 留盘，但要实测跨机 I/O 延迟 |
| **1M context 的 indexer 状态** | 协议要新增 scope 通道 | 先证明 indexer 可段内独立 |
| **Qwen4-4B 未发布** | 验收没有小模型 | 用 35B + 小 context 过渡 |
| **上游还在高速迭代** | rebase 成本 | 锁定 `59b716523`，等 Qwen4 生态稳定再跟 |

---

## 6. 当前状态（2026-12-04）

| 项 | 值 |
|---|---|
| fork 分支 | `rebase/onto-20261115` @ `d8b155e68`（13 提交，基 `59b716523`） |
| K-Llama 分支 | **`slimarc/v3`**（从 `slimarc/v2.2` 分出） |
| 模型 | `D:\qwen4`（Q4_K_M 32.76 GiB + MTP + mmproj） |
| 能跑 | 整模 CPU 5.3 t/s；切机**未测** |
| 下一步 | **读 `build_hc_mix`**，决定跨段传 2048 还是 8192 |
