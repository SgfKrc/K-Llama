# K-Llama v3 计划：从 Qwen3.5 到 Qwen4 的分段重构

> 状态：**方案**
> 更新日期：2026-12-17
> 适用范围：llama.cpp `5e06f582c`（基于 `26c4f74c7`）的 Qwen4 分段链、跨机 hidden 传输和验收装置。

| 文档 | 回答什么 |
| --- | --- |
| [`KVMEM-GAP.md`](KVMEM-GAP.md) | KVMem 上游差距，以及它的 Qwen4 支持为什么用不上 |

---

## 0. 为什么要有 v3

v2.2 和 v3 都能按源层划分状态。Qwen4 改变了段间残差宽度和每段的本地存储需求。

| 项目 | Qwen3.5 | Qwen4 |
| --- | --- | --- |
| 每行残差 | 单路 `n_embd` | 四路 `n_embd_out = 4 × n_embd` |
| 随上下文增长的状态 | 每组第 4 层的稠密注意力 KV | 每组第 4 层的 QSA KV 和该层自己的 indexer |
| 词嵌入 | `token_embd` | 另有 10.73 GiB 的 n-gram 表，由第 1 层使用 |

## 1. Qwen4 架构事实（2026-12-04 实测，UD-Q4_K_M）

```
arch = qwen4exp    file type = Q4_K - Medium (4.99 BPW)    file size = 32.76 GiB
n_ctx_train = 1048576   n_embd = 2048   n_embd_out = 8192   n_layer = 40 (n_layer_all = 41)
n_head = 16   n_head_kv = 2   n_rot = 64   n_embd_head_k/v = 256
n_ff = 0（纯 MoE）   n_expert = 256   n_expert_used = 8
```

层布局：`10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`。

每层有 `hc_attn_*` 和 `hc_ffn_*` 两组 HC。`down` 与 `inject` 可合并存为 `down_inject`（`qwen4exp.cpp:270`）。输出头另有 `output_hc_{norm,down,up}`。

layer 1 独有 `ple_{key,value,norm_key,norm_query,norm_conv,conv1d}`；全局 `per_layer_token_embd.weight`
是约 10,987 MiB 的 n-gram 表，加载时声明 `TENSOR_READ_LAZY`（`qwen4exp.cpp:231`）。

## 2. 三个跨机硬问题

### 2.1 段间需要完整的 `res_hc`（8192）

`src/models/qwen4exp.cpp:446` 的 `build_hc_combine` 将 2048 宽的 block 输出分别按 `2 × sigmoid(inject)` 加权，累加到四路残差中。零注入时各路权重为 1。

**每层的 block 读的是四路加权均值（2048），但残差本身是四条独立累积的通道。**
`mean(res_hc)` 丢掉的正是「四路之间差异」，而下一层的 `w_norm`（`[n_embd, hc]` 逐路 gamma）
和 `hc_down`（`[8192, 256]`）恰恰要分开处理它们。

`hc_down` 的 rank-256 只用于层内计算。llama.cpp 的 DFlash tap 是 2048 宽的折叠值，需与跨段残差分开。
每个边界的 FP32 残差为 32 KiB/token，2048 个 token 需 64 MiB。

### 2.2 线性注意力：cache 恒定，但每层两套 recurrent 状态

`qwen4exp.cpp:1718` 将注意力递归矩阵和卷积历史放在独立的 recurrent 行。两者由持有该层的段保存和回滚，长度恒定。

### 2.3 每个 QSA 层独立维护 indexer

`llama_memory_hybrid_idx` 在注意力 KV 之外保存 indexer。`indexer_kpool_row=2` 为 raw 和 pooled key 预留空间。
每 4 个 token 池化，`indexer_top_k / kpool = 2048 / 4 = 512`，另处理未满块的尾部。
`src/models/qwen4exp.cpp:506` 共享池化输入布局，各层按自己的投影权重算 key 并按层读写（`:288`、`:1044-1052`）。
`src/llama-memory-hybrid-idx.cpp:616` 按层寻址。区间从中间开始时仍按源层确定 GDN 或 QSA（`qwen4exp.cpp:164`）。

`kpool` 约束 token 维度，层切点无须取 4 的倍数。固定范围的 hop 不传 indexer、KV 或 recurrent。
迁移层归属时，需将这些状态与对应层一起迁移。`[0,3)` 仅含 GDN 和 PLE，适合做固定大小的迁移实验。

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
- [x] 宽度、白名单、warmup 三处改动（qwen35 smoke 22 项全过，Qwen4 本地调试链能起）
- [ ] **state 通道**：tail 段的图装不下 8192（见 §7 已知阻塞）

**M1 跨段状态模型** 让本地 tail 和远程段都能消费 8192 宽的 state，按段保存和恢复 recurrent、QSA 与 PLE。

**M2 协议 v11** 在 `llama-split-proto.h` 明确边界格式、窗口序号、提交与恢复语义，层迁移单独设计。

**M3 验收装置** 以 35B-A3B 重建 `verify.sh`，覆盖非整组切点、部分池化块和投机回滚。

**M4 文档与收尾** — README、v2.2 归档说明

## 5. 对照基线

用同一目标机器、权重、KV、请求和草稿设置做整模对照。分别判断扩大可运行容量、单请求提速和多用户吞吐。分段后需重查实际启用的内核和驻留率。

以下是第三方配置参考（RTX 4070 Laptop 8 GiB + AMD Ryzen 7 7745HX + 32 GiB RAM + NVMe，2026-12-04）。

| 输入 | 生成速度 | 配置 |
| --- | ---: | --- |
| 32.7K | **62.0 t/s** | 512K 上下文、INT8 KV、UD-IQ2_XXS、DFlash2 + lookup |
| 131.1K | 58.3 t/s | 同上 |
| 262.1K | 48.9 t/s | 同上 |
| 523.1K | 37.5 t/s | 同上 |

**投机方式对比**（同机同日、Strata 0.1.73、单请求）：无草稿 46.0 / DFlash2 单开 48.3 /
**DFlash2 + lookup 60.1**（短聊口径）/ **MTP 仅 4.0**（低精度小显存下 MTP 是负收益）。

**注意 70.4 t/s 不要与 60.1 并列**：那个数是代理会话后续轮（缓存命中 70.7%），不是 fresh prompt；仓库 `docs/` 里没有这个数，唯一出处是 `.qlh_tmp/sisyph/results/bench-dflash2-lookup/README.md`（2026-12-05）。

无法装下整模的设备仍可参与前段或尾段计算。能否提速取决于专家换入减少的时间能否覆盖段间通信与额外计算。

**关于 KV 量化不预设必需**：1M 档用 Q4_0 KV 只有 10.2 t/s，但那是 context 长度差 2 倍 + 权重缓存被挤薄，
**不能直接归因于 KV 量化**。先测 F16 KV 在目标 context 下的表现，不够再上 INT8。

## 6. 性能移植清单

**两条教训先记住**：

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
| P1-2 | 先测已有 CUDA 图内 MoE 缓存，再评估需要主机参与的 miss 路径 | 待测 | 每段独立建图 |
| P1-3 | 跨块 KV 复用判据（给 v3 前缀 KV 用） | 2–3 天 | 部分 |
| P1-4 | 按需拉取 KV 页（稀页直送，源头是 llama.cpp PR #33774） | 1–2 周 | 部分 |
| **P1-5** | **段间流水**：`decode_split` 按 head 的 ubatch 驱动，tail 算第 k 块时 head 算第 k+1 块 | 2–3 周 | 否（改驱动循环） |

P1-1 让一个 expert 权重服务多个 ubatch。Strata 的 layer-major prefill 可在层范围间交接残差（`prefill.cpp:10542`），
但分段加 prompt taps 时有退化条件（`:9538`）。`std::async` 交接见 `:9162`、`:10919`。

P1-5 的依据在 `src/llama-context.cpp:3920`。`decode_split` 先算完整逻辑批，再由 `split_synced` 同步并收集 hidden（`:2931`、`:3947`）。
`split_drive_local`（`:3886`）按段驱动，远程路径一发一收。可让 `decode_split` 按头段 ubatch 驱动，
用分块事件替代整段同步，`split_logit_plan` 按块收集后汇总。设备通道要先支持 8192 宽行（`qwen4exp.cpp:615`）。

2026-12-06 的 qwen35-2b、`-ngl 0` 三组差异在 8% 噪声内。两段共用 CPU 核，无法区分串行与重叠。
应以独立设备、分块时间线确认 prefill 的重叠。单请求无投机 decode 仍需等上一 token 的全部层算完。

### 6.3 明确不跟

| 项 | 理由 |
| --- | --- |
| GDN chunked | RTX 3060 上 0.73× |
| foresight swap slots | 实测全负 |
| 换量化格式（Strata 的 4.19 bpw pack） | 丢 GGUF 生态 |
| 路由偏置 `STRATA_ROUTE_PRIOR` | 改 logits，不能默认开 |
| 三阶权重池 / 并行 KV staging pool | 架构不同（跨机传 hidden ≠ 本机三层搬运） |

### 6.4 历史跑分的适用范围

三张 Tesla 的 Q8 同机案例涉及旧版 llama.cpp 和 MTP，未分离投机、QSA 和内核调度的贡献。

### 6.5 v1 的资源调度

v1 把所有资源放入统一对象，生命周期和数据流耦合过深。可在各段内部单独评估权重位置及搬运成本，远程专家还需核算每层同步。

### 6.6 与设备调度线的关系

`V3-GOAL.md`、`V3-STAGE-SWITCH.md`、`V3-IGPU-ROLE.md` 讨论单机按 prefill 和 decode 分配设备。
旧模型上 `op_offload` 的 m≥64 阈值会影响设备选择。Qwen4 的 PLE 和四路残差改变内存预算，原有 111 FLOP/byte、m≈31 的判据需要重测。

## 7. 风险与未决

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| **state 通道未通**（已知阻塞） | tail 段的图装不下 8192；`/completion` 500 | 复用 MTP 的 `llm_graph_input_embd_h` + `build_inp_embd_state`：`llama_batch_ext_select_n_embd_state` 对宽残差 arch 返回 `n_embd_out()`、hop 补 state 行、qwen4exp 在 `layer_lo > 0` 时用 state 作 `res_hc` 初值 |
| 远程段拒绝宽度不等 | `QLH_ALLOW_WIDE_HOP=1` 只放开头段 | 同步修改 `tools/split-stage/main.cpp:1206` 的协商和接收路径 |
| 10.73 GiB n-gram 表在头段 | 头段内存和 I/O 压力 | 按需读取，测本地 SSD 与缓存命中 |
| 切换层归属 | 失去 QSA 尾行或 recurrent 会导致前缀错位 | 源层映射、前缀校验与整段恢复测试 |
| 上游高速迭代 | rebase 成本 | 每周跟一次（已实测 15 分钟量级） |

## 8. 当前状态（2026-12-15）

| 项 | 值 |
| --- | --- |
| fork 分支 | `rebase/onto-20261115` @ `5e06f582c`（13 提交，基 `26c4f74c7`，已推 `mine`） |
| 本仓分支 | `slimarc/v3` |
| 能跑 | Qwen4 整模 CPU 5.3 t/s。开启调试开关后本地分段能启动 |
| 不能跑 | 默认拒绝宽 hop，调试链 `/completion` 500，远程段另有检查（§7） |
| 下一步 | state 通道（M1 的正式开工） |
