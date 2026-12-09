<p align="center">
  <img src="docs/assets/banner.svg" alt="K-Llama — Llama.cpp for Kircheis" width="100%">
</p>

# K-Llama v3

**按层分段的 llama.cpp 分布式推理系统：几台机器各持同一份 GGUF，每台只建自己那几层，段间只传一个隐藏态。v3 面向 Qwen4（`qwen4exp`）。**

**中文** | [English](docs/README.en.md)

> 状态：**方案（未实施）**——Qwen4 整模可跑，分段链在 state 通道落地前不出 token  
> 更新日期：2026-12-09  
> 上游基底：llama.cpp `d26407674`（2026-12-08）；13 个分段提交在 `H:\llamacpp-c` 的 `rebase/onto-20261115`（HEAD `d68d18075`）  
> 适用范围：对外入口——定位、与 v2.2 的差别、当前状态、关键约束、对照基线与文档索引。分段机制归 [ARCHITECTURE]，v3 计划归 [V3-PLAN]。

`llama-server` 自己就是链的驱动者：`/completion`、`/chat/completions`、slot、prompt cache 全走原生实现，客户端不需要知道段在哪台机器上。分段之后能力要与整模对齐，判据是逐位/逐字节相同，不比生成的文字（[SEGMENTED-LIMITS]、[TESTING]）。

**版本线**：v2.1 结题冻结（tag `v2.1`）；v2.2 是 Qwen3.5 归档线（分支 `slimarc/v2.2` 保持可编译，不再跟进上游）；v3 面向 Qwen4，跨段状态模型重做。v2.2 的数据在本文件一律标 `[v2.2 归档]`。

## 1. v3 与 v2.2 的差别

分层布局两代相同：40 层 = 10 组 × (3 层线性注意力 → MoE，1 层全注意力 → MoE)。`full_attn_interval = 4` 在两代都是默认值（Qwen3.5：`src/models/qwen35moe.cpp:21-29`；Qwen4：`src/models/qwen4exp.cpp:161-165`），`is_recr_impl[i]` 在每组的前 3 层为真、第 4 层为假。

**两代的第 4 层都是「全注意力」层，区别只在稠密还是稀疏**：Qwen3.5 的 full 层就是 `build_attn` + `build_attn_inp_kv`（`qwen35moe.cpp:386`、`:627`、`:682`），每个 token 读它前面的全部 KV。Qwen4 把同一层换成 QSA——key 按 `dsv4_compress_ratios[il]`（Qwen4 全模型为 4）个 token 一块池化，再按 `indexer_top_k` 选块（2048 token → 512 块），并另设一套 indexer KV（`qwen4exp.cpp:56-83`、`:498-501`）。

| | Qwen3.5（`qwen35moe`，v2.2 线） | Qwen4（`qwen4exp`，v3 线） |
| --- | --- | --- |
| 层布局 | 3 层线性 + 1 层全注意力，每 4 层一组 | 同左 |
| 每组的全注意力 | **稠密**：读全前缀 KV | **稀疏**：indexer 选 512 块（2048 token） |
| 残差流 | 单路，宽度 `n_embd` | **四路**，`n_embd_out = dsv4_hc_mult × n_embd = 8192`（`qwen4exp.cpp:54`），每层 10 个 `hc_*` 张量（`:266-273`） |
| 词嵌入 | `token_embd` | 另加一张 10.7 GB 的 n-gram 表 `per_layer_token_embd`（layer 1，`TENSOR_READ_LAZY`，`qwen4exp.cpp:215-226`） |
| 段边界宽度 | 2048 个 float | **8192 个 float**（`t_layer_inp[n_layer]` = `res_hc` reshape，`qwen4exp.cpp:609`） |

**v3 的新东西是后三行**：四路残差、每 4 层的那一次全注意力从稠密变稀疏、10.7 GB 的 n-gram 表。混合层布局本身两代都有。

跨段状态因此要重做：hop 从 2048 变 8192、多一条 indexer 前缀 KV 通道（约 16 B/token）、recurrent 状态每层两套（attention 侧 + conv 侧）。三条通道的设计与量级归 [V3-PLAN] §2。

## 2. 当前状态

| 项 | 结论 | 证据 |
| --- | --- | --- |
| Qwen4 整模 | 能跑：UD-Q4_K_M 32.76 GiB（含 10.7 GB lazy 表）纯 CPU 单序列 5.3 t/s（2026-12-06） | [V3-PLAN] §8 |
| Qwen4 分段 | 能起、不出 token：`llama_split_attach()` 通过、服务能起、warmup 不崩，`/completion` 返回 500 | [V3-PLAN] §7 第一条 |
| Qwen3.5-2B 回归 | 分段 smoke `split-smoke` 的 `[A]`–`[H]` 八组通过：单段导出与基线、两段、三段、非法 attach、远程 stage、链死边界（`-ngl 0`） | `tests/split-smoke.cpp` |
| 验收装置 | 现有 `verify.sh` 各组绑死 Qwen3.5-2B / Qwen3.6-35B 的层号与 tap 列表，要按 Qwen4 重建 | [V3-PLAN] §4 M3 |
| 跨机协议 | 协议 v11 未设计（8192 隐态 + indexer 前缀 KV + recurrent 两套） | [V3-PLAN] §M1–M2 |

`/completion` 500 的根因是 hop 宽度：Qwen4 的段边界出口是 8192 宽（`qwen4exp.cpp:609`），而 tail 的解码器把 hop 行当 `n_embd_inp()`（2048）宽的 embedding 读，`llama_batch_ext::set_token_embd` 拒绝宽度不等（`src/llama-batch.cpp:1375`；上下文见 `src/llama-context.cpp:2343-2355`）。落地方案是 state 通道——复用 MTP 已有的 `llm_graph_input_embd_h` / `build_inp_embd_state`，让 tail 在 `layer_lo > 0` 时把 hop 当 `res_hc` 初值（[V3-PLAN] §7）。

## 3. 关键约束

1. **架构白名单**：链首必须在 `output_norm` 之前导出隐藏态。`split_arch_exports_pre_norm()`（`src/llama-context.cpp:2336-2338`）认 `qwen35` / `qwen35moe` / `qwen4exp` 三个 arch；名单外的 arch 不建 `t_layer_inp[n_layer]`，接进链会静默产出通顺而错误的 token（argmax 通常仍对，数值全偏）。
2. **跨段宽度只有一条**：hop 宽度是 `llama_hparams::n_embd_out()`，不是每 arch 的常数。Qwen3.5 等于 `n_embd`（2048），Qwen4 等于 8192（`src/llama-context.cpp:2324-2332`）。同一份 `embd_layer_inp` 数组里还有每层 tap（DFlash 读，0..n_layer-1 槽），那些是 `hc_stream_mean` 折叠后的 2048（`qwen4exp.cpp:517`）——两条通道宽度不同，`split_gather_hidden()` 按槽记录的宽度读。
3. **`QLH_ALLOW_WIDE_HOP`**：hop 比 stage 输入宽时（Qwen4 的 8192 进 2048），`split_check_head()` 在 attach 时直接拒绝（`src/llama-context.cpp:2458-2463`）。`QLH_ALLOW_WIDE_HOP=1` 把拒绝降为 WARN（`split_allow_wide_hop()`，`:2357`），只为让 tail 侧边做边试；它不使链变正确，第一轮 decode 仍报 `embedding size mismatch`。
4. **切点对齐 indexer 的池化粒度**：QSA 每 `indexer_kpool` 个 token 池化一次 key，段边界取该值的倍数（Qwen4 为 4，[V3-PLAN] §2.3）。
5. **段计算与段间网络的账** `[v2.2 归档]`：一次 2048-token prefill 的 hand-off 是 64 MiB（8192 × f32 × 2048，[V3-PLAN] §2.1）；v2.2 在三条跨机路径上的 `iperf3 -P 4` 实测是 12.5 MB/s（`docs/deploy/CROSS-MACHINE.md:80`，2026-11-13），这笔传输要 5 s 量级。跨机分层只有在段计算时间明显长于传输时才值得做。

## 4. 对照基线

切机的定位是让装不下整模的设备也能参与。**对单个设备而言，装一段和装整模都是单机**——所以能提升整模的优化大部分也能提升单段，这是移植 Strata 单机优化的依据（[V3-PLAN] §5）。

必须打过的对手是 RTX 4070 Laptop 8 GiB（2026-12-04）：32.7K 输入 62.0 t/s（512K 上下文、INT8 KV、UD-IQ2_XXS、DFlash2 + lookup）；同机同日单请求下 MTP 只有 4.0 t/s，低精度小显存下是负收益。口径、全表与不可替代处见 [V3-PLAN] §5；那份「+92% 预填充」的归因见 [STRATA-4070-CASE]。

## 5. 与 v2.2 的关系

v2.2 是 Qwen3.5 归档线：分支 `slimarc/v2.2` 保持可编译，不再跟进上游，也不再新增 Qwen3.5 内容。它的机制与实测仍是分段链的参考，数字只对 Qwen3.5 成立：

| 主题 | 详细版 |
| --- | --- |
| 三个加载机制、接力点、硬约束 | [ARCHITECTURE] |
| 每条边界（单序列、`seq_rm`、多模态位置等）的根因与代价 | [SEGMENTED-LIMITS] |
| 分段实测：checkpoint、MTP、DFlash、协议 v9、跨机零损失 | [SPLIT-MEASUREMENTS] |
| 投机逐 prompt 明细与口径坑 | [SPECULATION-DATA] |
| 验收 | `verify/verify.sh` 的 Qwen3.5 各组 |

## 6. 快速开始

Qwen4 整模（纯 CPU，32.76 GiB 权重放得下的机器）：

```bash
llama-server -m qwen4.gguf -c 8192 -ngl 0
```

Qwen4 本地两段（当前预期：attach 通过、`/completion` 500）：

```bash
QLH_ALLOW_WIDE_HOP=1 llama-server -m qwen4.gguf \
  --split-layer-range 0:20 --split-tail-range 20:40 -c 8192
```

- `--split-layer-range` 是本进程加载的层，必须从 0 起；结尾要么给同机的 `--split-tail-range`，要么给可重复、按链序的 `--split-remote`（两者互斥）。
- 每台映射同一份 GGUF，只建自己那几层的张量，段间只传隐藏态。
- 切点取 `indexer_kpool` 的倍数（约束 4）。远程链的起停、拓扑与探活归 [DEPLOYMENT]，其口径是 v2.2 的，v3 协议未定。

## 7. 文档地图

| 目录 | 装什么 |
| --- | --- |
| `docs/` | 入口：`QUICKSTART.md`（从零跑通一条链）、`REPORT.md`（结题总纲）、`OPEN-ISSUES.md`（遗留问题）、`README.en.md`（英文镜像） |
| `docs/design/` | 机制与设计：ARCHITECTURE、V3-PLAN、ENGINE-COMPARISON、STRATA-4070-CASE、KVMEM-GAP、PROTOCOL-V9、TESTING、STYLE、DECISIONS；v3 设备调度线：V3-GOAL、V3-STAGE-SWITCH、V3-IGPU-ROLE；专题：MOE-搬运与计算优化（+ 验证）、LILICORR-轻量头、SLIM-ARC-接入计划等 |
| `docs/deploy/` | 构建与交付：BUILD、DEPLOYMENT、CROSS-MACHINE、THREE-SEGMENT、PACKAGING、PATCHES、PATCHES-DETAIL、ANDROID-SURFACE-段接入评估 |
| `docs/measure/` | 实测：SPLIT-MEASUREMENTS、SPECULATION-DATA、SPECULATION-MATRIX、MODEL-SWAP、SEGMENT-OFFLOAD、IGPU-SLOWDOWN、MEASUREMENT-PITFALLS、INDEX 等 |
| `docs/limits/` | 边界与代价：SEGMENTED-LIMITS、KV-CACHE、MOE-SPECULATION-ECONOMICS |
| `docs/issues/` | `ISSUE-*.md` 四篇（定位、根因、修复判据）与 `FIXES.md`（已修复登记） |
| `docs/report/` | 结题六章：`01-背景与目标.md` … `06-局限与结论.md` |
| `docs/legacy/` | 已归档：MEASUREMENTS、MEMORY-LIMITS、PROGRESS、TUI、SAMPLING、ANTI-ROT、INVENTORY、BASELINE 等 |

**v3 四篇**：

| 文档 | 回答什么 |
| --- | --- |
| [V3-PLAN] | v3 重构计划：三个跨机硬问题、兼容性策略、M0–M4 里程碑、对照基线、性能移植清单（P0/P1）、风险 |
| [ENGINE-COMPARISON] | 同模型下 llama.cpp 比 Strata 慢 1.5–2× 的三层原因 |
| [STRATA-4070-CASE] | 4070 Laptop 8 GiB 上「+92% 预填充」的真实归因 |
| [KVMEM-GAP] | KVMem 上游差距，及其 Qwen4 支持在 llama.cpp 路径上为何用不上 |

最常查的几篇：[ARCHITECTURE] · [PATCHES] · [BUILD] · [SEGMENTED-LIMITS] · [SPLIT-MEASUREMENTS] · [PROTOCOL-V9] · [DEPLOYMENT] · [TESTING] · [SEGMENT-OFFLOAD] · [MEASUREMENT-PITFALLS]。

## 8. 许可

MIT，见 [`LICENSE`](LICENSE)。上游 llama.cpp 同为 MIT，本仓库的补丁按同一许可分发；模型权重等第三方产物随其各自来源。

[ARCHITECTURE]: docs/design/ARCHITECTURE.md
[V3-PLAN]: docs/design/V3-PLAN.md
[ENGINE-COMPARISON]: docs/design/ENGINE-COMPARISON.md
[STRATA-4070-CASE]: docs/design/STRATA-4070-CASE.md
[KVMEM-GAP]: docs/design/KVMEM-GAP.md
[PATCHES]: docs/deploy/PATCHES.md
[BUILD]: docs/deploy/BUILD.md
[DEPLOYMENT]: docs/deploy/DEPLOYMENT.md
[TESTING]: docs/design/TESTING.md
[PROTOCOL-V9]: docs/design/PROTOCOL-V9.md
[SEGMENTED-LIMITS]: docs/limits/SEGMENTED-LIMITS.md
[SPLIT-MEASUREMENTS]: docs/measure/SPLIT-MEASUREMENTS.md
[SPECULATION-DATA]: docs/measure/SPECULATION-DATA.md
[SEGMENT-OFFLOAD]: docs/measure/SEGMENT-OFFLOAD.md
[MEASUREMENT-PITFALLS]: docs/measure/MEASUREMENT-PITFALLS.md
