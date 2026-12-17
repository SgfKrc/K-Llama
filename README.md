<p align="center">
  <img src="docs/assets/banner.svg" alt="K-Llama — Llama.cpp for Kircheis" width="100%">
</p>

# K-Llama v3

**按层分段的 llama.cpp 分布式推理系统：几台机器各持同一份 GGUF，每台只建自己那几层，段间只传一个隐藏态。v3 面向 Qwen4（`qwen4exp`）。**

**中文** | [English](docs/README.en.md)

> 状态：**方案（未实施）**——Qwen4 整模可跑，分段链在 state 通道落地前不出 token  
> 更新日期：2026-12-17
> 上游基底：llama.cpp `26c4f74c7`（2026-12-17）；13 个分段提交在 `H:\llamacpp-c` 的 `rebase/onto-20261115`（HEAD `5e06f582c`）  
> 适用范围：对外入口——定位、与 v2.2 的差别、当前状态、关键约束、对照基线与文档索引。分段机制归 [ARCHITECTURE]，v3 计划归 [V3-PLAN]。

`llama-server` 自己就是链的驱动者：`/completion`、`/chat/completions`、slot、prompt cache 全走原生实现，客户端不需要知道段在哪台机器上。分段之后能力要与整模对齐，判据是逐位/逐字节相同，不比生成的文字（[SEGMENTED-LIMITS]、[TESTING]）。

**版本线**：v2.1 结题冻结（tag `v2.1`）；v2.2 是 Qwen3.5 归档线（分支 `slimarc/v2.2` 保持可编译，不再跟进上游）；v3 面向 Qwen4，跨段状态模型重做。v2.2 的数据在本文件一律标 `[v2.2 归档]`。

## 1. v3 与 v2.2 的差别

分层布局两代相同：40 层 = 10 组 × (3 层线性注意力 → MoE，1 层全注意力 → MoE)。`full_attn_interval = 4` 在两代都是默认值（Qwen3.5：`src/models/qwen35moe.cpp:21-29`；Qwen4：`src/models/qwen4exp.cpp:161-165`），`is_recr_impl[i]` 在每组的前 3 层为真、第 4 层为假。

Qwen3.5 每组第 4 层用稠密注意力（`qwen35moe.cpp:386`、`:627`、`:682`）。Qwen4 在这些层用 QSA。各 QSA 层单独计算 indexer key，每 4 个 token 池化为一块，按 `indexer_top_k` 选块并保留未满块的尾部（`qwen4exp.cpp:66`、`:1044`、`:1189`）。

| | Qwen3.5（`qwen35moe`，v2.2 线） | Qwen4（`qwen4exp`，v3 线） |
| --- | --- | --- |
| 层布局 | 3 层线性 + 1 层全注意力，每 4 层一组 | 同左 |
| 每组的全注意力 | **稠密**：读全前缀 KV | **稀疏**：indexer 选 512 块（2048 token） |
| 残差流 | 单路，宽度 `n_embd` | **四路**，`n_embd_out = dsv4_hc_mult × n_embd = 8192`，每层两组 HC（`qwen4exp.cpp:270-278`） |
| 词嵌入 | `token_embd` | 另加一张 10.73 GiB 的 n-gram 表 `per_layer_token_embd`（layer 1，`TENSOR_READ_LAZY`，`qwen4exp.cpp:231`） |
| 段边界宽度 | 2048 个 float | **8192 个 float**（`t_layer_inp[n_layer]` = `res_hc` reshape，`qwen4exp.cpp:617`） |

固定分段时，层间传四路残差。indexer、注意力 KV 和两类 recurrent 状态都留在持有该层的段。改变层归属时才需一起迁移，见 [V3-PLAN] §2。Strata 后端线已拆为独立仓库。

## 2. 当前状态

| 项 | 结论 | 证据 |
| --- | --- | --- |
| Qwen4 整模 | UD-Q4_K_M 32.76 GiB（含 10.73 GiB lazy 表），纯 CPU 单序列 5.3 t/s（2026-12-06） | [V3-PLAN] §8 |
| Qwen4 分段 | 默认拒绝宽 hop。开启调试开关后本地两段能启动，`/completion` 返回 500。远程段另有启动检查 | [V3-PLAN] §7 第一条 |
| Qwen3.5-2B 回归 | 分段 smoke `split-smoke` 的 `[A]`–`[H]` 八组通过：单段导出与基线、两段、三段、非法 attach、远程 stage、链死边界（`-ngl 0`） | `tests/split-smoke.cpp` |
| 验收装置 | 现有 `verify.sh` 各组绑死 Qwen3.5-2B / Qwen3.6-35B 的层号与 tap 列表，要按 Qwen4 重建 | [V3-PLAN] §4 M3 |
| 跨机协议 | v11 待设计，需支持宽残差输入、窗口提交和恢复 | [V3-PLAN] §4 M1–M2 |

本地 tail 仍把 8192 宽的 hop 当作 2048 宽的 embedding 输入，`llama_batch_ext::set_token_embd` 拒绝宽度不等（`src/llama-context.cpp:3044`、`src/llama-batch.cpp:1375`）。计划借用 MTP 的 `build_inp_embd_state`，让 tail 在 `layer_lo > 0` 时以 hop 初始化 `res_hc`（`qwen4exp.cpp:663`）。

## 3. 关键约束

1. 头段必须在 `output_norm` 前导出残差。`split_arch_exports_pre_norm()` 接受 `qwen35`、`qwen35moe` 和 `qwen4exp`（`src/llama-context.cpp:2395`）。
2. hop 宽度由 `n_embd_out()` 决定。Qwen4 的 hop 为 8192，llama.cpp 的每层 tap 是 `hc_stream_mean` 折叠后的 2048（`qwen4exp.cpp:525`）。`split_gather_hidden()` 按槽读取宽度。
3. `QLH_ALLOW_WIDE_HOP=1` 只将头段的拒绝降为警告（`src/llama-context.cpp:2416`、`:2517`）。远程 `split-stage` 仍拒绝宽度不匹配（`tools/split-stage/main.cpp:1206`）。
4. 切点按源层号确定，QSA 的 `indexer_kpool=4` 只约束 token 池化。Strata 首段还需包含 PLE 所在的第 1 层（从 0 计数）。
5. 2048-token prefill 的 FP32 hidden 每跳为 64 MiB。按 `[v2.2 归档]` 的百兆链路推算，仅传输就需约 5.37 秒。

## 4. 对照基线

先用目标机器、相同权重和 KV 格式对照整模，分别记录可运行容量、首 token 时间、单请求生成间隔和多会话吞吐。4070 Laptop 上的 UD-IQ2_XXS 案例可供选择实验配置，见 [V3-PLAN] §5。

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
- 示例的切点 20 可按容量调整。远程链的起停、拓扑与探活见 [DEPLOYMENT]，其口径是 v2.2 的，v3 协议未定。

## 7. 文档地图

| 目录 | 装什么 |
| --- | --- |
| `docs/` | 入口：`QUICKSTART.md`（从零跑通一条链）、`REPORT.md`（结题总纲）、`OPEN-ISSUES.md`（遗留问题）、`README.en.md`（英文镜像） |
| `docs/design/` | 机制与设计：ARCHITECTURE、V3-PLAN、KVMEM-GAP、ANDROID-STREAM、PROTOCOL-V9、TESTING、STYLE、DECISIONS；v3 设备调度线：V3-GOAL、V3-STAGE-SWITCH、V3-IGPU-ROLE；专题：MOE-搬运与计算优化（+ 验证）、LILICORR-轻量头、SLIM-ARC-接入计划等 |
| `docs/deploy/` | 构建与交付：BUILD、DEPLOYMENT、CROSS-MACHINE、THREE-SEGMENT、PACKAGING、PATCHES、PATCHES-DETAIL、ANDROID-SURFACE-段接入评估 |
| `docs/measure/` | 实测：SPLIT-MEASUREMENTS、SPECULATION-DATA、SPECULATION-MATRIX、MODEL-SWAP、SEGMENT-OFFLOAD、IGPU-SLOWDOWN、MEASUREMENT-PITFALLS、INDEX 等 |
| `docs/limits/` | 边界与代价：SEGMENTED-LIMITS、KV-CACHE、MOE-SPECULATION-ECONOMICS |
| `docs/issues/` | `ISSUE-*.md` 四篇（定位、根因、修复判据）与 `FIXES.md`（已修复登记） |
| `docs/report/` | 结题六章：`01-背景与目标.md` … `06-局限与结论.md` |
| `docs/legacy/` | 已归档：MEASUREMENTS、MEMORY-LIMITS、PROGRESS、TUI、SAMPLING、ANTI-ROT、INVENTORY、BASELINE 等 |

**v3 设计与审计（llama.cpp 线）**

| 文档 | 回答什么 |
| --- | --- |
| [V3-PLAN] | v3 重构计划：三个跨机硬问题、兼容性策略、M0–M4 里程碑、对照基线、性能移植清单（P0/P1）、风险 |
| [KVMEM-GAP] | KVMem 上游差距，及其 Qwen4 支持在 llama.cpp 路径上为何用不上 |
| [ANDROID-STREAM] | Qwen4-Android-Stream 的审计：四路残差的完整状态通道参考、QSA 满窗短路、PLE 访问纪律、专家预取与热表的负面证据 |

Strata 线的调研、设计与探针已迁到独立仓库 `H:\sgfd9\projects\k-strata`。

最常查的几篇：[ARCHITECTURE] · [PATCHES] · [BUILD] · [SEGMENTED-LIMITS] · [SPLIT-MEASUREMENTS] · [PROTOCOL-V9] · [DEPLOYMENT] · [TESTING] · [SEGMENT-OFFLOAD] · [MEASUREMENT-PITFALLS]。

## 8. 许可

MIT，见 [`LICENSE`](LICENSE)。上游 llama.cpp 同为 MIT，本仓库的补丁按同一许可分发；模型权重等第三方产物随其各自来源。

[ARCHITECTURE]: docs/design/ARCHITECTURE.md
[V3-PLAN]: docs/design/V3-PLAN.md
[ANDROID-STREAM]: docs/design/ANDROID-STREAM.md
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
