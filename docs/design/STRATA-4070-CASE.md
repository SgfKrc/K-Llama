# 4070 Laptop 的 512K 案例：Strata 上「+92% 预填充」是怎么来的

> **面向 Qwen4-35B-A3B 的长上下文 · 基于第三方补丁仓库的审计 · 产出可移植清单与归因结论**
> 审计日期：2026-12-06
> 材料：[`Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop`](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-strata-4070laptop) + `H:\Strata`（engine 0.1.74）

---

## 0. 三条核心结论

**1. +92% 的主因不是 kernel，也不是 README 列的任何一处独立优化，而是「让 layer-major prefill 开起来」。**

它们自己的日志里写着：

```
原档 q4-int8-baseline-local-strata.log:141
  strata prefill: layer-major off for this prompt: no pinned RAM for the routing tables
同一份 :52
  only 5.00 of 10.50 GiB could be page-locked ... mlock failed (raise ulimit -l)
日用档 q4-int8-final-win-hot-lazy-reuse.log
  grep -c "layer-major off" = 0      ← 五档全走 layer-major
```

**解开这把锁的是 `qwen4-iq4-512k.patch` 里的 `HostTable`——`cudaHostAlloc` 失败退回 `std::malloc`，60 行。**

**2. 专家流量是唯一瓶颈，吞吐提升与流量降幅同量级。**

原档 32K 的 prefill plan 预算 **149.4 GB** 磁盘读 / 32K prompt；日用档实测 **75,859.2 MB**——**1.97×**，对应吞吐 `613.1 → 1,102.9` = **1.80×**。

512K 是 **86 个 super-chunk** 对 **408 个 1280-token chunk**，层-专家遍历 **4.75× 更少**（实际吞吐 1.92×，差额被 page cache 与 attention 吃掉）。

**3. 「分层连读」不是这个仓库的代码。**

它是 Strata 上游 `engine/src/prefill/prefill.cpp:8452` 起的 `lm_run`（`STRATA_PREFILL_LAYER_MAJOR=1`，约 1800 行）。本仓库的 5 个补丁只修了它的 3 个 bug。

**README 的「六处关键技术」里，只有跨块续驻 / 稀页直送 / 双态路由 / 融合专家 / CPU 宽算五项真在 patch 里。「热谱驻留」「分层连读」「三阶权重池」不在任何 patch 里**——它们是上游能力 + 一份标定好的配置，`NOTICE.md` 自己也承认。

---

## 1. 最值钱的发现：层外循环与按层切机可以共存

`prefill.cpp:8570-8573`：

> layer split (2026-10-24): each stage runs its own layers **layer-major over the same super-chunk** and hands the super-chunk's rows to the next one (`lm_prepare_chain`)

段间传递的实现（`prefill.cpp:9562-9577`）：

```cpp
if (l == LE && next_ != nullptr) {   // this stage's last layer
    if (c == 0 && next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
    cudaEventRecord(lb.ev_done[c & 1], cs);
    cudaStreamWaitEvent(m.copy, lb.ev_done[c & 1], 0);
    cudaMemcpyAsync(next_->impl_->lm.R_host + t0*D, m.R, T*D*4, DeviceToHost, m.copy);
}
```

**它传的是「每个 sub-chunk 的 T×D 行 residual」，段边界 = super-chunk 边界，不是层边界。**

**对我们的直接含义**：V3-PLAN 说 P0-2「去门铃」与 `--split-layer-range` 冲突、2–3 周 800–1500 行。Strata 给了一个更便宜的调和方案——

> 不把每层做成独立图，而是把「门铃」从**层**提到 **super-chunk**：段内层循环完全连续（每层一个 kernel 序列，无主机回合），只在 super-chunk 边界做一次同步 + 一次 hidden 传递。

`lm_prepare_chain` 还会迭代 4 轮让所有 stage 收敛到**同一个 S**（各 stage 显存/带宽不同时取最小），再做 `STRATA_PREFILL_LM_EVEN` 均分（32K 在 28K 容量下切成 2×16K 而不是 28K+4K）。

**硬前提**（`prefill.cpp:8573-8589` 的拒绝清单）：peer GPU / PLE 层不在第一段 / KVA / `stop_at_chunk` / `--prefill-pipe` 会让 layer-major **静默退回**。v3 的 `state 通道` 要小心别落进同样的坑。

---

## 2. 可执行清单

| 优先级 | 做什么 | 成本 | 需要 Strata 特有结构 | 备注 |
|---|---|---|---|---|
| **P0-1** | **锁页优先、普通内存兜底**：任何 `cudaHostAlloc` 失败不得关闭快路径，降级继续并打日志 | **0.5–1 天，~60 行** | 否 | patch `:13-41` 的 `HostTable`。**对我们跨机场景尤其重要**：pinned 更容易紧张，「快路径被静默关掉」在本机很难发现 |
| **P0-2** | profile 预填 | 2–3 天，~200 行 | 否 | 方法已明确：跑一遍真实负载 + 把 LRU/CRF 命中统计 dump 成静态初始表；两段式（探索档激进换入 → 稳定档 `12/64/0.90`）。产物格式见 §5 |
| **P0-3** | **DFlash2 selector codebook 存 Q4_0** | **0.5 天** | **否，C++ 零改动** | 见 §3 |
| P1-1 | 层外循环 prefill（super-chunk） | 3–6 周 | 否（改图调度） | **最值钱的一条**，与分段正交（Strata 已证明）；顺手缓解 P0-2 的冲突 |
| P1-2 | 跨块 KV 复用判据（给 v3 跨机前缀 KV 用） | 2–3 天 | 部分 | 判据极简：**同层身份 + 位置严格连续**（`staged_until == p0`）。跨机时把「位置连续」换成「页号连续且对端副本仍有效」。⚠️ 它们 64K 档 A/B 是 −0.5% |
| P1-3 | 按需拉取被选中的 KV 页（稀页直送） | 1–2 周 | 部分 | 判据：`kv_int8 && kv_mode==1 && idx_block==page_size && n_slots >= max(1024, max_pages)`，`max_pages = ⌈idx_top_k/page_size⌉+2`。**源头是 llama.cpp PR #33774**，应直接读那个 PR |
| P2-1 | Qwen4 IQ4_XS(gate/up) + Q4_K(down) fused kernel | 1–2 周 | 是 | 收益只在 PCIe/SSD 受限时才有 |
| P2-2 | CPU 侧 AVX-512 多 token Q4_K down | 3–5 天 | 否 | 技巧：**先用 `memcmp` 逐位校验向量内核与标量一致再启用** |
| 不抄 | 三阶权重池 / 并行 KV staging pool / `kv_stage_from_host` | — | 是 | 架构不同（跨机传 hidden ≠ 本机三层搬运） |

---

## 3. P0-3：DFlash2 selector 存 Q4_0（零 C++ 改动）

**K-Llama 的 llama.cpp 已经有 DFlash2**（`src/models/dflash2.cpp`）：

```cpp
dflash_selector_prev = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV, "weight"), { rank, n_vocab }, 0);
dflash_selector_next = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT, "weight"), { rank, n_vocab }, 0);
```

selector 查表走 `ggml_get_rows(ctx0, model.dflash_selector_next, ...)`，而 **`ggml_get_rows` 对任意量化类型可用**（逐行 dequantize）。所以**把这两张张量按 Q4_0 存进 GGUF 就能生效，C++ 一行不用改**——只要转换/量化脚本不跳过它们。

**收益双份**：
- 显存 **416 → 242 MiB**（−174 MiB，8 GiB 卡上是 2%）
- **decode 时 gather 带宽降到 28%**（每行 256 值：bf16 512 B → Q4_0 144 B），而 selector 在 decode 每步都要 gather `top_k × n_pos × n_blocks` 行

**风险**：codebook 是「候选 token 的 rank 维向量」，Q4_0 有量化噪声。它们实测草稿接受率 `135/188 = 71.8%`，可用，但**没做 BF16/Q4_0 的接受率严格 A/B**。

---

## 4. 可信度评估

### 4.1 数字对得上 ✅

三个 jsonl 逐条重算，README 表格**一个数都没错**。512K 日志完整：

```
522895 tokens in 86 super-chunk(s) of up to 6144
read in 568352 ms (920.0 tok/s), 256 generated in 8668 ms (29.5 tok/s),
drafts accepted 135 of 188, 6 checkpoints
```

首字 569.29 s（客户端含网络）vs 引擎 568.35 s；86 = ⌈522895/6144⌉ ✅；32K 的 6 = ⌈31711/6144⌉ ✅。**IQ2 那张表的负数也逐个核对无误**（87.8→75.5 = −14.0%，86.7→52.8 = −39.1%）。

### 4.2 有同权重同机器的原档，但不是同配置 ⚠️

- 同权重、同机器、同输入、同输出预算、同贪婪解码：成立
- **但原档 = 953 显存槽 + `--prefill 1280` + chunk-major；日用档 = 1000 槽 + `--prefill 2048` + layer-major**

`results/q4-512k/README.md:26` 明说了「两次原档均为 953 个显存专家槽和 1,280 token 子块」。交错复测那节更直白：「原档这次两次都只分到 1024 token 子块和约 1500 个专家槽，优化档两次为 2048 token 和约 1800–1900 个槽」。

**所以 +92% 是「配方 + 补丁」的合成效果，不是纯代码增量。**

### 4.3 方差极大，单次 A/B 不足信 ⚠️⚠️

同一台机器、同一个「原档」配置，32K 一处测 **1060.1**、交错复测测 **557.1**（1.9×）。

他们做了**交错 A/B**（原档→优化→优化→原档，取两轮平均）对冲，而且**没有**拿更好看的 **+152.8%** 去宣传，主表仍用正式 A/B 的 **+23.0%**。

**方向和量级可信，具体百分比不可信。**

### 4.4 逐项消融里有一条对自己不利

`results/q4-512k/` 有 19 个独立 A/B jsonl。64K 档（同槽内可比）：

| 变体 | 64K prefill t/s | 槽 |
|---|---|---|
| `controlled-stock-kv`（无续驻） | **690.0** | 1450 |
| `controlled-reuse-kv`（跨块续驻） | 686.4 | 1450 |
| `fit-reference` | 1345.1 | 1050 |
| `fit-q4-fusion` | 1214.0 | 1050 |
| `fit-kv-reuse` | 1044.7 | 1050 |
| `fit-sparse-pages` | 872.1 | 1050 |
| `final-win`（收官档） | 1237.8 | 1000 |

**跨块续驻在 64K 是 −0.5%（噪声内）；稀页直送在 64K 是负收益（872 vs 1345）；收官档也不是最快组合（`fit-reference` 更快）。**

README 的「64K 配方」表里也照实写了「热谱驻留＋跨块续驻＋四位融合专家 = 484.2」（最差）。

### 4.5 没有做到的

- **没有 512K 档的逐项消融**（只有 64K 有）
- **没有 BF16 vs Q4_0 codebook 的接受率 A/B**
- **没有 layer-major 在同配置下的 on/off A/B**——因为原档根本开不起来。这是最大的归因缺口，所以 §0 那条结论只能靠日志链（`mlock failed` → `no pinned RAM` → `layer-major off`）而非实测对照证明

---

## 5. 热谱标定的产物格式（供我们做 P0-2 参考）

`scripts/` 里**没有**标定脚本。`prepare-models.sh` 对 IQ4 档是 `cp profiles/q4/expert-profile-{iq4,baseline}.bin`（直接拷预置产物），对 IQ2 档是 `make_profile.py --no-base`（生成中性顺序）。

标定动作发生在 **Strata 上游服务里**：`--expert-profile-save P` 会在退出时 / 每 N 分钟把自适应层学到的东西写出来。所以方法论 = **用引擎自带的 save 功能跑一轮负载，不需要单独的训练脚本**。

产物格式（81,944 字节）：

```
offset 0:  "STRP" (0x50525453)      offset 4:  u32 version = 1
offset 8:  u32 n_layer  = 40        offset 12: u32 n_expert  = 256
offset 16: u32 n_ranked = 10240     offset 20: u32 slots     = 10240
offset 24: 10240 × 2 × i32          (iq4 档是真实排名序；baseline 档是 0,1,2,... 恒等序)
```

**我们不需要兼容这个格式**，只需要方法论：两段式（探索档 `--adapt-every 2 --adapt-swaps 96` → 稳定档 `12 换入 / 64 上限 / 衰减 0.90`）。

---

## 6. 这个仓库没有的东西（别去里面找）

1. **热谱驻留的标定脚本 / 训练代码**——不存在。学习逻辑在 Strata 上游 `expert_cache.cpp`，本仓库没 patch 它
2. **分层连读（layer-major）的实现**——`lm_run` 是上游的（`prefill.cpp:8452` 起约 1800 行），patch 只碰了 4 个 hunk
3. **三阶权重池的任何代码**——全在上游
4. **QSA 的 20,480 显存 KV 槽 + 5.16 GiB 锁页长历史**——上游 `--kv-resident 20480 --kv-grow` 的运行时行为
5. **层切分（layer split）的实测**——虽然 Strata 上游支持 `lm_prepare_chain`，但本仓库完全没跑分段（单机单卡）
6. **原始 GPU 遥测**——只有 jsonl 里的 `free_vram_mib` / `pcie` 两个字段，没有 `nvidia-smi` 采样曲线

## 7. 一个移植时要小心的点

`qwen4-iq4-512k.patch` 的 `moe_fused_iq.cu` 里，`H_SUM` 的改动把 `has_min(WT)` 提成模板参数后，`kq_512` 的 `if constexpr (H_SUM)` 语义变了（原来只对 Q5_1 成立，现在对 Q4_K 也成立）。它们补了 `H_SUM=false` 的显式实例化，但**没有说明哪些组合被隐式跳过**。移植这块要格外小心正确性。
