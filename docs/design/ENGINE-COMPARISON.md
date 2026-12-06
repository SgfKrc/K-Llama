# Strata vs llama.cpp：同样的模型，1.5–2× 的差距在哪

> **面向 Qwen4-35B-A3B · 基于源码级对照 · 产出可移植 / 不可移植的拆分与优先级**
> 调查日期：2026-12-06
> 材料：`H:\Strata`（v0.2.28 / engine 0.1.74）、`H:\llamacpp-c`（基 `59b716523`）

---

## 0. 一句话结论

**差距不在量化 kernel，不在投机验证结构，而在「谁在每层之间参与决策」。**

Strata 把 MoE 层写成「GPU 图内带主机门铃的协同 kernel」，主机全程不 sync；llama.cpp 把它写成
「主机参与决策的 ggml 子图」，**每层强制一次主机↔设备往返**。

---

## 1. 三层原因（按贡献从高到低）

| 层 | Strata | llama.cpp | 性质 |
|---|---|---|---|
| **① miss 的 expert 谁算** | GPU 与 CPU **同时**算不同分片 | 默认 `--moe-cache-cpu-share 0`，miss 全走 PCIe；开 share 后按层**串行** | 架构性 |
| **② 每层 plan 在哪算** | 全在 **device kernel** | 每层 **D2H 拉 ids + `ggml_backend_synchronize`** | **实现性，可抄** |
| **③ 常驻集合怎么选** | 文件自带热专家排名（`STRTP` profile） | 运行时 LRU/CRF，冷启动全 compulsory miss | 实现性 |

### 1.1 最可疑的两行

`src/llama-moe-cache.cpp:1078-1080`：

```cpp
ggml_backend_tensor_get_async(backend, sel, ids.data(), ...);
ggml_backend_synchronize(backend);
```

**每层一次 D2H + 全设备同步**，40 层就是 40 次。

### 1.2 为什么这么贵（算术，非实测）

- 每 expert slab ≈ 1.2–1.7 MB（`q4_elastic.hpp:44`；HOW_IT_WORKS 说 ~700 experts/GB）
- 每 token：8 routed × 40 层 = 320 slab ≈ 384–540 MB
- 82.2% 命中 → 每 token 约 **68–97 MB miss**
- 每层约 1.7–2.4 MB，PCIe 4.0 x16 实测 ~12 GB/s ≈ **140–200 µs/层**
- **sync 使上传无法跨层流水**：每层都要等上一层 GPU 工作全部排队完成
- 40 层 × (sync + ≥2 split launch) 是**毫秒级固定开销**，而整 token 预算只有 14.5 ms（69 t/s）

**这就是「缓存只减字节、不减往返」的含义** —— `--moe-cache-mib` 把命中率提到 82.2%、tg
18.05 → 31.99 之后仍然追不上，原因在这里。

### 1.3 Strata 的机制（源码依据）

1. 每层 router 之后，device 把 `x / ids / weights` 写进 mapped pinned 内存并 `doorbell_ring` 自增
   （`engine/src/core/verify.cpp:3137-3155`，`doorbell_publish_kernel` 在
   `kernels/cuda/elementwise.cu:522`）
2. 主机线程（与 launch 线程分离，`STRATA_VERIFY_ASYNC_LAUNCH`）轮询序号，把 miss 派给 CPU pool 或 PCIe 拷贝
3. GPU 继续算常驻 expert + 共享 expert（后者 fork 到第二 stream，`verify.cpp:2995-3002`）
4. 走到 combine 前才在 `doorbell_wait_kernel`（`elementwise.cu:217-226`，`while (*flag != want)`）spin
5. 全常驻时退化成「zero-doorbell graph」`verify.cpp:1486/1560`

**llama.cpp 侧的对应实现**：`src/llama-moe-cache.cpp:1094`（主机 LRU `g.lru.plan(...)`）、
`src/llama-graph.cpp:2594-2596`、`ggml/src/ggml-backend.cpp:2289-2302`（split 串行）、
`ggml-backend.cpp:2328`（CPU backend 阻塞）。

**llama.cpp 自己知道这里有问题**：`llama-moe-cache.cpp:1061-1062` 注释「the scheduler starts a new
split at the lookup because it reads a host weight」；`:1065-1069` 甚至运行时 `GGML_ABORT` 断言
「选中 expert 的节点不能和 lookup 在同一个 split」。

---

## 2. 三个被推翻的假设

| 假设 | 实际 |
|---|---|
| 量化 kernel 有差异 | ❌ `kernels/cuda/iq_kernels.cu:1-6` 原文「transcribed from llama.cpp (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu …)」 |
| Q2_K 的 MMVQ 覆盖缺失 | ❌ `ggml/src/ggml-cuda/mmvq.cu:47` 明确 `case GGML_TYPE_Q2_K: return vec_dot_q2_K_q8_1;`，`:177/:198` 给了 ncols |
| 投机验证结构不同 | ❌ 两边都是「一次 forward 验证所有 draft」（`HOW_IT_WORKS.md:43` vs `src/llama-context.cpp:3287`） |

**唯一真正的量化差异**：Strata 自有 pack 格式（`q4_codec.hpp`，256 权重/superblock，fp16 D + 4 个
8-bit 子尺度，对称无 min，4.19 bpw vs ggml Q4_K 4.5 bpw）。**换格式 = 换文件，GGUF 用不了。**

---

## 3. 一个反直觉的数据

Strata 有份 benchmark 是 **3×Tesla 32GB 跑 Q8**（全常驻、**零 miss**），结果
**Strata 105 vs llama.cpp 51**（`docs/bench-results/2026-12-04-community-3x-tesla-32gb-qwen4-35b-a3b/README.md:52-54`）。

**即使 expert tier 完全不起作用，Strata 还有 ~2×。** 那部分来自：MTP 投机 + 每层 launch/sync 数 +
QSA 退化（llama.cpp 的 `qwen4exp.cpp:497-502` 明写「the CUDA lightning indexer takes 32 or 64 heads,
QSA has a few, so it **scores with plain ops**」）。

**含义：把 MoE tier 抄完，如果 qwen4exp 路径还是「普通 op 打 QSA + 每层一个 split」，仍然有明显差距。**

---

## 4. 可移植 / 不可移植

### 4.1 架构性（动不了）

| 项 | 为什么 |
|---|---|
| CPU/GPU 同时算不同 expert | 需要「图内阻塞等主机」。ggml scheduler 的语义是 split 串行（`ggml-backend.cpp:2289-2302`） |
| 专用几何 kernel（`qsa_select` 等） | 对 `n_embd=2048, idx_heads=4, top_k=8` 做 `static_assert` 特化；我们要通用 |
| 自有 pack 格式 | 换格式丢 GGUF 生态 |
| VMM 弹性（KV 借 expert 前缀的块） | 需要 CUDA VMM + 地址不变的图 |

### 4.2 实现性（能抄）

| 优先级 | 项 | 成本 | 与 `split_*` 冲突？ |
|---|---|---|---|
| **P0** | **profile 预填**（加载时按离线热专家排名预填槽位，之后交给现有 CRF/LRU） | **2–3 天，~200 行** | **否** |
| **P0** | 去门铃（device 写 ids 到 pinned + 主机 helper 线程轮询 + 图内 device copy） | 2–3 周，800–1500 行 | **是**（每个 stage 都要自成图） |
| **P1** | 命中判定 + 槽位分配挪到 device | 1–2 周，400–600 行 | 依赖门铃 |
| **P1** | prefill 的 expert 流式环 + 借槽 + 跨层预取 | 3–6 周，~2000 行 | 是（显存规划打架） |
| P2 | QSA indexer 专用打分 kernel | 2–3 周，~1000 行 | 否 |
| P2 | PLE 表 O_DIRECT + 提前 issue | 3–5 天，~200 行 | 否 |
| P2 | `-ub` 提高（2048→8192 方向） | 半天 | 显存峰值上升 |

### 4.3 明确不要跟

| 项 | 理由 |
|---|---|
| GDN chunked | **RTX 3060 上 0.73×，更慢**（`DETAILS.md:1738`）；只在 ≥128 SM 的卡默认开 |
| foresight swap slots | **实测全负**（`DETAILS.md:1739`，RTX 3060 4 slots: 0.95） |
| 换量化格式 | 丢 GGUF |
| 路由偏置 `STRATA_ROUTE_PRIOR` | 改 logits，虽在 3060 上 +15~37% |

---

## 5. 对 K-Llama 的意义

### 5.1 护城河在协议层，不在引擎层

Strata 也有「分段」——但它自己的 `chain_overlap`（`verify.cpp:4327`），**不是通用机制**，而且：

| | K-Llama | Strata |
|---|---|---|
| 切段位置 | ggml **DAG** 找断点 | **显式层循环** `for (l = lo; l < hi; ++l)` |
| 现有机制 | `split_*` 全套（协议 v9/v10、120s 超时、链死而进程活、链式投机） | `chain_overlap`（窗口级预发） |
| 三层流水 | 无 | **有且强**（GPU expert cache / CPU 算 miss / SSD 查表） |
| 分段后 | 传 hidden、等网络 | **流水必断**，损失更大 |
| 跨机抽象 | 有（TCP 链） | **无**（`split/` 和 `tp/` 都是同机多卡） |

**「把 Strata 改成分段」在引擎层不难（层循环显式），但它的性能建立在三层流水上，段边界必然空转。**

### 5.2 v1 时代的「资源抽象」思想：值得回看

K-Llama v1 提过「资源抽象和聚合」——让引擎不知道是否分布式，只知道 GPU / RAM / SSD 资源。这个
想法**膨胀成屎山后被放弃**，但**思想本身对上 Strata 的流水断裂问题是对的**：

- Strata 的调度器**本来就是按资源做决定的**：「这个 expert 在 VRAM 就 GPU 算，在 RAM 就 CPU 算，
  在 SSD 就流式读」——**它不需要知道资源的物理位置，只需要知道代价**
- 如果把这个抽象延伸到「另一台机器」：把「远程 expert」当成「在 RAM 但传输更贵的 expert」，
  **流水就能跨机延伸**——GPU 算本地的同时，CPU 算本地的 + 远程算远程的，combine 前统一等

**这就是「资源抽象」当初想做但没做成的东西。** 失败原因是它被实现成了「一个统一的资源池对象 +
所有地方都查它」，最后变成了穿在数据流上的蛛网。

**更轻的形态可能成立**：不给引擎一个全局对象，而是给**每一层**一个「这个张量在哪、代价多少」的
查询，让 MoE 的 miss 处理逻辑去问它。范围小、无生命周期、不穿数据流。

**这条留在 v3 的设计里，不现在做** —— 它的前提是「先有跨机的 expert 调度」，而我们现在连 Qwen4
的分段都还没跑通。

---

## 6. 没查到的（诚实记录）

1. **「3060 上 69 vs 43.6」这一对在 Strata 仓库里找不到**：`docs/` 没有 RTX 3060 + Qwen4 的数据点。
   最接近的同机对照是 3×Tesla 32GB 那份（Q8，105 vs 51）。
2. **「82.2% 命中率 / 18.05→31.99」在 `H:\llamacpp-c` 里找不到**：只有 `docs/moe-cache.md` 的方法学，
   没有那个实测记录。按我们自己的记忆用，未独立验证。
3. **`paper/Strata-Paper.pdf` 没读成**：环境无 pypdf/PyPDF2/pdfminer，手工解压 stream 也没命中。
4. **QSA fused kernel 在 3060 上的收益**：没查到。有选择器两遍法的实测（RTX 3090 256K prompt +5.2%），
   但那是 prompt 且是大卡。
5. **Strata 每 token 的 kernel launch 数**：没有直接统计，只有 `STRATA_DECODE_TIMING` / nsys 的叙述。
6. **3060 12GB + IQ3_XXS 的精确 expert 常驻数**：没查到，要跑 `--info`。
