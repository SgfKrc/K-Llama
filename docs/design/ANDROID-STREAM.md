# 手机上的 Qwen4 流式推理：Qwen4-Android-Stream 里值得借鉴的东西

> 状态：**已验证**
> 更新日期：2026-12-15
> 适用范围：16 GB 手机的 llama.cpp 服务和 qstream 引擎。依据为源码与项目记录，未在手机上复测。
> 材料：`H:\sgfd9\projects\Qwen4-Android-Stream`（3 个提交，`independent/` 为自写引擎）

---

## 0. 一句话

**项目分两条互不相干的路径**：一条是把 `qwen4.cmake` 源码补丁叠在 BigMoeOnEdge 的 llama.cpp 上做安卓聊天服务；
另一条是 `independent/` 下**从零手写**的 ARM64 + Hexagon 引擎 `qstream`（ADB 驱动，带 DFlash2 投机）。
**两者都没有多机分段**——整个模型在一个进程里，按算子分给 CPU / Hexagon DSP / Adreno。
核心命题是：**16 GB 手机放不下专家，就让 top-8 专家从闪存按需流式读取，并把读、算、路由、缓存排成流水线。**

---

## 1. 两条路径与硬件

| | A. 安卓聊天服务（根目录） | B. `qstream`（`independent/`） |
| --- | --- | --- |
| 运行时 | BigMoeOnEdge 的 llama.cpp + `qwen4.cmake` 覆盖补丁 + `engine.cpp` 启动器 | 从零写的 C++（`engine.cpp` 1993 行、HVX 专家核 1236 行） |
| 权重 | Unsloth UD-IQ2_M 双分片（26.6 GB） | `fengerhu1/...-gguf-hexagon-q2k` 主干 + tiled 专家包（Q2_K） |
| 上下文 | 2048 token | 2048 默认，`--long-context --window 32768` 到 32K |
| 投机 | llama.cpp 的 1 层 MTP 或 DFlash2 草稿 | 自实现 5 层 DFlash2（block=8、selector_top_k=16） |
| 对外 | `127.0.0.1:18766/v1/chat/completions`（SSE）；APK | 主机分词 + ADB 推 token ID（`run.py`） |

硬件：**SM8850 · 16 GB · Android 16 · Hexagon v81 · Adreno 840**；CPU ARMv9.2 NEON。
- Hexagon：聊天服务只把 `output.weight`（Q5_K）放 HTP0（`--npu`），可选 `Q4_HTP_QKV` / `Q4_HTP_TRUNK`；
  `qstream` 的 DSP 跑 Q2_K 专家（`experts.c` HVX），**GDN 与 HC 不在 DSP 上做**。
- Adreno：Vulkan 计算着色器只做 PLE 的 key/value 投影（`gpu/ple.comp`、`ple-vulkan.cpp`，BF16 权重常驻 40 MiB，4 token 复用一次）；
  `qstream` 的 OpenCL（GQA / Q4_0 dense / 热专家）是实验，有数值分歧，默认不开。

**测速（`results/`，未锁频、多为 2 轮）**：`qstream` 短提示 **预填充 44.6 / 解码 26.4 tok/s**（二分查找代码，84→128 token）；
32K 窗口 **28.7 / 7.4**。聊天服务路径 **UD-IQ2_M 2K 上下文约 5.3–5.6 tok/s 解码**；低量化 IQ1_M 7.4 / IQ2_XXS 6.9。
**两条路径权重和运行时都不同，不能横比。**

---

## 2. Qwen4 的四个特殊结构怎么处理

### 2.1 四路残差 / hyper-connection（与我们的 state 通道最相关）

**8192 的残差从来不出手机内存，也不走任何外设**——CPU↔DSP、CPU↔GPU 传的都是 2048 hidden 或 PLE 的 8192 key。
它是「按算子分后端」，不是「按层分段」。但 `independent/` **从头到尾把 8192 当唯一残差载体**，是一份可对照的公式：

- 初始 `hidden[i] = [4, 2048]`：token_embd 复制四份（`independent/engine.cpp:1269-1273`）。
- 每层两次 mix：`mixes("hc_attn", hidden)` → 2048 给注意力；`combine(hidden, out, inject)` 按四个标量注入回四路；
  `mixes("hc_ffn", hidden)` → 2048 给 FFN（`:223-243`、`:245-314`、`:1317-1371`）。
- 数学（`independent/reference.py:59-80`）：
  `v = (RMSNorm_perlane(h) * hc_*_norm[4×2048]).flatten()`（**每路独立 gamma，不能先平均**）；
  `gate = hc_*_up @ silu((hc_*_down @ v) * 0.25)`（8192→256→8192，低秩 256）；
  `x = mean_s(v_s * sigmoid(gate_s))` → 2048；`inj = 2 * sigmoid((hc_*_inject @ v) * 0.25)`（4 个标量）；`h_s += inj_s * block_out`。
- **head 前也先 `mix("output_hc", hidden)` 折成 2048** 再乘 `output.weight`（`:1575-1582`）——head 不需要 8192×vocab。
- **写回/回滚**：投机验证里 `hidden` 是逐 token 普通向量，不参与 journal；只需快照/回滚 GDN delta/conv、PLE history、KV（`:957-963`）。

**对 K-Llama**：
1. 段边界状态可定义为 `[T, 4, 2048]`（每 token 32 KiB FP32）；tail 的 `layer_lo>0` 初值就是它，之后原样跑 `mixes → sublayer → combine`。
2. `inject` 是 4 个标量、`combine` 是四路逐路标量乘加——**不能传均值**，也做不到低秩压缩。
3. **工作量提醒**（按矩阵形状估算，非实测）：每个 mix ≈ 8192×256 + 256×8192 + 8192×4 ≈ 4.23M MAC，每层两个 ≈ 8.45M/token；
   top-8 专家约 25.2M MAC/token → **HC 的低秩投影约占专家计算的 1/3**。它专门写了 `--fused-hc`（down+inject 共享输入、
   gate 的 σ+0.25+mean 融进输出循环，不物化 8192 的 gate）。**在 tail 图上做 CUDA 图时 HC 融合值得做，但别当免费。**
4. PLE 在层 1 也注入四路（`ple_apply` 对 4 个 stream 各有 key/query/score/gate 与卷积，`:551-580`），不是单路。

### 2.2 QSA / indexer

**两条路径都没有「跨块/跨层复用 indexer KV」**。分两种：

**A. 聊天服务：满窗时直接短路，不建 indexer**（`qwen4.cmake:387-400`）

条件：`n_seq_max==1`、causal、非 MTP、`swa==NONE`、`n_ctx_seq <= indexer_top_k(2048)`、`kpool>1`、`select_tail`。
此时 indexer 选出的 cell 与普通因果 mask 完全一致 → 不建 indexer KV、不做池化评分和 top-k。
日志：`q4-qsa: causal mask covers all 2048 cells (indexer top_k=2048)`；图节点 **5,355 → 4,975**。
138-token 的「原 QSA + 短窗口因果 mask」组合预填充 6.95→9.01（+29.5%），**但同组同时改了 PLE 的位置，
作者自己说不能把这 29.5% 全归给 QSA**（`results/SM8850-Adreno-QSA/README.md`）。

**B. `qstream`：根本不实现 indexer，QSA 层就是稠密 GQA**（`engine.cpp:421-502`）
`l % 4 == 3` 的层走 `attention_block`，全位置扫描，可加 `--q8-kv`（按 head int8）。
**没有 pool、scoring、top-k、indexer KV**——它 32K 的 28.7/7.4 是**稠密**结果，不是稀疏路径。

满足上列全部条件时，K-Llama 可测试满窗绕过 indexer。长上下文由持有各 QSA 层的段维护 `llama_memory_hybrid_idx`。
两种情况下固定切点都无需随 hidden 传输 indexer，见 [V3-PLAN.md](V3-PLAN.md) §2.3。

### 2.3 10.7 GB n-gram 表（`per_layer_token_embd`，layer 1）

- 聊天服务（`README.md:75-84`）：**mmap 按需访问** + 随机访问提示；`qwen4.cmake:403-414` 的补丁只是省 CPU
（复用 row-ID 缓冲、`ctx` 从 vector 改栈数组、三元 hash 复用二元 XOR）。
- `qstream`（`engine.cpp:503-580`）：整体 mmap；`QSTREAM_RANDOM_PLE` 对表 `madvise(MADV_RANDOM)` 防顺序预读；
  每 token 用 token + 前两个 token、3 个 multiplier 做 XOR hash 得 **16 个行号**（两组各 8 行），逐行现场解码；
  `advise_rows`（`:524-550`）在 layer 0 之前对 16 行做页级 `madvise(MADV_WILLNEED)`；`--overlap-ple` 用 worker 在 layer 0 计算时预取。
  PLE 的 key 是 8192 宽、value 是 2048 宽，4 路分别做 `score`/`gate` 后注入、各自 RMSNorm 后 4-tap conv，history 环 10 位置。
- GPU 的 PLE 投影：Vulkan `ple-graph.inc` 把 key（2048→8192）与 value（2048→2048）合成一次调度，
  **BF16 权重常驻 40 MiB、4 token 复用一次**、FP32 累加，探针 1,177,600 个输出逐值相等。

**对 K-Llama**：不要量化它，按行随用随读——**mmap + `MADV_RANDOM` + 精确页 `WILLNEED` + 与 layer 0 计算重叠 + hash 复用**。
这套纪律比「给 10.7 GB 表找地方放」更现实。PLE 投影放 GPU 的「key/value 合一次、4 token 共享权重」也可映射到 CUDA。

### 2.4 Gated DeltaNet

**全在 CPU**（NEON），不在 Hexagon 或 GPU。`linear()`（`engine.cpp:361-392`）：32 个 value head、key/query 128、value 128；
状态 `delta` **32×128×128 float = 2 MiB/层**、`conv` 3×8192 float = 96 KiB/层（按代码算，30 个线性层约 63 MiB FP32）。
优化：`--block-gdn`（一个 head 状态行在小批多位置间保持热）、`--four-gdn`、`--bulk-gdn`（candidate-major 回滚快照）、
`--journal-conv`（只存被覆盖的 conv 环槽）。聊天服务的 `gpu/gdn-rows.inc` 是同一思想（`Q4_GDN_ROWS=1`，
`n_tokens<=8` 时一个 head 状态行跨候选位置保持热，逐位保持 ggml 算术顺序，每位置存快照用于部分接受回滚）。

**回滚**（`engine.cpp:1587-1648` `commit()`）：GDN delta 用第一候选前快照 + 后续位置 `(keys,residual,forget)` 重放；
conv 用环槽覆盖 journal；KV `truncate(position)`；PLE 恢复 `overwritten_history`。这是**投机验证 + 线性注意力状态回滚**的完整参考。

---

## 3. 专家调度

### 3.1 聊天服务路径（llama.cpp + BigMoeOnEdge ExpertStreamSource）

- 加载器本体（BigMoeOnEdge）不在本仓库。本仓库可见的注入：按层放专家槽、I/O 线程 `pread`、每专家 ready 标志。
- **ready-query**（`ready-query.inc` + `iq2-ready-order.inc`）：CPU 后端在算 `MUL_MAT_ID` 前向 streamer 查 bitmask
  「本次 top-8 哪些已 ready」，按 ready 重排访问顺序，先算就绪的；未就绪仍走阻塞 hook。相当于 **poll 式 doorbell**。
  只在 `IQ2_XXS && ne00==2048 && ne01==512 && n_as==256 && n_ids==8 && ne11==1 && nth==4` 生效。
- **两层前瞻预取**（`Q4_PREFETCH_EXPERTS=1|2|adaptive`）：在 router 里「Submit il+2」；adaptive 在解码层 0 检查
  `累计预取>=128 且实际复用<25%` 时停掉。实测（138 token、64 输出）：关闭 5.99 → 固定预取 **5.20（变差）**；
  固定 4.32 → 自适应 5.45（投机读 1,467→159 MiB）。**固定预取有害，自适应只止损，默认关闭。**
- **相邻读取**（`adjacent-read.hpp`）：同分片同层相邻专家、连续缓冲一次读两段。预填充只少 **0.31%** 读取——**无收益，默认关**。
- **Q4_0 常驻热专家 / HTP 放置**：重装 2.8–9.3 ms，覆盖只有 2.0%（留出提示）；**32 步排名里 top-64 只覆盖留出 5.27% 槽位、1.16% 未缓存字节**。边际。
- 持久 CPU worker（`Q4_KEEP_WORKERS`）等小项。

### 3.2 qstream

- **每层一个 256→capacity 槽位 bank**（`block.hpp` `BlockCache`），槽在 DSP rpcmem slab；LRU 老化；
  **按层去重本层所有 token 的需求**（同一专家在该层只读一次）；正在用的槽不可覆盖。
- **微批内所有 token 是一条 layer-major 的 `BatchRows`**：`for l in 40 { mix → attention → mix → experts }`，
  `block->forward(handle, l, ..., routed, routes)` 处理**整个 chunk 的该层**（`:1275-1585`）。即「一个专家权重服务 S 个 token」；
  DSP 每次 RPC 8 行，`--expert-rows 16` 扩到 16 行（同一专家在 16 行 tile 一次算完）。超过槽位容量退回 8 行滚动 tile。
- **读与算重叠**：`pipeline()`（`block.hpp:813`）DSP 跑当前 8 行 tile 时读下一 tile；`prefill-stream` 整层并集一次读满；
  `--prefill-ahead` 用下一个 tile 的精确路由读；`--fd-overlap`、`--direct-experts`（O_DIRECT）、`DemandReaders` 2–8 持久读线程。
- **就绪优先**：`--ready-first/--ready-all` 重排行顺序让常驻专家多的行先算；`--prefill-first` 给前 8 行预测到的专家加权。
- **下一层前瞻**：`--lookahead-eval/prefetch`，用第 l+1 层的 router 对当前 `routed` 投影取 top-k——**有损预测**
  （真实下一层 router 吃的是经过本层 FFN+注入后的 hidden）；只在 decode 或 ≤8 行验证里开。
- **在线热表 `--prefill-hot k`**（`:1462-1495`）：第一个 chunk 结束后，用下一层 router 对 chunk 全部 routed 行求 top-8 频次，
  取 top-k 作为下一层 `ranked`，CPU 线程异步预读。**不需要离线 profile**。
- 实测：`--expert-rows 16` + ready-first + 预读：预填充 +3.5~4.0%；完整 128 token 验证因 90.7 ℃ 中止。

### 3.3 与 Strata `ExpertSource` / doorbell 对比

- 聊天服务是 **I/O 线程池 + ready 标志 + 阻塞 hook**；本仓库只加了 ready bitmask 查询（poll 式）与自适应预取熔断。
- `qstream` 是 **FastRPC 异步 RPC + 共享 rpcmem 槽 + DSP worker**；没有设备到主机的 doorbell，靠 CPU 在发起 RPC 时排定顺序。
- 可映射到我们的：`ExpertSource` 加 `poll(ids)->mask`，调度器按 ready 重排 ubatch 内 top-k 的计算顺序——比把整个 `MUL_MAT_ID` 拆成每专家一图简单。
  缓存上它证明：**每层独立 LRU 槽 + 去重**本身就贡献大部分收益（5120 MiB vs 共享槽：解码 +21%、读取 −91%）。

---

## 4. 对 K-Llama 的借鉴清单

### 4.1 能移植（无需专用硬件）

| # | 项 | 证据 | 备注 |
| --- | --- | --- | --- |
| 1 | **8192 残差作为一等状态**（直接解 state 通道） | `independent/engine.cpp:1269-1273`、`:223-314`、`reference.py:59-80` | tail 入口 `[T,4,2048]`，head 前 `output_hc` fold；不要传 mean |
| 2 | **QSA 满窗短路** | `qwen4.cmake:387-400` | `n_ctx<=2048` 单序列因果 → 不建 indexer；速度 29.5% 与 PLE 耦合，图节点 −380 是干净数 |
| 3 | **PLE 访问纪律** | `qwen4.cmake:403-414`、`engine.cpp:503-580` | `MADV_RANDOM` + `WILLNEED` 页级 + 与 layer 0 重叠 + hash 复用 |
| 4 | **GDN 回滚 journal** | `engine.cpp:1587-1648`、`gpu/gdn-rows.inc` | 对 DFlash2/MTP 验证与 v3 的两套 recurrent 状态 |
| 5 | **ready-query 调度** | `ready-query.inc` | poll 式；组合实测 +3.5~4% |
| 6 | **gate/up 合并投影** | `tests/repack_gate_up.py` | UD-IQ2_M 上 +2.07%（中）/+4.02%（英）解码；需重排 GGUF |
| 7 | **宽 ubatch 两难** | `SM8850-prefill-256` | 64→128 有效（读取 −27.4%、速度 +13.6%）；128→256 读取仍降但端到端变差 |
| 8 | **ABBA 基准方法学** | `compare.py` | 每轮新进程、验证加速确发生、同题文本一致才计入 |

### 4.2 只能借鉴思路 / 需要专用硬件

- Hexagon HVX/HMX 专家核、Q2_K 面板重排、16 行 tile、rpcmem slab、FastRPC 零拷贝——DSP 专属；
  **但 CPU/GPU 双缓冲 tile、pin 住正在消费的槽、下一 tile 路由已在手时只写非 pin 槽** 这套流水线设计可平移到 CUDA stream + pinned host 缓存。
- Adreno Vulkan PLE 融合（key+value 一次调度、4 token 复权重）——思路可移 CUDA。
- OpenCL 的 Q8-KV 分头 GQA、Q4_0 dense、GPU 热专家——实验性质，有数值分歧。
- HTP 的 output.weight / QKV / trunk 卸载、Q4_0 常驻热专家——边际，覆盖低；移动 GPU 上应重新评估。

### 4.3 不适用 / 不建议照搬

- **相邻专家合并读取**：只省 0.31% 读取，无收益。
- **固定两层前瞻预取**：5.99→5.20 t/s；只留可停读的自适应版，且它相对关闭仍略差。**别当 P0-2 的主力。**
- **静态离线热专家表作为主要优化**：top-64 覆盖留出槽位 5.27%、未缓存字节 1.16%（按字节 2.53%）。
  **P0-2「profile 预填」预期收益可能很小，应先用真实 decode 轨迹算覆盖/字节约占比再决定容量。**
- **256 微批**：读量下降但端到端不升。
- **Q4_0 重编专家权重**：误差小但字节增加、覆盖低、解码没提升（与 P0-3 的 selector Q4_0 不是一回事）。
- 套用 qstream 的 26 t/s 当目标没有意义（不同精度/草稿/硬件）。

### 4.4 排序（对 K-Llama 的价值）

1. **四路残差完整状态通道模板**（§2.1）——v3 当前最大阻塞的直接参考。
2. **QSA 满窗短路**（§2.2）可减少满足条件的短上下文请求在段内的计算量。
3. **PLE 表访问与预取**（§2.3）——直击 10.7 GB 表在 8 GB 卡上的现实。
4. **专家预取/热表的负面+正面证据**（§3）——直接决定 P0-2 的设计与验收口径。
5. **投机验证的 GDN 回滚 + ready-query 调度**（§2.4/§3.1）——两块可落地的模板。

---

## 5. 数据可信度

- 正向：温度 0、多组验证输出文本逐字一致；ABBA 交叉、逐轮 JSON 保留；`compare.py` 会检查加速是否真的发生（日志里要有
  `HTP0 model buffer`、`q4-gpu: ... completed PLE` 等）；作者把单机/两轮/合成文本的结论标成「筛选性、不能外推」，实验开关默认关闭。
- 局限：**单台 SM8850、多数 2 轮、多为一题、合成文本、未锁频未控温**；波动常大于 2–4% 的差异。
- 口径：预填充**含首个输出 token**；读量是引擎记账的专家权重字节，不是 NAND 总线；峰值 RSS 是 VmHWM。
- 独立引擎的原始逐轮日志**没有提交进仓库**（只有 `BENCHMARKS.md` 汇总），无法重算。

## 6. 许可提醒

根 `LICENSE` 是 **Apache 2.0 正文 + 商用附加条款**；`independent/` 是新增提交（commit 6946999），同样在受限范围；
BigMoeOnEdge（Apache 2.0）和 llama.cpp（MIT）是第三方。**若要商用搬代码需先确认许可，或只取设计自行重写。**

## 7. 没查到的

- 聊天服务路径的 llama.cpp 核心源码不在仓库（依赖同级 BigMoeOnEdge，本机未找到）——QSA/HC 图实现、`ExpertStreamSource` 本体看不到。
- 独立引擎没有实现 QSA indexer：32K 数据是稠密 GQA，**没有跨块/跨层 indexer KV 复用的数据**。
- **没有跨设备传 `res_hc` 的经验**：无多机/分段/激活序列化；只证明 8192 在单机图里不是问题。
- 没有 HC 单独计时；「约 1/3 专家 MAC」是矩阵形状估算。
- 没有 DFlash2 selector 的 Q4_0 实验（P0-3 在它这里无直接证据）。
