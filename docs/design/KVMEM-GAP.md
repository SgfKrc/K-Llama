# KVMem 落后 236 提交：不是我们落后，是上游往前走了 593 个 llama.cpp 提交

> **KVMem 上游差距审计 · 基于 `461b05c..f220085` 的目录级拆解 · 产出跟与不跟的判断**
> 审计日期：2026-12-06
> 材料：`G:\C\PYT\qlh\.qlh_tmp\kvmem-probe`（remote `mine` = `https://github.com/SgfKrc/kvmem.git`）

---

## 0. 一句话

**「落后 236 个提交」这个体感是错的。** `git diff --numstat 461b05c mine/master` 按目录拆开：

| 目录 | 文件 | + | − |
|---|---:|---:|---:|
| **backends（vendor 补丁）** | 108 | **188 864** | 1 379 |
| docs（benchmark 存档） | 68 | 37 958 | 122 |
| tests | 31 | 4 163 | 421 |
| scripts | 42 | 3 939 | 420 |
| ui | 37 | 2 697 | 329 |
| kvmem（运行时库） | 38 | 2 091 | 312 |
| tools | 25 | 1 310 | 149 |
| **src（adapter 本体）** | **10** | **327** | **212** |

**KVMem 内核只微调了 500 行**，24 万行里 78% 是 NInfer / Radiance / PolyStrata 的 vendor 补丁和 benchmark 存档。

而且 **236 里有 113 个是 merge commit，真提交 123 个**，时间跨度 2026-11-13 → 12-05。

---

## 1. 236 个提交的构成

### 按类型

| 类型 | 数 |
|---|---:|
| fix | 29（另有约 4 条 `Fix …` 无前缀） |
| feat | 27 |
| test | 11 |
| docs | 8 |
| `PolyStrata:` 前缀（无 type） | 6 |
| build | 4 |
| perf | 3 |
| ci | 2 |
| ninfer / radiance 前缀 | 3 |
| 其它动词开头 | 29 |

### 按主题

| 主题 | 数 | 说明 |
|---|---:|---|
| NInfer / Layerwise | **35** | 新增的第三方后端线，近三成 |
| **PolyStrata** | **33** | 最大的一块，11-24 之后爆发 |
| UI / console / launcher / health | 15 | |
| **llama.cpp 路径** | **10** | 含 `47fdebd build(llamacpp): update upstream to b12431` |
| KVMem 核心 / 其它 | 10 | |
| docs | 7 | |
| ci / build | 6 | |
| Radiance | 5 | |
| test | 2 | |

### 关键提交

| 提交 | 内容 | 为什么重要 |
|---|---|---|
| `47fdebd` | **build(llamacpp): update upstream to b12431** | llamacpp submodule `cd959bae` → `a946eb54`（2026-11-16）。**这是「能不能跟」的分水岭** |
| `90f6220` | v0.20.poly1：Qwen4-35B-A3B KVMem + presets + vision（#407，+18 600） | **唯一一个带 Qwen4 的提交** |
| `f220085` | 6 GB+ 放行 Quality preset（#413） | master HEAD |
| `dd9a129` | Gemma-4 base KV 走 iSWA wrapper | 新增 `llama-memory-kvmem-iswa.*`（本地没有） |
| `7c37066` | `llamacpp-mtp-logical-position.patch` | 给 llama.cpp 的 MTP 补 `logical_pos` |
| `fc08851` / `b39288a` / `106c443` | 统一 keep band、最小历史准入、token history 复用 | KVMem 语义层面的小改进 |

**注意**：`git log --grep=qwen` 在 236 个提交里**只命中 2 条**。Qwen4 支持是 12-05 一次性塞进 `90f6220` 的，没有渐进积累。

---

## 2. `polystrata` 是什么（纠正一个猜测）

### 它是新后端接入，不是 presets、也不是引擎本体

- `backends/polystrata` 是 **git submodule**，指向 `https://github.com/simplexai-labs/PolyStrata.git`（本地版本还是旧地址 `VecSzn/PolyStrata.git`）
- KVMem 对它只做 **5 个有序补丁**（`backends/versions.json`）：

| patch | 作用 |
|---|---|
| `polystrata-v0220-poly10-kvmem-engine.patch` | KVMem 引擎注入（sage `v0.2.20-poly.10`） |
| `polystrata-v0220-poly10-kvmem-frontend.patch` | Terminal 前端 / monitor / prefill 进度 |
| **`polystrata-qwen4-kvmem.patch`** | **Qwen4 全部支持都在这里（48 KB）** |
| `polystrata-kvmem-thinking-pressure.patch` | thinking 采样 + 压力保护 |
| `polystrata-vision-overlay.patch` | GPU elastic vision |

### `strata` 指什么

PolyStrata 的 README 自己讲得很清楚：

> It runs fourteen models, **on two engines**:
> - Qwen3.8-Flash-Next … **Its engine is the Strata project's, unchanged.**
> - The other thirteen run on **an engine written for PolyStrata**（即 `strata-poly`）
> - Hy4-Flash … on **the Strata project's own engine (`strata-hy4`)**
> - **Qwen4-35B-A3B … on `strata-poly`（`--family qwen4`）**

**所以 `polystrata` 里的 `strata` 确实指 Strata 引擎项目，但 Qwen4 跑在 PolyStrata 自研的第二引擎上，不是 Strata 原引擎。**

### 和 Sisyph 同源吗？不是

| 维度 | KVMem / polystrata | Sisyph（`STRATA-4070-CASE.md`） |
|---|---|---|
| 承载仓库 | `simplexai-labs/PolyStrata`（`strata-poly` 引擎） | `saatvik-viniak/Strata` 原引擎 0.1.73 + 本地 4 个补丁 |
| 引擎版本线 | `v0.2.20-poly.8 → poly.10` | 0.1.73 + PR #7797 / #7949 / #7810 |
| 作者 | WANG Leye（北大，占 224/236） | `C₂₂H₂₅NO₆`（单 commit 仓库） |
| Qwen4 实现位置 | `engine/src/poly/qwen4.cpp` 的 `Block.idx_pool` / `idx_raw_ring` | Strata 原引擎的 Qwen4 路径 |
| 共同上游 | `Niko1221/Strata` | 同 |

**名字里的 `strata` 指同一个引擎项目，但两条线不同源、不同人、不同引擎。** 它们解决的是同一类问题（8 GB 上跑 35B + 长上下文），QSA 的处理思路可以互相参考。

---

## 3. Qwen4 支持：在 PolyStrata 里完成，在 llama.cpp 路径里是空白

### 3.1 位置

`git grep -l qwen4 mine/master` 的结果**全部落在** `backends/patches/`、`docs/`、`README`、`kvmem/include/kvmem/launch_contract.hpp`——**`src/adapter/` 里一个 qwen4 字样都没有**。

`polystrata-qwen4-kvmem.patch` 的全部改动都在 `engine/src/poly/`。

| 项 | 做法 |
|---|---|
| KV 类型 | F16 / Q8_0（**没有** fp8/int8，Gemma 才有） |
| **QSA indexer pool** | `Block.idx_pool`（4:1 池化后的 indexer key）**登记为 KVMem payload plane**，随主 KV 一起 stage-out / stage-in |
| QSA `idx_raw_ring` | 原始未池化 ring，**留在引擎侧**，不进 KVMem |
| GDN + PLE 状态 | checkpoint schema `qwen4-gdn-ple-f32-v1` |
| embedded MTP | blk.40 原生 MTP（**禁用**外部 `--draft-model` / `--dflash2`） |
| 互斥 | `--basinkv`、`--dflash2`、`--kv-resident` 全部 guard |
| 10.7 GB n-gram 表 | **不归 KVMem 管**。PLE 表由 `strata-poly` 的 engram/mmap 路径管理；KVMem 只 checkpoint 其 per-layer 状态 |

### 3.2 QSA indexer KV 的处理（三条关键代码）

```
// 1) 把 pool 加成一个 payload plane，按 block 对齐
require(plane.idx_block > 0 && block_tokens % plane.idx_block == 0 &&
        (uint64_t(plane.idx_dim) * sizeof(float)) % plane.idx_block == 0,
        "KVMem QSA indexer pool must divide block tokens cleanly");
const uint64_t idx_row_stride = (uint64_t(plane.idx_dim) * sizeof(float)) / plane.idx_block;
add(plane.layer, kvmem::PayloadPlaneKind::RawKey, plane.idx_pool, idx_row_stride, alignof(float));

// 2) 迁移时与主 KV 同批
for (...) if (p.idx_pool != nullptr) payload_.push_back(reinterpret_cast<uint8_t*>(p.idx_pool));

// 3) block 描述里带上 idx_pool / idx_block / idx_dim
```

额外字节：`extra_bytes_ += (idx_block - 1) * idx_dim * sizeof(float)`。

**核心思想：不虚拟化 indexer，而是把「池化后的 indexer key」当成主 KV 的一个附属 payload 面，块级同迁。**

这正是它在 PolyStrata 里成立的原因——`idx_pool` 和主 KV 在同一个 `Block` 结构里，block 是 KVMem 的调度单位。

### 3.3 致命点：llama.cpp 路径的 indexer 完全没接

我们 fork 的上游（`2ed8d0971`）里，Qwen4 的 memory 是 **`llama_memory_hybrid_idx`**（`src/llama-memory-hybrid-idx.{cpp,h}`），注释原文：

> `llama_memory_hybrid` plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
> the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so **cell j is one token in both**

KVMem 的注入点是 `llama_memory_kvmem_maybe_create()`，fallthrough：

```cpp
if (llm_arch_is_hybrid(model.arch)) {
    return new llama_memory_kvmem_hybrid(model, params, cparams);
}
return new llama_memory_kvmem(model, params, cparams);
```

而 `LLM_ARCH_QWEN4EXP` **在 `llm_arch_is_hybrid()` 的名单里**（`src/llama-arch.cpp:1493-1525`）。

**KVMem 里没有任何 qwen4 / hybrid_idx / indexer 处理**（`git grep -i "hybrid_idx\|indexer"` 只命中一行 `#include`，那是 patch 的上下文行，不是修改）。

**后果**：开 `-DLLAMA_KVMEM=ON` 跑 Qwen4，`create_memory` 返回 `llama_memory_kvmem_hybrid`（只有两套 cache），而 `qwen4exp` 的 graph 做 `static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)`（`src/models/qwen4exp.cpp:478`、`673`）——**UB，直接崩或静默读错。没有 guard、没有 warn。**

**这就是「KVMem 的 Qwen4 支持」和「我们需要的 Qwen4 支持」之间的鸿沟：他们的 Qwen4 在另一个引擎里，跟我们的 llama.cpp 路径不是同一套 KV 结构。**

---

## 4. adapter 接口是否还有效

### 好消息：`llama_memory_i` 虚接口没变

- KVMem master pin 的 llamacpp base：**`a946eb54`**（`b12431`，2026-11-16）
- 我们的 K-Llama 基：**`2ed8d0971`**（2026-12-06）
- `git merge-base --is-ancestor a946eb54 2ed8d0971` → **是祖先**；两者间 **593 个上游提交**
- `git diff a946eb54 2ed8d0971 -- src/llama-memory.h` → **空**

虚函数签名、`llama_memory_context_ptr`、`seq_pos_*` 全部一致。adapter 的 class 声明层面能对上。

### 坏消息：注入点周围全漂了

| 文件 | 漂移 | KVMem 是否改它 |
|---|---|---|
| `src/llama-graph.cpp` | **840 行**（+645 −316） | **是**（attn Q/K capture 钩子、kpool 输入） |
| `src/llama-kv-cache.cpp` | 197 行 | 是 |
| `src/llama-memory.cpp` | 21 行 | |
| `src/llama-context.h` | 9 行 | 是 |
| **`src/llama-memory-hybrid-idx.*`** | **84 + 4 行** | **完全没碰** |
| **`src/models/qwen4exp.cpp`** | **121 行** | **完全没碰** |

另外还多了一层 `llama_memory_hybrid_idx` 的第三 cache 语义（"cell j is one token in both"），这是 KVMem 的 slot-pool 模型里不存在的东西。

**结论：接口还在，但 52 文件 / 2941 行的 `llamacpp-kvmem.patch` 打到今天这棵树上会大面积冲突（`graph.cpp` 一处就 840 行漂移）。「能不能跟」的答案是：能跟，但要重导补丁，不是 rebase 一下的事。**

---

## 5. 本地 3 个修复：一个都没进上游

| 本地修复 | master 现状 | 证据 |
|---|---|---|
| `seq_pos_min/max` 报 store 逻辑历史 | **没有**，纯转发 | `mine/master:src/adapter/llama-memory-kvmem.cpp:2931` = `return kv_->seq_pos_min(seq_id);` |
| hybrid 的 `seq_pos` override | **被删了** | `llama-memory-kvmem-hybrid.h` 里没有声明，本地那 8 行注释也不在 |
| 每 stage 在序列起点 rebind | **没有**，只构造时 bind 一次 | master `kvmem_capture_bind(this)` 只在 `:1140`；本地在 2709 + 2789 各加一次 |
| MTP follower rebind | **没有**，master 只有一处 bind | `llama-memory-kvmem-mtp.cpp:177` 一处；本地 177 + 253 两处 |

**容易误认的一条**：master 的 `7c37066 Fix logical KV positions in multimodal llama.cpp MTP` 是 **llamacpp 侧的 patch**（给 llama.cpp 的 MTP 路径补 `logical_pos`），跟 adapter 里的 `seq_pos_min` 逻辑历史、跟 rebind **都不是一回事**。

**推断（未跑测试验证）**：master 的 `llama_memory_kvmem` 仍是「slot pool over native `llama_kv_cache`」结构，所以那 3 个修复的 bug **很可能仍在**——只是上游没人用 `--split-layer-range` 同进程双 context，碰不到。

**rebase 成本**：3 个修复共 196 行，目标文件都在，**半天能重贴**，但前提是先把 llamacpp 补丁重导完。

---

## 6. 跟不跟：不整树跟，按需取

### 判断表

| 维度 | 判断 |
|---|---|
| 上游 adapter 接口是否变了 | **虚接口没变**；但注入点漂了 ~2000 行，新增 `llama_memory_hybrid_idx` |
| Qwen4 支持是否完成 | **在 PolyStrata 里完成，在 llama.cpp 路径里是空白**（且无 guard，开了会崩） |
| `polystrata` 是否和 Sisyph 同源 | **名字同、上游同，但不是一条线** |
| 跟的成本 | 3 修复 ~半天；**真实成本是重导 52 文件 / 2941 行的 llamacpp 补丁** |
| 不跟的代价 | KVMem 停在 v2.1 口径；Qwen4 + KVMem + llama.cpp 这条路必须自己写 `hybrid_idx` 适配 |

### 建议

**1. 不要跟 236 个提交。** 78% 是 vendor 补丁，跟「给 Qwen4 做分段」没有直接关系。

**2. `polystrata-qwen4-kvmem.patch` 值得当设计参考读一遍**，尤其是：

- **「把池化后的 indexer key 登记成 payload plane、块级同迁」**——这是我们 v3 §2.3 要解决的问题的形式。我们的 `llama_memory_hybrid_idx` 是「cell j 一个 token 三 cache 对齐」，和他们的 `Block` 结构不同，但这个思路可以直接用
- `qwen4-gdn-ple-f32-v1` 的 checkpoint schema 把 GDN 与 PLE 状态一起纳入
- 但**不能直接搬**：`strata-poly` 的 `Block` 是 KVMem 的调度单位，llama.cpp 的是第三 cache

**3. 如果一定要给 llama.cpp 的 Qwen4 上 KVMem**，真正的工作量是新增 `llama_memory_kvmem_hybrid_idx`（让第三套 indexer cache 跟随主 KV 的 stage-out / compact）——**这是上游没做的，不是 rebase 能解决的**。估中高。

**4. 本地 3 个修复继续留着。** 重贴前别丢。

**5. 如果只 cherry-pick 一部分**，选对 llama.cpp 路径有意义的：

- `dd9a129` Gemma-4 iSWA wrapper（新增文件，冲突小）
- `8e9021f` / `7e216a8` / `2db1699` NariQ
- `7c37066` mtp-logical-position
- `fc08851` 统一 keep band、`b39288a` 最小历史准入、`106c443` token history 复用

加起来仍是 `src/` 那 327 行的量级，不与 backends 的 18 万行绑死。

**6. `PATCHES.md` 要补一句**：现在写「KVMem 补丁未随 v2.2 重导，对 v2.2 树 apply 会冲突」——这句**依然准确**，但原因要更新：**不是我们落后，是上游往前走了 593 个 llama.cpp 提交**（它的基 `a946eb54` 是 11-16，我们的基 `2ed8d0971` 是 12-06）；而且**上游 master 已到 v0.20.poly1，Qwen4 支持只在 PolyStrata 引擎，llama.cpp 路径未接 `hybrid_idx`**。

---

## 7. 没查到 / 未能验证的

1. **`simplexai-labs/PolyStrata` 与 `saatvik-viniak/Strata` 的确切 fork 关系**——GitHub API 被限流 403；只有 README/NOTICE 的间接证据
2. **master 上 `seq_pos` / rebind 的 bug 是否仍有现网表现**——需要真实跑 `--split-layer-range` 双 context，本次只读未跑
3. **PolyStrata `strata-poly` 的「跨块续驻」与 Sisyph Q4 补丁的「跨块续驻」是否算法同源**——两者 QSA 层都做相邻子块复用 INT8 KV，但代码库不同，未做逐行比对
