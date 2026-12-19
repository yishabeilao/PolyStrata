# PolyStrata 引擎 conversation 磁盘恢复错读修复 · 技术记录（2026-12-19）

- 交付链：`19ba08fc4`（官方 main 基点）→ `be24120c0`（恢复前清场+流同步 + WDDM 事件踢回退）→ `6e96b5f77`（scales 偏移修正 + 装载流序修复 + 清插桩）
- 分支：`pengbin/engine-disk-restore`（自有 fork 维护分支）
- 复现与验收协议：冻结 P3（冷恢复正向复用）+ P5（压缩重测）+ 错读链 P4 + 性能护栏
- 适用环境：Windows / CUDA / 2080 Ti（sm75），plane-major KV 布局，Q4_0 KV，`ring==0`（无 host KV 环）

---

## 1. 改动代码

| 提交 | 内容 | 文件 |
|---|---|---|
| `be24120c0` | ① `git revert 1121e57b0`（WDDM prefill event kick + 8GB 运行时下限守卫，性能回退，详见 §7）② 恢复前全量清场 + 流同步（串台根因修复）③ 诊断插桩 | qwen4.cpp / engine.cpp / engine.hpp / wddm_runtime_floor.hpp / vram_budget_test.cpp |
| `6e96b5f77` | ① scales 清场行偏移修正（长尾根因①）② `load_card_rows` Q4_0 装载流序修复（长尾根因②）③ 移除全部诊断插桩 | qwen4.cpp / conversations.hpp |

合计 5 文件，+112/−324 行；`qwen4.cpp` 最终仅 2 处 hunk，全部限定在磁盘恢复路径（`restore_extra_only` / `load_card_rows`），正常前向、MTP、PLE、热路径零触碰。

## 2. 问题根因表现

**现象 A（串台，100% 可复现）**：会话切换 + 磁盘恢复后，第二个会话的注意力读到第一个会话的残留 KV——冷恢复续答直接输出上一会话的关键词（如 PLANE 会话答出 MANGO-07）。恢复的数据本身无损（GPU 探针字节级比对 same=1）。

**现象 B（长尾，约 ½ 轮间歇）**：串台修复后仍存在——同一会话恢复后，上下文「部分弱化」，模型对已建档内容召回退化、编造关键词（如 M12-ALPHA）；无跨会话泄漏。

**业务侧后果**：CLI agent 的多轮真实任务中，长会话经磁盘恢复后答非所问、读错文件（错读链 P4：毒饵 doc-05 被优先读取而非目标 doc-02）。

**架构背景**：`Engine::reset()`（会话切换）只清 state/pos/host-ring，不清 GPU KV 行、idx_pool 键与 MTP 槽残留；磁盘恢复只覆盖 `[0..P)`，`[P..max_context)` 的旧数据留在原位，注意力可路由进去。

## 3. 修复思路和方案

实验矩阵（决定性单变量实验，每轮冷循环独立盘目录）：

| 实验 | 结果 |
|---|---|
| 首恢复+全量数据 | 正确 |
| 首恢复+部分数据（P=1554 截断） | 「看不见」（召回缺失） |
| 二恢复（修复前） | 串台（读到第一会话残留） |
| 二恢复（清场后） | 正确 |
| 只清 idx 键 | 无效 |
| 全部写入同步化 | 间歇性大幅下降但未消除 → 指向跨流次序 |

由此定型方案：**恢复前对 `[P..max_context)` 全量清场（行 + 键，分步 VMM 安全）+ 流同步**；残余间歇由 worker 定位出两个独立根因（§4 的 ②③）。

已排除的假设（洗清项）：best() 前缀匹配错位、写入侧污染、idx 不加载、恢复字节错、basinkv 路径、state_ memset 跨流（静态定性证伪）。

## 4. 修复代码

**Hunk 1 —— `restore_extra_only` 恢复前清场（qwen4.cpp:10299-10338）**：

```cpp
{   // [fix] invalidate residual rows at/above the restored position: rows beyond
    // `pos` still hold the previous conversation's KV (reset() does not clear them) and
    // attention can route into that stale content. Clear q4 / quantized-8 rows and the
    // QSA indexer keys. VMM-safe: stepwise, stopping at the first unmapped stretch.
    const int kv_stride = n_kv_ * head_dim_;
    const int nb = kv_stride / 32;
    const size_t q4_row = (size_t) nb * sizeof(block_q4_0);
    for (const CacheSlot& S : slots_) {
        const Block& B = blocks_[(size_t) S.il];
        if (S.k_q4) {
            for (int64_t r = pos; r < opt_.max_context; ) {
                const int64_t m = std::min<int64_t>(opt_.max_context - r, 256);
                if (cudaMemsetAsync((uint8_t*) S.k_q4 + (size_t) r * q4_row, 0,
                                    (size_t) m * q4_row, cs(st_)) != cudaSuccess)
                    break;
                cudaMemsetAsync((uint8_t*) S.v_q4  + (size_t) r * q4_row, 0, (size_t) m * q4_row, cs(st_));
                cudaMemsetAsync((uint8_t*) S.k_codes + (size_t) r * kv_stride, 0, (size_t) m * kv_stride, cs(st_));
                cudaMemsetAsync((uint8_t*) S.v_codes + (size_t) r * kv_stride, 0, (size_t) m * kv_stride, cs(st_));
                cudaMemsetAsync((uint8_t*) S.k_scales + (size_t) r * nb * sizeof(uint16_t), 0,
                                (size_t) m * nb * sizeof(uint16_t), cs(st_));      // [6e96b5f77] 偏移修正
                cudaMemsetAsync((uint8_t*) S.v_scales + (size_t) r * nb * sizeof(uint16_t), 0,
                                (size_t) m * nb * sizeof(uint16_t), cs(st_));      // [6e96b5f77] 偏移修正
                r += m;
            }
            cudaGetLastError();
            ck(cudaStreamSynchronize(cs(st_)), "clear stale rows sync");
        }
        if (S.idx_pool && B.idx_block > 0) { /* 同样分步清 idx 键块 */ }
    }
}
```

两个关键点：
- **scales 偏移**（`6e96b5f77` 修正）：`k_scales/v_scales` 是 `uint16_t*`，行跨度是 `nb` 个 uint16_t；原始笔误按字节偏移 `(r * nb)` 计，清场起点实际落在 `pos/2` 行——恢复前缀的**后半段 scales 被清零**（量化系数归零 → 注意力权重塌掉），这正是「长尾 ½ 轮弱化」的直接根源；同时 `[max/2..max)` 区间的陈旧行未被清到。修正为 `(size_t) r * nb * sizeof(uint16_t)`。
- 清场对**所有 slot** 生效（含 MTP 层槽位），行/键分步（256 行/512 键一批）遇未映射即停（VMM 安全），末尾同步保证 prefill 前全部落地。

**Hunk 2 —— `load_card_rows` Q4_0 装载流序（qwen4.cpp:10713-10737）**：

```cpp
} else if (opt_.kv_format == KvFmt::kQ4_0) {
    ...
    for (const CacheSlot& B : slots_) {
        if (!B.k_q4 && !B.h_k_q4) continue;
        if (ring > 0) { /* host ring 路径不变 */ }
        else {
            ck(cudaMemcpyAsync((uint8_t*) B.k_q4 + at, src + sk, bytes, cudaMemcpyHostToDevice, cs(st_)),  // [6e96b5f77] 原为同步 cudaMemcpy
               "load rows k_q4");
            dequant_q4_to_q8(B.k_q4 + (size_t) first * nb, B.k_codes + (size_t) first * kv_stride,
                             B.k_scales + (size_t) first * nb, kv_stride, (int) n, st_);
            ...
        }
    }
    if (ring == 0) ck(cudaStreamSynchronize(cs(st_)), "load rows q4 unpack");   // [6e96b5f77] 新增
}
```

**机理**：原实现用同步 `cudaMemcpy`（legacy 默认流）做 H2D，随后在 **non-blocking 的 `st_`** 上启动 `dequant_q4_to_q8` kernel——legacy 流只对 blocking 流隐式有序，对 non-blocking 流**无序**：pageable 拷贝的设备侧落地与 dequant kernel 的执行之间没有边，GPU 乱序时 dequant 读到拷贝前/半拷贝的 q4 行，反量化出的 q8 就是旧会话或半新半旧数据——串台的间歇性残余由此而来。修正：拷贝移到 `cs(st_)`（与清场/后续流同系的异步流），装载循环后同步；copy → dequant → 后续读写全部同流有序。

## 5. 编译构建

- 构建：`vcvars64` + `ninja -C build-hake-mmq strata-poly`（MMQ 变体；基线对照构建 `build-latest-mmq`）
- 产物：`strata-poly.exe` 139,985,408 字节，SHA-256 前 16 位 `203cf31b03ebbd37`
- 纪律：链接前必须杀掉在跑的 `strata-poly`（否则 LNK1104 文件占用）；测试引擎实例 RAM 预算 30GB、启动前主机空闲 ≥3GiB
- 生产 exe：`E:\LLM\polystrata\PolyStrata\terminal\engine-poly\strata-poly.exe`（旧版 42b3a59f 备份同目录，一步回退）

## 6. 部署测试

**验收（worker，4 轮冻结协议，同构建基线对照）**：
- r1/r3 满分 25/25 断言；r2/r4 24/25——唯一失败项为 p4 A「业务计数 6」断言，用**全新引擎 + cached=0（无恢复）**复现同一措辞省略，判定为模型表达随机而非恢复缺陷
- 单会话对照 17/19（同上措辞项 + 一处按设计跳过）
- GPU 恢复字节级探针 same=1；请求体 sha256 与代理捕获逐字节一致

**性能护栏（base=19ba08fc4 官方 main vs cand=6e96b5f77 修复版）**：

| 指标 | base | cand | Δ |
|---|---|---|---|
| prefill 4717 tok/s | 1354.2 | 1356.8 | +0.19% |
| decode tok/s | 100.8 | 103.7 | **+2.88%** |
| 多轮任务总耗时 | 41.11s | 39.65s | **−3.55%** |
| 任务轮次累计 | 11.75s | 10.17s | −13.45% |

零回退；结论 PASS。

**P5 质量门**：22/24（2 项为模型输出波动/截断，P5 压缩路径不涉本改动；老运行同性质）。

**生产终验（换装后，10/10）**：PLANE-31 建档 1587 tok → 优雅停机落盘 118MB → 杀进程冷重启（17–19s 就绪）→ 磁盘恢复续答：**重用 1586/1623 tok、答案一字不差、零串台、磁盘加载证据在案** → 热复用轮 PASS → 优雅停机。测试残留已清，全新 `conv-disk-v2` 空目录交生产。

**回退路径**：exe 换回备份 + config 还原当日备份，一步到位。

## 7. 配置优化

随本修复定型的运行参数（均已实测）：

| 参数 | 值 | 说明 |
|---|---|---|
| `--conversation-cache-disk-queue` | 4096 | 落盘队列深度（原 512 偏小，突发恢复时排队） |
| `--prompt-cache-every` | 1024 | 增量落盘节拍（原 4096，崩溃窗口过大） |
| `--conversation-checkpoint-dtype` | bf16 | checkpoint 精度（体积减半、无损召回） |
| `--conversation-cache-min-tokens` | 1024 | 落盘门槛（止血期曾临时设 10^9 禁写，修复后恢复） |
| `--conversation-cache-disk-dir` | conv-disk-v2（全新目录） | 换代切换，旧目录归档后清理 |

**WDDM prefill event kick 回退（`git revert 1121e57b0`）**：上游该提交在 Windows `Engine::read()/run()` 等待点加入 4ms 周期轮询 + 8GB 运行时下限守卫，实测在本机（2080 Ti、全专家常驻）造成**均匀 ~30% prefill 税**（中会话 1.49s→2.76s，长会话 11.3s→15.7s）。revert 属性能修复，随分支维护，不进上游 PR（详见 §10 可采性）。

## 8. 优化效果（生产实测）

| 场景 | 数字 |
|---|---|
| 冷 prefill（首轮建档） | 1587 tok / 2.74s = 579 tok/s |
| 热 prefill（缓存命中） | 847 tok / 0.70s = 1217 tok/s |
| decode | 80–107 tok/s（MTP 接受率 56/87≈64%） |
| 冷启动（模型+专家装载） | 17–19s |
| 磁盘恢复重用 | 1586/1623 = 97.7% 上下文免重算 |

**系统负载（引擎日志实录）**：GPU 2080 Ti 22G——专家 8373/10496 常驻 12.3 GiB，KV 1586 tok 仅 112 MiB，余 6.2 GiB 空闲（压力守卫实测工作：自动把专家收到 8138 保余量）；主机锁页内存 4.3 GiB（非驻留专家）+ 进程合计约 5.2 GiB；17 CPU 线程；**空闲 CPU = 0**；每 1600 tok 会话落盘约 118MB、异步 8.1ms 不挡生成。

## 9. 用例设计（冻结协议）

**冷循环生命周期**（所有恢复类用例的骨架）：
1. 建档：会话 ≥ min-tokens（1024）+ 每种量化格式各 ≥1 会话；
2. **spacer 请求**：一次性小请求（<1024 tok）把目标会话挤出 current 槽——否则优雅停机不落盘（生命周期坑①）；
3. `POST /unload?wait=120` 优雅停机（wait=120 等待在途落盘；记 engine-config.log 字节偏移读增量证据）；
4. 杀 serve 进程 + 重开（真正冷启动）；
5. 续答目标会话 → 断言。

**四项核心断言**（每个冷恢复用例必查）：own keyword（自己的关键词召回）/ no foreign（无跨会话关键词）/ positive reuse（prompt tokens 命中缓存，`cached>0`）/ disk load evidence（引擎日志出现磁盘装载行）。

**专项设计**：
- **P4 错读链**（错读回归专用）：B 毒饵会话（≥1536 tok，业务计数 15）先落盘 → 冷重启 → A 原体会话（业务计数 6）恢复首发；断言首读指向 doc-02、无 15 污染、代理捕获 sha256 与请求体逐字节一致（证明「读错」不是驱动器伪造）。
- **单会话对照**（run-single）：无会话切换的纯冷恢复，隔离「切换清场」与「恢复装载」两个变量。
- **措辞波动隔离**：断言失败时，用全新引擎 + `cached=0` 重放同一请求——波动复现即模型表达随机，非恢复缺陷。
- **驱动器纪律**：直连引擎端口（不走工具代理，代理会间歇吞请求）；`python -I` 隔离运行；驱动 config 的 log/cwd 绝对路径必须指向专属证据目录，严禁污染在案现场。

## 10. 上游可采性结论

| 改动点 | 性质 | 官方可采性 |
|---|---|---|
| WDDM prefill event kick 回退（1121e57b0 revert） | 性能（Windows/sm75 实测均匀 ~30% prefill 税） | **as-is 不采**（官方有意提交）；作为 issue 数据点/讨论条件化 |
| 恢复前全量清场+流同步（be24120c0 主体） | 正确性（串台根因） | **可采**：非设备特定、最小 diff、完整复现+验收 |
| scales 偏移修正 + 同流异步拷贝（6e96b5f77） | 正确性（长尾根因：量化系数清错半区 + 跨流乱序） | **可采**：同上；plane-major KV 布局模型通病 |

上游（GitHub issues）未检索到同形态报告（"conversation disk restored wrong" 零结果），本修复将是首报；同族先例 #710 / #804 为不同形态，issue 草案中引为差异对照。

---

*附：证据目录（本机）——四轮验收+性能+P5+逐 hunk 审查 `p3-hake-accept-20261219\`；交接 `p3-instr-20261219\worker-handoff.md`；生产终验 `prod-accept-20261219\`；复现协议现场 `p3-cache-reuse-20261219\`（在案勿动）。本文档不含任何凭据。*
