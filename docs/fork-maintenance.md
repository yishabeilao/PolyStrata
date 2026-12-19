# Fork 长期维护原则（pengbin/engine-disk-restore，2026-12-19 老板定）

本 fork（`yishabeilao/PolyStrata`）与分支 `pengbin/engine-disk-restore` 的长期维护原则：

1. **紧跟最新官方版本**：基线永远是上游 `simplexai-labs/PolyStrata` 的 `main` 最新；定期同步 rebase，不长期漂离。
2. **改动最小化**：只做两类改动——
   - **少量问题代码修复**（正确性缺陷，如本分支的磁盘恢复清场+流序修复，修复优先考虑贡献回上游）；
   - **适配自己硬件的代码**（目标设备：2080 Ti 22G 魔改卡 / sm75 图灵架构 / Windows CUDA）。
3. **形态**：可能是单点开发修改，也可能是**回退对图灵（Turing）显卡不适用的上游代码**——先例即本分支的 `git revert 1121e57b0`（WDDM prefill event kick，在 sm75 全专家常驻下实测 ~30% prefill 税）。
4. **回退类改动不进上游 PR**：上游不采 as-is（官方有意提交），只作为 issue 数据点/讨论条件化（见性能 issue 草案）；正确性修复走干净分支进 PR。
5. 分支文档：技术记录见 `docs/conversation-disk-restore-fix.md`；新增设备适配改动时随手更新本文档的先例清单。

---

## 2026-12-20 补充：fork 基线口径、升级流程与日检盯梢（老板 12-20 定）

### 1. 当前生产基线（上游合入 #902 之前）

- 生产构建基线 = 本 fork 分支 `pengbin/engine-disk-restore`（本补充提交前 tip `d9079c3e3`，含 `19ba08fc4` 官方 main 基点 + 串台清场/长尾修复 `be24120c0`、`6e96b5f77` + 文档提交；`d9079c3e3` 之后的提交仅改文档，不影响 exe）。
- 现生产 exe `E:\LLM\polystrata\PolyStrata\terminal\engine-poly\strata-poly.exe`（SHA-256 `203cf31b03ebbd37…`，139,985,408 字节）就是由该分支代码构建，**当前无换装动作**。
- 上游 `#902` 合入前，不以官方 `main` 替换生产构建；上游 `main` 新提交只作为待评估输入。

### 2. 上游更新后的标准升级流程

1. `git fetch origin main`（或 `upstream`）并记录最新 `main` SHA。
2. 将最新 `main` 合并/rebase 到 `pengbin/engine-disk-restore`，保留本分支的 WDDM prefill 回退（`1121e57b0` revert）与磁盘恢复正确性修复；解决冲突后构建候选 exe。
3. **对比测试（防回退口径）**：旧生产 exe vs 新候选 exe，同模型、同盘（专用 disk-dir）、同参数、专用端口；主判据为多轮真实任务总耗时（复用 + 非复用），分项看 prefill/decode tok/s、MTP 接受率与质量门；要求**速度与质量双优（至少不回退）**后才可放行。
4. 通过后定版构建，记录新 exe SHA-256/字节数与旧 exe 备份；生产换装前备份 config 与旧 exe。
5. 生产换装后做冷/热恢复与多轮终验；异常时用备份 exe + config 一步回滚。

### 3. 上游三件状态快照（2026-12-20）

| 项 | 状态 | 说明 |
|---|---|---|
| #901 | OPEN | 正确性 issue：conversation disk-restore 读陈旧 KV（跨会话串台 + 量化 scales 半区清零） |
| #902 | OPEN | 修复 PR（head `yishabeilao:pengbin/disk-restore-fix`，base `main`；Intake 标签检查 `UNSTABLE`，无 review 结论） |
| #904 | OPEN | 性能 issue：WDDM prefill event kick（`1121e57b0`）在 Windows sm75 全专家常驻下 ~30% prefill 税 |
| 上游 `main` | `5a3951735`（2026-12-19 18:49 +0800） | `[Engine] Metal: overlap aggregated MoE prefill, Apple10 defaults, and window-outer deferred GR (#894)` |

### 4. 日检盯梢 automation

- Orca automation：`PolyStrata 上游盯梢（日检）`，id `92d830f4-09e9-4ed5-a7b8-6151e35ecdfc`，每天 09:00 运行，落在本项目主 coordinator chat。
- 检查内容：上游 `main` 最新 SHA + #901/#902/#904 状态（`gh api`），与状态文件 `D:\Using\Temp\AITemp\engine-opt-20261217\upstream-watch-state.json` 比对；**有变化才报老板**（含新 main 提交、三件状态/评论变化），无变化或 `gh` 失败则安静（`NO_REPLY`）。
- 首跑仅写入状态文件建基线，不误报；状态文件已由 2026-12-20 收口时初始化为基线。
