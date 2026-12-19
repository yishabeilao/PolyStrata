# Fork 长期维护原则（pengbin/engine-disk-restore，2026-12-19 老板定）

本 fork（`yishabeilao/PolyStrata`）与分支 `pengbin/engine-disk-restore` 的长期维护原则：

1. **紧跟最新官方版本**：基线永远是上游 `simplexai-labs/PolyStrata` 的 `main` 最新；定期同步 rebase，不长期漂离。
2. **改动最小化**：只做两类改动——
   - **少量问题代码修复**（正确性缺陷，如本分支的磁盘恢复清场+流序修复，修复优先考虑贡献回上游）；
   - **适配自己硬件的代码**（目标设备：2080 Ti 22G 魔改卡 / sm75 图灵架构 / Windows CUDA）。
3. **形态**：可能是单点开发修改，也可能是**回退对图灵（Turing）显卡不适用的上游代码**——先例即本分支的 `git revert 1121e57b0`（WDDM prefill event kick，在 sm75 全专家常驻下实测 ~30% prefill 税）。
4. **回退类改动不进上游 PR**：上游不采 as-is（官方有意提交），只作为 issue 数据点/讨论条件化（见性能 issue 草案）；正确性修复走干净分支进 PR。
5. 分支文档：技术记录见 `docs/conversation-disk-restore-fix.md`；新增设备适配改动时随手更新本文档的先例清单。
