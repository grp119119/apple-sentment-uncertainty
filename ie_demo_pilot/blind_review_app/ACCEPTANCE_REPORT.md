# Task 4 人工视觉盲审前端验收报告（供第三方审核）

## 1. 验收概览与范围边界

- **应用目录**：`ie_demo_pilot/blind_review_app/`（独立目录实现，未修改任何原有感知模块、策略模块、阈值配置或既有实验日志；原有 70 条单元测试 `python3.12 -m unittest discover -s tests` 全部通过）。
- **Schema 版本**：`task4_blind_review_v2`
- **默认部署配置**：`127.0.0.1:8765`（本机回环，同一台 Mac 依次评测；不开放公网或默认局域网监听；临时验收服务已停止，端口 `8765` 已释放）。
- **两层验收状态（严格区分后端自动化与真实 Chrome 实机）**：
  1. **后端 HTTP 集成、安全隔离与双评审模拟验收（自动化）**：**18 / 18 项全部通过**（测试日期：`2026-12-10`，原始机器日志已归档于 `third_party_audit_bundle/acceptance_verification_log.json`；注：开展真实 Chrome 实机验收前按协议执行了 `--reset-simulated` 清空 `results/simulated/`）；前端静态检查（macOS `jsc` 语法检查 `JS_SYNTAX_OK` + 50 个 DOM ID 100% 匹配）通过。
  2. **真实 Chrome 实机验收（C1–C5）**：**5 / 5 项全部通过（PASS）**（实机浏览器：`Google Chrome 158.0.8127.108`，测试日期：`2026-12-10`，附 1 项 C2 自定义进度条 `<div>` 自动化点击工具限制的透明说明，详见第 3 节与独立记录 `chrome_live_verification_record.md`）。

### 关键边界声明（供第三方审核重点核查）

1. **播放验证边界**：服务端校验的是**浏览器前端上报的播放遥测数据**（并叠加服务端基于 OpenCV 实测片长的真值核对），要求同时满足「单次连续播放至结束（仅容许明确计时误差 `150–300ms`）」与「达到播放覆盖门槛（`watched_coverage_ratio ≥ 0.95`）」。该机制可有效防止误点、未播提交与界面拖拽跳过，但不能防范本地主动篡改浏览器脚本，也**无法验证评审视线是否始终停留在屏幕上**。
2. **盲审隔离边界**：预登记 36 文件白名单与路径穿越拦截约束的是 **HTTP 接口可访问的文件范围**，并通过 14 条攻击用例逐一验证；若需操作系统进程级物理不可读，需额外以独立低权限 OS 用户或容器运行。
3. **独立复算范围（明确分层）**：
   - **仅凭盲审导出文件即可独立复算**：评审间原始一致数/一致率、`cannot_judge` 的人数与条数、具体评审分歧、阶段内变化及描述性 Cohen's κ；
   - **复算“人工盲审 vs 视觉模型 / 原始标注”分歧**：必须在**两位正式评审均完成提交并终态锁定后**，由研究团队**单独提供**三类离线对照材料——样本匿名映射表（`blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`）、模型逐帧与聚合输出日志（`task4_visual_per_frame_audit.jsonl` / `task2_screening_log.jsonl`）、以及对应代码 Git Commit SHA 与模型权重/预处理运行版本。

---

## 2. 后端自动化验收清单（18 / 18 通过，测试日期：2026-12-10）

原始机器日志：`ie_demo_pilot/blind_review_app/third_party_audit_bundle/acceptance_verification_log.json`

| # | 验收项 | 结果 | 实测证据摘要 |
| ---: | --- | :---: | --- |
| 1 | 服务健康与媒体预登记数量 | PASS | `200 OK`，仅预登记 36 个盲审文件（18 张拼图 + 18 条静音视频），`schema=task4_blind_review_v2` |
| 2 | 独立随机访问码与哈希存储 | PASS | 为 2 名正式评审与 2 名模拟评审生成高熵随机访问码；`access_registry.json` 仅存 SHA-256，无明文 |
| 3 | 拒绝可猜编号与禁止账号列表 | PASS | `"" / R1 / R2 / reviewer_1 / sim_reviewer_1 / admin` 全部返回 `401`；未登录 `/api/session` 返回 `401`；`/api/reviewers` 返回 `403` |
| 4 | 路径穿越、任意文件与解密表拦截 | PASS | 14 条测试（含 `../`、`%2e%2e`、`%252e%252e`、直接请求 `blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`、`tokens/access_registry.json`、`PRIVATE_REVIEWER_CODES.txt`、`results/real/*`、`contact_sheets_annotated/*`、`B01` 直接名与越界序号 `0`/`19`）全部返回 `403`/`404` |
| 5 | 接口响应零编号/零标签泄露 | PASS | `/api/auth` 与 `/api/session` 响应中不含 `B01`–`B18`、不含 `G0000` 真实样本号 |
| 6 | 静态拼图动态去顶栏（零修改原图） | PASS | `/api/media/stage1/1` 返回 `200`、尺寸 `(514, 1350, 3)`（精准裁去顶部 40px `Blind Sample ID: Bxx` 栏），响应带 `Cache-Control: no-store` |
| 7 | 未锁第一阶段禁止进入第二阶段 | PASS | 锁定前请求 `/api/media/stage2/1` 与 `POST /api/stage2/submit` 均返回 `403 STAGE1_NOT_LOCKED` |
| 8 | 枚举校验、高信心无法判断与重试幂等 | PASS | 非法情绪 `"开心"` 与越界信心 `6` 均返回 `400`；`cannot_judge` + 信心 `5` 正常保存 `200`；同 `client_submission_id` 重试返回 `200` 且 `idempotent_replay=true` |
| 9 | 第一阶段断点续评与独立乱序保持 | PASS | 作答 7/18 后模拟刷新恢复：`completed=7, next_pos=8`，`stage1_order != stage2_order`，重登后题序 100% 不变 |
| 10 | 未满 18 题禁止锁定第一阶段 | PASS | 仅答 17/18 时调用 `/api/stage1/lock` 返回 `400 STAGE1_INCOMPLETE (missing=[18])` |
| 11 | 第一阶段锁定不可逆且不回显 | PASS | 锁定后 `stage1_answers=null`，再访问第一阶段图片返回 `403 STAGE1_LOCKED`，尝试修改第一阶段答案返回 `409 STAGE1_LOCKED`，重复锁定幂等 |
| 12 | 第二阶段静音视频 HTTP Range 支持 | PASS | `Range: bytes=0-1023` 返回 `206 Partial Content`、`Accept-Ranges: bytes`、精确 1024 字节 |
| 13 | 播放防绕过与伪造拦截（5 类攻击） | PASS | 未完播标志、低于 0.95 覆盖门槛（`0.90`）、非单次连续播程（`single_continuous_pass_completed=false`）、单次耗时超出明确计时误差、伪造极短片长（`100ms`）——5 类全部返回 `400 PLAYBACK_INCOMPLETE` |
| 14 | 模拟评审 1 全流程 + 重播 + 终态锁定 | PASS | 覆盖重播（`play_count=2`）、拦截计数（`seek_forward_blocked_count=1`）、第 9 题断点续评、提交重试幂等、终态导出 CSV/JSON；终态后再改返回 `409`、再拉视频返回 `403` |
| 15 | 模拟评审 2 独立全流程隔离 | PASS | 独立新随机题序（与评审 1 不同且两阶段互异），完全不可见评审 1 任何记录，独立导出 CSV/JSON |
| 16 | 正式目录与原始盲审包零污染 | PASS | `results/real/` 仍为 `0` 文件；全部 18 张原始盲审拼图与解密表 SHA-256 均未变化 |
| 17 | 导出 CSV 与 JSON 一致性及旧列留空 | PASS | 两位模拟评审各 18/18 行在 CSV 与 JSON 中逐字段 100% 吻合；旧表兼容列 `target_face_ok`、`visual_quality_issue`、`confidence_1_to_5`、`notes` 全部严格留空 |
| 18 | 仅凭导出 CSV 的第三方独立复算 | PASS | 不读任何服务端状态，仅凭两份导出 CSV 复算结果与注入模拟真值 100% 一致（详见第 4 节） |

---

## 3. 真实 Chrome 实机验收（5 / 5 PASS，测试日期：2026-12-10）

- **Chrome 版本**：`Google Chrome 158.0.8127.108`（macOS；`Chrome/158.0.0.0`）
- **实机执行窗口（UTC）**：`2026-12-10T11:25:20Z` – `2026-12-10T11:39:15Z`
- **执行方式**：以 `python3.12 -u ie_demo_pilot/blind_review_app/server.py --host 127.0.0.1 --port 8765 --reset-simulated` 启动全新隔离模拟会话，通过 Chrome DevTools MCP 驱动真实 Chrome UI（全程禁用 `evaluate_script`，零脚本注入、零遥测伪造），仅使用模拟账号 `sim_reviewer_1`（账号 A）与 `sim_reviewer_2`（账号 B），验收完成后已停止临时服务。

| 序号 | 验收项 | 预期结果 | 实际结果 | 状态 |
| ---: | --- | --- | --- | :---: |
| C1 | **阶段锁定** | 答满 18 题锁定阶段 1 进入阶段 2；浏览器后退或刷新均无法修改阶段 1，也不回显阶段 1 答案。 | 账号 A 真实点击答完 18 题（顶栏显示模拟模式、拼图已裁去顶栏且零样本号泄露、`17/18` 锁定按钮隐藏、`18/18` 显现），确认锁定进入第二阶段（`2026-12-10T11:29:55.242405+00:00`）；浏览器后退→前进与刷新均锁在第二阶段；`/api/session` 确认 `stage1_locked=true, stage1_answers=null`；直接访问 `/api/media/stage1/1` 返回 `403 STAGE1_LOCKED`。 | **PASS** |
| C2 | **播放门槛** | 静音视频无声可播；未播、部分播、拖到末尾均不可提交；完成单次连续播放后可提交；从头重播正常完成。 | 18 条静音视频经 `206` 无声流畅播放且无原生控件进度条；未播（`0.0s / 5.1s`）与部分播/中途暂停（第 3 题 `7% / 14% / 15%`）提交按钮均保持 `disabled`；18/18 条完成真实单次连续播完解锁（实测 `watched_coverage_ratio=1.0`，`single_pass_elapsed_ms - gt_ms ∈ [-10ms, +219ms]`）；第 1 题点击「从头重播」完整重播并递增至 `play_count=3, ended_count=3`。*如实附注*：因 `evaluate_script` 禁用且自定义 `#scrub-track` 为无 ARIA 角色的 `<div>`，本次自动化工具未向该 `<div>` 发送点击；快进防护已由无原生控件、前端三重拦截与后端 5 类绕过测试共同保障。 | **PASS**（附工具限制说明） |
| C3 | **刷新与续评** | 播放中刷新后未完播不可用于提交；已提交答案、题序与阶段锁定状态均能恢复。 | 第 3 题（`7.2s`）播至 `1.9s / 7.2s`（`26%`）中途刷新；刷新后保持第二阶段锁定与 `2 / 18` 进度、仍停在第 3 题且片长同为 `7.2s`（题序未变），未完播状态清零为 `0.0s / 7.2s` 且提交按钮保持 `disabled`；回点第 1 题完整恢复已存答案与备注 `simA_s2_note_1`。 | **PASS** |
| C4 | **评审隔离** | 退出模拟账号 A 后同浏览器登录模拟账号 B，看不到 A 的答案与进度；再登录 A 可恢复自己的进度。 | A 于第二阶段 `2 / 18` 退出后，同窗口登录 B 进入全新的第一阶段 `0 / 18`，完全看不到 A 的记录；B 作答前 2 题（备注 `simB_s1_note_1/2`）落盘，实查两账号两阶段题序全部独立互异；退出 B 重登 A 后准确恢复 A 的第二阶段 `2 / 18` 与备注 `simA_s2_note_1`。 | **PASS** |
| C5 | **结果落盘** | 模拟结果仅写入 `results/simulated/`，正式目录 `results/real/` 仍为空。 | 账号 A 真实播完并提交全部 18 条静音视频进入终态页（`2026-12-10T11:39:06.238142+00:00`），刷新保持终态、再拉 `/api/media/stage2/1` 返回 `403 STAGE2_COMPLETED`；磁盘实查仅 `results/simulated/` 写入 4 文件，CSV 与 JSON `18 / 18` 行逐字段一致且 4 个旧兼容列全空，`results/real/` 保持 **`0` 个文件**。 | **PASS** |

完整实机验收明细、真实 Chrome 逐题播放遥测统计与控制台观测（零 JS 报错，仅默认 `/favicon.ico -> 403` 白名单拦截）详见独立记录 `ie_demo_pilot/blind_review_app/chrome_live_verification_record.md`；本次真实 Chrome 端到端模拟导出样本亦归档至 `third_party_audit_bundle/chrome_live_sim_reviewer_1_blind_review_v2.{csv,json}`。

---

## 4. 模拟导出样本独立复算参考结果

仅读取 `third_party_audit_bundle/` 中由双评审模拟套件生成的两份导出 CSV（`sim_reviewer_1_blind_review_v2.csv` 与 `sim_reviewer_2_blind_review_v2.csv`，对应 `acceptance_verification_log.json`）独立复算结果（全部为模拟注入数据，不代表真实样本判断）：

| 阶段 | 样本数 | 原始一致数 / 一致率 | R1 `cannot_judge` | R2 `cannot_judge` | 至少一人 `cannot_judge` | 分歧条数 | 描述性 Cohen's κ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 第一阶段（静态五帧） | 18 | `12 / 18` (`66.67%`) | 3 条 | 3 条 | 6 条 | 6 条（`B02, B06, B08, B10, B13, B18`） | `0.5925` |
| 第二阶段（静音视频） | 18 | `15 / 18` (`83.33%`) | 1 条 | 1 条 | 2 条 | 3 条（`B08, B12, B16`） | `0.7840` |

---

## 5. 第三方审核材料包清单（敏感文件均留在本地）

已统一汇总至独立目录 `ie_demo_pilot/blind_review_app/third_party_audit_bundle/`，仅包含可外发审核的非敏感文件：
- `THIRD_PARTY_REVIEW_BRIEF.md`（审核说明与两道请第三方独立回答的问题）
- `PROTOCOL.md`（实验协议与方法学边界）
- `ACCEPTANCE_REPORT.md`（本验收报告）
- `chrome_live_verification_record.md`（真实 Chrome 158 实机 C1–C5 验收独立记录）
- `acceptance_verification_log.json`（18/18 后端自动化验收原始日志）
- `sim_reviewer_1_blind_review_v2.csv` & `sim_reviewer_1_blind_review_v2.json`（双评审独立复算模拟样例 1，对应第 4 节与 `acceptance_verification_log.json`）
- `sim_reviewer_2_blind_review_v2.csv` & `sim_reviewer_2_blind_review_v2.json`（双评审独立复算模拟样例 2，对应第 4 节与 `acceptance_verification_log.json`）
- `chrome_live_sim_reviewer_1_blind_review_v2.csv` & `chrome_live_sim_reviewer_1_blind_review_v2.json`（真实 Chrome 158 端到端实机模拟导出副本，含 18 条静音视频真实浏览器播放遥测）

**严格留在本地、未放入审核包的文件**：
- 访问码文件：`tokens/PRIVATE_REVIEWER_CODES.txt`、`tokens/access_registry.json`
- 解盲映射表：`ie_demo_pilot/outputs/visual_audit/blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`
- 模型预测与标注日志：`task4_visual_per_frame_audit.jsonl`、`task2_screening_log.jsonl`、`contact_sheets_annotated/`
- 正式评测目录：`results/real/`（当前严格为空，`0` 个文件）
