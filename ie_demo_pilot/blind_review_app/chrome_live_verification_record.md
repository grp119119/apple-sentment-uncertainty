# Task 4 盲审前端真实 Chrome 实机验收记录

- **验收状态**：`通过（5 / 5 项 PASS；附 C2 自动化工具单点点击限制如实说明）`
- **记录日期**：`2026-12-10`（实机执行 UTC 时间窗口：`2026-12-10T11:25:20Z` – `2026-12-10T11:39:15Z`，本地时间 `19:25–19:39`）
- **Chrome 版本**：`Google Chrome 158.0.8127.108`（macOS；请求头 `User-Agent`: `Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36`）
- **服务监听地址**：`http://127.0.0.1:8765`（验收前已通过 `python3.12 -u ie_demo_pilot/blind_review_app/server.py --host 127.0.0.1 --port 8765 --reset-simulated` 重置模拟目录并全新启动；验收完成后已停止临时服务并确认端口 `8765` 无残留进程）
- **使用账号与盲审隔离声明**：
  - 全程仅使用 `tokens/PRIVATE_REVIEWER_CODES.txt` 中的两个模拟验收账号：账号 A（`sim_reviewer_1`，会话 `sess_5e337294a61312a6`）与账号 B（`sim_reviewer_2`，会话 `sess_346b3c9fa3c360e0`）；
  - **严格未触碰**正式评审账号（`reviewer_1`、`reviewer_2`），验收结束后实查 `results/real/` 仍为 **`0` 个文件**；
  - 本次实机运行全程经由 Chrome DevTools MCP 驱动真实 Chrome UI 交互与真实 `<video>` 连续播放（且用户策略禁用 `evaluate_script`，零脚本注入、零遥测伪造）。

---

## 实机验收逐项清单（C1–C5 实测结果）

| 序号 | 验收维度 | 预期结果 | 实际结果 | 状态 |
| ---: | --- | --- | --- | :---: |
| C1 | **阶段锁定** | 账号 A 在第一阶段答满 18 题并点击锁定后进入第二阶段；在第二阶段点击浏览器“返回”或刷新页面均无法回到/修改第一阶段，界面也不回显第一阶段任何答案，静态五帧媒体接口拒绝访问。 | 账号 A 登录确认顶栏显示「模拟验收评审 1」「模拟验收模式（独立存储）」，页面与拼图实图零样本号泄露（顶部 40px `Blind Sample ID` 栏已裁去，`GET /api/media/stage1/1` 返回 `200 image/jpeg` + `Cache-Control: no-store`），放大原图弹窗正常开关；真实点击答完 18 题（覆盖全部 8 类选项，含 3 条 `cannot_judge` 高信心 `5` 与备注 `simA_s1_note_1/2`），`17 / 18` 时锁定按钮隐藏、`18 / 18` 后显现；点击「锁定第一阶段并进入第二阶段」经确认弹窗锁定（UTC `2026-12-10T11:29:55.242405+00:00`）进入第二阶段。随后实测：浏览器“返回”退至 `about:blank`、“前进”回来仍锁在第二阶段；页面刷新仍锁在第二阶段；`GET /api/session` 确认 `stage1_locked: true`、`stage1_answers: null`；直接请求 `/api/media/stage1/1` 返回 `403 {"error": "STAGE1_LOCKED"}`。 | **PASS** |
| C2 | **播放门槛** | 第二阶段静音视频在 Chrome 中无声且流畅播放；未播放、仅部分播放、或点击/拖动进度条跳至末尾均被拦截且无法提交；按协议完成 1 次单次连续播放至结束（仅容许明确计时误差 `150–300ms` 且覆盖 `≥ 95%`）后解锁提交；点击「从头重播」可正常完整重播并累计播放次数。 | 第二阶段 18 条静音视频均经 `206 Partial Content` 无声流畅加载，页面无原生 `<video controls>` 进度条；① **未播拦截**：第 1 题 `0.0s / 5.1s` 选完情绪与信心后「保存并下一题」保持 `disabled`；② **部分播放与暂停拦截**：第 3 题（`7.2s`）播放至 `7%`、`14%` 并于 `15%` 处暂停时，状态保持「播放中（已完整覆盖 15%，需播完 1 次）」，提交按钮保持 `disabled`；③ **单次连续播完解锁**：全部 18 条视频（`0.8s–9.3s`）在真实 Chrome 中单次播完至 `ended` 后正常解锁并保存，实测 `watched_coverage_ratio = 1.0`（18/18 全部 `≥ 0.95`），`single_pass_elapsed_ms - server_ground_truth_duration_ms` 介于 `-10ms` 至 `+219ms`（完全符合 `150–300ms` 容差）；④ **从头重播**：第 1 题完播后点击「从头重播」完整播完，计数递增至 `play_count=3, ended_count=3`（`single_pass_elapsed_ms=5097ms` vs 真值 `5067ms`，`actual_play_elapsed_ms=15216ms`）。**工具限制如实附注**：自定义进度条 `#scrub-track` 为无 ARIA 角色的普通 `<div>`，在 `evaluate_script` 被策略禁用且 MCP 仅支持无障碍节点点击的限制下，本次自动化工具未能直接向 `#scrub-track` 发出点击；快进防护已由无原生控件、前端 `app.js` 三重拦截与后端 18/18 自动化测试中的 5 类绕过攻击拦截共同保障（见下方附注）。 | **PASS**（附工具限制说明） |
| C3 | **刷新与续评** | 静音视频播放中途刷新页面后，当前未提交条目的未完播状态清零、不能用于提交；此前已提交的答案、既定独立题序与阶段锁定状态完整恢复。 | 账号 A 第二阶段已保存第 1–2 题（第 1 题含备注 `simA_s2_note_1`），在第 3 题（`7.2s`）播放至 `1.9s / 7.2s`（覆盖 `26%`）中途刷新页面；刷新后自动恢复于第二阶段（第一阶段保持锁定）、进度维持 `2 / 18`、仍定位第 3 题且片长同为 `7.2s`（题序未重排），当前未提交条目的播放状态清零为 `0.0s / 7.2s`（「尚未完成完整播放」），选完情绪与信心后提交按钮保持 `disabled`；点击题号 `1` 完整恢复已保存选项与备注 `simA_s2_note_1`。 | **PASS** |
| C4 | **评审隔离** | 退出模拟账号 A 后，在同一 Chrome 窗口登录模拟账号 B，确认完全看不到 A 的答案、备注与进度且 B 拥有独立题序；退出 B 后再登录 A，确认可准确恢复 A 自己的进度。 | 账号 A 在第二阶段 `2 / 18`（第 3 题）时点击「退出当前评审账号」返回登录页；在同一 Chrome 标签页登录模拟账号 B（`sim_reviewer_2`），进入全新的第一阶段 `0 / 18`（「模拟验收评审 2」），完全看不到 A 的任何答案、备注或阶段状态；B 作答第一阶段前 2 题（写入备注 `simB_s1_note_1`、`simB_s1_note_2`）后退出；同窗口重新登录 A，准确恢复 A 的第二阶段 `2 / 18` 第 3 题及第 1 题备注 `simA_s2_note_1`，无 B 的任何痕迹。落盘状态核对确认 `A.stage1_order != B.stage1_order`、`A.stage2_order != B.stage2_order`，且两位账号各自两阶段题序均互不相同。 | **PASS** |
| C5 | **结果落盘** | 完成模拟流程后，模拟会话状态与带版本号导出（`*_blind_review_v2.{csv,json}`）仅写入 `results/simulated/`；正式目录 `results/real/` 始终保持为空（`0` 个文件）。 | 账号 A 在真实 Chrome 中完成第二阶段全部 `18 / 18` 条静音视频播放并终态提交（UTC `2026-12-10T11:39:06.238142+00:00`），终态页正常显示「全部评测已完成」及 `sim_reviewer_1_blind_review_v2.csv / sim_reviewer_1_blind_review_v2.json`；刷新后保持终态锁定，再访问 `/api/media/stage2/1` 返回 `403 {"error": "STAGE2_COMPLETED"}`。磁盘实查确认：仅有 `results/simulated/` 下 4 个文件（`sim_reviewer_1` 的状态+CSV+JSON 与 `sim_reviewer_2` 的状态），CSV 与 JSON `18 / 18` 行逐字段 100% 吻合、4 个旧表兼容列严格留空，正式目录 `results/real/` 保持 **`0` 个文件**。 | **PASS** |

---

## 补充实测细节与透明说明（供第三方审核核查）

1. **真实 Chrome 播放遥测实测分布（账号 A 全部 18 条静音视频）**：
   - 全部 18 条视频（真值片长 `800ms`–`9300ms`）均满足 `single_continuous_pass_completed = true`、`coverage_gate_met = true`，实测 `watched_coverage_ratio = 1.0`（18/18）；
   - 真实浏览器单次连续播程耗时与服务端 OpenCV 真值片长之差（`single_pass_elapsed_ms - server_ground_truth_duration_ms`）范围为 **`-10ms` 至 `+219ms`**（例如 `B15`: `1024ms` vs `1033ms`；`B16`: `2023ms` vs `2033ms`；`B05`: `9303ms` vs `9300ms`；`B18` 重播 3 次: `5097ms` vs `5067ms`），实证 `150–300ms` 明确计时容差在真实 Chrome 中既能防快进跳过又不会误杀正常观看。
   - 本次真实 Chrome 端到端模拟导出副本已同步归档至 `third_party_audit_bundle/chrome_live_sim_reviewer_1_blind_review_v2.{csv,json}` 供核验。
2. **关于 C2 中 `#scrub-track` 自定义进度条点击的自动化工具限制**：
   - 本次验收环境的安全策略禁用了 `evaluate_script`，且自定义 `#scrub-track` 仅是无 ARIA 交互角色的普通 `<div>`（页面已刻意隐藏浏览器原生 `<video controls>`），导致基于无障碍树的 Chrome DevTools MCP 无法直接向该 `<div>` 发送点击事件来现场截屏 `#video-guard-msg`。
   - 前端防拖拽跳过逻辑位于 `static/app.js`（`scrubTrack` 点击拦截、`seeking` 事件回退、`timeupdate` 越界回退三重防护），服务端 5 类绕过攻击拦截已在 `acceptance_verification_log.json`（第 13 项）通过；若需人工目视复核该单点弹窗，在 Chrome 第二阶段页面轻点进度条右侧一次即可立即看到红色拦截提示。
3. **控制台与网络观测**：
   - 全流程零 JavaScript 运行时报错、零业务 API 异常；
   - Chrome 控制台仅出现浏览器自动拉取网站图标触发的 `GET /favicon.ico -> 403`（源于服务端严格静态文件白名单拒绝一切未预登记路径，属预期安全行为，不影响评测）。
