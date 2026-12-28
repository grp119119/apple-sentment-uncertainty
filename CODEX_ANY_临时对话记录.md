# Codex 与 Any 临时任务看板（当轮有效）

> **使用规则**：本文件每次派发新一轮任务时清空重写，仅保留当轮工单与 Codex 交付；历史正式记录以项目正式文档为准。
> **前序验收与交叉审核结论（2026-12-28）**：
> 1. `policy_bridge.py` 中 `sky_for`（下雨阈值 `-0.36`）与 `mist_for` 斜坡区间舒适性校准已落地并通过 `63/63` 单测与 `ALL_FROZEN_INTACT: True` 校验（本轮**必须完整保留**该校准及 `BASELINE_NEUTRAL_MIST = 0.25`）。
> 2. 基于 12/28 最新 20 轮真机实测（`session_id: 9daad347cc6948289ac2a102843eee3f`）暴露的 5 项基础功能与代码逻辑问题，交叉审核正式批准落地 **Study 2 Phase 1B.2 五项基础功能修复**；维持 `policy-v1.0-frozen` 冻结不动，暂不启用“高熵低冲突 → `TENTATIVE`”解耦，先完成本工单全部修复并通过验收，再执行 `Ours` vs `baseline_emotion_only` 双条件真机彩排。

---

## 本轮工程开发工单（Any 源码校准部署 → Codex 执行）：Study 2 Phase 1B.2 五项基础功能逻辑修复

### 〇、绝对红线（零容忍）

1. **严格只读、零改动以下全部路径**：
   - `ie_demo_pilot/policy_v1/*`（6 个冻结文件字节数与 SHA-256 必须 100% 匹配 `FREEZE_MANIFEST.json`，交付时必须输出 `ALL_FROZEN_INTACT: True`）；
   - `affective/*`（**含 `affective/llm_adapter.py` 在内严禁任何改动**；Token 用量采集必须在 `ie_demo_pilot/study2/realizer.py` 内部完成）；
   - `ie_demo_pilot/study1/*`、`ie_demo_pilot/task3_pretest/*`、`ie_demo_pilot/task5_visual_model_comparison/*`；
   - `config/*`、`models/*`、`main_v4.py`、`run_live_interaction.py`、`GEMINI.md`、`CODEX_HANDOFF_AND_BOUNDARIES.md`、`docs/*`；
   - `ie_demo_pilot/study2/web/garden_preview/*`、`ie_demo_pilot/study2/exports/*`（严禁改动任何既有真机导出日志）。
2. **本轮不涉及前端视觉重构**：
   - 严禁修改 `garden_renderer.js`、`garden_mapper.js`、`orb.js`、`index.html`、`style.css`；前端唯一允许的最小交互补充是在 `ie_demo_pilot/study2/web/desk.js` 为真机模式下取消勾选「锁定成长阶段」增加二次 `confirm()` 确认。
   - 保留 `policy_bridge.py` 已落地的 `sky_for`（`-0.36`）、`mist_for`（`[.72,.93] / [.35,.75] / [.38,.80]`）与 `BASELINE_NEUTRAL_MIST = 0.25` 不变。
3. **参与端零泄露红线**：
   - `/events` 与 `/api/display`（`project_participant_payload`）继续死守 5 顶层键 + 9 `visual` 键固定白名单；新增的 `generation_id`、续讲合并日志、`token_usage`、`整体情感倾向 / 信息性质 / 感知确定度`、`config_check` 严禁以任何形式泄漏到参与端响应或字幕文本中。
4. **交付必附证据**：交付报告必须附 `git diff --stat`、冻结文件 SHA-256 校验输出、全量单测输出与 Study 1 `30/30` 复现输出。

---

### 一、问题 1：双阈值迟滞 VAD 与续讲防插嘴合并保护（P0）

#### 1.1 双阈值迟滞 VAD 与断句参数（`contracts.py` + `server.py` + `audio_capture.py`）
- **默认断句静音窗口调整为 `1.8 s`**：
  - 将 `Study2Config.vad_utterance_end_s` 默认值从 `1.25` 改为 **`1.8`**（同步更新 `server.py:main()` 中 `--vad-utterance-end-s` 默认值为 `1.8`；保持 `passive_silence_window_s = 15.0` 与 `25 s` 单句硬上限不变）。
  - *既有单测同步校准*：`test_study2.py` 中 `Rules.test_windows` 默认值断言同步更新为 `1.8`（如 `1.75` 返回 `None`，`(1.8, 3., 15.)` 返回 `True`），并将 `test_implicit_and_resume`、`test_spoken_boundary_clauses_and_priority` 等使用默认 `CFG` 的合成 `Event("speech", ..., 1.25)` 更新为 `1.8`。
- **迟滞双阈值 + `450 ms` 尾音切片（`EnergyVAD` in `audio_capture.py`）**：
  - **起音阈值 `start_threshold = 0.012`**：当尚未进入说话状态（`not self.parts`）时，仅当帧 `rms >= 0.012` 才触发起音（拼入 `self.pre` 300ms 前滚缓冲）；`rms < 0.012` 继续仅推入 `self.pre`。
  - **续音保持阈值 `hold_threshold = 0.006`**：一旦已处于说话状态（`bool(self.parts)`），只要帧 `rms >= 0.006`，即判定为有声续音（累加 `self.voiced += len(pcm)`、更新 `self.peak` 与 `self.last_voice = now`、重置 `self.quiet = 0`）；仅当 `rms < 0.006` 时才累加 `self.quiet += len(pcm)`。
  - **句尾保留缓冲 `450 ms`**：切出 `UtteranceEvent` 时，从已录制的尾部 `self.quiet` 帧中切片保留最多 `450 ms`（`tail = min(self.quiet, int(.45 * RATE))`，即最多 `7200` 样本 / 9 块，**零额外等待延迟**），总样本长度仍严格受 `25 * RATE` 硬上限封顶（防环境底噪高于 `0.006` 时无限长开）；`event.end_ts` 保持为 `self.last_voice`。

#### 1.2 续讲防插嘴合并与单调递增 `generation_id` 防竞态（`live_runner.py` + `server.py`）
- **核心防竞态机制**：
  1. 在会话运行期内维护**单调递增的 `generation_id`（整型计数器）**：每次准备发起一轮回复生成时分配新 `generation_id`；每当检测到用户重新开口起音（`vad.speaking` 变为 `True`）、新 `UtteranceEvent` 入队、或会话发生 `new / stop / void` 时，立即使旧 `generation_id` 失效。
  2. **上屏前硬校验**：在 `LiveRunner.process()` 调用 `realizer.generate()` 之前，以及 `realizer.generate()` 返回后准备调用 `app.commit()` 上屏之前（在 `with app.changed:` 锁内），双重校验当前 `generation_id` 是否仍为最新有效 ID，且当前没有正在进行的续讲（`not vad.speaking and self.events.empty()`）。一旦过期或用户正在续讲，**立即丢弃本次旧回复，绝不允许旧回复延迟上屏或覆盖新回复**。
  3. **续讲音频/文本合并闭环**：
     - 当上一段有效语音 `U1` 因用户续讲（在 `U1` 尚未上屏显示前用户继续开口）被拦截时，将 `U1` 暂存至 `LiveRunner` 的续讲暂存区（保存 `pcm_16k`、最早 `start_ts`、最近 `end_ts`、`max(peak_volume)`、已识别文本片段列表 `[phrase_1]` 及最近一次有效感知快照备份，会话切换/停止时清空）；
     - 待用户下一段 `UtteranceEvent`（`U2`）断句到达时，将暂存的 `pcm_16k` 与 `U2.pcm_16k` 拼接（超过 `25 * RATE` 时保留最新 `25 * RATE` 样本，时间窗取 `(first_start_ts, u2.end_ts)`，峰值音量取 `max`）统一做一次完整感知与策略+生成（若拼接后 ASR 偶发未包含前段文字或返回空，则安全回退用已知有效分段文本拼接，绝不丢字）；
     - **防误触吞句兜底**：若用户中途仅发出 `< 350 ms` 轻咳/敲桌（导致 `vad.speaking` 短暂为 `True` 后未产出 `UtteranceEvent` 就恢复安静），或 `U2` 仅产出 `NO_VALID_SPEECH_TEXT`，当 `vad.speaking` 结束且队列为空时，自动为暂存的 `U1` 分配新 `generation_id` 完成生成与上屏，确保用户的有效发言绝不会因一声轻咳而永久丢失！
  4. **严格防重复计数与零污染**：
     - 被撤销/合并的中间片段**绝不调用 `app.commit()` 生成独立 `Turn`**，因此**绝不写入有效对话历史（`delivered_history`）、绝不增加 `session.turns` / `growth_count`、绝不推进 `confirm_cap`（`consecutive_confirm_count`）或 `passive_cooldown`**；
     - 仅在研究者调试日志中保留合并审计记录（例如在 `session.journey` 记录 `event="continuation_merged"` 含分段数与失效 `generation_id`，并在最终合并落盘 `Turn.observation` 中记录 `"generation_id"` 与 `"merged_segments"` 计数，参与端白名单严禁透传）；
     - 若已进入 `pending`（尚未收到前端 `/api/seen`）的轮次被新轮次 `cancel_pending()` 覆盖为 `"superseded"`，同步回退该未展示轮次预加的 `growth_count`（注意保持单轮 `pending` 未被覆盖时 `growth_count` 仍为 `1`，兼容既有 `test_content_guard_private_on_both_display_routes`）；
     - `Ours` 与 `baseline_emotion_only` **100% 共享**同一套 VAD 断句与续讲合并机制。

---

### 二、问题 2：恢复脱敏多模态摘要进入 `Realizer`（P0）

1. **统一命名与防偏置中性死区（严禁使用“非语言情绪底色”命名）**：
   - 因融合后的 `valence / arousal` 包含文本模态，字段名统一规定为 **`"整体情感倾向"`**、**`"信息性质"`**、**`"感知确定度"`**。
   - 定义双条件 100% 共用的纯函数 `affect_tendency(valence: float, arousal: float | None) -> str`（放宽中性死区 `|valence| < 0.25`，防止感知模型轻度偏负把对照组或实验组人工拉丧）：
     - `valence >= 0.25` → `"偏轻快积极"`
     - `valence <= -0.25` → 若 `arousal is not None and arousal >= 0.58` 返回 `"偏紧绷高唤醒"`，否则返回 `"偏低落沉重"`
     - `-0.25 < valence < 0.25` → 若 `arousal is not None and arousal >= 0.65` 返回 `"偏紧绷高唤醒"`，否则返回 `"偏平缓中性"`
2. **双组公平分层构造 `cues`（`live_runner.py` 与 `server.py` 统一复用同一构造函数）**：
   - 保留原有模态可用性键（`"画面"`, `"声音"`, `"文字"` → `"可用" | "信号缺失" | "信号不清"`，被动静默附加 `"停顿": "持续无语音回应"`）。
   - 按最终执行的 `guarded_mode`（及 `defer_mode == "none"`）分层注入（仅由 `guarded_mode` 决定，不写条件分支污染）：
     - **`guarded_mode == "DIRECT"`**（含 `Ours` 的 `DIRECT` 与 `baseline_emotion_only` 常规回复 —— **两组在 `DIRECT` 下 `cues` 与 `build_messages()` 输出 100% 同构、字节级一致！**）：
       - `"整体情感倾向"`: `affect_tendency(valence, arousal)`
       - `"信息性质"`: `"辅助参考，不代表用户真实感受，不得据此否定用户明确表达的感受"`
     - **`guarded_mode == "TENTATIVE"`**（仅 `Ours`）：
       - `"整体情感倾向"`: `affect_tendency(valence, arousal)`
       - `"信息性质"`: `"辅助参考，不代表用户真实感受，不得据此否定用户明确表达的感受"`
       - `"感知确定度"`: `"当前多模态线索存在部分模糊，仅作温和低承诺参考，切勿替用户下定论"`
     - **`guarded_mode == "CONFIRM"`**（仅 `Ours`）：
       - **严格隐藏（不传入）`"整体情感倾向"`**；
       - `"感知确定度"`: `"当前多模态线索模糊或与字面尚未一致，严禁顺着单个字面词瞎猜用户心情好坏"`
       - `"信息性质"`: `"尚未证实具体感受，请优先依据用户明确表达温和核对或陪伴"`
     - **`WAIT` / `DEFER`**（或 `defer_mode != "none"`）：不调用 LLM，不附加情感倾向字段。
   - **严守防泄露与防编造**：两组继续严格禁止编造五官微动作（皱眉/嘴角/眼神等）、禁止直接念出 7 分类情绪标签、禁止在回复中复读提示词内部字段名（如“整体情感倾向”“感知确定度”）、禁止泄露 `H / C / q_fus` 数值。

---

### 三、问题 3：`Realizer` 表达约束与策略-行为一致性（P0）

1. **两组共享 `SYSTEM` 提示词升级（`realizer.py`）**：
   - 明确加入：**当用户明确提出安慰或情感支持诉求（如“安慰安慰我”“陪我说说话”）时，必须先正面、温暖地接住并回应用户的情绪诉求，不得以“留白”为由推脱或冷淡回避；严禁在非 `DEFER` 模式下生成“我不说话了 / 先不说话 / 我先闭嘴 / 安静不打扰你”等虚假退让话术。**
   - 保留既有画面非控制声明（无法手动停雨/切换生长阶段）及禁编造面部微动作/禁贴心理标签规则。
2. **五模式行为边界对齐（`RULES` in `realizer.py`）**：
   - `"DIRECT"`：`"自然明确承接用户已说清的信息与感受，不无依据断言深层心理状态，不以提问结尾。"`
   - `"TENTATIVE"`：`"保留判断余地，用温和、低承诺的陈述句承接已知事实，把话语主动权留给用户，严禁反问、提问或强行要求确认（句末不使用问号）。"`
   - `"CONFIRM"`：`"围绕确有歧义或尚未明朗的感受做低压力核对或温和陪伴，不机械强制每次必须带问号；严禁顺着单个字面词瞎猜用户心情好坏，严禁在信息未明时急着给“喝热水/快睡觉”等打发式行动建议；若用户明确求安慰或对提问表达压力，则直接温和陪伴承接。"`
   - `WAIT` / `DEFER`：保持既有确定性实现不变（`WAIT` / `implicit_silent` / `explicit_silent` 不发声返回 `None`；`DEFER + explicit_ack` 返回简短退让确认且不挽留）。
3. **代码硬护栏 `_check_answer(answer, mode=None)` 增补非 `DEFER` 虚假退让拦截**：
   - 当 `mode != "DEFER"` 时，若模型输出包含智能体自称停止说话/退场的话术（例如匹配 `"我就在这儿陪着你，不说话了，安静地待一会儿。"`、`"那我不说话了"`、`"我先不说话了"`、`"先不说了"`、`"我先闭嘴"`、`"我先安静不打扰你"` 等智能体自称闭嘴句式；**注意区分并放行**对用户说的共情句，如 `"你不想说话也没关系"`、`"不用勉强自己说话"`），立即抛出 `ValueError("虚假退让话术")`；
   - 命中后走既有单次修正重试机制（最多重试 1 次），仍违规时走 `mock_reply` 安全陈述兜底并记录 `fallback="content_guard"`。

---

### 四、问题 4：短时对话历史扩至 10 轮与真实 Token 用量落盘（P1）

1. **`delivered_history` 扩至最近 10 轮、单条上限 140 字（`realizer.py`）**：
   - `delivered_history(turns, session_id)` 取当前 `session_id` 内最近 **`10`** 轮（`[-10:]`），`build_messages()` 中 `brief(s)` 单条摘要上限从 `96` 扩至 **`140`** 字（`history[-10:]`）。
   - 严格过滤条件不变：仅纳入同一 `session_id`、无 `error`、`delivery["caption"] == "displayed"`（实际已展示上屏）、`transcript.strip()` 非空、`verbal_reply` 非空、且非 `WAIT / DEFER`、`defer_mode == "none"` 的有效轮次（被续讲撤销/覆盖、失败、未展示的回复严禁进入历史）。
   - `Ours` 与 `baseline_emotion_only` 100% 一致；对话历史**绝不**回流上游多模态感知或 `policy-v1.0-frozen`。
2. **如实记录实际 Token 用量与 `generation_ms`（零改动 `affective/*`）**：
   - 在 `ie_demo_pilot/study2/realizer.py` 内使用标准库 `urllib.request` 直接请求 `f"{cfg.base_url}/chat/completions"`（完全复用 `LLMConfig.from_env()`、`model=MODEL`、`temperature=0.45`、`max_tokens=360`，以及当 `"dashscope" in cfg.base_url.lower() and "qwen3" in MODEL.lower()` 时附加 `"enable_thinking": False` 及 HTTP 400 降级重试逻辑），直接解析响应 JSON 中的 `usage` 字段（`prompt_tokens`、`completion_tokens`、`total_tokens`）。
   - **向后兼容要求**：保留 `Realizer._cloud(messages) -> str` 返回纯文本（供既有单测 `test_cloud_real_request_body_without_network` 及外部 mock 无缝通过），内部可通过 `_cloud_with_usage(messages) -> tuple[str, dict | None]`（若单测中外部 `patch.object(Realizer, "_cloud", ...)` 或传入自定义 `transport` 返回 `str` 或 `(str, usage_dict)` 均能自适应兼容！）。
   - 若单轮发生 1 次内容护栏重试（共调用 2 次 LLM），累加两次调用的 `prompt_tokens / completion_tokens / total_tokens` 并记录 `"attempts": 2`（正常一次通过记录 `"attempts": 1`）。
   - 在 `Reply` 中新增可选字段 `token_usage: dict | None = None`，在 `server.py:commit()` 中如实写入 `Turn.observation["token_usage"]`（未调用 LLM 或 mock 模式下为 `None`），与 `Turn.timing_ms["generation_ms"]` 一并落盘；同步在 `contracts.py` 的 `_PRIVATE` 与 `test_study2.py` 的 `check_public` 中加入 `token_usage|prompt_tokens|completion_tokens|total_tokens` 防泄漏拦截。

---

### 五、问题 5：15s 静默观察重新武装与 Stage 4 强锁（P1）

1. **15s 被动静默观察状态规则（`server.py` + `live_runner.py` + `policy_bridge.py`）**：
   - **触发前提（消除开场未开口抢跑）**：当前会话必须**已完成至少 1 轮实际展示的用户主动对话**（即 `session.turns` 中存在 `session_id == session.session_id`、`boundary["user_initiated"] is True` 且 `delivery.get("caption") == "displayed"` 的有效主动轮次）。刚点击「开始体验」但尚未完成首轮主动对话上屏前，`Demo.arm()` 与 `LiveRunner.tick()` 均**不得启动** 15s 静默计时！
   - **计时起点（从上屏完成后开始算 15s）**：仅在上一轮回复收到 `/api/seen` 确认实际展示完成（`Demo.seen()` 将 `delivery["caption"]` 置为 `"displayed"` 并清除 `self.receipt`）后，才重置并开始计算 `15.0 s` 静默窗口；系统感知推理、LLM 生成以及等待前端渲染回执期间绝不计入用户沉默时间。
   - **拦截与恢复（重新武装机制）**：
     - 以下任一情况均严格禁止触发自动静默观察：① 用户正在说话（`vad.speaking`）或存在待合并的续讲暂存 / 队列非空 / 后台推理生成中（`self.job`） / 待确认回执中（`app.receipt`）；② 同一段连续静默内已触发过 1 次（`state.passive_used` 为 `True`）；③ 处于 `passive_cooldown` 冷却期内（`state.guard.passive_cooldown_turns_remaining > 0`）；④ 处于 `DEFER / implicit_silent` 退让休息状态（`state.resting` 为 `True`）。
     - 当用户重新主动发起一轮有效对话并完成上屏显示后，`state.passive_used` 归零（且冷却计数按冻结护栏递减），自动重新武装下一段 15s 静默观察能力！
     - *注*：Demo 模式下研究者手动点击模拟按钮 `run_scene("silence", automatic=False)` 及直接调用 `transition()` 的离线纯函数单测保持既有行为兼容；自动计时器触发（`Demo.arm()` / `Demo.tick()` 与 `LiveRunner.tick()`）严格执行上述四重门禁。
2. **Stage 4 强锁与启动配置校验落盘（`server.py` + `web/desk.js`）**：
   - `--mode live` 下新建会话（`Demo.reset()`）：默认恢复 `lock_growth_stage = True` 且 `locked_stage = 4`（除非初始化 `Demo(..., lock_growth_stage=False)` 时显式传入了 `False`；Demo 模式下保持既有 `growth_lock` 跨 `new` 行为以兼容 `Garden.test_growth_and_lock`）。
   - 研究者后台 `ie_demo_pilot/study2/web/desk.js`：在 `live` 模式下当研究者尝试取消勾选 `#growthLock`（`!e.target.checked`）时，弹出 `confirm("真机模式默认锁定成长阶段 4 以保证双条件对照公平，确认解除锁定吗？")`，若取消则恢复 `e.target.checked = true` 并终止请求。
   - 会话启动日志落盘：在 `Demo.control("start", ...)` 记录 `"started"` 事件时，一并落盘 `config_check` 字典（至少包含 `condition`、`mode`、`llm_backend`、`lock_growth_stage`、`locked_stage`、`stage`、`vad_utterance_end_s`、`passive_silence_window_s`、`policy_core_version`、`realizer_version`），便于事后审计每场真机实验的启动锁定状态。

---

### 六、单元测试补齐与交付验收标准（完成后停点待 Any 独立审核）

1. **在 `ie_demo_pilot/study2/test_study2.py` 补齐覆盖全部 5 项新机制的硬核单测**：
   - **测试 A（迟滞 VAD + 450ms 尾音 + 续讲合并防竞态）**：
     - 验证 `< 0.012`（如 `0.0075`）不误触发起音，起音后 `0.0075 >= 0.006` 持续保活不断句，`< 0.006` 持续 `1.8s` 后切出并精确附带 `450 ms`（`7200` 样本）尾音，且 `25s` 硬上限生效；
     - 验证用户续讲触发合并时：旧 `generation_id` 的慢速 LLM 回复绝不上屏覆盖新回复，被合并的旧片段不写入 `turns`、不进 `delivered_history`、不重复累加 `growth_count` 或 `consecutive_confirm_count`，且轻咳/空转写不会弄丢前一段有效发言；验证 `Ours` 与 `baseline_emotion_only` 行为一致。
   - **测试 B（`DIRECT` 双组提示词同构与三模式脱敏线索分层）**：
     - 验证同一观测在 `DIRECT` 下 `Ours` 与 `baseline_emotion_only` 生成的 `cues` 与 `build_messages()` 完全一致，包含 `"整体情感倾向"`（验证 `|valence| < 0.25` 落入 `"偏平缓中性"`）与 `"信息性质"`，且不含 `"非语言情绪底色"`；
     - 验证 `TENTATIVE` 含低承诺确定度提示、`CONFIRM` 严格隐藏 `"整体情感倾向"` 且传入防盲猜提示。
   - **测试 C（非 `DEFER` 虚假退让拦截与求安慰承接约束）**：
     - 验证 `"我就在这儿陪着你，不说话了，安静地待一会儿。"`、`"那我先不说话了"` 等在 `DIRECT / TENTATIVE / CONFIRM` 下均被 `_check_answer` 拦截并触发 1 次重试及 `content_guard` 兜底；同时 `"你不想说话也没关系，慢慢来。"` 正常放行。
   - **测试 D（10 轮 140 字历史窗口与真实 `token_usage` 解析落盘）**：
     - 验证 12 轮已展示有效对话中 `delivered_history` 精确保留最近 10 轮（单条上限 140 字），排除 `pending / superseded / error / WAIT / DEFER`；
     - 在无外网 mock `urlopen` 下验证 OpenAI 兼容响应中的 `usage`（含重试累加）准确写入 `Turn.observation["token_usage"]`，且参与端投影严禁泄漏。
   - **测试 E（15s 静默开场防抢跑、上屏后计时、主动发言重新武装与 Stage 4 强锁）**：
     - 验证 `start` 后未发言经过 `30s` 绝不触发开场静默轮；首轮主动对话在 `pending` 期间经过 `20s` 不触发，`/api/seen` 上屏后满 `15s` 精确触发 1 次静默观察，同一段静默再过 `30s` 不重复触发；用户再次主动发言并 `seen` 后，新的 `15s` 静默可重新触发（而在 `passive_cooldown > 0` 或 `DEFER/resting` 下严格拦截）；
     - 验证 `live` 模式切换条件 / `new` 默认恢复 `lock_growth_stage=True (stage=4)`，且 `"started"` 日志包含完整 `config_check`。
2. **全量验证命令（全部必须 0 错误通过）**：
   - JS 语法检查：`for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; done`
   - Python 编译检查：`python3.12 -B -m py_compile ie_demo_pilot/study2/*.py`
   - 全量回归单测：`python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py`
   - Study 1 原决策复现：`30/30 PASS`
   - 双模式 CLI 冒烟（`--mode demo --port 0` 与 `--mode live --no-camera --no-mic --llm-backend mock --port 0`，本轮不调真实外网 LLM、不开物理摄像头麦克风）
   - 冻结清单校验：`ALL_FROZEN_INTACT: True` + `git diff --stat`（确认 `affective/*`、`policy_v1/*` 等受保护路径零改动，残留进程为 `0`）。
3. **交付停点**：将完整交付报告追加至本文件末尾（`## Codex 交付 · Study 2 Phase 1B.2 五项基础功能逻辑修复`），停点等待 Any 独立审核。

---

## Codex 交付 · Study 2 Phase 1B.2 五项基础功能逻辑修复

2026-12-28（上海时间）｜开发与离线自检完成，停点待 Any 独立审核。

**全量回归 75/75 通过**（原 63 项及新增 12 项，覆盖 A–E 五组），**Study 1 原决策 30/30 PASS**，**冻结文件 6/6 匹配**。本轮两个 CLI 均以 SIGINT 正常退出，本轮进程残留为 0。另有工单前启动的 live 服务，详见第 4 节。

### 1. 变更与验收覆盖

| 组别 | 实现与验证 |
|---|---|
| A · 断句与续讲 | 默认断句 1.8 s，起音 / 保持阈值 0.012 / 0.006。保留 300 ms 前滚、350 ms 最短有声、最多 450 ms 已录尾音（7200 样本）、25 s 硬上限与末次有声时间。双条件共用回调、队列和串行处理。起音、入队、new / stop / void 使旧 ID 失效。生成前和提交前均在同一条件锁内检查会话、ID、说话状态与队列。撤销片段只留研究端审计，最终轮记录 generation_id 和 merged_segments。测试覆盖感知中起音、慢回复返回前续讲、仅后段转写、空转写、轻咳、跨会话作废、成长与护栏不重复计数。 |
| B · 脱敏线索 | Demo 和 Live 复用 build_cues 与 affect_tendency。按最终模式分层，验证 ±0.25 和唤醒度 0.58 / 0.65 边界、双组 DIRECT 消息字节一致、TENTATIVE 低承诺提示、CONFIRM 隐藏倾向、静默与退让不附加倾向。 |
| C · 表达护栏 | 更新共用 SYSTEM 和三种发声规则，保留 WAIT / DEFER 的确定性路径。对虚假退让做单次修正重试，仍违规时使用安全陈述并记录 content_guard。测试覆盖求安慰、三模式违规样例及面向用户的共情句放行。 |
| D · 历史与用量 | 只取同会话已展示的最近 10 轮有效对话，每条摘要最多 140 字。历史仅供表达层使用。realizer.py 内通过 urllib 读取 usage，保留文本接口、二元组传输和 HTTP 400 去掉 enable_thinking 的一次降级。用 mock urlopen 验证一次通过、两次累加、generation_ms 与临时 JSON 导出。未返回用量时不估算。/events、/api/display 均核对 5 个顶层键和 9 个 visual 键，字幕拦截内部字段。 |
| E · 静默与锁定 | 首轮有效主动发言收到 seen 后才开始计时。待展示、说话、续讲暂存、队列、推理、冷却、已观察及休息状态均受门禁约束。两次主动上屏后分别验证满 15 s 触发，同段不重复。pending 被覆盖后撤回预加成长并隐藏旧字幕。Live 新会话恢复 Stage 4 强锁，保留显式 False 例外与 Demo 跨会话设定。started 记录 10 项 config_check。前端只改 desk.js 的解锁确认。 |

合并音频只保留最新 25 s，感知窗口沿用最早起点和最近终点，音量取峰值。联合识别没有新增文字时，单独复核后段。后段也无效或仅有短咳时，用有效快照重新申请 ID。为避免慢生成期间第 3 段因原两格队列已满被丢弃，改为按序排队，切换或停止会话时清空。若推理长期慢于输入，排队音频会占用额外内存。已发出的模型请求仍可执行至返回，失效结果禁止提交。真实设备、外网模型效果与双条件真机彩排均未执行。

### 2. 编译、前端与全量回归

```bash
for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; done
python3.12 -B -m py_compile ie_demo_pilot/study2/*.py
```

通过 PYTHONPYCACHEPREFIX 将显式编译产物放在项目外临时目录。另用 Node VM 模拟确认框、DOM 和请求，检验取消恢复勾选且零请求、确认解锁、Demo 解锁与重新锁定。

```text
PASS ie_demo_pilot/study2/web/desk.js
PASS ie_demo_pilot/study2/web/garden_mapper.js
PASS ie_demo_pilot/study2/web/garden_renderer.js
PASS ie_demo_pilot/study2/web/orb.js
PY_COMPILED: 9
desk.js live cancel / live accept / demo unlock / live relock: 4/4 PASS
```

```bash
python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py
```

```text
............................................[ WARN:0@2.003] global net_impl_backend.cpp:388 setPreferableTarget Targets are not supported by the new graph engine for now
...............................
----------------------------------------------------------------------
Ran 75 tests in 1.168s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo --port 0: loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
```

保留 OpenCV 后端警告原文。测试使用合成 PCM、模拟设备、模拟 LLM 响应和本机回环 HTTP/SSE，导出测试使用临时目录。未调用真实外网 LLM，未开启物理摄像头或麦克风。

### 3. Study 1 独立复现与竞态复测

```bash
python3.12 -B -m unittest -v ie_demo_pilot.study2.test_study2.FrozenReplay.test_real_30_two_adapters
```

```text
test_real_30_two_adapters (ie_demo_pilot.study2.test_study2.FrozenReplay.test_real_30_two_adapters) ... ok

----------------------------------------------------------------------
Ran 1 test in 0.005s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
```

对新增的慢生成与恢复、生成前拦截与会话清理、真机模拟回执计时分别重复 20 次。以下为额外复测输出，不重复计入 75 项。

```text
2026-12-28 18:49:40.860 python3.12[68046:29660259] 2026-12-28 18:49:40.860578 [W:onnxruntime:Default, telemetry_1ds.cc:613 operator()] Failed to persist telemetry device ID; using an in-memory identifier
----------------------------------------------------------------------
Ran 60 tests in 0.469s

OK
20 cycles: 200 interrupted replies, 60 session invalidations, 40 live silence windows PASS
```

### 4. 双模式 CLI 冒烟与进程核对

逐一读取本机 /api/display、/researcher/health 和 /researcher/state，验证就绪页白名单、传感器关闭、mock 后端、默认窗口与 live 强锁，再发送 SIGINT 并等待子进程退出。

```text
python3.12 -B -m ie_demo_pilot.study2.server --mode demo --port 0
Demo http://127.0.0.1:57210/  /researcher
display=ready 5+9; health= ['demo', 'disabled', 'disabled', 'mock'] config= {'vad_utterance_end_s': 1.8, 'passive_silence_window_s': 15.0}
SIGINT exit= 0 stderr= ''
python3.12 -B -m ie_demo_pilot.study2.server --mode live --no-camera --no-mic --llm-backend mock --port 0
Live http://127.0.0.1:57214/  /researcher
display=ready 5+9; health= ['live', 'disabled', 'disabled', 'mock'] config= {'vad_utterance_end_s': 1.8, 'passive_silence_window_s': 15.0}
SIGINT exit= 0 stderr= ''
```

进程核查区分了本轮子进程和既有服务。PID 64504 于 2026-12-28 16:51:09 启动，监听 127.0.0.1:8765，早于本工单。本轮未向其发送请求或停止信号，以免丢失未导出会话。**本轮残留 0，机器上已有服务 1 个**。该进程未加载本轮改动。

```text
Study 2 CLI total: 1
64504 python3.12 -B -m ie_demo_pilot.study2.server --mode live --port 8765
This run remaining: 0
```

### 5. 冻结与保护路径复核

按 ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json 的 frozen_file_checksums 逐项比对实际字节数与 SHA-256，开发前后均匹配。最终输出如下。

```text
__init__.py 1122 318a0b42777ebc56be12b38183b73a944bdeec6cfc70814073760eaf0ffa724b PASS
thresholds_v1_frozen.json 956 47cf982716da526259552df0fb5175debd29370ebe8b87f11bcf568b7e248c94 PASS
policy_v1.py 19193 78d51a283680627fcccbd46258a6161206bbe8bff9aea77540911b040ffb9404 PASS
realizer_v1.py 16712 b8a90c1effe5cef66dfbf77b18523914f1fe82b910a8fdeaf60281231c41d035 PASS
test_policy_v1.py 14521 8f1213184bee0879f40c2cabe4aae5bcf01762f54377b4d36aa35a76e14be6af PASS
run_smoke_validation_31.py 14103 686cc8523b1dd2612ab949c464c7ad9abb55451e0592c0c2f5f94c7a0c16fce4 PASS
ALL_FROZEN_INTACT: True
```

对工单所列 14 组保护路径逐文件比对大小、纳秒修改时间和 SHA-256，含既有 exports 和除 desk.js 外的全部 web 文件。核验暂存差异指纹未变，既有 sky_for 下雨阈值 −0.36、mist_for 三组斜坡和基线雾度保持原样。未启用高熵低冲突解耦。

```text
Protected files (size, mtime_ns, SHA-256): 279 unchanged
Staged diff unchanged; original ticket preserved
sky_for / mist_for / ambient_signal unchanged; BASELINE_NEUTRAL_MIST = 0.25
git diff --check (Study 2): PASS; protected unstaged diff: empty
```

### 6. Git 差异与交付边界

下方是追加本报告前的 `git diff --stat`（仅用 `-c core.quotePath=false` 显示中文路径）。此命令相对暂存区，含接手时已有的工单重写与 policy_bridge.py、test_study2.py 校准差异。接手时已暂存的 docs/目标期刊/Time-Schedule.md 等文件保持原样，未暂存或提交任何本轮改动。

```text
 CODEX_ANY_临时对话记录.md             | 733 ++++++----------------------------
 ie_demo_pilot/study2/audio_capture.py |  23 +-
 ie_demo_pilot/study2/contracts.py     |  14 +-
 ie_demo_pilot/study2/live_runner.py   | 179 ++++++---
 ie_demo_pilot/study2/policy_bridge.py |  13 +-
 ie_demo_pilot/study2/realizer.py      | 137 +++++--
 ie_demo_pilot/study2/server.py        |  81 +++-
 ie_demo_pilot/study2/test_study2.py   | 464 ++++++++++++++++++++-
 ie_demo_pilot/study2/web/desk.js      |  11 +-
 9 files changed, 915 insertions(+), 740 deletions(-)
```

以下补充按接手时的工作树副本对比本轮代码净变更，排除原有差异及本报告。

```text
+ 15 - 8 ie_demo_pilot/study2/audio_capture.py
+ 11 - 3 ie_demo_pilot/study2/contracts.py
+133 -46 ie_demo_pilot/study2/live_runner.py
+  5 - 0 ie_demo_pilot/study2/policy_bridge.py
+112 -25 ie_demo_pilot/study2/realizer.py
+ 59 -22 ie_demo_pilot/study2/server.py
+428 -16 ie_demo_pilot/study2/test_study2.py
+  8 - 3 ie_demo_pilot/study2/web/desk.js
+771 -123 total
```

**交付停点**　等待 Any 独立审核。未开展双条件真机彩排。
