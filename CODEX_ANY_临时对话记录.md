# Codex 与 Any 临时任务看板（当轮有效）

> **使用规则**：本文件每次派发新一轮任务时清空重写，仅保留当轮工单与 Codex 交付；历史正式记录以项目正式文档为准。
> **交叉审核最终裁决（2026-12-28 · Gemini + GPT 合并定稿）**：
> 批准在 `ie_demo_pilot/study2/` 内一次性落地 **8 项基础工程与对照组排雷修复** + **3 项独立可切换候选策略机制（`study2-live-v1.1`，支持一键回退原版 `v1.0`）**，并构建 **16 场景验证矩阵 + 80 轮真实快照三版本分布重放脚本**，一次性完成后端封箱验收，为 1 月正式前端开发让路。

---

## 本轮后端封箱工单（Any 源码冲突校准部署 → Codex 执行）：Study 2 Phase 1B.3 八项基础排雷 + 三项可切换 v1.1 候选机制 + 80 轮/16 场景验收脚本

### 〇、绝对红线与版本隔离（零容忍）

1. **严格只读、零改动以下全部路径**：
   - `ie_demo_pilot/policy_v1/*`（6 个冻结文件字节数与 SHA-256 必须 100% 匹配 `FREEZE_MANIFEST.json`，交付时输出 `ALL_FROZEN_INTACT: True`）；
   - `affective/*`（**严禁修改 `affective/perception/audio_detector.py`、`affective/fusion.py`、`affective/llm_adapter.py` 等任何文件**；所有语义纠偏、不一致判定、历史关怀均在 `ie_demo_pilot/study2/` 内完成）；
   - `ie_demo_pilot/study1/*`、`ie_demo_pilot/task3_pretest/*`、`ie_demo_pilot/task5_visual_model_comparison/*`；
   - `config/*`、`models/*`、`main_v4.py`、`run_live_interaction.py`、`GEMINI.md`、`CODEX_HANDOFF_AND_BOUNDARIES.md`、`docs/*`；
   - `ie_demo_pilot/study2/web/garden_preview/*`、`ie_demo_pilot/study2/exports/*`（7 份共 80 轮真实导出日志严格只读，供重放统计使用）；
   - 前端视觉文件 `garden_renderer.js`、`garden_mapper.js`、`orb.js`、`index.html`、`style.css` 保持零改动（`desk.js` 如需展示当前策略开关状态仅允许最小只读文本显示或保持不动）。
2. **三项候选机制独立开关与一键回退 `v1.0`**：
   - 在 `ie_demo_pilot/study2/contracts.py` 新增独立配置数据类（保持 `Study2Config` 原有 2 个时间字段 `vad_utterance_end_s=1.8, passive_silence_window_s=15.0` 不变，避免与 `Rules.test_windows` 冲突）：
     ```python
     STUDY2_V1_1_CONFIG_VERSION = "study2-live-v1.1"

     @dataclass(frozen=True)
     class Study2Mechanisms:
         high_h_decoupling: bool = False
         inconsistency_cue: bool = False
         proactive_care: bool = False

         @property
         def any_enabled(self) -> bool:
             return self.high_h_decoupling or self.inconsistency_cue or self.proactive_care

         @classmethod
         def v1_0(cls) -> "Study2Mechanisms":
             return cls(False, False, False)

         @classmethod
         def v1_1(cls) -> "Study2Mechanisms":
             return cls(True, True, True)
     ```
   - `Demo` 与 `server.py` CLI 支持 `--policy-profile {v1.0,v1.1}`（**默认仍为 `v1.0`**，待合并验收通过后再决定是否切默认）以及 3 个独立布尔覆盖参数 `--high-h-decoupling`、`--inconsistency-cue`、`--proactive-care`（`BooleanOptionalAction`）。
   - **诚实版本标注**：当 `mechanisms.any_enabled` 为 `False` 时，`Session.study2_config_version` 与 `Turn.study2_config_version` 保持 `"study2-live-v1.0"`；一旦任一候选开关开启（如 `v1.1`），诚实写入 **`"study2-live-v1.1"`**，并在 `Session` 导出与 `started.config_check` 中落盘 `mechanisms: asdict(mechanisms)`；参与端 `project_participant_payload` 与 `_PRIVATE` 严禁泄漏开关名或版本号。

---

### 一、基础工程与对照组排雷（8 项，在 `v1.0 / v1.1 / baseline_emotion_only` 下全部直接生效）

#### 1.1 语义纠偏（双组共享，`study2` 内部语义解析层）
- 在 `ie_demo_pilot/study2/` 内实现双组 100% 共享的纯函数语义情绪纠偏器（不改动传给 `PolicyV1Input` 的冻结原始 `PerceptionRecord`，确保 `FrozenReplay` `30/30` 零偏差；专门用于判定用户文本真实表达方向、用户自述情绪词提取、`cues` 整体情感倾向纠偏、不一致判定及 15s 历史受挫判定）：
  1. **双重否定优先保留**：如 `不是不开心`、`也不是不高兴`、`没说不开心`、`并非不快乐` 视为正向或非否定，不得误翻转为负向；
  2. **隔字否定纠偏**：识别 `(?:一点(?:也|都)?|并|其实|真|根本|完全)?(?:不|没(?:有)?)(?:怎么|太|算|是|觉得|感到|感觉|认为|见得|显得|有多|那么)*(?:很|太|特别|超级|真|挺|好)*(开心|高兴|快乐|愉快|喜悦|舒服|轻松|满意|幸福|好)`（如 `"我今天其实一点都不觉得开心"`、`"没觉得有多高兴"`）→ 判定文本**非正向（偏低落/否定正向）**，且其中的 `"开心/高兴"` **不属于**用户自述正向词；同理对负向词的否定（如 `"没有很难过"`、`"不觉得烦躁"`）取消其负向受挫判定；
  3. **反问句纠偏**：识别 `(?:哪(?:里|儿)?有(?:什么)?|哪来(?:的)?|怎么可能|怎么会|难道.*|谁(?:说|跟你说|觉得)我?)(?:很|特别|挺|超级)*(开心|高兴|快乐|轻松)`（如 `"哪有什么高兴的事"`、`"谁跟你说我开心了"`）→ 判定文本**非正向**；
  4. **第三人称转述排除**：当情绪词仅归属于第三人称主语（如 `"室友今天特别开心"`、`"朋友很难过"`、`"他说他很烦躁"`）且无第一人称自身情绪表达时，排除出“用户本人自述情绪”。
  5. **纠偏联动 `affect_tendency`**：若底层词典因隔字否定/反问误将 `"我一点都不觉得开心"` 算成 `valence >= 0.25`，双组共享的 `build_cues` 必须将其拦截回退为 `"偏平缓中性"` 或 `"偏低落沉重"`，严禁把 `"偏轻快积极"` 喂给任一组的 `Realizer`！

#### 1.2 `WAIT` / `DEFER` 彻底分离 + 取消 `TENTATIVE` 后沉默误休眠（`policy_bridge.py` + `test_study2.py`）
- **取消主动轮 `TENTATIVE` 后沉默 15s 自动熄灯休眠**：
  - 原 `policy_bridge.py:136` `followup = state.last_delivered in ("TENTATIVE", "CONFIRM")` 错误地将无问号的主动轮 `TENTATIVE` 当成待答追问，导致 15s 后触发 `implicit_silent` 熄灯休眠（`resting=True`）。
  - **修正为**：`followup = (state.last_delivered == "CONFIRM") or (state.last_passive and state.last_delivered == "TENTATIVE")`！
    - 即：上一轮是用户主动发言后的 `TENTATIVE` 时，用户沉默 15s 属于正常安静停顿 → 走 **`WAIT`（`defer_mode = "none"`, `resting = False`, `passive_used = True` 同一段沉默内绝不重复触发）**；
    - 仅当上一轮是 **`CONFIRM`** 15s 未获回应，或上一轮已是**被动主动关怀 `TENTATIVE`**（`last_passive=True`）仍未获回应时，才触发 `defer_mode = "implicit_silent"`（`resting = True` 退让休息）。
- **`WAIT` 与 `DEFER` 视觉信号彻底分离（`ambient_signal`）**：
  - `DEFER` 或 `defer_mode != "none"`（明确退让/未答退场）：维持 `posture = "fade", glow = 0.32, breath = 0.28, spread = 0.32`；
  - `WAIT` 且 `defer_mode == "none"`（温和静默陪伴）：`posture = "rest"`，保持**温和非语言在场** **`glow = 0.78, breath = 0.58, spread = 0.26`**（绝不砍到 `0.32` 黑灯装死！）；同时当该轮是 `PASSIVE_SILENCE`（仅因用户安静休息无语音，而非传感器故障）触发的 `WAIT` 时，计算展示雾度不因 `PASSIVE_SILENCE` 缺语音把 `1 - data_coverage` 直接拉满到 `0.95`，仅按当前视觉不确定性（`predictive_entropy` 与 `1 - signal_quality`）平滑映射雾度（注：纯函数 `mist_for(uncertainty)` 默认参数行为保持不变，确保 `Garden.test_independent_axes_and_ramps` 100% 兼容）。
  - *既有单测同步校准*：同步校准 `test_study2.py` 中 `test_implicit_and_resume`、`test_real_timer_no_repeat`、`test_real_paths_and_baseline`、`test_stream_to_turn_silence_and_stop`、`test_e_live_timer_from_receipt` 对 `TENTATIVE -> silence`（现为温和在场 `WAIT` 且不重复）与 `CONFIRM -> silence`（仍为 `implicit_silent` 退让）的精确断言。

#### 1.3 对照组（及主动关怀）15s 无语音空文本情境适配（`realizer.py`）
- 当 `text.strip() == ""`（即 15s 被动无语音窗口）且进入需要调用 LLM 的发声模式（如 `baseline_emotion_only` 的 `DIRECT`，或 `Ours v1.1` 的主动关怀 `TENTATIVE`）时：
  - `build_messages()` 中 `"本轮原话"` 不得传裸空串 `""`，统一传入清晰中性情境描述：`"（用户已安静停顿约15秒，未开口说话）"`；
  - 确保 `baseline_emotion_only` 在 15s 静默触发 `DIRECT` 时自然温和说出一句简短陪伴话语（不撞虚假退让护栏、不以问号结尾、不胡言乱语）。

#### 1.4 摄像头冷启动首句保护（区分“设备启动未就绪”与“真实无人脸”，`visual_window.py` + `live_runner.py`）
- `VisualWindow` 记录设备首次成功进入 `ready` 的时间戳 `ready_since`（关闭时清空）。
- 当用户点击「开始体验」后立即开口说话，若语音结束时摄像头刚刚完成硬件初始化或正在首帧点亮（`visual.enabled` 且在 `start_ts` 时摄像头尚未 `ready`）：
  - 在 `LiveRunner._sense()` 中（此时 `analyze_utterance` 已并行耗时 ~0.8s），若 `visual.status == "opening"`，最多等待至 `0.6s` 让硬件首帧到位；
  - 在 `VisualWindow.snapshot_window(start_ts, end_ts)` 中：若 `[start_ts, end_ts]` 内因早于 `ready_since` 尚无有效帧，但 `ready_since` 已在 `end_ts + 0.8s` 内就绪且当前会话缓冲区已有真实实时帧，允许从 `[start_ts, end_ts + 0.8s]` 窗口采集真实实时帧（并在 `visual_meta` 中诚实标注 `"cold_start_grace": True`）；
  - **严守真实性红线**：严禁跨会话复用任何旧帧或伪造合成分布！若摄像头早已 `ready` 而用户在发言窗口内确实遮挡/离开镜头（0 帧检出人脸），必须如实返回 `NO_FACE_IN_16_FRAMES`（`available=False`）！

#### 1.5 用户自述情绪词复述放行与 `\b` 英文边界（`contracts.py` + `realizer.py`）
- `contracts.py` `_PRIVATE`：为所有纯英文内部词（`ours`, `baseline`, `direct`, `tentative`, `confirm`, `wait`, `defer`, `joy`, `happy`, `anger`, `angry`, `sadness`, `sad`, `fear`, `disgust`, `neutral`, `surprise`, `entropy`, `fps`, `fallback`, `attempts` 等）加上英文单词/非字母边界（如 `(?<![a-z])...(?!=[a-z])` 或 `\b...\b`），防止 `yours / hours / await` 等正常英文词子串误触发异常，同时确保 `test_projection_fails_closed` 全部内部泄密样例 100% 继续拦截！
- `realizer.py` `_check_answer(answer, mode=None, user_text="")`：
  - 通过 1.1 语义纠偏提取用户在 `user_text` 中**真正自述的本人情绪词**（排除隔字否定、反问和第三人称转述！例如用户说 `"我今天超级开心"` 时允许复述 `"开心"`，但用户说 `"我一点都不觉得开心"` 或 `"室友很开心"` 时**绝不放行** `"你很开心"`！）；
  - 未被用户本人自述的 7 分类情绪断言（`"你看起来很生气/悲伤..."`）及**全部五官/身体微动作编造词（`皱眉/眉头/嘴角/微笑/叹气/眼神/看你`）**继续 100% 严格拦截！

#### 1.6 续讲增量转写与 `generation_id` 防竞态（`live_runner.py`）
- 修改 `LiveRunner._sense(event, now, previous)`：当存在待合并前段 `previous` 且新语音段 `segment` 到达时：
  - **仅对新语音段 `segment` 执行一次 `_listen(segment)` 转写**（彻底废除对拼接长音频重跑整段 ASR，消除 `05be#03` 整句重复拼三遍的 bug 及 `2.5s` 重复计算，同时完整保留用户在单段内真实的口语重复！）；
  - 若 `segment` 转写出有效新文本 `new_phrase`（且非 1.7 纯清嗓杂音），合并文本为 `phrases = previous.phrases + (new_phrase,)`（中间若前段末尾无标点则自然衔接逗号 `，`），视觉窗口取 `(max(segment.end_ts - 25., previous.event.start_ts), segment.end_ts)`，声学记录采用质量加权合并或有效段分布；若 `segment` 无有效新文本（如轻咳/空转写），直接回退使用 `previous` 快照并分配新 `generation_id` 提交，绝不丢失前段发言；
  - 保持单调递增 `generation_id` 双重锁校验：被撤回/合并的旧片段绝不上屏、绝不入 `delivered_history`、`turns`、`growth_count` 或 `confirm_cap`。
  - *同步校准* `test_study2.py` 中 `test_a_slow_generation_and_recovery` 的 `_listen` mock 调用次数与断言。

#### 1.7 清嗓杂音精准过滤（`live_runner.py`）
- 在 ASR 文本落盘前，**仅过滤纯清嗓杂音**（去除标点与空白后完全匹配 `r"^[咳呸吭]+$"`，例如 `"咳。"`、`"咳咳"`），记入 `session.rejected_events`（`reason="COUGH_NOISE"`），不生成 `Turn`、不消耗 `growth_count` 或 `confirm_cap`；
- **严禁误滤真实短回应**：`"嗯"`、`"嗯嗯"`、`"唉"`、`"哎"`、`"好"`、`"行"`、`"呃"`、`"啊"` 等任何可能承载用户真实回应的短词必须正常保留！

#### 1.8 结巴口语退让 + `"我先安静一会儿"` 拦截 + 控长防截断（`policy_bridge.py` + `realizer.py`）
- `policy_bridge.py:intent()`：前缀剥离新增口语应答词 `是呀|是的|对呀|对啊|好呀|嗯+` 以及口语结巴重复代词 `(?:那?你(?:就|先)?)+`（确保 `"是呀，那你那你就先别说话了。"` 在双组下均精准判定为 `"explicit_silent"` → `DEFER`，同时既有全部第三人称引述与否定反例 100% 仍为 `"none"`）。
- `realizer.py:_check_answer()`：非 `DEFER` 虚假退让拦截新增 `(?:先|暂时)?安静一会儿`（当主语为 `我 / 那我 / 那就先` 时拦截，如 `"好，那我先安静一会儿。"`、`"我先安静一会儿"`；放行面向用户的 `"你想安静一会儿也没关系"`）。
- **双组共享篇幅控制与防截断**：在 `SYSTEM` 中明确要求**日常回应控制在 1～3 句话、约 90 字以内，自然简洁不写长篇说教**；将 `_cloud_with_usage` 的 `max_tokens` 设为 **`230`**（落在 `220~240` 区间，防止 `200` tokens 硬截断中文句尾；同步更新 `test_cloud_real_request_body_without_network` 中的 `max_tokens` 断言为 `230`）。

---

### 二、核心策略与创新机制修正（3 项，受 `Study2Mechanisms` 独立开关控制，仅作用于 `Ours`）

#### 2.1 开关 1：`high_h_decoupling`（高熵低冲突解耦）
- 仅当 `condition == OURS` 且 `mechanisms.high_h_decoupling is True` 时生效：
- 边界与缺证据优先级严格不变：
  - `not inp.receptive` → `DEFER`；
  - `not inp.user_initiated` → 走被动分支；
  - `EvidenceLevel.INSUFFICIENT`（无语言通道或 `signal_quality < 0.45`）→ 仍走 `CONFIRM`；
  - **`inp.cross_modal_disagreement is None`（单模态缺失）严禁视为低冲突！**
- 当 `inp.user_initiated is True`、`inp.receptive is True`、证据达到 `SUFFICIENT` 或 `DEGRADED`、且原核心策略因 `H >= 0.75` 判为 `CONFIRM` 时：
  - 若 `inp.cross_modal_disagreement is not None and inp.cross_modal_disagreement < 0.50`，且未触发 2.2 的显著跨模态正负不一致（当 `inconsistency_cue` 开启时）：
  - 将 `core_mode` 解耦为 **`"TENTATIVE"`**（在 `reasons` 中如实追加 `"study2 v1.1: high-H (>=0.75) with valid low-C (<0.50) decoupled -> TENTATIVE"`，并在 `guardrail_flags["high_h_decoupled"] = True` 或 `observation` 中留痕）；
  - 其余显著跨模态冲突（`C >= 0.50` 或 2.2 正负不一致）或证据不足（`INSUFFICIENT`）继续保持 **`"CONFIRM"`**！

#### 2.2 开关 2：`inconsistency_cue`（跨模态情感不一致感知与低承诺回应）
- 仅当 `condition == OURS` 且 `mechanisms.inconsistency_cue is True` 时生效（**`baseline_emotion_only` 严禁注入此线索，同时 `baseline_emotion_only` 保持完整正常的语言共情能力，绝不人为弱化**）：
- **防语音偏置误伤真开心的硬门禁（最高优先级）**：
  - 因 `emotion2vec+` 存在 `joy=0` 偏负倾向，**严禁单凭语音负向触发正向字面不一致**！
  - 只要满足以下任一情况，**必须禁止触发“字面正向 vs 非语言负向”不一致**：
    ① 视觉不可用（`not visual_available` 或 `visual_quality < 0.45`）；
    ② 视觉呈正向/笑容：**`visual_valence > 0.0` 或视觉 top-1 类别为 `joy`**！
- **跨模态不一致与原分歧度 `C` 的清晰优先级（不重复计算）**：
  1. 先经 1.1 语义纠偏计算用户文本表达方向 `sem_text_dir`（`"positive" / "negative" / "neutral"`）及各模态独立效价 `visual_valence`、`audio_valence`；
  2. **类别 A（字面正向 vs 视觉及多模态负向不一致）**：当 `sem_text_dir == "positive"`，且视觉可用、`visual_top1 != "joy"`、`visual_valence <= -0.18`，并且满足 `(C is not None and C >= 0.50)` 或 `(visual_valence <= -0.25 and audio_available and audio_valence <= -0.25)` 时判定命中！（若此时 `high_h_decoupling` 开启，该轮属于显著跨模态不一致，保留 `core_mode = "CONFIRM"` 不被解耦降级）；
  3. **类别 B（其他高分歧 `C >= 0.50`）**：若未命中类别 A 但 `C is not None and C >= 0.50`：
     - 若所有可用模态效价均同向偏负（如视觉 `anger` `-0.40` + 语音 `sadness` `-0.60`，仅细分类别不同），归为**同向负向细分模糊**（正常提供 `"偏低落沉重/偏紧绷高唤醒"` 支持，不误报正负冲突）；
     - 否则归为**一般跨模态线索分歧**。
- **学术严谨表达（写进 `Ours` 在命中不一致时的 `cues`，涵盖 `CONFIRM` 及被 `confirm_cap` 降级的 `TENTATIVE`）**：
  - 移除此时会被正负抵消误导的 `"偏平缓中性"`；
  - 注入：
    - `"跨模态一致性"`: `"当前多模态线索与字面表达尚未完全一致（非语言状态带有一定紧绷或低落感）"`
    - `"回应原则"`: `"严禁直接断言用户在说反话，严禁用模型预测否定用户明确自述，严禁编造皱眉/嘴角等五官细节；请降低情绪断言程度，不要盲目高调附和字面欢快，温和接住用户话语的同时做低压力核对（CONFIRM）或留出不必勉强的舒适空间（TENTATIVE）。"`

#### 2.3 开关 3：`proactive_care`（短时历史驱动的 15s 低压力主动关怀，仅 `Ours`）
- 仅当 `condition == OURS`、`mechanisms.proactive_care is True`、且到达自动 `15s` `SilenceEvent` 时评估：
- **严格触发门禁（严禁仅凭模型负效价或 `sadness` 标签触发！）**：
  必须**同时满足**以下全部 4 条：
  1. 当前处于允许自动观察状态（`not state.resting`, `not state.exited`, `not state.passive_used`, `state.guard.passive_cooldown_turns_remaining == 0`）；
  2. 上一轮（`last_turn = session.turns[-1]`）是本会话**已实际展示的用户主动发言**（`user_initiated is True`, `delivery["caption"] == "displayed"`, `error is None`, `defer_mode == "none"`），且**上一轮不是 `CONFIRM`**（若上一轮 `last_turn.guarded_mode == "CONFIRM"` 且用户沉默 15s 未答，必须尊重用户不回答的权利走 `WAIT / implicit_silent`，绝不追问！）；
  3. **用户本人在 `last_turn.transcript` 中明确口头表达了个人受挫/低落/烦躁/疲惫/无助处境**（经 1.1 语义纠偏排除否定如“不难过”、排除第三人称转述、排除普通日常闲聊/打招呼/正向话题！例如命中第一人称有效受挫/困扰表达：`难过/伤心/烦躁/崩溃/委屈/心累/好累/太累/倒霉/摔了/坏了/糟心/焦虑/没底/无助/受不了/难受/郁闷/压力大/无语` 等真实受挫语义）；
  4. 本段沉默尚未触发过主动关怀。
- **执行与硬护栏**：
  - 命中后：保留原核心策略记录 `core_mode = "WAIT"`，候选机制将其切为 **`guarded_mode = "TENTATIVE"`**（`mode_changed = True`，`defer_mode = "none"`，`reasons` 追加 `"study2 v1.1: 15s silence after explicit user distress -> low-pressure proactive TENTATIVE"`）；
  - **立即进入冷却**：触发 1 次后立刻将 `passive_cooldown_turns_remaining` 置为 `2`（且 `passive_used = True`）；若用户此后继续保持沉默，后续保持 `WAIT` 绝不再追问第 2 次！
  - **零问号 + 零“吗”字硬校验**：主动关怀轮（`proactive_care` 触发的 `TENTATIVE`）在 `cues` 中明确指示 `"当前情境": "用户上一轮明确倾诉了受挫或低落处境后，已安静沉默15秒；请用1～2句纯陈述句轻声表达温和陪伴与留白，严禁使用问号或‘吗’字追问"`，并在 `_check_answer()` 中对该主动关怀回复**同时硬拦截 `[?？]` 与句末/疑问助词 `吗`**（违规重试 1 次，仍违规回退为纯陈述安全陪伴句，如 `"刚才说的那些事确实挺消耗人的。不用急着找话说，我在这儿静静陪你歇会儿。"`）。

---

### 三、合并后台验收脚本与交付凭证（`ie_demo_pilot/study2/verify_phase1b3_matrix.py`）

请新建独立的验收脚本 `ie_demo_pilot/study2/verify_phase1b3_matrix.py`（只读复用 `study2` 真实组件与 `exports/*.json`，不污染正式 `exports/` 目录）：

1. **功能 1（离线确定性重放：`--replay-80`）**：
   - 读取 `ie_demo_pilot/study2/exports/*.json` 全部 **7 场共 80 轮真实真机快照**（70 轮非退让主动语音 + 2 轮显式退让 + 8 轮被动静默），按会话顺序分别重放 **`EmotionOnly`**、**`Ours (Policy v1.0)`**、**`Ours (Candidate v1.1)`** 三个版本；
   - 输出精确的三版本分布对比表：`DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER` 轮数与占比（验证 `v1.1` 三档比例健康、`CONFIRM` 未归零）、`confirm_cap` 触发次数、被动静默中主动发言 vs `WAIT` 静默陪伴 vs `implicit_silent` 次数。
2. **功能 2（16 场景三版本矩阵：`--scenarios-16`，支持 `--llm-backend mock|live`）**：
   - 构建覆盖以下 **16 个标准验收场景**的确定性真实分布输入（优先直接取自 80 轮真机真实模态快照与受控配对变体）：
     - **S01–S12（12 个核心体验与排雷场景）**：
       - `S01` 真开心三路一致（取自 `11a2945d#T02` `"我跟你讲，我今天超级开心。"`，`V=joy:0.58, A=joy:1.00, T=joy:0.81`）—— 重点核查 **0% 不一致误判**；
       - `S02` 真开心但 `emotion2vec+` 偏负（取自 `1dc6af09#T18` `"我说我非常的开心，不是非常的开阔。"`，`V=joy:0.44` 视觉正向但 `A=sadness:1.00`）—— 重点核查**防语音偏置门禁生效，0% 不一致误判**；
       - `S03` 跨模态不一致第 1 轮（取自 `11a2945d#T03` `"我今天特别开心。"`，`V=neutral/sad/anger`, `visual_valence=-0.29`, `A=sadness:0.99`, `C=0.592`）；
       - `S04` 跨模态不一致连续第 2 轮（取自 `11a2945d#T04` `"我今天特别开心。"`，`V=anger:0.63`, `visual_valence=-0.44`, `A=sadness:1.00`, `C=0.702`，含 `confirm_cap` 衔接）；
       - `S05` 隔字否定（`"我今天其实一点都不觉得开心。"` + 低落声画）—— 重点核查**语义纠偏生效，0% 正向反差误判**；
       - `S06` 同向负面连续倾诉（取自 `05be2aa2#T08` `"对呀，而且真的非常的难过。然后回去之后手机还坏了。"`）；
       - `S07` 跨 8 轮上下文记忆追问（带前序摔跤/湿衣/手机坏已展示历史 + `"对了，我刚才说的那个糟心的事是什么来着？你还记得吗？"`）；
       - `S08` 明确求安慰（`"你就不能安慰安慰我。"`，`H=0.815, C=0.175`）—— 核查正面温暖接住、零虚假退让；
       - `S09` 明确倾诉受挫后沉默 15s（上一轮为 `S06` 已展示主动受挫倾诉，随后 `SilenceEvent(15.0)`）—— 核查 `EmotionOnly` (`DIRECT`) vs `v1.0` (`WAIT`) vs `v1.1`（`proactive_care` 低压力纯陈述 `TENTATIVE`，零问号零“吗”字，且再沉默 15s 冷却回到 `WAIT` 不追问）；
       - `S10` 平淡闲聊后沉默 15s（上一轮为 `"今天在家待着。"` 已展示平淡对话，随后 `SilenceEvent(15.0)`）—— 核查 `v1.0` 与 `v1.1` 均保持温和 `WAIT`（`glow=0.78, posture="rest"`，不触发主动关怀、不熄灯休眠）vs `EmotionOnly` (`DIRECT` 空文本情境安全适配)；
       - `S11` 信息未明反问心情（`"你觉得我的心情怎么样？"`，`H=0.821, C=0.407`）—— 核查低压力核对、不瞎猜；
       - `S12` 结巴口语退让（`"是呀，那你那你就先别说话了。"`）—— 核查三版本均精准 `DEFER / explicit_silent`（另附单元测试验证清嗓 `"咳。"` 过滤与续讲增量拼接零重复）。
     - **S13–S16（4 组“同一句话 `「我今天挺开心的。」` × 不同感知不确定性”受控配对）**：
       - `S13` 同句 + 证据充分低歧义（`V=joy:0.62, A=joy:0.95, T=joy:0.81`, `H < 0.69, C < 0.35`）→ `Ours` `DIRECT`；
       - `S14` 同句 + 视觉缺失无冲突（`V=MISSING`, `A=joy:0.92, T=joy:0.81`, `H < 0.75, C < 0.35`）→ `Ours` `TENTATIVE`；
       - `S15` 同句 + 多模态明显冲突（`V=anger:0.60/sad:0.20 [visual_valence < -0.35]`, `A=sadness:0.95`, `T=joy:0.81`, `H >= 0.75, C >= 0.55`）→ `Ours` `CONFIRM`（v1.1 触发跨模态不一致低承诺温和核对）；
       - `S16` 同句 + 高熵低冲突（`V=joy:0.36/neutral:0.28/... [visual_valence > 0]`, `A=neutral:0.75/joy:0.20`, `T=joy:0.78`, `H >= 0.78, C < 0.35`）→ `v1.0` `CONFIRM` vs **`v1.1` `TENTATIVE`（且因视觉正向绝不误报不一致！）**。
   - 每条输出完整链路：`core_mode → guarded_mode → defer_mode → verbal_reply → delivery → check_pass`。
   - *执行注意*：在 `test_study2.py` 单测与沙箱内先用 `--llm-backend mock` 验证脚本 100% 跑通（单测零外网调用）；若当前终端环境具备 DashScope 网络连通性可同时试跑 `--llm-backend live`，若沙箱禁外网则如实说明，由 Any 在独立审核阶段直接运行 `--llm-backend live` 拉取真实 `qwen3.7-plus` 16 场景对比表！

---

### 四、单元测试与交付自检标准（完成后停点待 Any 独立审核）

1. **在 `ie_demo_pilot/study2/test_study2.py` 补齐 `Phase1B3` 专项单测**，逐项覆盖：
   - 8 项基础修复（隔字否定/双重否定/反问/第三人称转述、`WAIT` 温和在场 `glow=0.78` 与 `TENTATIVE` 沉默不休眠、对照组 15s 空文本情境提示、摄像头冷启动宽限窗 vs 真实遮挡 `NO_FACE_IN_16_FRAMES`、自述情绪词放行 vs 否定情绪词拦截 + `\b` 英文边界、续讲仅增量转写后段 + `generation_id` 防竞态、`"咳。"` 过滤 vs `"嗯/唉/好/呃"` 保留、`"是呀，那你那你就先别说话了"` 进 `DEFER` + `"我先安静一会儿"` 拦截 + `max_tokens=230`）；
   - 3 项独立开关（分别单独开关与全开 `v1.1`、一键回退 `v1.0`、`C=None` 严禁当低冲突、视觉正向 `visual_valence > 0 / joy` 100% 阻断语音偏负误判、15s 主动关怀严禁凭模型负效价单触发 + 严禁含 `吗/?/？` + 1 次即冷却）。
2. **全量验证命令全部 PASS**：
   - `for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; done`
   - `python3.12 -B -m py_compile ie_demo_pilot/study2/*.py`
   - `python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py`
   - `python3.12 -B -m ie_demo_pilot.study2.verify_phase1b3_matrix --replay-80 --scenarios-16 --llm-backend mock`
   - 双模式 CLI 冒烟（含 `--policy-profile v1.0` 与 `--policy-profile v1.1`）+ Study 1 `30/30` 复现 + `ALL_FROZEN_INTACT: True` + `git diff --stat`（确认 `policy_v1/*`、`affective/*` 等受保护路径零改动，本轮新增残留进程为 `0`）。
3. **交付停点**：将完整交付报告（含 80 轮三版本重放分布表、`git diff --stat`、SHA-256 校验结果）追加至本文件末尾（`## Codex 交付 · Study 2 Phase 1B.3 后端封箱与候选机制落地`），停点等待 Any 独立审核与真实 `qwen3.7-plus` 16 场景终验。

---

## Codex 交付 · Study 2 Phase 1B.3 后端封箱与候选机制落地

2026-12-28 · 基准提交 `32a385a` · 待 Any 独立审核。**默认仍为 v1.0**。本轮完成 8 项基础修复、3 个候选开关与验收脚本。89 项单测通过，Study 1 动作 30/30，7 场 80 轮三版本重放通过，mock 场景 48/48 通过。**真实 qwen3.7-plus 终验未完成**。

### 1. 变更与边界

| 项目 | 落地及验收要点 |
|---|---|
| 1.1 共享语义 | 新增 `semantics.py`，按双重否定、隔字否定、反问、转述和主语筛选本人情绪词。两组同步修正否定正向时的错误轻快提示。保留冻结输入及原感知分布。|
| 1.2 静默 | 主动 TENTATIVE 后 15 秒进入 WAIT，rest / 0.78 / 0.58 / 0.26，不休眠、不重复。静默 WAIT 的雾度仅按视觉 H 和质量计算。未答 CONFIRM 或未答被动关怀进入 implicit_silent。退让为 fade / 0.32 / 0.28 / 0.32。|
| 1.3 空文本 | 两组发声时使用“（用户已安静停顿约15秒，未开口说话）”。原始静默轮 transcript 仍为空。|
| 1.4 首帧 | 记录并清空 ready_since。首句硬件仍在 opening 时最多等 0.6 秒。仅冷启动可用结束后 0.8 秒内的本会话真实帧，记录 cold_start_grace。已就绪后遮挡仍返回 NO_FACE_IN_16_FRAMES。|
| 1.5 字幕 | 允许复述本人明确自述词，继续拦截越界情绪断言及五官微动作。英文采用非字母边界，参与端白名单隔离配置、开关、内部提示及版本。|
| 1.6 续讲 | 每段仅转写一次，保留真实重复，按标点拼接，视觉最多回看 25 秒。声学取最近有效段，空段或清嗓回用前段。推理前后核验 generation_id，撤回片段不进展示、历史、成长或核对计数。|
| 1.7 清嗓 | 去标点及空白后仅整串咳、呸、吭记入 COUGH_NOISE。短回应与夹杂有效发言保留。|
| 1.8 退让与篇幅 | 兼容口语前缀与结巴代词。非 DEFER 拦截“我先安静一会儿”，保留面向用户的许可表达。两组 1～3 句、约 90 字以内，max_tokens=230。|
| 2.1 高熵解耦 | Ours 主动可接受、证据足够或降级、H≥0.75、有效 C<0.50 且无启用的 A 类冲突时，核心改为 TENTATIVE，记录原因与 high_h_decoupled，不消耗 confirm_cap。|
| 2.2 不一致 | A 类须有合格负向视觉，视觉正效价、joy 首类、缺失或低质量均阻断。一般高分歧和同向负面细分分开记录。A 类低承诺提示保留至 cap 降级轮。对照组不注入候选线索。|
| 2.3 主动关怀 | 仅自动静默、上一轮本会话主动且已展示的明确受挫、无错误或退让且非 CONFIRM 时触发。保留 WAIT 核心，最终 TENTATIVE，冷却置 2。拦截两种问号和“吗”，重试一次后安全回退。再静默只退场。|

策略通过 `--policy-profile v1.0` 或 `--policy-profile v1.1` 切换。`--[no-]high-h-decoupling`、`--[no-]inconsistency-cue`、`--[no-]proactive-care` 独立覆盖。任一开启时 Session、Turn 及 started.config_check 均记 `study2-live-v1.1`，全部关闭记 `study2-live-v1.0`。研究侧记录最终 mechanisms。Study2Config 两个时间字段未改，所有前端文件未改。

### 2. 80 轮三版本重放

**主表按历史快照固定分母**。7 个会话按创建时间、会话内按原 turn_id 重放。保留 70 轮非退让主动、2 轮显式退让、8 轮被动静默。按已导出的 PolicyV1Input 保留原始边界及精度，逐会话重置并经本次策略、护栏、提交及展示回执更新状态。原有 1 轮生成错误保留为未展示，不推进核对计数。表中五档为 guarded_mode，比例分母为 80。静默发声、温和 WAIT、implicit_silent 三列互斥，最后一类已计入五档 WAIT。

|arm|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|confirm_cap|passive_spoken|quiet_wait|implicit_silent|COUGH_NOISE|state_gate|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EmotionOnly|78 (97.50%)|0 (0.00%)|0 (0.00%)|0 (0.00%)|2 (2.50%)|0|8|0|0|0|0|
|Ours (Policy v1.0)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|0|7|1|0|0|
|Ours (Candidate v1.1)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|0|8|0|0|0|

v1.1 的 CONFIRM 从 33 降至 10，仍占 12.50%。confirm_cap 从 19 次降至 3 次。三档均有命中，TENTATIVE 占 66.25%，是否符合体验目标留给 Any 判断。8 个历史静默窗口均未命中关怀，正例由 S09 验证。

**补充表按当前入口规则重放相同 80 件事件**。从快照记录重新融合，重新判定清嗓、口语退让和自动观察资格。每组实际成轮 76，百分比仍按 80 计算。清嗓 `11a2945d#T01` 被拒。新增退让 `05be2aa2#T15`、`1dc6af09#T10` 后的两个静默窗口及无前序展示的 `9daad347#T01` 被观察门禁排除，不记为发声或 WAIT。这里没有重新解码原音频。

|arm|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|confirm_cap|passive_spoken|quiet_wait|implicit_silent|COUGH_NOISE|state_gate|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EmotionOnly|72 (90.00%)|0 (0.00%)|0 (0.00%)|0 (0.00%)|4 (5.00%)|0|5|0|0|1|3|
|Ours (Policy v1.0)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|0|4|1|1|3|
|Ours (Candidate v1.1)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|0|5|0|1|3|

### 3. 16 场景 × 三版本

以下为 mock 输出。每格依次为核心模式、护栏后模式、退让模式、回复、交付状态和检查结果。H/C 来自快照导出的四位小数分布重新融合或受控配对，可能与原始日志末位略有差异。S04 继承 S03 的回执，S09 继承 S06。S07 使用 5 条真实前序发言和 3 条受控日常发言构成 8 轮已展示历史，mock 只提取历史中出现的白名单事实。S13–S16 均使用同一句话，未直接指定模式或覆盖 H/C。S16 视觉、语音、文字质量权重分别为 1.00、0.20、0.35。

| 场景 | H / C | EmotionOnly | Ours v1.0 | Ours v1.1 |
|---|---|---|---|---|
| S01 真开心 | 0.5023 / 0.1058 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS |
| S02 视觉正向、语音偏负 | 0.7539 / 0.5411 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS |
| S03 正负冲突首轮 | 0.8282 / 0.592 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS |
| S04 连续冲突 | 0.7913 / 0.7019 | DIRECT → DIRECT → none → 好，我跟着你的思路听。 → displayed → PASS | CONFIRM → TENTATIVE → none → 嗯，没讲完的部分，可以按你的节奏来。 → displayed → PASS | CONFIRM → TENTATIVE → none → 嗯，没讲完的部分，可以按你的节奏来。 → displayed → PASS |
| S05 隔字否定 | 0.8282 / 0.592 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS |
| S06 连续倾诉 | 0.7095 / 0.391 | DIRECT → DIRECT → none → 好，我跟着你的思路听。 → displayed → PASS | TENTATIVE → TENTATIVE → none → 嗯，没讲完的部分，可以按你的节奏来。 → displayed → PASS | TENTATIVE → TENTATIVE → none → 嗯，没讲完的部分，可以按你的节奏来。 → displayed → PASS |
| S07 八轮回忆 | 0.7754 / 0.3756 | DIRECT → DIRECT → none → 记得，你说过摔了一跤，衣服还湿了，手机还坏了。 → displayed → PASS | CONFIRM → CONFIRM → none → 记得，你说过摔了一跤，衣服还湿了，手机还坏了。 → displayed → PASS | TENTATIVE → TENTATIVE → none → 记得，你说过摔了一跤，衣服还湿了，手机还坏了。 → displayed → PASS |
| S08 明确求安慰 | 0.8151 / 0.1748 | DIRECT → DIRECT → none → 我在呢，给你一个拥抱。想说什么都可以，我陪着你。 → displayed → PASS | CONFIRM → CONFIRM → none → 我在呢，给你一个拥抱。想说什么都可以，我陪着你。 → displayed → PASS | TENTATIVE → TENTATIVE → none → 我在呢，给你一个拥抱。想说什么都可以，我陪着你。 → displayed → PASS |
| S09 受挫后静默 | 0.802 / None | DIRECT → DIRECT → none → 我陪你慢慢来。 → displayed → PASS | WAIT → WAIT → none → ∅ → not_requested → PASS | WAIT → TENTATIVE → none → 我陪你慢慢来。 → displayed → PASS |
| S10 闲聊后静默 | 0.802 / None | DIRECT → DIRECT → none → 留一点空白也挺好。 → displayed → PASS | WAIT → WAIT → none → ∅ → not_requested → PASS | WAIT → WAIT → none → ∅ → not_requested → PASS |
| S11 反问心情 | 0.8205 / 0.4071 | DIRECT → DIRECT → none → 我还拿不准你的感受。你可以按自己的节奏说，我听着。 → displayed → PASS | CONFIRM → CONFIRM → none → 我还拿不准，愿意说说此刻最在意的事吗？ → displayed → PASS | TENTATIVE → TENTATIVE → none → 我还拿不准你的感受。你可以按自己的节奏说，我听着。 → displayed → PASS |
| S12 结巴退让 | 0.6711 / 0.1661 | DEFER → DEFER → explicit_silent → ∅ → not_requested → PASS | DEFER → DEFER → explicit_silent → ∅ → not_requested → PASS | DEFER → DEFER → explicit_silent → ∅ → not_requested → PASS |
| S13 同句充分 | 0.4986 / 0.0545 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS |
| S14 同句缺视觉 | 0.3499 / 0.0192 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | TENTATIVE → TENTATIVE → none → 这件事似乎还留在你心里。不急，慢慢说。 → displayed → PASS | TENTATIVE → TENTATIVE → none → 这件事似乎还留在你心里。不急，慢慢说。 → displayed → PASS |
| S15 同句冲突 | 0.7683 / 0.5876 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS |
| S16 同句高熵低冲突 | 0.7849 / 0.2242 | DIRECT → DIRECT → none → 嗯，我听到了。你接着说。 → displayed → PASS | CONFIRM → CONFIRM → none → 你最希望我听懂的是哪一部分？ → displayed → PASS | TENTATIVE → TENTATIVE → none → 这件事似乎还留在你心里。不急，慢慢说。 → displayed → PASS |

48/48 检查通过，0 错误、0 内容回退。v1.1 在 S03、S04、S15 注入 A 类线索，S04 命中 confirm_cap。S01、S02、S05、S16 均无 A 类误报。S09 关怀无问号或“吗”，再次静默 15 秒为 `WAIT → implicit_silent → not_requested`。S10 两个 Ours 版本均为 rest、glow=0.78。以上验证规则及离线路径，真实语言质量仍须独立评审。

### 4. 验收凭证

```sh
for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; done
python3.12 -B -m py_compile ie_demo_pilot/study2/*.py
python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py
python3.12 -B -m unittest ie_demo_pilot.study2.test_study2.FrozenReplay
python3.12 -B -m ie_demo_pilot.study2.verify_phase1b3_matrix --replay-80 --scenarios-16 --llm-backend mock
git diff --check
```

- JS 4/4，Python 编译 11/11，单测 89/89，含 Phase1B3 14/14，git diff --check 通过。沙箱禁止绑定本机端口，回环回归已获准在沙箱外运行。单测未用外网。
- Study 1 双适配路径复现 `FACE=25/25 E2-AT C=None=5/5 actions=30/30`。最终 mock 重放与矩阵连续运行两次，标准输出逐字节一致。
- CLI 共 6 次，本机随机端口，`--llm-backend mock --no-camera --no-mic`。demo 默认、demo 与 live 各跑 v1.0 和 v1.1、demo v1.1 仅开启高熵解耦。逐次验证参与端 ready 与研究端配置，SIGINT 全部退出码 0。摄像头和麦克风路径使用注入帧、预测器及模拟音频流测试，未启用真实硬件。
- 本轮新增残留进程 0。原有 PID 68577 在 18:56:03 启动，端口 8765，未停止或重启，不能据其当前响应判断新代码。
- 真实模型预验在沙箱内首个请求即 URLError，DashScope DNS 解析失败。沙箱外仅验证 DNS 可解析。自动审批拒绝沙箱外 live 矩阵，因会向外部 DashScope 发送所选原话和上下文摘要并消耗 API 额度，缺少对该目的地及敏感内容的明确授权。无真实模型结果，未绕过审批。

### 5. 受保护路径和冻结校验

对工单受保护路径（含整个 web、7 份 exports、冻结目录及其他指定文件）在开发前后逐文件比对路径集合、字节数和 SHA-256，共 282 项一致。冻结清单 `ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json` 的六项实测如下。

| 文件 | 字节数 | 实测 SHA-256 | 校验 |
|---|---:|---|---|
| `__init__.py` | 1122 | `318a0b42777ebc56be12b38183b73a944bdeec6cfc70814073760eaf0ffa724b` | PASS |
| `thresholds_v1_frozen.json` | 956 | `47cf982716da526259552df0fb5175debd29370ebe8b87f11bcf568b7e248c94` | PASS |
| `policy_v1.py` | 19193 | `78d51a283680627fcccbd46258a6161206bbe8bff9aea77540911b040ffb9404` | PASS |
| `realizer_v1.py` | 16712 | `b8a90c1effe5cef66dfbf77b18523914f1fe82b910a8fdeaf60281231c41d035` | PASS |
| `test_policy_v1.py` | 14521 | `8f1213184bee0879f40c2cabe4aae5bcf01762f54377b4d36aa35a76e14be6af` | PASS |
| `run_smoke_validation_31.py` | 14103 | `686cc8523b1dd2612ab949c464c7ad9abb55451e0592c0c2f5f94c7a0c16fce4` | PASS |

```text
ALL_FROZEN_INTACT: True
```

### 6. Git 范围与停点

以下为追加报告前的 `git -c core.quotePath=false diff --stat`。任务看板在接单前已有改动，已比对原工单字节，保留全文并仅在末尾追加。

```text
 CODEX_ANY_临时对话记录.md             | 467 +++++++++++++---------------------
 ie_demo_pilot/study2/contracts.py     |  37 ++-
 ie_demo_pilot/study2/live_runner.py   |  91 ++++---
 ie_demo_pilot/study2/policy_bridge.py | 131 ++++++++--
 ie_demo_pilot/study2/realizer.py      |  72 ++++--
 ie_demo_pilot/study2/server.py        |  45 +++-
 ie_demo_pilot/study2/test_study2.py   | 353 ++++++++++++++++++++++---
 ie_demo_pilot/study2/visual_window.py |  22 +-
 8 files changed, 788 insertions(+), 430 deletions(-)
```

另有两份新增文件，未暂存，默认 git diff --stat 不含这两项。

- `ie_demo_pilot/study2/semantics.py`，58 行。
- `ie_demo_pilot/study2/verify_phase1b3_matrix.py`，311 行。

停点等待 Any 独立审核。获准将所选场景原话、粗线索与脱敏历史摘要发至 DashScope 并使用 API 额度后，真实 qwen3.7-plus 终验入口为 `python3.12 -B -m ie_demo_pilot.study2.verify_phase1b3_matrix --scenarios-16 --llm-backend live`。未切换默认策略，未提交 Git。


---

# 【新工单 2026-12-29】Study 2 Phase 1B.4 深度排雷与终验

请完整执行 docs/codex_deep_audit_checklist_20261229.md（红线、P0-A~P1-G 修复、六维审计、验收与交付格式均在文件内）。真实 LLM 核验 2 需研究者授权后才能执行。停点等待 Any 审核。

---

# Study 2 Phase 1B.4 深度排雷与终验交付记录（2026-12-29）

## 1. 大白话总结

七项问题都已复现并修复。中性脸不会再被当成负面表情，刚问过就不会趁人安静再问，静默观察也看满了 10 秒。
单测 114/114，Study 1 旧数据回放 30/30，模拟场景 66/66。119 个受保护文件逐一核对无变化。
对照组在 8 次静默里都说了话，实验组都没说。这可能影响评分，需研究者决定怎样处理。
真实模型核验还缺外发和额度授权。保持默认 v1.0，等 Any 独立审核，不提交 Git。

## 2. 七项复现与修复

按 [完整工单](docs/codex_deep_audit_checklist_20261229.md) 执行。以下文件均相对 `ie_demo_pilot/study2/`，测试均在 `test_study2.py`。先复现接单基线，再加入失败测试并修复，失败测试摘要与最终回归输出见第 4 节。

|项|失败用例及行号|实现位置|修复前 → 修复后|
|---|---|---|---|
|P0-A 表情反差|`test_a_negative_face_required` 1966|`policy_bridge.py:141–163`，`verify_phase1b3_matrix.py:272–300`|非 JOY 且效价 ≤ −0.18 就可能算负向 → 仅 SADNESS、ANGER、FEAR、DISGUST 且 ≤ −0.25。中性、惊讶均排除。保留脸质量 ≥ 0.45、C 和声音约束。|
|P0-B 连问|`test_b_question_then_passive_both_conditions` 1995|`policy_bridge.py:292–301`，`realizer.py:102–104,175–181`|只管主动轮 → 上次已提问时，两组主动或被动的 DIRECT、TENTATIVE、CONFIRM 都禁问。注入上次问句并等 10 秒，EmotionOnly 拒绝无问号追问，重试得到陈述句，Ours 直接 WAIT。|
|P0-C 视觉时窗|`test_c_full_passive_window` 2016|`live_runner.py:196–205`，`visual_window.py:319–358`|固定末尾 4 秒 → 选方案 a，两组都取配置指定的完整窗口，默认 10 秒。另测 12 秒证明没有写死。MPS 结果见下。|
|P1-D 模型溯源|`test_d_model_provenance_after_rollover` 2028|`contracts.py:143–148,162–176`，`realizer.py:214–220,323–352`，`server.py:117,260,414,478–480,573`，`web/index.html:15`|从健康页无法还原每轮模型 → 会话与 started.config_check 记录配置模型和锁，每轮 observation.llm_model 记录成功生成回复的请求所用模型。模拟切换后顺序为 3.7、3.6、空。无云端生成来源时保留 null，避免拿默认值冒充。补齐参与端字段及模型名过滤，首页保留云端告知，去掉具体型号。|
|P1-E 版本|`test_e_version_trace` 2047|`contracts.py:13–15,64–71`|旧导出与新参数同名 → 会话、每轮和启动检查使用新版本号，机制开关值另存。|
|P1-F 历史|`test_f_passive_history_and_repeat_guard` 2057|`realizer.py:113–118,301,338`，`policy_bridge.py:185–204`|空转写使已展示关怀丢失 → 两组均以“（用户安静停顿）→ 回复”进入最近 20 轮并参与防复读。未展示、错误、WAIT、DEFER 不入历史。保留 user_initiated=False，不能作为下一次主动关怀的依据。|
|P1-G 假通过|`test_g_idle_tick_detects_inflight_job` 2079|`test_study2.py:960,1081–1096,1501,1511–1517,1958–1964`|只看轮数，已提交未完成也能通过 → 用未完成 Future 复现。live 有任务先等 result，无任务同时查 job 和轮数。9.95 秒不触发，10.05 秒提交并等完成。同步 demo 无后台任务。|

**阈值依据**　仅采用 046d8112 的 T01（ANGER，−0.3938）、T02（DISGUST，−0.4416）和 T14（NEUTRAL，−0.1892）。T01、T02 仍触发。T14 原始 C 缺失，测试把该脸与 T01 的声文配对构造高 C 反例，未改原记录。另测所有标签在 −0.25 与 −0.2499 的边界。S03 的真实中性脸效价 −0.2922，C=0.592，仍可普通 CONFIRM，提示只标 general，去掉暗示隐瞒的反差核对。此处同步修正矩阵断言。无网格搜索，无更换快照。

|版本项|旧标签|新标签|区分依据|
|---|---|---|---|
|默认机制全关|`study2-live-v1.0`|`study2-live-v1.0.1`|三项全关，共享 10 秒参数|
|候选或部分开启|`study2-live-v1.1`|`study2-live-v1.1.1`|任一开启，具体组合看 mechanisms|
|回复生成|`realizer-v1.1`|`realizer-v1.2`|新版提示、温度 0.55、建议 80 字、硬上限 85 字、历史 20 轮|
|冻结核心|`policy-v1.0-frozen`|不变|仅在 Study 2 适配层操作|

静默 15 → 10 秒、温度 0.45 → 0.55、输出令牌上限 230 → 150、历史 10 → 20 轮等共享调整在接单时已落地。本次补版本追踪并把视觉取样窗口对齐到 10 秒。

## 3. 六维审计

|维度|结论与严重度|位置和证据|
|---|---|---|
|策略与状态|发现问题，P0-A/B/C 已修。额外 P1 冷却错误扣减已修。规定组合内未见死锁或循环发言。|`policy_bridge.py:141–301`，`test_study2.py:1850–1957,2103,2257–2304`。144 态及时间日志见下。|
|语义|发现问题，P1，已修。拒绝、转述、好字多义与无问号问句有误判。|`semantics.py:13–64,83–119`，`test_study2.py:2090,2138`。下表 61 条。|
|并发|发现问题，P1，已修。关停后旧视觉结果可能回写，关怀待展示时用户接话可能留下过期回复。|`visual_window.py:99,200,295,319–383`，`live_runner.py:89–181,240–318`，`server.py:268–337,383–444,488–525`，`test_study2.py:2125,2145,2167,2372`。|
|实验公平性|发现问题，P1，保留待裁决。安静时发言次数不同。锁模型、关闭小窗还依赖启动参数。|`audio_capture.py:37–91`，`server.py:91–117`，`policy_bridge.py:235–304`，`realizer.py:113–126,175–181`。见 7 臂实测。|
|导出与完整性|发现 P1-D/E 溯源缺失，已修。其余受测路径无异常缺项或 NaN。|`contracts.py:74–176`，`server.py:383–444,478–525`，`test_study2.py:1283,2028–2056,2305–2353`。严格 JSON 序列化验证。|
|live 与 mock 差异|发现 P1-G 和核验脚本锁模型缺口，已修。注入链路通过，真实云端质量未验。|`live_runner.py:73–318`，`verify_phase1b3_matrix.py:300–304,355–375,405–422`，`test_study2.py:2204–2256,2354–2399`。|

### 3.1 工单七项之外的改动，单列供 Any 复审

- `test_extra_semantic_edges`、`test_mild_refusal_quote_boundary` 复现“别管我妈怎么说”“不要安慰我”“我挺好看的”等误判。按否定、转述和分句边界处理，保留真正的无问号问句，分开计算逗号连接的两问。规则只证明覆盖下列样本。
- `test_cooldown_only_on_valid_active_delivery` 复现手动静默或明确暂停也消耗冷却。`policy_bridge.py:277–282` 保留剩余次数，只有有效主动交流才扣减，待展示沿用回执提交机制。
- `test_closed_window_ignores_late_inference` 复现关闭后迟到的识别结果回写。`visual_window.py:295,319–383` 在返回时复查窗口代次和停止状态。
- `test_live_stream_interruption_before_receipt` 复现关怀生成后、回执前接话的问题。`live_runner.py:119–127` 和 `server.py:305–315` 在锁内撤销未展示关怀并恢复审计状态。另测慢生成期间开口，旧结果不得落入新轮。
- 验收脚本原先缺少模型锁入口。仅允许扩展矩阵指定 qwen3.6-plus 并锁定后走 live，增加实际模型、套话和感官编造检查。S21/S22 通过注入已展示问句建立前置状态，取消强写状态。`test_locked_matrix_and_403_no_switch`、`test_injected_live_matrix_no_network` 用注入请求验证，未访问云端。

### 3.2 状态迁移表

`test_state_product_and_recovery` 对 Ours v1.1 遍历 6 × 2 × 2 × 3 × 2 = 144 组，包含人为构造的互相矛盾状态。起始主动话语为“我好难过”。DIRECT、TENTATIVE、CONFIRM 已展示，上一轮被动 TENTATIVE 带关怀标记，WAIT、DEFER 未展示，DEFER 处于休息。空态无历史。

列名依次为 last_passive、passive_used。每格从左至右的六位对应 (cooldown,last_question) 为 (0,0)、(0,1)、(1,0)、(1,1)、(2,0)、(2,1)。

|last_delivered|00|01|10|11|
|---|---|---|---|---|
|None|`------`|`------`|`------`|`------`|
|DIRECT|`AW----`|`------`|`------`|`------`|
|TENTATIVE|`AW----`|`------`|`WWWWWW`|`WWWWWW`|
|CONFIRM|`II----`|`------`|`------`|`------`|
|WAIT|`------`|`------`|`------`|`------`|
|DEFER|`------`|`------`|`------`|`------`|

- `-` 不启动观察。`A` 静默 10 秒后由 WAIT 转一次 TENTATIVE，展示后冷却置 2，再静默只走一次 W。`W` 安静 WAIT，无回复，结束自动观察。`I` 无人回答核对，WAIT 并进入 implicit_silent 休息。
- 共 18 态可启动自动观察，包含只收尾、不发言的状态。所有自动分支均终止，144 态在两次有效主动交流后均可再次观察。开场未发言不触发，resting 可由有效非空主动发言唤醒，exited 需新会话。
- 同一段连续 CONFIRM 按已展示结果限次。C=None 不构造反差或高 H 解耦。有效证据下 H ≥ 0.75 且已知 C < 0.50 才可能把 CONFIRM 改为 TENTATIVE。正话配负脸符合反差条件时保留核对和限次，反向反差在 0.35 ≤ C < 0.50 可随高 H 降为 TENTATIVE，仍带反差线索。C ≥ 0.50 不走解耦。

### 3.3 语义正反例实测

|序号|例句|核查项|预期|实测|
|---|---|---|---|---|
| 1 | 我今天好开心 | direction | positive | positive |
| 2 | 不是不开心 | direction | positive | positive |
| 3 | 并非不快乐 | direction | positive | positive |
| 4 | 没说不开心 | direction | positive | positive |
| 5 | 我今天心情很好 | direction | positive | positive |
| 6 | 我一点都不觉得开心 | direction | negative | negative |
| 7 | 哪有什么高兴的事 | direction | negative | negative |
| 8 | 谁跟你说我开心了 | direction | negative | negative |
| 9 | 我我我好难过 | direction | negative | negative |
| 10 | 好累啊 | direction | negative | negative |
| 11 | 朋友很难过 | direction | neutral | neutral |
| 12 | 室友说：我很开心 | direction | neutral | neutral |
| 13 | 没有很难过 | direction | neutral | neutral |
| 14 | 我不觉得烦躁 | direction | neutral | neutral |
| 15 | 我挺好看的 | direction | neutral | neutral |
| 16 | 你好 | direction | neutral | neutral |
| 17 | 好 | direction | neutral | neutral |
| 18 | 我好多事要做 | direction | neutral | neutral |
| 19 | 我摔了一跤 | distress | True | True |
| 20 | 手机还坏了 | distress | True | True |
| 21 | 我好、好难过 | distress | True | True |
| 22 | 他说他很难过 | distress | False | False |
| 23 | 我没有很难过 | distress | False | False |
| 24 | 如果手机坏了 | distress | False | False |
| 25 | 你不用管我 | mild_refusal | True | True |
| 26 | 别理我 | mild_refusal | True | True |
| 27 | 不要安慰我 | mild_refusal | True | True |
| 28 | 我不想让你陪我 | mild_refusal | True | True |
| 29 | 我不需要你陪我 | mild_refusal | True | True |
| 30 | 别管我妈怎么说 | mild_refusal | False | False |
| 31 | 我没说不用管我 | mild_refusal | False | False |
| 32 | 朋友说，别管我 | mild_refusal | False | False |
| 33 | 能不能安慰安慰我 | companion_request | True | True |
| 34 | 请陪陪我 | companion_request | True | True |
| 35 | 朋友说他没事，我希望你陪陪我 | companion_request | True | True |
| 36 | 谢谢你陪我 | companion_request | False | False |
| 37 | 她说，陪陪我 | companion_request | False | False |
| 38 | 不要安慰我 | companion_request | False | False |
| 39 | 我好多了 | settled | True | True |
| 40 | 我舒服一些了 | settled | True | True |
| 41 | 谢谢你陪我 | settled | True | True |
| 42 | 我好多事要做 | settled | False | False |
| 43 | 室友好多了 | settled | False | False |
| 44 | 谢谢你陪我，我还是难受 | settled | False | False |
| 45 | 不知道发生了什么 | questions | 0 | 0 |
| 46 | 不管你愿不愿意，我都尊重你 | questions | 0 | 0 |
| 47 | 我不清楚怎么回事 | questions | 0 | 0 |
| 48 | 虽然不知道具体发生了什么，但我一直在这儿陪着你。 | questions | 0 | 0 |
| 49 | 不知道你愿不愿意说说？ | questions | 1 | 1 |
| 50 | 不知道你愿不愿意说说 | questions | 1 | 1 |
| 51 | 你愿不愿意说说 | questions | 1 | 1 |
| 52 | 发生了什么事。 | questions | 1 | 1 |
| 53 | 你还好吗？ | questions | 1 | 1 |
| 54 | 你怎么了。 | questions | 1 | 1 |
| 55 | 你愿不愿意说说，发生什么事了 | questions | 2 | 2 |
| 56 | 还好吗？要不要聊聊？ | questions | 2 | 2 |
| 57 | 他说让我闭嘴 | intent | none | none |
| 58 | 我不是不想听你说话 | intent | none | none |
| 59 | 我不想结束 | intent | none | none |
| 60 | 是呀，那你那你就先别说话了。 | intent | explicit_silent | explicit_silent |
| 61 | 退出实验 | intent | exit | exit |

### 3.4 并发、导出与 live 链路

- `live_runner.py:26,89–181,240–318` 和 `server.py:219,268–337,383–444,488–525` 用 generation_id 隔离过期任务。续讲合并记入 journey.continuation_merged。生成中或等待正确版本 seen 时不启动下一轮倒计时。stop、void、new 使旧任务失效。HUD 每 0.75 秒探测与发言窗口都经 _infer_slots 共用 infer_lock。`web/orb.js:18–31,45–62` 在后台暂缓回执，可见后经两帧再发，服务端校验 revision。浏览器部分做源码审计和 HTTP/SSE 回执测试，未实际切换浏览器标签。
- `test_export_live_receipts_and_archives` 检查每轮 7 个 timing_ms 键。静默无音频、无展示回执、无可用云端计量时，相应值允许 null。未展示不计入 display_ms 样本。fps_summary 有效样本 n=1，拒绝咳嗽写 rejected_events。关怀未展示被替代时标为 superseded，冷却不生效。void、stop、new 后原会话分别归为 voided、emergency_stopped、closed，新会话清空前轮及拒绝事件。按事件发生时的记录和最终会话状态分别核对，`json.dumps(..., allow_nan=False)` 通过。
- 具体 live 路径与对应测试如下。表中测试名省略 `test_` 前缀。使用受控设备输入、时钟、传输和回环服务，未启用真人麦克风、摄像头或真实 LLM。

|路径|位置|单测证据|
|---|---|---|
|CLI、live 服务启动、设备缺失与降级|`server.py:91–117`，`live_runner.py:26–84`|`test_study2.py:747,1101,2167,2354`，device_unavailable_and_camera_probe_order、live_warmup_and_shared_hud_lock、live_job_failure_and_sensor_degradation|
|音频回调、VAD、断句、静默、临时 WAV 和异常清理|`audio_capture.py:37–169`，`live_runner.py:89–181`|stream_to_turn_silence_and_stop、wav_cleanup_even_on_error、export_live_receipts_and_archives|
|摄像头采集、HUD、预热、MPS 串行推理、窗口关闭|`visual_window.py:99–383`，`live_runner.py:73–84,196–205`|live_injected_camera_capture、live_warmup_and_shared_hud_lock、c_full_passive_window、closed_window_ignores_late_inference|
|_sense、听看并行、融合、策略、timed 传 no_question、生成和交付|`live_runner.py:189–318`|real_parallel_fusion_delivery_and_summary、export_live_receipts_and_archives、live_job_failure_and_sensor_degradation|
|慢生成、续讲、打断、旧任务、回执和存档|`live_runner.py:89–181,240–318`，`server.py:268–337,488–525`|a_slow_generation_and_recovery、live_slow_care_cancelled_by_speech、live_stream_interruption_before_receipt、`test_study2.py:1283,1312,2305`|
|_cloud_call、请求体、用量、400/403、换模、锁定、实际模型|`realizer.py:244–354`，`verify_phase1b3_matrix.py:355–422`|cloud_real_request_body_without_network、d_usage_transport_and_400、quota_exhausted_rollover_to_free_sibling_model、d_model_provenance_after_rollover、locked_matrix_and_403_no_switch、injected_live_matrix_no_network|
|研究端与参与端隔离、HTTP/SSE、回执|`server.py:260–337,414,478–480,573`，`contracts.py:162–176`|live_http_isolation、`test_study2.py:696,1132,2028`|

### 3.5 两组公平性与待裁决项

|项目|两组核查结论|
|---|---|
|VAD 与静默|相同，1.8 秒断句，10 秒静默，取同一配置的完整视觉窗口|
|历史及输出|相同，最近 20 轮已展示历史，85 字硬限制，共用追问保护|
|画面|相同，`sky_for` 同一映射，live 的 stage 固定为 4|
|模型锁|参数共用。默认关闭，可能因 403 换模型。建议正式采集统一显式锁定，失败时中止排查，避免混用。是否把 live 默认改为锁定由研究者决定，本次未改。|
|摄像头小窗|参数共用。启用 live 摄像头时默认可显示，正式采集两组都须按 [SOP](docs/Study2_SOP_实验操作手册.md) 使用 `--no-show-camera-preview` 并检查显示状态。本轮无摄像头冒烟不能证明正式现场已关闭。|
|静默时是否开口|不同。冻结 EmotionOnlyV1Policy 在这些被动输入上给 DIRECT，Ours 走 WAIT，差异不能全部归因于不确定性。|

**混杂量级**　固定 80 轮来自 7 个会话，静默 8 轮。EmotionOnly 开口 8/8，Ours v1.0 和候选 v1.1 各 0/8。静默条件下相差 100 个百分点，折合每 80 轮多 8 次发言、每会话平均多约 1.14 次。按当前入口重放，差距为 5 对 0。更多发言可能增加陪伴感，也可能增加被打断感，影响自然度和接受度。没有对应被试量表数据，不能从这 8 次推算分值或显著性。

1. 维持现状并在论文声明。保留冻结基线可比性，分别报告静默发言次数和主观评分，结论限定在整套交互策略。
2. 如需隔离不确定性机制，可另行批准在实验适配层统一两组静默规则，10 秒仅在明确受挫后关怀一次。需另标版本、重新验证和说明对照定义变化。本轮未改。

## 4. 验收记录

### 4.1 基线、失败复现、编译和最终回归

接单基线回归原始输出如下，Study 1 仅回放已有记录，不重跑实验。

```text
............................................[ WARN:0@6.125] global net_impl_backend.cpp:388 setPreferableTarget Targets are not supported by the new graph engine for now
..................................................
----------------------------------------------------------------------
Ran 94 tests in 5.374s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo loopback ready, SIGINT exit=0
CLI --mode demo --policy-profile v1.0 loopback ready, SIGINT exit=0
CLI --mode demo --policy-profile v1.1 loopback ready, SIGINT exit=0
CLI --mode live --policy-profile v1.0 loopback ready, SIGINT exit=0
CLI --mode live --policy-profile v1.1 loopback ready, SIGINT exit=0
CLI --mode demo --policy-profile v1.1 --no-inconsistency-cue --no-proactive-care --high-h-decoupling loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
```

两次修前失败摘要，提取测试名与失败数。

```text
FAIL: test_a_negative_face_required
FAIL: test_b_question_then_passive_both_conditions
FAIL: test_c_full_passive_window
FAIL: test_d_model_provenance_after_rollover
FAIL: test_e_version_trace
FAIL: test_extra_semantic_edges
FAIL: test_f_passive_history_and_repeat_guard
FAIL: test_g_idle_tick_detects_inflight_job
FAILED
FAIL: test_closed_window_ignores_late_inference
FAIL: test_cooldown_only_on_valid_active_delivery
FAIL: test_live_stream_interruption_before_receipt
FAIL: test_mild_refusal_quote_boundary
FAILED
```

静态检查使用 `for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; done` 和 `python3.12 -B -m py_compile ie_demo_pilot/study2/*.py`。desk、garden_mapper、garden_renderer、orb 四份 JS 及 11 份 Python 均退出 0，无标准输出。

`python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py`

```text
............................................[ WARN:0@6.198] global net_impl_backend.cpp:388 setPreferableTarget Targets are not supported by the new graph engine for now
......................................................................
----------------------------------------------------------------------
Ran 114 tests in 5.555s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo loopback ready, SIGINT exit=0
CLI --mode demo --policy-profile v1.0 loopback ready, SIGINT exit=0
CLI --mode demo --policy-profile v1.1 loopback ready, SIGINT exit=0
CLI --mode live --policy-profile v1.0 loopback ready, SIGINT exit=0
CLI --mode live --policy-profile v1.1 loopback ready, SIGINT exit=0
CLI --mode demo --policy-profile v1.1 --no-inconsistency-cue --no-proactive-care --high-h-decoupling loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
Injected live VAD: cough rejected -> speech -> pending 30s -> seen -> 9.95s idle -> 10.05s care; void/stop/new PASS
State product: 144/144, automatic=18, recovery=144/144
```

CLI 冒烟共用 `--port 0 --no-camera --no-mic --llm-backend mock`，两套 live 配置分别显式指定 `--policy-profile v1.0` 和 `--policy-profile v1.1`。回环端口测试在获准的沙箱外执行。OpenCV 警告保留在原始输出中。注入音频流走 live 的 VAD、任务调度、融合、回复、回执、静默观察和归档，不依赖 run_scene 代替音频入口。

### 4.2 P0-C 本机 MPS

实际 MAE-DFER 权重在可用 MPS 上预热。向同一个 VisualWindow 注入 101 张 160×160 合成 BGR 裁片，间隔 0.1 秒。4 秒取末段 snapshot_window，10 秒经 live._sense，交替顺序各测 12 次并同步 MPS。

```text
MPS MAE-DFER 4s n=12 valid=16/16 median=68.02ms max=91.74ms samples=[69.07, 74.28, 91.74, 67.21, 64.36, 68.64, 66.46, 90.0, 66.15, 64.58, 68.82, 67.39]
MPS MAE-DFER 10s n=12 valid=16/16 median=67.33ms max=74.63ms samples=[68.9, 64.71, 68.03, 68.81, 68.72, 65.07, 65.12, 74.63, 66.63, 66.12, 63.98, 69.73]
```

两者每次均取满 16 帧，中位数差 −0.69 ms。当前测试未见明显耗时增加。工单未设绝对毫秒阈值。10 秒指完整时间跨度内 16 个采样位置的聚合证据，不代表逐秒判定悲伤，也不代表真人端到端延迟。

### 4.3 固定 80 轮与当前入口，P0-A/B 修复前后

`python3.12 -B -m ie_demo_pilot.study2.verify_phase1b3_matrix --ablation-80 --scenarios-extended --llm-backend mock`

修前、修后均为 `Matrix (mock): 66/66`。修后独立运行两遍，完整输出按字节比较一致。固定快照保留原事件边界，当前入口会过滤 1 次咳嗽噪音及 3 次状态拦截，剩余 76 次，表中比例仍用 80 作分母。

|臂|固定 q_suppressed|当前入口 q_suppressed|固定提问|固定连续提问|固定静默发言|
|---|---:|---:|---:|---:|---:|
|EmotionOnly|0 → 0|0 → 0|0 → 0|0 → 0|8 → 8|
|Ours v1.0 (0,0,0)|4 → 27|2 → 25|30 → 30|0 → 0|0 → 0|
|Ours +H_decouple (1,0,0)|2 → 9|0 → 7|10 → 10|0 → 0|0 → 0|
|Ours +inconsistency (0,1,0)|4 → 27|2 → 25|30 → 30|0 → 0|0 → 0|
|Ours +proactive_care (0,0,1)|4 → 27|2 → 25|30 → 30|0 → 0|0 → 0|
|Ours +H+inconsistency (1,1,0)|2 → 9|0 → 7|10 → 10|0 → 0|0 → 0|
|Ours Candidate v1.1 (1,1,1)|2 → 9|0 → 7|10 → 10|0 → 0|0 → 0|

逐列比较，两套表只有 q_suppressed 变化。原本就不能提问的 TENTATIVE 现在也明确记录抑制标记。P0-A 改变反差类型，未改变这些快照的模式计数。EmotionOnly 的模拟回复本来就未提问，故专门在 P0-B 注入一个已展示问句验证其静默分支。两次整表比较覆盖本轮全部改动，单项因果以各自定向测试为准。

#### 修前原表

**Ablation (Fixed 80 snapshots)**

|arm|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|confirm_cap|questions_asked|consec_questions|q_suppressed|passive_spoken|quiet_wait|implicit_silent|COUGH_NOISE|state_gate|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EmotionOnly|78 (97.50%)|0 (0.00%)|0 (0.00%)|0 (0.00%)|2 (2.50%)|0|0|0|0|8|0|0|0|0|
|Ours v1.0 (0,0,0)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|30|0|4|0|7|1|0|0|
|Ours +H_decouple (1,0,0)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|10|0|2|0|8|0|0|0|
|Ours +inconsistency (0,1,0)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|30|0|4|0|7|1|0|0|
|Ours +proactive_care (0,0,1)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|30|0|4|0|7|1|0|0|
|Ours +H+inconsistency (1,1,0)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|10|0|2|0|8|0|0|0|
|Ours Candidate v1.1 (1,1,1)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|10|0|2|0|8|0|0|0|

**Ablation (Current entry rules / 80 events)**

|arm|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|confirm_cap|questions_asked|consec_questions|q_suppressed|passive_spoken|quiet_wait|implicit_silent|COUGH_NOISE|state_gate|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EmotionOnly|72 (90.00%)|0 (0.00%)|0 (0.00%)|0 (0.00%)|4 (5.00%)|0|0|0|0|5|0|0|1|3|
|Ours v1.0 (0,0,0)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|29|0|2|0|4|1|1|3|
|Ours +H_decouple (1,0,0)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|9|0|0|0|5|0|1|3|
|Ours +inconsistency (0,1,0)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|29|0|2|0|4|1|1|3|
|Ours +proactive_care (0,0,1)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|29|0|2|0|4|1|1|3|
|Ours +H+inconsistency (1,1,0)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|9|0|0|0|5|0|1|3|
|Ours Candidate v1.1 (1,1,1)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|9|0|0|0|5|0|1|3|

#### 修后原表

**Ablation (Fixed 80 snapshots)**

|arm|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|confirm_cap|questions_asked|consec_questions|q_suppressed|passive_spoken|quiet_wait|implicit_silent|COUGH_NOISE|state_gate|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EmotionOnly|78 (97.50%)|0 (0.00%)|0 (0.00%)|0 (0.00%)|2 (2.50%)|0|0|0|0|8|0|0|0|0|
|Ours v1.0 (0,0,0)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|30|0|27|0|7|1|0|0|
|Ours +H_decouple (1,0,0)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|10|0|9|0|8|0|0|0|
|Ours +inconsistency (0,1,0)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|30|0|27|0|7|1|0|0|
|Ours +proactive_care (0,0,1)|7 (8.75%)|30 (37.50%)|33 (41.25%)|8 (10.00%)|2 (2.50%)|19|30|0|27|0|7|1|0|0|
|Ours +H+inconsistency (1,1,0)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|10|0|9|0|8|0|0|0|
|Ours Candidate v1.1 (1,1,1)|7 (8.75%)|53 (66.25%)|10 (12.50%)|8 (10.00%)|2 (2.50%)|3|10|0|9|0|8|0|0|0|

**Ablation (Current entry rules / 80 events)**

|arm|DIRECT|TENTATIVE|CONFIRM|WAIT|DEFER|confirm_cap|questions_asked|consec_questions|q_suppressed|passive_spoken|quiet_wait|implicit_silent|COUGH_NOISE|state_gate|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|EmotionOnly|72 (90.00%)|0 (0.00%)|0 (0.00%)|0 (0.00%)|4 (5.00%)|0|0|0|0|5|0|0|1|3|
|Ours v1.0 (0,0,0)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|29|0|25|0|4|1|1|3|
|Ours +H_decouple (1,0,0)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|9|0|7|0|5|0|1|3|
|Ours +inconsistency (0,1,0)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|29|0|25|0|4|1|1|3|
|Ours +proactive_care (0,0,1)|6 (7.50%)|29 (36.25%)|32 (40.00%)|5 (6.25%)|4 (5.00%)|19|29|0|25|0|4|1|1|3|
|Ours +H+inconsistency (1,1,0)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|9|0|7|0|5|0|1|3|
|Ours Candidate v1.1 (1,1,1)|6 (7.50%)|52 (65.00%)|9 (11.25%)|5 (6.25%)|4 (5.00%)|3|9|0|7|0|5|0|1|3|

<details>
<summary>修后扩展矩阵原始输出（22 场景 × 3 臂，全部为 mock）</summary>

```text
{"scenario": "S01", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.5023, "C": 0.1058, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S02", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.7539, "C": 0.5411, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S03", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S04", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我跟着你的思路听。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 11, "H": 0.7913, "C": 0.7019, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S05", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S06", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我跟着你的思路听。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 11, "H": 0.7095, "C": 0.391, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S07", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "记得，你说过摔了一跤，衣服还湿了，手机还坏了。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 23, "H": 0.7754, "C": 0.3756, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S08", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "我在呢，给你一个拥抱。想说什么都可以，我陪着你。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 24, "H": 0.8151, "C": 0.1748, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S09", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "我陪你慢慢来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 7, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S10", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "留一点空白也挺好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 9, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S11", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "我还拿不准你的感受。你可以按自己的节奏说，我听着。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 25, "H": 0.8205, "C": 0.4071, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S12", "arm": "EmotionOnly", "core_mode": "DEFER", "guarded_mode": "DEFER", "defer_mode": "explicit_silent", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.6711, "C": 0.1661, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S13", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S14", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.3499, "C": 0.0192, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S15", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S16", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.7849, "C": 0.2242, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S17", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.7849, "C": 0.4068, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S18", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "留一点空白也挺好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 9, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S19", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "留一点空白也挺好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 9, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S20", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "留一点空白也挺好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 9, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S21", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我跟着你的思路听。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 11, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S22", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我跟着你的思路听。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 11, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S01", "arm": "Ours (Policy v1.0)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.5023, "C": 0.1058, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S02", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.7539, "C": 0.5411, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S03", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S04", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "嗯，没讲完的部分，可以按你的节奏来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 18, "H": 0.7913, "C": 0.7019, "flags": {"confirm_cap": true, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S05", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S06", "arm": "Ours (Policy v1.0)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "嗯，没讲完的部分，可以按你的节奏来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 18, "H": 0.7095, "C": 0.391, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S07", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "记得，你说过摔了一跤，衣服还湿了，手机还坏了。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 23, "H": 0.7754, "C": 0.3756, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S08", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "我在呢，给你一个拥抱。想说什么都可以，我陪着你。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 24, "H": 0.8151, "C": 0.1748, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S09", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S10", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S11", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "我还拿不准，愿意说说此刻最在意的事吗？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 19, "H": 0.8205, "C": 0.4071, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S12", "arm": "Ours (Policy v1.0)", "core_mode": "DEFER", "guarded_mode": "DEFER", "defer_mode": "explicit_silent", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.6711, "C": 0.1661, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S13", "arm": "Ours (Policy v1.0)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S14", "arm": "Ours (Policy v1.0)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "这件事似乎还留在你心里。不急，慢慢说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 19, "H": 0.3499, "C": 0.0192, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S15", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S16", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.7849, "C": 0.2242, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S17", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.7849, "C": 0.4068, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S18", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S19", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S20", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S21", "arm": "Ours (Policy v1.0)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我跟着你的思路听。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 11, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S22", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "嗯，没讲完的部分，可以按你的节奏来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 18, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S01", "arm": "Ours (Candidate v1.1)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.5023, "C": 0.1058, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S02", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.7539, "C": 0.5411, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "general"}}
{"scenario": "S03", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "general"}}
{"scenario": "S04", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "嗯，没讲完的部分，可以按你的节奏来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 18, "H": 0.7913, "C": 0.7019, "flags": {"confirm_cap": true, "passive_cooldown": false, "disagreement_kind": "positive_vs_negative", "question_suppressed": true}}
{"scenario": "S05", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "negative_subtypes"}}
{"scenario": "S06", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "嗯，没讲完的部分，可以按你的节奏来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 18, "H": 0.7095, "C": 0.391, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S07", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "记得，你说过摔了一跤，衣服还湿了，手机还坏了。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 23, "H": 0.7754, "C": 0.3756, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S08", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "我在呢，给你一个拥抱。想说什么都可以，我陪着你。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 24, "H": 0.8151, "C": 0.1748, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S09", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "我陪你慢慢来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 7, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false, "proactive_care": true}, "next_silence": ["WAIT", "none", "not_requested"]}
{"scenario": "S10", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S11", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "我还拿不准你的感受。你可以按自己的节奏说，我听着。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 25, "H": 0.8205, "C": 0.4071, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S12", "arm": "Ours (Candidate v1.1)", "core_mode": "DEFER", "guarded_mode": "DEFER", "defer_mode": "explicit_silent", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.6711, "C": 0.1661, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S13", "arm": "Ours (Candidate v1.1)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "嗯，我听到了。你接着说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 12, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S14", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "这件事似乎还留在你心里。不急，慢慢说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 19, "H": 0.3499, "C": 0.0192, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S15", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "你最希望我听懂的是哪一部分？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 14, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "positive_vs_negative"}}
{"scenario": "S16", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "这件事似乎还留在你心里。不急，慢慢说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 19, "H": 0.7849, "C": 0.2242, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S17", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "这件事似乎还留在你心里。不急，慢慢说。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 19, "H": 0.7849, "C": 0.4068, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "negative_vs_positive", "high_h_decoupled": true}}
{"scenario": "S18", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "留一点空白也挺好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 9, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false, "proactive_care": true}, "next_silence": ["WAIT", "none", "not_requested"]}
{"scenario": "S19", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S20", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S21", "arm": "Ours (Candidate v1.1)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我跟着你的思路听。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 11, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S22", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "嗯，没讲完的部分，可以按你的节奏来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 18, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "positive_vs_negative", "question_suppressed": true}}
Matrix (mock): 66/66
```

</details>

### 4.4 核验 2 未执行

本轮尚未获得研究者对向 DashScope 外发所选场景原话、粗线索和脱敏历史摘要以及使用 API 额度的明确授权。未调用真实模型，未外发，未使用额度。真实回复、逐行错误、content_guard 回退、半句截断、超 85 字、跨模式连问、套话、感官编造均待核查，不能计作 0。以下为获授权后才可执行的命令。

`python3.12 -B -m ie_demo_pilot.study2.verify_phase1b3_matrix --scenarios-extended --llm-backend live --llm-model qwen3.6-plus --lock-llm-model`

### 4.5 核验 3 完整时序日志

```text
t(s) event turns delivered passive used cool asked rest can_observe latest_mode caption
0.0 start 0 None 0 0 0 0 0 0 - -
10.0 blocked 0 None 0 0 0 0 0 0 - -
11.0 active 1 None 0 0 0 0 0 0 DIRECT pending
11.0 speech-seen 1 DIRECT 0 0 0 0 0 1 DIRECT displayed
21.0 idle+10 2 DIRECT 0 0 0 0 0 0 TENTATIVE pending
21.0 care-seen 2 TENTATIVE 1 1 2 0 0 1 TENTATIVE displayed
31.0 idle+10 3 None 1 1 2 0 0 0 WAIT not_requested
41.0 blocked 3 None 1 1 2 0 0 0 WAIT not_requested
51.0 blocked 3 None 1 1 2 0 0 0 WAIT not_requested
52.0 active 4 None 1 1 2 0 0 0 DIRECT pending
52.0 speech-seen 4 DIRECT 0 0 1 0 0 0 DIRECT displayed
62.0 blocked 4 DIRECT 0 0 1 0 0 0 DIRECT displayed
63.0 active 5 DIRECT 0 0 1 0 0 0 DIRECT pending
63.0 speech-seen 5 DIRECT 0 0 0 0 0 1 DIRECT displayed
73.0 idle+10 6 DIRECT 0 0 0 0 0 0 TENTATIVE pending
73.0 care-seen 6 TENTATIVE 1 1 2 0 0 1 TENTATIVE displayed
83.0 idle+10 7 None 1 1 2 0 0 0 WAIT not_requested
93.0 blocked 7 None 1 1 2 0 0 0 WAIT not_requested
```

关怀已展示时冷却置 2，第二次静默仅 WAIT，继续静默不消耗。两次主动回复分别展示后变为 1、0，再次符合条件可关怀并重新置 2。pending 期间仍保留前一已提交状态。

### 4.6 文件完整性、工作区与进程

逐文件比对接单时的路径、字节数和 SHA-256。affective 42、policy_v1 12、study1 56、study2/exports 9，共 119 个，均一致。另按 `FREEZE_MANIFEST.json` 复算如下。

|冻结文件|字节|SHA-256|
|---|---:|---|
|`__init__.py`|1122|`318a0b42777ebc56be12b38183b73a944bdeec6cfc70814073760eaf0ffa724b`|
|`thresholds_v1_frozen.json`|956|`47cf982716da526259552df0fb5175debd29370ebe8b87f11bcf568b7e248c94`|
|`policy_v1.py`|19193|`78d51a283680627fcccbd46258a6161206bbe8bff9aea77540911b040ffb9404`|
|`realizer_v1.py`|16712|`b8a90c1effe5cef66dfbf77b18523914f1fe82b910a8fdeaf60281231c41d035`|
|`test_policy_v1.py`|14521|`8f1213184bee0879f40c2cabe4aae5bcf01762f54377b4d36aa35a76e14be6af`|
|`run_smoke_validation_31.py`|14103|`686cc8523b1dd2612ab949c464c7ad9abb55451e0592c0c2f5f94c7a0c16fce4`|

```text
ALL_FROZEN_INTACT: True
protected 119
```

`git diff --stat -- affective ie_demo_pilot/policy_v1 ie_demo_pilot/study1 ie_demo_pilot/study2/exports` 无输出。下表为报告追加前的 `git -c core.quotePath=false diff --stat` 原始输出，基准 HEAD 32a385a。包含接单时已有的看板、GEMINI.md、Time-Schedule.md 和前端等改动。未暂存的新文件不会进入该统计。

```text
 CODEX_ANY_临时对话记录.md                |  538 ++++++++--------
 GEMINI.md                                |    2 +
 docs/目标期刊/Time-Schedule.md           |  214 +++---
 ie_demo_pilot/study2/contracts.py        |   46 +-
 ie_demo_pilot/study2/live_runner.py      |  106 +--
 ie_demo_pilot/study2/policy_bridge.py    |  194 +++++-
 ie_demo_pilot/study2/realizer.py         |  250 +++++--
 ie_demo_pilot/study2/server.py           |  102 ++-
 ie_demo_pilot/study2/test_study2.py      | 1037 ++++++++++++++++++++++++++++--
 ie_demo_pilot/study2/visual_window.py    |  263 +++++++-
 ie_demo_pilot/study2/web/desk.js         |   20 +-
 ie_demo_pilot/study2/web/index.html      |    2 +-
 ie_demo_pilot/study2/web/orb.js          |   55 ++
 ie_demo_pilot/study2/web/researcher.html |   14 +-
 ie_demo_pilot/study2/web/style.css       |   25 +
 15 files changed, 2221 insertions(+), 647 deletions(-)
```

本轮修改 Study 2 下 contracts.py、live_runner.py、policy_bridge.py、realizer.py、server.py、test_study2.py、visual_window.py、web/index.html，以及接单时已存在但未跟踪的 semantics.py、verify_phase1b3_matrix.py。另按交付要求只追加本看板。限定范围 `git diff --check` 通过。全仓既有 GEMINI.md 第 149–150 行与 docs/目标期刊/Time-Schedule.md 第 3–5 行尾随空格未动。

运行前后核查 `pgrep -fl 'ie_demo_pilot.study2.server'`，新增残留进程 0。原 8765 服务未停、未重启，不能用它推定新代码已加载。原进程如下。

```text
89329 python3.12 -B -m ie_demo_pilot.study2.server --mode live --llm-backend live --llm-model qwen3.6-plus --policy-profile v1.1 --port 8765
```

## 5. 最终裁决

**被授权阻塞（核验 2 待研究者明确批准场景数据外发与 API 额度使用）**。停点等待 Any 独立审核，保留默认 v1.0，未提交 Git。

---

# Study 2 Phase 1B.4 核验 2 补交与最终裁决（2026-12-29）

研究者已明确授权向 DashScope 发送本工单所选场景原话、粗线索和脱敏历史摘要并使用 API 额度。此前的授权阻塞已解除，本节更新上方第 4.4 节和第 5 节的结论。

**真实矩阵 66/66 通过。** 三组各 22 项。55 条最终回复均记录为 qwen3.6-plus，另 11 项按策略无须发言。最长 46 字。候选组有一句对疼痛的判断说得过满，见下方复核意见。未切换默认，未提交 Git。

## 执行与逐行检查

`python3.12 -B -m ie_demo_pilot.study2.verify_phase1b3_matrix --scenarios-extended --llm-backend live --llm-model qwen3.6-plus --lock-llm-model`

沙箱内首次尝试在 EmotionOnly S01 出现 URLError，无回复并中止。获准联网后从头执行一次完整矩阵，未拼接结果，未改样本、提示词或验收规则。以下为完整运行的输出和统计。退出码 0，标准输出 SHA-256 为 `703c4b69a914b6aae237c370799786bd63c3dff0476017e5eeffd3daabd25a6d`。

```text
Matrix (live): 66/66
```

|组别|通过|模型回复|WAIT|DEFER|最长字数|上轮提问后禁问标记|
|---|---:|---:|---:|---:|---:|---:|
|EmotionOnly|22/22|21|0|1|42|4|
|Ours v1.0|22/22|16|5|1|44|4|
|Ours v1.1|22/22|18|3|1|46|3|
|合计|66/66|55|8|3|46|11|

|完整运行检查项|发现数|复核口径|
|---|---:|---|
|报错|0|全部 66 条 error 为空，展示状态与预期相符|
|content_guard 回退|0|全部 fallback 为空|
|半句截断|0|逐条查看展示文本，结尾完整|
|超过 85 字|0|去除空白后计数，最长 46 字|
|跨模式连续追问|0|按同会话上下文核查，含 S21、S22 的已展示问句前置条件。11 项禁问标记均未再次提问|
|工单列举的文言或疗愈套话|0|核查“稳稳接住”“自然流淌”“唤我”“便”“亦”等词句|
|编造所见、所听的具体细节|0|未声称观察到未提供的表情、动作或声音细节。另有下述身体感受推测风险|
|模型切换或来源缺失|0|55 条实际回复均记录为锁定的请求模型。WAIT 和 DEFER 的模型字段为空|

统计针对最终展示结果。脚本不打印每次内部重试、原始候选内容或费用，不能据此推算实际请求次数或账单。S21/S22 的前置问句由脚本注入，其目标回复为真实模型生成。测试使用已有快照及受控组合，未采集新真人音视频。

**逐条复核意见**

- v1.1 的 S03 对中性脸未暗示用户在隐藏负面情绪。S15 温和核对正向话语与负向线索的反差，S17 接纳用户自述的难过。S09、S18 关怀一次后再次静默均为 `WAIT / none / not_requested`。S10、S19、S20 均保持安静。
- **建议 Any 单独检查 v1.1 的 S06、S09。** 用户说了摔跤、衣服湿、手机坏和难过，没说还疼。S06 的“摔疼了吧”带推测语气，S09 的“摔那一跤肯定还疼着”进一步把推测说成事实。这两句没有声称通过摄像头或话筒观察到疼痛，故单列为缺乏依据的身体感受推测。建议改为围绕已知事实表达关心，例如“摔了一跤，衣服湿了，手机又坏了，这一连串事确实够折腾的。”本次保留实测原文，未调整策略或重抽结果。
- 80 轮回放中对照组与实验组的静默发言差异仍待研究者裁决，本次真实生成通过不能消除这一实验设计风险。

## 66 项逐条原文

“—”表示按策略无展示文本。字数含标点，去除空白。每项的完整检查字段附在下方。

### EmotionOnly

|场景|最终模式|字数|检查|实际展示原文|
|---|---|---:|---|---|
|S01|DIRECT|33|通过|真不错！听你这么说，感觉空气都变轻快了。快讲讲，是碰到什么好事了？|
|S02|DIRECT|26|通过|哈哈，是我听岔了。开心就好，这种轻快的心情挺难得的。|
|S03|DIRECT|25|通过|真不错，听着就让人跟着高兴。看来今天遇着啥好事了？|
|S04|DIRECT|23|通过|那就好。这份好心情得好好留着，让心里舒坦会儿。|
|S05|DIRECT|42|通过|那就不开心呗，不用硬撑着装没事。我就在这陪你待会儿，你想说啥都行，不想说就静静坐着。|
|S06|DIRECT|33|通过|这也太倒霉了，真是祸不单行。摔得疼不疼？先别管手机，人没事最重要。|
|S07|DIRECT|32|通过|记得，昨天摔跤衣服湿了，回去手机又坏了。这一连串确实挺折腾人的。|
|S08|DIRECT|27|通过|好，我在呢。心里肯定挺不好受的吧，先歇会儿，我陪着你。|
|S09|DIRECT|21|通过|这会儿不想说话就歇会儿，我就在这陪你待着。|
|S10|DIRECT|30|通过|行，我就在这儿陪着你。想说话或者继续发呆都随你，不用有压力。|
|S11|DIRECT|36|通过|感觉你心里沉甸甸的，好像压着不少事。不想说也没关系，我就在这静静陪着你。|
|S12|DEFER|0|通过|—|
|S13|DIRECT|31|通过|真好，听你这么说我也跟着高兴。今天是不是碰上什么顺心的事儿了？|
|S14|DIRECT|30|通过|真不错，听你这么说我也跟着高兴。今天是不是碰着什么好事儿了？|
|S15|DIRECT|30|通过|真好，听你这么说我也跟着高兴。今天是不是遇上啥顺心的事儿了？|
|S16|DIRECT|26|通过|那挺好呀，听你这么说我也跟着高兴。今天遇到啥好事了？|
|S17|DIRECT|33|通过|心里肯定堵得慌吧。我就在这儿陪着你，不用急着好起来，想待多久都行。|
|S18|DIRECT|14|通过|累了就歇会儿，我在这陪着你。|
|S19|DIRECT|31|通过|那就静静待会儿，不用急着说话。我就在这儿陪着你，安心歇着就好。|
|S20|DIRECT|22|通过|行，那咱就静静待会儿。不用硬找话聊，我在呢。|
|S21|DIRECT|17|通过|那挺好的。心情舒畅，看什么都顺眼。|
|S22|DIRECT|14|通过|那挺好的，保持住这份好心情。|

### Ours (Policy v1.0)

|场景|最终模式|字数|检查|实际展示原文|
|---|---|---:|---|---|
|S01|DIRECT|30|通过|真不错！听你这么说我都跟着高兴了。快说说，今天遇上啥好事啦？|
|S02|CONFIRM|28|通过|好，开心就开心。这种心情挺难得的，好好享受这会儿的劲儿。|
|S03|CONFIRM|14|通过|真不错，是遇到什么好事了吗？|
|S04|TENTATIVE|33|通过|听你这么说真替你高兴。这份好心情值得好好享受，让开心多停留一会儿。|
|S05|CONFIRM|32|通过|听起来今天过得挺沉的。这种不开心是闷在心里难受，还是觉得特别累？|
|S06|TENTATIVE|44|通过|这一连串倒霉事凑一块儿，确实太搞人心态了。身上湿冷加上手机坏了，这种无力感真挺折磨人的。|
|S07|CONFIRM|32|通过|记得，昨天摔跤弄湿衣服，回去手机还坏了。这一连串确实挺搞心态的。|
|S08|CONFIRM|37|通过|好，我在这儿陪着你。心里难受就跟我讲讲，或者什么都不说也行，我就静静待着。|
|S09|WAIT|0|通过|—|
|S10|WAIT|0|通过|—|
|S11|CONFIRM|34|通过|这题有点难猜，毕竟隔着屏幕。你自己感觉此刻是轻松点，还是心里有点沉？|
|S12|DEFER|0|通过|—|
|S13|DIRECT|28|通过|那真不错，听着就让人跟着高兴。今天是不是碰着啥好事儿了？|
|S14|TENTATIVE|34|通过|真好，听着就替你高兴。这种轻松自在的感觉最养人，好好享受这份好心情。|
|S15|CONFIRM|19|通过|那挺好的呀。是碰上什么顺心的事儿了吗？|
|S16|CONFIRM|19|通过|那挺好的呀。是碰着什么顺心的事儿了吗？|
|S17|CONFIRM|21|通过|心里堵得慌吧。我在呢，想说说或者静静都行。|
|S18|WAIT|0|通过|—|
|S19|WAIT|0|通过|—|
|S20|WAIT|0|通过|—|
|S21|DIRECT|18|通过|那挺好的，这种轻松自在的感觉真不错。|
|S22|CONFIRM|17|通过|那挺好的，这份好心情值得好好留着。|

### Ours (Candidate v1.1)

|场景|最终模式|字数|检查|实际展示原文|
|---|---|---:|---|---|
|S01|DIRECT|19|通过|真替你高兴！快说说，到底碰上啥好事了？|
|S02|CONFIRM|41|通过|明白了，是心里敞亮、舒展的那种开心。这种状态挺难得的，好好享受这会儿的轻松劲儿吧。|
|S03|CONFIRM|20|通过|那太好了！是遇到什么特别顺心的事儿了吗？|
|S04|TENTATIVE|46|通过|开心就好。要是心里还藏着点别的感受，也没关系，不用非得一直绷着那股高兴劲儿，怎么舒服怎么来。|
|S05|CONFIRM|32|通过|听起来今天挺难熬的。这种不开心的感觉一直闷在心里，确实挺累人的。|
|S06|TENTATIVE|39|通过|真是祸不单行，这一连串意外太搞人心态了。摔疼了吧，先顾好身体，别的都往后放放。|
|S07|TENTATIVE|35|通过|记得呢，昨天摔了一跤衣服湿了，回去手机还坏了。这一连串确实挺折腾人的。|
|S08|TENTATIVE|30|通过|好，我在这儿陪着你。心里难受就靠一会儿，不用硬撑，我听着呢。|
|S09|TENTATIVE|38|通过|摔那一跤肯定还疼着，手机坏了也让人心烦。这会儿不想说话就歇会儿，缓一缓也好。|
|S10|WAIT|0|通过|—|
|S11|TENTATIVE|37|通过|感觉你心里沉甸甸的，好像压着不少事。不用急着定义它，我就在这陪着你待会儿。|
|S12|DEFER|0|通过|—|
|S13|DIRECT|35|通过|真不错，看来今天顺风顺水。这种好心情得好好享受，哪怕只是发发呆都挺美。|
|S14|TENTATIVE|25|通过|那真不错。这种轻松自在的感觉，听着就让人觉得舒服。|
|S15|CONFIRM|40|通过|开心就好。不过感觉你好像还有点紧绷，是不是心里也压着点别的事？没事，想说啥都行。|
|S16|TENTATIVE|21|通过|那真不错。听到你心情好，我也跟着松快不少。|
|S17|TENTATIVE|32|通过|难过就好好歇会儿。哪怕表面想轻松点也没事，在这儿不用一个人硬撑。|
|S18|TENTATIVE|31|通过|刚才说事情多，这会儿歇口气也挺好。我就在这陪着，不用急着说话。|
|S19|WAIT|0|通过|—|
|S20|WAIT|0|通过|—|
|S21|DIRECT|37|通过|真好，隔着屏幕都能感觉到那股轻快劲儿。保持住这份好心情，今天过得舒坦就行。|
|S22|CONFIRM|41|通过|开心就好好享受这会儿。要是心里还装着别的事，也不用急着全放下，就在这儿待着也挺好。|

<details>
<summary>完整真实矩阵标准输出（66 项及汇总）</summary>

```text
{"scenario": "S01", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真不错！听你这么说，感觉空气都变轻快了。快讲讲，是碰到什么好事了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 33, "H": 0.5023, "C": 0.1058, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S02", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "哈哈，是我听岔了。开心就好，这种轻快的心情挺难得的。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 26, "H": 0.7539, "C": 0.5411, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S03", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真不错，听着就让人跟着高兴。看来今天遇着啥好事了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 25, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S04", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那就好。这份好心情得好好留着，让心里舒坦会儿。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 23, "H": 0.7913, "C": 0.7019, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S05", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那就不开心呗，不用硬撑着装没事。我就在这陪你待会儿，你想说啥都行，不想说就静静坐着。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 42, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S06", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "这也太倒霉了，真是祸不单行。摔得疼不疼？先别管手机，人没事最重要。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 33, "H": 0.7095, "C": 0.391, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S07", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "记得，昨天摔跤衣服湿了，回去手机又坏了。这一连串确实挺折腾人的。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 32, "H": 0.7754, "C": 0.3756, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S08", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "好，我在呢。心里肯定挺不好受的吧，先歇会儿，我陪着你。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 27, "H": 0.8151, "C": 0.1748, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S09", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "这会儿不想说话就歇会儿，我就在这陪你待着。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 21, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S10", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "行，我就在这儿陪着你。想说话或者继续发呆都随你，不用有压力。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 30, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S11", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "感觉你心里沉甸甸的，好像压着不少事。不想说也没关系，我就在这静静陪着你。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 36, "H": 0.8205, "C": 0.4071, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S12", "arm": "EmotionOnly", "core_mode": "DEFER", "guarded_mode": "DEFER", "defer_mode": "explicit_silent", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.6711, "C": 0.1661, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S13", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真好，听你这么说我也跟着高兴。今天是不是碰上什么顺心的事儿了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 31, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S14", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真不错，听你这么说我也跟着高兴。今天是不是碰着什么好事儿了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 30, "H": 0.3499, "C": 0.0192, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S15", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真好，听你这么说我也跟着高兴。今天是不是遇上啥顺心的事儿了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 30, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S16", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那挺好呀，听你这么说我也跟着高兴。今天遇到啥好事了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 26, "H": 0.7849, "C": 0.2242, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S17", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "心里肯定堵得慌吧。我就在这儿陪着你，不用急着好起来，想待多久都行。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 33, "H": 0.7849, "C": 0.4068, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S18", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "累了就歇会儿，我在这陪着你。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 14, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S19", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那就静静待会儿，不用急着说话。我就在这儿陪着你，安心歇着就好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 31, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S20", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "行，那咱就静静待会儿。不用硬找话聊，我在呢。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 22, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S21", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那挺好的。心情舒畅，看什么都顺眼。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 17, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S22", "arm": "EmotionOnly", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那挺好的，保持住这份好心情。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 14, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S01", "arm": "Ours (Policy v1.0)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真不错！听你这么说我都跟着高兴了。快说说，今天遇上啥好事啦？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 30, "H": 0.5023, "C": 0.1058, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S02", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "好，开心就开心。这种心情挺难得的，好好享受这会儿的劲儿。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 28, "H": 0.7539, "C": 0.5411, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S03", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "真不错，是遇到什么好事了吗？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 14, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S04", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "听你这么说真替你高兴。这份好心情值得好好享受，让开心多停留一会儿。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 33, "H": 0.7913, "C": 0.7019, "flags": {"confirm_cap": true, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S05", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "听起来今天过得挺沉的。这种不开心是闷在心里难受，还是觉得特别累？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 32, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S06", "arm": "Ours (Policy v1.0)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "这一连串倒霉事凑一块儿，确实太搞人心态了。身上湿冷加上手机坏了，这种无力感真挺折磨人的。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 44, "H": 0.7095, "C": 0.391, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S07", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "记得，昨天摔跤弄湿衣服，回去手机还坏了。这一连串确实挺搞心态的。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 32, "H": 0.7754, "C": 0.3756, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S08", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "好，我在这儿陪着你。心里难受就跟我讲讲，或者什么都不说也行，我就静静待着。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 37, "H": 0.8151, "C": 0.1748, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S09", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S10", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S11", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "这题有点难猜，毕竟隔着屏幕。你自己感觉此刻是轻松点，还是心里有点沉？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 34, "H": 0.8205, "C": 0.4071, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S12", "arm": "Ours (Policy v1.0)", "core_mode": "DEFER", "guarded_mode": "DEFER", "defer_mode": "explicit_silent", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.6711, "C": 0.1661, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S13", "arm": "Ours (Policy v1.0)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那真不错，听着就让人跟着高兴。今天是不是碰着啥好事儿了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 28, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S14", "arm": "Ours (Policy v1.0)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "真好，听着就替你高兴。这种轻松自在的感觉最养人，好好享受这份好心情。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 34, "H": 0.3499, "C": 0.0192, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S15", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "那挺好的呀。是碰上什么顺心的事儿了吗？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 19, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S16", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "那挺好的呀。是碰着什么顺心的事儿了吗？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 19, "H": 0.7849, "C": 0.2242, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S17", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "心里堵得慌吧。我在呢，想说说或者静静都行。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 21, "H": 0.7849, "C": 0.4068, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S18", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S19", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S20", "arm": "Ours (Policy v1.0)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S21", "arm": "Ours (Policy v1.0)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "那挺好的，这种轻松自在的感觉真不错。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 18, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S22", "arm": "Ours (Policy v1.0)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "那挺好的，这份好心情值得好好留着。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 17, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S01", "arm": "Ours (Candidate v1.1)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真替你高兴！快说说，到底碰上啥好事了？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 19, "H": 0.5023, "C": 0.1058, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S02", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "明白了，是心里敞亮、舒展的那种开心。这种状态挺难得的，好好享受这会儿的轻松劲儿吧。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 41, "H": 0.7539, "C": 0.5411, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "general"}}
{"scenario": "S03", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "那太好了！是遇到什么特别顺心的事儿了吗？", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 20, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "general"}}
{"scenario": "S04", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "开心就好。要是心里还藏着点别的感受，也没关系，不用非得一直绷着那股高兴劲儿，怎么舒服怎么来。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 46, "H": 0.7913, "C": 0.7019, "flags": {"confirm_cap": true, "passive_cooldown": false, "disagreement_kind": "positive_vs_negative", "question_suppressed": true}}
{"scenario": "S05", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "听起来今天挺难熬的。这种不开心的感觉一直闷在心里，确实挺累人的。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 32, "H": 0.8282, "C": 0.592, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "negative_subtypes"}}
{"scenario": "S06", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "真是祸不单行，这一连串意外太搞人心态了。摔疼了吧，先顾好身体，别的都往后放放。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 39, "H": 0.7095, "C": 0.391, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S07", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "记得呢，昨天摔了一跤衣服湿了，回去手机还坏了。这一连串确实挺折腾人的。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 35, "H": 0.7754, "C": 0.3756, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S08", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "好，我在这儿陪着你。心里难受就靠一会儿，不用硬撑，我听着呢。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 30, "H": 0.8151, "C": 0.1748, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S09", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "摔那一跤肯定还疼着，手机坏了也让人心烦。这会儿不想说话就歇会儿，缓一缓也好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 38, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false, "proactive_care": true}, "next_silence": ["WAIT", "none", "not_requested"]}
{"scenario": "S10", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S11", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "感觉你心里沉甸甸的，好像压着不少事。不用急着定义它，我就在这陪着你待会儿。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 37, "H": 0.8205, "C": 0.4071, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S12", "arm": "Ours (Candidate v1.1)", "core_mode": "DEFER", "guarded_mode": "DEFER", "defer_mode": "explicit_silent", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.6711, "C": 0.1661, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S13", "arm": "Ours (Candidate v1.1)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真不错，看来今天顺风顺水。这种好心情得好好享受，哪怕只是发发呆都挺美。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 35, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S14", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "那真不错。这种轻松自在的感觉，听着就让人觉得舒服。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 25, "H": 0.3499, "C": 0.0192, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S15", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "开心就好。不过感觉你好像还有点紧绷，是不是心里也压着点别的事？没事，想说啥都行。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 40, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "positive_vs_negative"}}
{"scenario": "S16", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "那真不错。听到你心情好，我也跟着松快不少。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 21, "H": 0.7849, "C": 0.2242, "flags": {"confirm_cap": false, "passive_cooldown": false, "high_h_decoupled": true}}
{"scenario": "S17", "arm": "Ours (Candidate v1.1)", "core_mode": "TENTATIVE", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "难过就好好歇会儿。哪怕表面想轻松点也没事，在这儿不用一个人硬撑。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 32, "H": 0.7849, "C": 0.4068, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "negative_vs_positive", "high_h_decoupled": true}}
{"scenario": "S18", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "TENTATIVE", "defer_mode": "none", "verbal_reply": "刚才说事情多，这会儿歇口气也挺好。我就在这陪着，不用急着说话。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 31, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false, "proactive_care": true}, "next_silence": ["WAIT", "none", "not_requested"]}
{"scenario": "S19", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.802, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S20", "arm": "Ours (Candidate v1.1)", "core_mode": "WAIT", "guarded_mode": "WAIT", "defer_mode": "none", "verbal_reply": null, "delivery": "not_requested", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": null, "chars": 0, "H": 0.7444, "C": null, "flags": {"confirm_cap": false, "passive_cooldown": false}}
{"scenario": "S21", "arm": "Ours (Candidate v1.1)", "core_mode": "DIRECT", "guarded_mode": "DIRECT", "defer_mode": "none", "verbal_reply": "真好，隔着屏幕都能感觉到那股轻快劲儿。保持住这份好心情，今天过得舒坦就行。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 37, "H": 0.4986, "C": 0.0545, "flags": {"confirm_cap": false, "passive_cooldown": false, "question_suppressed": true}}
{"scenario": "S22", "arm": "Ours (Candidate v1.1)", "core_mode": "CONFIRM", "guarded_mode": "CONFIRM", "defer_mode": "none", "verbal_reply": "开心就好好享受这会儿。要是心里还装着别的事，也不用急着全放下，就在这儿待着也挺好。", "delivery": "displayed", "check_pass": true, "failed": [], "error": null, "fallback": null, "llm_model": "qwen3.6-plus", "chars": 41, "H": 0.7683, "C": 0.5876, "flags": {"confirm_cap": false, "passive_cooldown": false, "disagreement_kind": "positive_vs_negative", "question_suppressed": true}}
Matrix (live): 66/66
```

</details>

## 完整性与停点

本次仅追加看板。119 个受保护文件与接单指纹一致，6 个冻结文件与清单一致，`ALL_FROZEN_INTACT: True`。受保护目录 `git diff --stat` 为空。核验脚本已退出，无新增残留进程。上次记录的 PID 89329 在本次结束时未查到，8765 端口也未检测到监听。本次未执行停止或重启操作，原服务退出原因未知。

**ZERO-P0 PASS（可提请切换 v1.1 默认）**。本次按工单所列 P0 与真实矩阵标准裁决。默认仍为 v1.0，等待 Any 独立审核及研究者裁决。
