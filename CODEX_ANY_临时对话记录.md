# Codex 与 Any 临时任务看板（当轮有效）

> **使用规则**：本文件每次派发新一轮任务时清空重写，仅保留当轮工单与 Codex 交付；历史正式记录以项目正式文档为准。
> **前序验收结论**：
> 1. Study 2 Phase 1A+ Digital Garden 已通过 Any 独立代码审计、`41/41` 单测与真实 Chrome `1440×900 @ DPR 2` `60.0 FPS` 验收（`PASS`）；
> 2. 策略完整性只读审查与 168 条确定性策略重放已通过 Any 全量独立复算（零误差 `PASS`）。研究者已正式拍板：**① 永久维持 `policy-v1.0-frozen` 核心不变，停止讨论策略表增删，不立项 `Policy v1.1`；② 前端采用已验收通过的水晶莲花 Digital Garden 正式版（保留 `garden_preview/` 独立小样不动）；③ 正式启动 Study 2 Phase 1B（真机 Mac 摄像头/麦克风并行链路 + 真实 `qwen3.7-plus` 多轮对话 + 2 项最小工程/对照修补）。**

---

## 本轮重型工程工单（Any 校准部署 → Codex 执行）：Study 2 Phase 1B 真机多模态并行实时交互系统（`--mode live`）

### 一、任务目标与不可触碰红线

在 `ie_demo_pilot/study2/` 独立目录内，将现役 Digital Garden 演示系统升级为**支持真实 Mac 摄像头 + 真实麦克风 + 真实本地多模态感知并行推理 + 真实云端 `qwen3.7-plus` 多轮对话**的完整实时交互原型（`--mode live`），**同时 100% 保留 `--mode demo`、`/?view=sphere` 与既有全部回归测试通过**，并一并落地策略审计与前置体检中确认的 **3 项最小工程/实验控制修补**。

#### 绝对禁止触碰红线（零容忍）
1. **严格只读、零改动以下任何路径**：
   - `ie_demo_pilot/policy_v1/*`（6 个冻结文件 SHA-256 必须保持 `ALL_FROZEN_INTACT: True`）；
   - `ie_demo_pilot/study1/*`、`ie_demo_pilot/task3_pretest/*`、`ie_demo_pilot/task5_visual_model_comparison/*`；
   - `affective/*`、`config/*`、`models/*`、`main_v4.py`、`run_live_interaction.py`、`GEMINI.md`、`CODEX_HANDOFF_AND_BOUNDARIES.md`；
   - `ie_demo_pilot/study2/web/garden_preview/*`（保留独立美术小样原样不动）。
2. **所有新增与修改严格限制在 `ie_demo_pilot/study2/` 目录内**；绝不改动 `policy-v1.0-frozen` 决策逻辑与 4 组阈值；绝不破坏 `30/30` Study 1 快照复现（`FACE=25/25`, `E2-AT C=None=5/5`）。
3. **参与端零按钮、零泄露与隐私红线**：
   - 运行期 `/` 参与端保持零控制按钮、零内部模式/情绪/方法/熵值泄露（`/events` 与 `/api/display` 仍严格白名单 5 顶层键 + 9 `visual` 键）；
   - **原始音视频零落盘**：摄像头帧仅存有界内存环形缓冲；单句音频仅为供 `AudioEmotionDetector.analyze_audio()` 读取写入临时 WAV，推理结束必须在 `finally:` 中立即删除；严禁持久化保存原始视频/录音文件或泄露 `.env` 凭证。
4. **Demo 与 Live 严格隔离红线**：
   - 在 `--mode live` 下，**禁用 `/researcher/garden_preview` 手动视觉覆盖与 `/researcher/scene` 模拟演练场景**（返回 `400` 清晰提示），严禁假数据混入真实实验会话日志！

---

### 二、前置体检与三方终审确认的 4 项最小修补（本轮一并落地并补全单测）

1. **修复 `realizer.py:88` 实机必崩 Bug（Any 前置体检新发现）**：
   - `affective/llm_adapter.py:89` 中 `LLMConfig.is_configured` 是 `@property`（布尔属性），不是方法；而 `ie_demo_pilot/study2/realizer.py:88` 写成了 `if not cfg.is_configured():`，一旦 `--mode live` 调 `_cloud()` 必然抛出 `TypeError: 'bool' object is not callable`！
   - **要求**：修正为 `if not cfg.is_configured:`，并核对 `LLMAdapter._chat_completion(messages, temperature=.45, max_tokens=360)` 的完整调用路径（`affective/llm_adapter.py:175-228` 已默认针对 DashScope Qwen3 关闭 `enable_thinking`，确保秒级响应）；在 `test_study2.py` 中补齐对 `_cloud()` 路径的离线 mock 单测（不发真实网络请求）。
2. **修复 `confirm_cap` 送达时序错位（策略审计唯一核准的 `F` 护栏修补）**：
   - 现役代码中 `server.py:260` 在生成与展示回执前就累加 `consecutive_confirm_count`，导致一条从未向用户展示（被 `superseded` 覆盖或生成失败 `reply.error`）的 `CONFIRM` 也白白吃掉连续确认名额；
   - **要求**：改为**仅当同会话相邻上轮实际完成展示（`guarded_mode == "CONFIRM"` 且 `delivery["caption"] == "displayed"` 且 `error is None`）时，才计入连续确认上限**；未展示、被覆盖、或生成失败的 `CONFIRM` 不消耗名额；同时当 `reply.error is not None`（生成/校验失败无字幕）时，`delivery["caption"] = "error"` 且**不递增 `growth_count`**。
3. **Study 2 正式实验控制锁与退让口令补强**：
   - **实验成长锁默认保护**：新增 CLI 参数 `--lock-growth-stage / --no-lock-growth-stage` 与 `--locked-stage`（默认 `4`）；在 `--mode live` 下默认开启 `lock_growth_stage=True, locked_stage=4`（彻底消除未锁定时跨组阶段漂移），并在 `Turn.journey` 与 `Session` 导出日志中独立记录 `growth_count`、`lock_growth_stage`、`locked_stage` 及 `rejected_events`（如静默期被拒收的无文本事件）；
   - **退让口令边界补强（`policy_bridge.py:43-54`）**：保留“不把引述故事当指令”（如 `"他说别说话"`、`"朋友让我不用回复"` 必须仍返回 `none`）的原则，同时补齐策略审计发现的真实自然口头拒绝漏识别（如 `"我有点累，别说话了"`、`"我不想说话"`、`"不用回复我"`、`"先别打扰我了"` 正确识别为 `explicit_silent` 或 `explicit_ack`），并在 `test_study2.py` 补全正反例单测。
4. **`baseline_emotion_only` 改为固定中性雾效 `0.25`（Gemini + ChatGPT 终审唯一微调）**：
   - 将 `ie_demo_pilot/study2/policy_bridge.py:178` 中 `baseline_emotion_only` 条件的自动投影 `mist` 由 `0.0` 改为固定常量 **`0.25`**（例如 `BASELINE_NEUTRAL_MIST = 0.25`，不随 `H / C / q_fus` 动态浮动，与 `posture` 除显式退让外锁 `"open"`、`sky` 同源映射、`stage` 锁定保护配套）；
   - 已核验实际渲染数学（`garden_mapper.js:21-24`）：`mist = 0.25` 时 `veil = (0.25 - 0.15) / 0.85 ≈ 0.1176`，仅产生极轻微空间空气感（云层 `veil² ≈ 0.014`，外缘轻散 `≈ 9%`，花瓣轮廓保持 `89%` 清晰），在 `/researcher`（`< 0.3`）仍归入 `低 · low`；同时 `Ours` 低不确定为 `0.05`（`veil = 0` 清晰通透）、中 `0.50`、高 `0.95`，两组画面质感统一且清晰隔离“是否随不确定性动态变化”的实验自变量；同步更新 `test_study2.py` 对应基线断言。

---

### 三、Phase 1B 核心真机并行架构（严格复用已冻结感知配方）

已确认本机 `python3.12` 环境已装齐：`cv2 5.1.0`、`torch 2.15.0`、`funasr 1.4.27`、`sounddevice 0.5.6`、`soundfile 0.14.0`、`onnxruntime 1.32.0`、`numpy 2.5.5`（**未安装 `pyaudio` / `webrtcvad`**，严禁依赖这两个缺失包！）。权重路径已核实存在：`DEFAULT_MAE_DFER_CKPT`（`dfew_fold1.pth`）与 `models/visual/face_detection_yunet_2023mar.onnx`。

#### 模块 1：新增 `ie_demo_pilot/study2/visual_window.py`（摄像头环形缓冲 + 16 帧 MAE-DFER 适配器）
1. **后台采集与轻量 YuNet 连续检测**：
   - 使用 `cv2.VideoCapture`（macOS 默认自动探测 `[1, 0, 2]`，支持 `--camera-index` 指定，支持 `--no-camera` 显式关闭以测试真实 `E2-V`）；摄像头不可用或权限拒绝时优雅降级为不可用状态，绝不崩溃；
   - 后台守护线程以约 `8–12 Hz` 抽帧并运行 `models/visual/face_detection_yunet_2023mar.onnx`（`score_threshold=0.6, nms_threshold=0.3`），仅保留最大人脸 BGR 裁剪图、检测置信度与单调时间戳 `(ts, crop_bgr_or_None, conf)` 存入**有界内存环形缓冲**（如最近 `20 s` / 最多 `240` 条）；
   - 连续追踪 `face_absent_continuous_s`（连续未检出人脸的秒数，供 `Event.face_absent_continuous` 实测填入；**严禁任何视线追踪**）。
2. **与 Study 1 100% 同源的 16 帧窗口推理 `snapshot_window(start_ts, end_ts)`**：
   - 在给定时间窗 `[start_ts, end_ts]`（被动静默观察时取最近 `4.0 s` 窗）内均匀取 **16 个槽位**，使用 `ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference` 中的 `fill_missing_face_crops_nearest`、`preprocess_bgr_crops_to_mae_dfer` 与 `MAEDFERPredictor`（`DEFAULT_MAE_DFER_CKPT`，**`device="auto"` 优先 `mps`、无 MPS 时优雅回退 `cpu`**，支持 `--visual-device {auto,mps,cpu}`，全程 `fp32`，启动时 `warmup(steps=2)`）；
   - **严格复刻 `task3_visual_adapter.py:172-182` 的冻结数值配方**：
     - 温度缩放 **`T = 1.5`**：`probs = softmax(logits_cpu / 1.5)`；
     - 视觉信号质量：**`q_visual = mean(max(0.05, min(1.0, conf))) * (valid_face_frames / 16.0)`**；
     - `0/16` 有效人脸时返回 `PerceptionRecord(modality=VISUAL, available=False, signal_quality=0.0, missing_reason="NO_FACE_IN_16_FRAMES")`；
   - 返回 `(PerceptionRecord, meta_dict)`，含 `valid_face_frames`、`device`、`preprocess_ms`、`model_forward_ms`、`face_absent_continuous_s`；预留依赖注入接口以便单元测试用合成帧与 mock predictor 离线全覆盖。

#### 模块 2：新增 `ie_demo_pilot/study2/audio_capture.py`（Mac 麦克风流 + 双窗能量 VAD + 实时音量共振）
1. **基于 `sounddevice.InputStream` 的纯内存音频流**：
   - `16 kHz` 单声道 `float32`，帧块约 `50–100 ms`，支持 `--mic-device` 与 `--no-mic`（方便测试真实 `E2-AT`）；无权限或设备异常时优雅降级不崩；
   - 实时计算归一化 RMS 音量 `0.0–1.0`，说话期间以约 `8–12 Hz` 节流推送真实语音 `pulse` 给 Digital Garden，驱动中央花核随人声实时微震共鸣（不写入 `session.turns`、不触发策略决策）。
2. **双时间窗 VAD 状态机（严格对齐 `Study2Config`）**：
   - 噪声底自适应或可配能量阈值（含约 `0.3 s` 前滚缓冲、最短有效发言 `≥ 0.35 s`、单句最长上限 `25 s` 防长静音卡死）；
   - **断句窗（`vad_utterance_end_s = 1.25 s`）**：检测到连续停顿达 `1.25 s` 时切出完整单句 `UtteranceEvent(pcm_16k, start_ts, end_ts, peak_volume)`；
   - **被动观察窗（`passive_silence_window_s = 15.0 s`）**：仅在会话处于 `running`、无处理中轮次、无未签收字幕回执、且不处于 `resting` 冷却静默时计时；持续无语音满 `15.0 s` 发射 `SilenceEvent(elapsed_s, face_absent_continuous)`；
   - 单句推理调用 `affective.perception.audio_detector.AudioEmotionDetector`（启动 `warmup()` 预热 `SenseVoiceSmall` + `emotion2vec+`），临时 WAV 必须在 `finally:` 立即物理删除。

#### 模块 3：新增 `ie_demo_pilot/study2/live_runner.py` 并集成 `server.py --mode live`
1. **真并行多模态推理与全链路耗时打点**：
   - 当 `UtteranceEvent` 到达：使用 `ThreadPoolExecutor(max_workers=2)` **并行执行**：
     - 线程 A：`AudioEmotionDetector.analyze_audio(temp_wav, source=PerceptionSource.MICROPHONE, language="zh")` → `(audio_rec, text_rec)` + 真实 `asr_transcript`；
     - 线程 B：`VisualWindow.snapshot_window(start_ts, end_ts)` → `(visual_rec, visual_meta)`；
   - 当 `SilenceEvent` 到达（被动 `15 s`）：仅执行 `VisualWindow.snapshot_window(now - 4.0, now)`，`audio_rec / text_rec` 为不可用占位（确保单模态 `C = None`）；
   - 经 `safe_fuse_records([visual_rec, audio_rec, text_rec])` 融合 → 经 `policy_bridge.transition()` 执行冻结 `Policy v1.0` + 修正版双护栏 → 经 `Realizer("live")` 调用真实 `qwen3.7-plus`（`temperature=0.45, max_tokens=360`，仅传同会话脱敏最近 3 轮已展示历史，禁编造面部微动作）→ 推送 9 键脱敏 `visual` + `caption` → 等待真实 `seen` 回执；
   - **完整实测耗时记录**（每轮写入 `Turn.timing_ms` 并在 `Session.export()` 汇总 P50 / P95）：
     - `audio_ms`、`visual_ms`、`perception_wall_ms`（并行墙钟耗时）、`fusion_policy_ms`、`generation_ms`（云端 `qwen3.7-plus` 耗时）、`display_ms`（推流到浏览器真实渲染回执）、`total_turn_ms`（用户说完到字幕出现总耗时）。
2. **CLI 与前后端状态适配（严格保持 `/` 零按钮零泄露）**：
   - `server.py` 扩展 CLI：
     `python3.12 -B -m ie_demo_pilot.study2.server --mode {demo,live} --port 8770 [--camera-index N] [--mic-device N] [--visual-device auto|mps|cpu] [--no-camera] [--no-mic] [--llm-backend auto|live|mock] [--lock-growth-stage | --no-lock-growth-stage] [--locked-stage 4]`
   - `/` 参与端就绪页：依据服务端 `mode`（可安全透传 `live` 布尔值仅用于 ready 页知情提示文案，不泄露任何方法/策略/情绪词！）自动展示对应知情提示——`demo` 维持原本地演示说明，`live` 明确提示“当前已开启本地摄像头与麦克风感知，原始音视频不上传，仅将转写文本与脱敏上下文发送至云端 `qwen3.7-plus`；可随时说「结束」或示意研究者中止”；进入 `running` 后依然零按钮零泄露；
   - `/researcher` 研究者后台：
     - 顶栏与状态栏显示运行模式（`LIVE 真机` / `LOCAL DEMO`）、硬件健康指示（摄像头/最近人脸数/MAE-DFER 设备、麦克风/音量、LLM 后端）以及本轮实测分段耗时（`感知 / LLM / 总耗时 ms`）；
     - 在 `--mode live` 下明确标示并禁用/灰显模拟演练场景与 `Digital Garden 视觉预演覆盖`，确保正式实时实验零污染；保留 `condition` 切换、新被试会话、成长阶段锁、急停、作废与会话 JSON 导出。

---

### 四、执行自检与交付验收标准（完成后停点待 Any 独立审核与真机联调）

1. **离线全量自检（本轮不强制消耗云端配额、不强制在无头终端开摄像头录音）**：
   - `node --check` 校验 `ie_demo_pilot/study2/web/*.js` 全部通过；
   - 补全 `ie_demo_pilot/study2/test_study2.py`：覆盖
     - `realizer._cloud()` 的 `cfg.is_configured` 属性修复（mock 传输）；
     - `baseline_emotion_only` 固定中性雾效 `mist == 0.25`（且不随 `H / C / q_fus` 波动）与 `Ours` 动态雾效对比；
     - `confirm_cap` 送达门禁（未展示/`superseded`/报错不耗名额，已展示才耗名额）；
     - `intent()` 复合自然拒绝正例 + 第三人称引述反例；
     - `visual_window.py` 16 帧采样、最近邻补齐、`T=1.5`、`q_visual` 公式与 `0/16` 丢脸降级；
     - `audio_capture.py` 双窗 VAD（`1.25 s` 断句、`15 s` 静默）、音量 `pulse` 与临时 WAV 清理；
     - `live_runner.py` 并行音画融合、单模态被动 `C=None`、耗时字段与 P50/P95 汇总、live 模式下 `garden_preview` 与 `scene` 被 400 拦截、以及默认成长锁保护；
   - 跑通全量回归测试：
     `python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py`
   - 跑通 CLI 启动冒烟：`--mode demo --port 0` 与 `--mode live --no-camera --no-mic --llm-backend mock --port 0` 均可正常启动、响应健康/状态接口并 `SIGINT` 干净退出（退出码 `0`）；
   - 如当前终端环境可读取权重，可选执行一次纯本地离线 `MAEDFERPredictor`（零云调用）加载核对并如实记录设备（`mps` 或 `cpu`）与耗时；不擅自消耗真实云端 LLM 额度（真实摄像头+麦克风+`qwen3.7-plus` 实测将在 Any 审核后由研究者本机亲自开启）。
2. **红线与冻结核验**：
   - 6 文件 SHA-256 校验输出 `ALL_FROZEN_INTACT: True`；
   - 核验全部受保护目录与 `web/garden_preview/*` 零改动；确认残留后台进程为 `0`。
3. **追加交付报告**：
   - 将完整交付记录追加至本文件末尾（`## Codex 交付 · Study 2 Phase 1B 真机多模态并行实时系统`），列出全部新增/修改文件、核心架构与耗时字段说明、全部自检命令与原始输出、研究者真机启动命令与已知限制；
   - **停点等待 Any 独立代码审核、全量测试复跑、Chrome 界面验真，再由研究者开启首次真机面对面实测！**

---

## Codex 交付 · Study 2 Phase 1B 真机多模态并行实时系统

2026-12-14　执行者 Codex　**离线自验完成，待 Any 独立审核**。56/56 单测通过，Study 1 快照复现 30/30。Demo 和 Live 双禁用 mock 均通过回环冒烟。未开真实摄像头或麦克风，真实云调用 0 次，未进行 Chrome 或真人验收。实际设备、识别质量、云端连通性和端到端延迟仍待实测。

### 1　范围和四项修补

新增 3 个模块，修改 9 个既有文件。以下为从工作区开工摘要逐文件比对得到的完整工程变动清单。

- 新增 `ie_demo_pilot/study2/audio_capture.py`
- 修改 `ie_demo_pilot/study2/server.py`
- 新增 `ie_demo_pilot/study2/live_runner.py`
- 新增 `ie_demo_pilot/study2/visual_window.py`
- 修改 `ie_demo_pilot/study2/contracts.py`
- 修改 `ie_demo_pilot/study2/test_study2.py`
- 修改 `ie_demo_pilot/study2/policy_bridge.py`
- 修改 `ie_demo_pilot/study2/realizer.py`
- 修改 `ie_demo_pilot/study2/web/researcher.html`
- 修改 `ie_demo_pilot/study2/web/index.html`
- 修改 `ie_demo_pilot/study2/web/desk.js`
- 修改 `ie_demo_pilot/study2/web/style.css`

另仅追加根目录 `CODEX_ANY_临时对话记录.md`，原文 SHA-256 为 `c723a4901b9cb7dd598d8c030c45b0cff12bafb9f405f8cd3e6b53c826ca7d61`。未改动策略、阈值、正式花园映射与渲染器、球体回退和独立美术小样。下文工程行号相对 `ie_demo_pilot/study2/`。

|项目|落地与证据|
|---|---|
|云端属性|realizer.py:83–90 按布尔属性读取 is_configured。沿用 affective/llm_adapter.py:89–90,175–228 的 DashScope 路径。test_study2.py:582 起在 urlopen 边界截获请求体，验证 qwen3.7-plus、0.45、360 和 enable_thinking=false。原适配器对特定 400 可移除该字段重试，未承诺真实响应秒数。|
|确认送达|server.py:250–276,324–377。冻结包装器照常计算。提交时计数归零，只在同会话当前待签收字幕的匹配 revision 收到 seen、动作 CONFIRM 且无错误时写回 1，同时更新日志 after。未展示、被覆盖、失败均不占名额。错误交付记 error，不增长。已显示表示浏览器回执，不代表用户理解。|
|实验控制与口令|server.py:64–131,174–192,324–378,573–605，contracts.py:72–114，policy_bridge.py:46–60。Live 默认同锁阶段 4，Demo 默认解锁。支持显式开关和指定阶段。会话独立导出 growth_count、lock_growth_stage、locked_stage 和 rejected_events 明细，Turn.journey 存前三者与当时拒收累计数。记录空转写、状态拒收和排队溢出等。口令按整句匹配，覆盖四个要求的正例与第三人称反例，不推断短答意图。|
|基线雾效|policy_bridge.py:43,174–189，server.py:121–131。baseline_emotion_only 自动投影恒为 0.25，包括首轮前。除显式退让外姿态 open，天空同源。Ours 保持连续动态雾效。仅 Demo 仍允许研究者手动预演。|

### 2　并行架构、状态与数据边界

- **视觉**。visual_window.py:19–174。启动时 MAE-DFER fp32 两步预热，auto 按 MPS 优先、不可用回落 CPU。开始体验后按指定编号或 1、0、2 探测。YuNet 0.6/0.3，目标 10 Hz，仅复制最大脸 BGR 裁剪，内存环形缓冲最多 320 条、30 秒，覆盖 25 秒单句和断句等待。无视线特征。窗内均匀取 16 个时间点，最近采样超过 150 ms 视为缺槽，短句可能复用邻近帧，16 槽不代表 16 次独立观测。按未补齐槽计算有效率，再使用冻结最近邻补齐与 160 px 预处理。CPU logits / 1.5 后 softmax，q 为截到 [0.05,1] 的有效置信度均值乘有效槽数/16。零脸返回 NO_FACE_IN_16_FRAMES 和质量 0。设备错误只记类型，不虚构持续无人脸。
- **音频**。audio_capture.py:31–161。16 kHz 单声道 float32，800 样本一块，RMS 阈值默认 0.012，300 ms 前滚，至少 350 ms 有声，25 秒封顶。连续停顿默认 1.25 秒断句。单句临时 PCM16 WAV 在 finally unlink，底层增益临时文件沿用 affective/perception/audio_detector.py:273–304,390–409 的清理。音视频不进入会话导出。运行中脉冲按约 10 Hz 更新显示，不建轮次，等待回执时不以音量刷新 revision。
- **编排**。live_runner.py:29–218。单个串行轮次工作器配两个并行感知工作线程。麦克风回调只处理内存块与有界入队，最多积压两句。主动时音频调用 analyze_audio(MICROPHONE, zh)，与同时间窗视觉同时执行。空 ASR 记录拒收，不伪造发言。静默观察仅在 running、设备可观察、无发言、无排队、无在途轮次、无待回执、无冷却且允许被动触发时计时。满 15 秒取最近 4 秒视觉，声文缺失，单模态 C=None。明确 --no-mic 且相机工作可走仅画面被动观察，双禁用不自动生成事件。混合证据经 safe_fuse_records、transition、原护栏、Realizer 进入共享提交路径。云请求期间不持有 HTTP 会话锁，急停、作废或换会话后丢弃迟到结果。已发出的请求无法撤回。
- **表达与界面**。realizer.py:10–39,75–109，server.py:210–247,379–428,467–550。Live auto 使用真实后端，没有凭证时不静默切到模拟回复，Demo 始终 mock。云端仅传本轮转写、简要可用性线索和同会话最近三对合格已送达历史的脱敏摘要，不传音视频、原始感知记录或密钥。历史正则属于有限脱敏，本轮原话及研究者本地导出含文本。参与端 HTML 在 ready 根据实际开关给出知情提示，运行期继续隐藏控制区。/api/display 和 /events 仍 5 个顶层键、9 个 visual 键。/researcher 展示模式、设备、近一秒检出脸的帧数、最近窗口、后端、音量、时延。Live 禁用并拒绝 scene、pulse 和 garden_preview，HTTP 400。保留成长锁、新会话、切换条件、急停、作废与导出。
- **计时**。contracts.py:72–114，live_runner.py:155–218，server.py:258–276。audio_ms 包含临时文件与分析，visual_ms 为窗口推理，perception_wall_ms 为并行实际墙钟，fusion_policy_ms 包括融合、决策和准备，generation_ms 计表达函数耗时（包括可能的云重试，mock 或静默时不代表云耗时，联合 llm_called、llm_backend 与 error 解读）。display_ms 从提交推流到浏览器 seen，total_turn_ms 从最后有声块末端到 seen，含断句等待和可能的排队。被动以观察窗末端为起点。未展示的两项回执耗时及被动 audio_ms 保留 null。Session.export().timing_summary_ms 按每字段非空值做线性插值 P50/P95 和 n。旧 demo 计时键保留。

### 3　离线自验命令与原始结果

均在仓库根目录执行。Python 使用 -B 和内存 compile，不写入编译缓存。真实设备与云端均未用于测试。

**最终语法检查**

```sh
for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; echo "OK $f"; done
python3.12 -B - <<'PY'
from pathlib import Path
for p in sorted(Path("ie_demo_pilot/study2").glob("*.py")):
    compile(p.read_bytes(),str(p),"exec")
    print("OK",p)
PY
```

```text
OK ie_demo_pilot/study2/web/desk.js
OK ie_demo_pilot/study2/web/garden_mapper.js
OK ie_demo_pilot/study2/web/garden_renderer.js
OK ie_demo_pilot/study2/web/orb.js
OK ie_demo_pilot/study2/__init__.py
OK ie_demo_pilot/study2/audio_capture.py
OK ie_demo_pilot/study2/contracts.py
OK ie_demo_pilot/study2/live_runner.py
OK ie_demo_pilot/study2/policy_bridge.py
OK ie_demo_pilot/study2/realizer.py
OK ie_demo_pilot/study2/server.py
OK ie_demo_pilot/study2/test_study2.py
OK ie_demo_pilot/study2/visual_window.py
```

**全量回归**

```sh
python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py
```

```text
.....................................[ WARN:0@1.518] global net_impl_backend.cpp:388 setPreferableTarget Targets are not supported by the new graph engine for now
...................
----------------------------------------------------------------------
Ran 56 tests in 0.747s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo --port 0: loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
```

test_study2.py:575–941 新增 15 项。并行测试用两线程屏障验证两路确实同时进入。另用替身 InputStream 走真实回调、VAD、临时 WAV、并行派发、回执、静默退场与停止。冻结的历史测试和断言保留，对照雾效相关期望随工单调整。OpenCV 警告来自模拟设备拒绝时的 YuNet 初始化，未据此判断真实相机性能。

<details>
<summary>首次受限、修正与复测记录</summary>

首次运行同一全量命令时，沙箱拒绝 127.0.0.1 端口绑定，LocalHTTP 三项均在 server_bind 报 `PermissionError: [Errno 1] Operation not permitted`，`Ran 41 tests in 0.032s`，`FAILED (errors=3)`。获准使用回环端口后复跑结果如下。

```text
.........................................
----------------------------------------------------------------------
Ran 41 tests in 0.750s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo --port 0: loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
```

新增测试的中间一次结果如下。RMS 原 float32 累加误差超出 7 位断言，改为 float64 累加，保持 float32 输入及原断言。

```text
...........................................F.........
======================================================================
FAIL: test_vad_and_silence_window (ie_demo_pilot.study2.test_study2.Phase1B.test_vad_and_silence_window)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/test_study2.py", line 699, in test_vad_and_silence_window
    self.assertAlmostEqual(event.peak_volume,.5)
AssertionError: 0.5000000695387523 != 0.5 within 7 places (6.95387523119706e-08 difference)

----------------------------------------------------------------------
Ran 53 tests in 0.820s

FAILED (failures=1)

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo --port 0: loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
```

```sh
python3.12 -B -m unittest ie_demo_pilot.study2.test_study2.Phase1B.test_vad_and_silence_window
```

```text
2026-12-14 15:51:22.092 python3.12[67893:18216465] 2026-12-14 15:51:22.092766 [W:onnxruntime:Default, telemetry_1ds.cc:613 operator()] Failed to persist telemetry device ID; using an in-memory identifier
.
----------------------------------------------------------------------
Ran 1 test in 0.003s

OK
```

```sh
python3.12 -B -m unittest ie_demo_pilot.study2.test_study2.Phase1B.test_stream_to_turn_silence_and_stop ie_demo_pilot.study2.test_study2.Phase1B.test_device_unavailable_and_camera_probe_order ie_demo_pilot.study2.test_study2.Phase1B.test_rejected_asr_no_growth_or_cloud
```

```text
2026-12-14 15:57:41.548 python3.12[69451:18223076] 2026-12-14 15:57:41.548769 [W:onnxruntime:Default, telemetry_1ds.cc:613 operator()] Failed to persist telemetry device ID; using an in-memory identifier
.[ WARN:0@0.529] global net_impl_backend.cpp:388 setPreferableTarget Targets are not supported by the new graph engine for now
..
----------------------------------------------------------------------
Ran 3 tests in 0.028s

OK
```

</details>

**Demo 和 Live CLI 冒烟**。子进程分别启动 `python3.12 -B -m ie_demo_pilot.study2.server --mode demo --port 0` 和 `python3.12 -B -m ie_demo_pilot.study2.server --mode live --no-camera --no-mic --llm-backend mock --port 0`。均未启动真实采集。

```sh
python3.12 -B - <<'PY'
from http.client import HTTPConnection
import json,subprocess,signal,sys
for opt in ["--mode demo --port 0","--mode live --no-camera --no-mic --llm-backend mock --port 0"]:
    p=subprocess.Popen([sys.executable,"-B","-m","ie_demo_pilot.study2.server",*opt.split()],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        line=p.stdout.readline().strip()
        print(line)
        port=int(line.split("127.0.0.1:")[1].split("/")[0])
        for path in ("/researcher/health","/researcher/state","/api/display","/","/?view=sphere","/researcher"):
            c=HTTPConnection("127.0.0.1",port,timeout=4)
            c.request("GET",path)
            r=c.getresponse()
            data=r.read()
            c.close()
            assert r.status==200
            print(path,r.status,end=" ")
            if path.endswith("health"):
                h=json.loads(data)
                assert h["llm_backend"]=="mock" and h["camera"]==h["mic"]=="disabled"
                print(h["mode"],h["camera"],h["mic"],h["llm_backend"])
            elif path.endswith("state"):
                s=json.loads(data)
                assert s["lock_growth_stage"]==("live" in opt) and s["locked_stage"]==4
                print(s["session_status"],s["lock_growth_stage"],s["locked_stage"])
            elif path.endswith("display"):
                d=json.loads(data)
                assert len(d)==5 and len(d["visual"])==9
                print(d["screen"],len(d),len(d["visual"]))
            else:
                print("html")
    finally:
        if p.poll() is None:p.send_signal(signal.SIGINT)
        try:out,err=p.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise
        print("SIGINT exit",p.returncode,"stderr_bytes",len(err))
        assert p.returncode==0
PY
```

```text
Demo http://127.0.0.1:64539/  /researcher
/researcher/health 200 demo disabled disabled mock
/researcher/state 200 ready False 4
/api/display 200 ready 5 9
/ 200 html
/?view=sphere 200 html
/researcher 200 html
SIGINT exit 0 stderr_bytes 0
Live http://127.0.0.1:64546/  /researcher
/researcher/health 200 live disabled disabled mock
/researcher/state 200 ready True 4
/api/display 200 ready 5 9
/ 200 html
/?view=sphere 200 html
/researcher 200 html
SIGINT exit 0 stderr_bytes 0
```

**本地权重核对与合成输入**。以下为当前沙箱的单次 CPU 数据，仅用于确认加载和计算链路。合成数组没有情绪真值，不能替代 MPS、实拍或持续性能验收。

```sh
python3.12 -B - <<'PY'
import time
from ie_demo_pilot.task5_visual_model_comparison.mae_dfer_inference import DEFAULT_MAE_DFER_CKPT
from ie_demo_pilot.study2.visual_window import VisualWindow, YUNET
print("local",DEFAULT_MAE_DFER_CKPT.is_file(),YUNET.is_file())
if DEFAULT_MAE_DFER_CKPT.is_file():
 v=VisualWindow()
 start=time.perf_counter()
 v.warmup()
 print("device",v.health()['device'],"status",v.status,"load_ms",getattr(v.predictor,'load_time_ms',None),"load+warmup_ms",round(1000*(time.perf_counter()-start),2))
 assert v.enabled
PY
```

```text
local True True
device cpu status waiting load_ms 805.81 load+warmup_ms 1055.12
```

```sh
python3.12 -B - <<'PY'
import numpy as np,time
from ie_demo_pilot.study2.visual_window import VisualWindow
v=VisualWindow()
v.warmup()
assert v.enabled
for j in range(16):
    v.push(j*.1, np.full((160,160,3), 100+j, dtype=np.uint8), .8)
r,m=v.snapshot_window(0.,1.5)
print("synthetic only",r.available,len(r.mapped_scores),round(sum(r.mapped_scores.values()),5),round(r.signal_quality,4),m)
v.close()
PY
```

```text
synthetic only True 7 1.0 0.8 {'valid_face_frames': 16, 'total_frames': 16, 'temperature': 1.5, 'device': 'cpu', 'preprocess_ms': 4.906, 'model_forward_ms': 118.826, 'face_absent_continuous_s': 0.0, 'missing_slots': [], 'fill_map': {}}
```

### 4　冻结、范围及残留核验

开工时以工作树为基准排除 .git、看板和允许开发的 Study 2 文件，明确保留 garden_preview。包含未跟踪文件。比较路径、模式、大小、mtime_ns 与 SHA-256，符号链接取目标文本。.venv 中 652 个离线或无数据块占位文件仅核对元数据。工单列明的受保护目录都核对了内容。开发目录另按文件前后内容摘要比对，变动仅为第 1 节清单。

<details>
<summary>执行前原始输出</summary>

```text
__init__.py 318a0b42777ebc56be12b38183b73a944bdeec6cfc70814073760eaf0ffa724b True
thresholds_v1_frozen.json 47cf982716da526259552df0fb5175debd29370ebe8b87f11bcf568b7e248c94 True
policy_v1.py 78d51a283680627fcccbd46258a6161206bbe8bff9aea77540911b040ffb9404 True
realizer_v1.py b8a90c1effe5cef66dfbf77b18523914f1fe82b910a8fdeaf60281231c41d035 True
test_policy_v1.py 8f1213184bee0879f40c2cabe4aae5bcf01762f54377b4d36aa35a76e14be6af True
run_smoke_validation_31.py 686cc8523b1dd2612ab949c464c7ad9abb55451e0592c0c2f5f94c7a0c16fce4 True
ALL_FROZEN_INTACT: True
metadata-only 652
files 1163 tree_sha256 26a9a39bf2330ccb8cb09389adf11866c53755ea429b9a1e676c725b2aa65bf4
```

</details>

```sh
python3.12 -B - <<'PY'
import hashlib,json,pathlib
p=pathlib.Path('ie_demo_pilot/policy_v1')
m=json.loads((p/'FREEZE_MANIFEST.json').read_text())
checks=m['frozen_file_checksums']
ok=len(checks)==6
for k,v in checks.items():
    digest=hashlib.sha256((p/k).read_bytes()).hexdigest()
    print(k,digest,digest==v['sha256'])
    ok=ok and digest==v['sha256']
print('ALL_FROZEN_INTACT:',ok)
assert ok
import os,hashlib,stat,json
def fail(e):raise e
files=[]
for root,dirs,names in os.walk('.',onerror=fail):
 if root=='.':dirs[:]=[a for a in dirs if a!='.git']
 for name in names+[a for a in dirs if os.path.islink(os.path.join(root,a))]:
  path=os.path.join(root,name)
  if path=='./CODEX_ANY_临时对话记录.md' or (path.startswith('./ie_demo_pilot/study2/') and not path.startswith('./ie_demo_pilot/study2/web/garden_preview/')):continue
  s=os.lstat(path)
  if stat.S_ISLNK(s.st_mode): h=hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
  elif getattr(s,"st_flags",0)&0x40000000 or (s.st_size and not s.st_blocks):h='placeholder'
  else:
   with open(path,'rb') as fp:h=hashlib.file_digest(fp,'sha256').hexdigest()
  files.append((path,s.st_mode,s.st_size,s.st_mtime_ns,h))
print("metadata-only",sum(a[-1]=='placeholder' for a in files))
print('files',len(files),'tree_sha256',hashlib.sha256(json.dumps(sorted(files),ensure_ascii=False,separators=(',',':')).encode()).hexdigest())
from collections import Counter
print("metadata-only by root",dict(Counter(p.split('/')[1] for p,_,_,_,h in files if h=='placeholder')))
for name in ["ie_demo_pilot/policy_v1","ie_demo_pilot/study1","ie_demo_pilot/task3_pretest","ie_demo_pilot/task5_visual_model_comparison","ie_demo_pilot/study2/web/garden_preview","affective","config","models"]:
    scoped=[row for row in files if row[0].startswith("./"+name+"/")]
    assert scoped and all(row[-1]!='placeholder' for row in scoped)
    print(name,len(scoped),"covered")
PY
```

```text
__init__.py 318a0b42777ebc56be12b38183b73a944bdeec6cfc70814073760eaf0ffa724b True
thresholds_v1_frozen.json 47cf982716da526259552df0fb5175debd29370ebe8b87f11bcf568b7e248c94 True
policy_v1.py 78d51a283680627fcccbd46258a6161206bbe8bff9aea77540911b040ffb9404 True
realizer_v1.py b8a90c1effe5cef66dfbf77b18523914f1fe82b910a8fdeaf60281231c41d035 True
test_policy_v1.py 8f1213184bee0879f40c2cabe4aae5bcf01762f54377b4d36aa35a76e14be6af True
run_smoke_validation_31.py 686cc8523b1dd2612ab949c464c7ad9abb55451e0592c0c2f5f94c7a0c16fce4 True
ALL_FROZEN_INTACT: True
metadata-only 652
files 1163 tree_sha256 26a9a39bf2330ccb8cb09389adf11866c53755ea429b9a1e676c725b2aa65bf4
metadata-only by root {'.venv': 652}
ie_demo_pilot/policy_v1 9 covered
ie_demo_pilot/study1 56 covered
ie_demo_pilot/task3_pretest 74 covered
ie_demo_pilot/task5_visual_model_comparison 67 covered
ie_demo_pilot/study2/web/garden_preview 21 covered
affective 22 covered
config 2 covered
models 2 covered
```

首次沙箱查询进程提示 `zsh:1: operation not permitted: ps`，获准后仅统计服务进程。CLI 两个子进程均已回收，未保留 HTTP 服务。

```sh
ps -axo pid=,command= | awk '/[Pp]ython[^ ]* .* -m ie_demo_pilot[.]study2[.]server/ {n++} END {print "study2_server_processes", n+0}'
```

```text
study2_server_processes 0
```

### 5　审核停点与研究者操作

**待 Any 独立审核通过后**，由研究者在项目根目录用现有本地模型和环境凭证启动。以下真机命令本轮未执行。

```sh
python3.12 -B -m ie_demo_pilot.study2.server --mode live --port 8770 --visual-device auto --llm-backend live --lock-growth-stage --locked-stage 4
```

研究者端 `http://127.0.0.1:8770/researcher`，参与端 `http://127.0.0.1:8770/`，旧版球体 `http://127.0.0.1:8770/?view=sphere`。可指定 --camera-index N 和 --mic-device N。模型在启动时预热，设备于参与者确认开始后启动。Mac 权限、设备编号、音频模型本地缓存、环境噪声、MPS 和云端真实时延仍须核实。若麦克风不可用，口头结束不能生效，研究者应使用急停。设备断开与 ASR 漏检不能解释为参与者拒绝。建议 Any 用无硬件 mock 先核对两模式的网页状态、显隐、回执、灰显、导出与锁定，再由研究者本人进行首次真实面对面实测。

**停点**。本轮没有自行批准实验、启动真人采集或进入后续阶段。

## Codex 补交 · Study 2 正式参与端切换为三株七朵粒子百合

2026-12-14。研究者在上一轮交付后指定“用新版界面”。本次更新取代上一轮关于正式渲染器维持原样的说明。请 Any 按以下版本审核。

- `ie_demo_pilot/study2/web/garden_renderer.js` 第 244、292、359–476 行。沿用独立小样 `garden_preview/bouquet.js` 的百合曲面、草丛与站位。整株扎根于底边，完整体按左中右 2、3、2 朵开花，侧枝从弯曲主茎长出。花瓣由细光丝和粒子构成，风压使粒子局部松散后回聚。未带入小样的事件监听或独立动画时钟。
- 同文件第 477–595 行。继续由 `orb.js` 驱动，共用 `GardenMapper`。天气调节光色、雨点和摆动，雾效调整轮廓与粒子间距，姿态影响开放、倾斜、探出、光圈、静息与退暗，音量脉冲作用于主花心。四阶段依次为光种、萌芽、三株主花、三株七花。欢迎页给说明文字让位，进入后铺满横屏。以上属于视觉实现，未验证参与者能否区分各状态。
- `ie_demo_pilot/study2/web/style.css` 第 30 行。给可见字幕加暗色阴影，降低粒子干扰。仅此两处代码改动和本看板追加。未修改原始小样、后端、策略、成长计数、球体入口、消息格式与基线雾效。Demo 和 Live 通过 `server.py` 第 442–474 行提供同一份正式页面与渲染器。

### 自验及复核

```sh
for f in ie_demo_pilot/study2/web/*.js; do node --check "$f" || exit 1; done
python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py
```

4 个 JS 文件语法检查通过，另以 Python 3.12 逐一内存编译 Study 2 根目录 9 个 Python 文件通过。单测原始输出如下。

```text
.....................................[ WARN:0@1.628] global net_impl_backend.cpp:388 setPreferableTarget Targets are not supported by the new graph engine for now
...................
----------------------------------------------------------------------
Ran 56 tests in 0.808s

OK

Study 1 replay: FACE=25/25 E2-AT C=None=5/5 actions=30/30
CLI --mode demo --port 0: loopback ready, SIGINT exit=0
Loopback HTTP/SSE: consent, display receipt, pulse, silence, emergency, void, JSON export, reset PASS
```

Node 模拟 Canvas 覆盖 4 个阶段 × 4 种天气 × 5 种姿态，轮换雾值与脉冲，含 3 种视口的 ready/running/ended。共 333 帧，点精灵 1642–4156，绘图栈归零，无非有限坐标或帧内新建渐变。此项不代表实际帧率。

隔离 Chrome 与本机临时 `DemoServer(0, lock_growth_stage=True, locked_stage=4)` 在 1440 × 900 下访问正式 `/`。首次调试连接遇到代理 HTTP 502，仅对本次本地测试绕开代理后完成。最终截图在 `/private/tmp/study2-lily-z70wpwcj/`，仅作本机临时复核，未放入项目。依次为 ready.png、lilies.png、A.png 晴开低雾、B.png 风听高雾、C.png 雨静中雾，解除锁定后通过 Demo 覆盖阶段 1.png 至 3.png，以及 ended.png。退出码 0，未捕获页面运行时异常。测试实例已关闭。

按 `ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json` 的 frozen_file_checksums 逐一计算 SHA-256。范围核对沿用上一轮基准，项目外层快照包含独立小样，排除 .git、本看板及 Study 2 其余部分，652 个云占位文件只比元数据。另对照本次动手前 Study 2 其余文件摘要。
```text
__init__.py 318a0b42777ebc56be12b38183b73a944bdeec6cfc70814073760eaf0ffa724b True
thresholds_v1_frozen.json 47cf982716da526259552df0fb5175debd29370ebe8b87f11bcf568b7e248c94 True
policy_v1.py 78d51a283680627fcccbd46258a6161206bbe8bff9aea77540911b040ffb9404 True
realizer_v1.py b8a90c1effe5cef66dfbf77b18523914f1fe82b910a8fdeaf60281231c41d035 True
test_policy_v1.py 8f1213184bee0879f40c2cabe4aae5bcf01762f54377b4d36aa35a76e14be6af True
run_smoke_validation_31.py 686cc8523b1dd2612ab949c464c7ad9abb55451e0592c0c2f5f94c7a0c16fce4 True
ALL_FROZEN_INTACT: True
metadata-only 652
files 1163 tree_sha256 26a9a39bf2330ccb8cb09389adf11866c53755ea429b9a1e676c725b2aa65bf4
```

Any 可在项目根目录用以下命令复核完整体，打开 `http://127.0.0.1:8770/`。普通 Demo 未锁定时点击开始会从光种起步。另请检查原有 `/?view=sphere`、字幕回执、窄屏、长句、高雾辨识及 Retina 帧率。

```sh
python3.12 -B -m ie_demo_pilot.study2.server --mode demo --port 8770 --lock-growth-stage --locked-stage 4
```

本次只对 Demo 做 Chrome 截图。未开启真实摄像头、麦克风或云端，真实 Live 视觉联动与性能仍待复核。停点交 Any 独立审核。
