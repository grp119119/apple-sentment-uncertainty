# Codex 工单：Study 2 Phase 1B.4 深度排雷与终验（2026-12-29）

> 来源：[study2_live_feedback_checklist_20261229.md](./study2_live_feedback_checklist_20261229.md) 第六节（三方合议终版）落地后，Antigravity 独立审核发现的遗留问题。
> 分工：**Antigravity 只审核，Codex 负责排查、复现、修复与跑验收**。

## 0. 当前基线（Antigravity 已复核，接单前请先复现）

| 项目 | 结果 |
|---|---|
| 全量单测（policy_v1 + study1 + study2） | 94/94 OK（本机回环端口需沙箱外运行） |
| Study 1 复现 | `FACE=25/25 E2-AT C=None=5/5 actions=30/30` |
| 80 轮 7 臂消融 | 已出表，7 臂 `consec_questions = 0` |
| 22 场景 × 3 臂 mock 矩阵 | 66/66 PASS |
| 22 场景 × 3 臂**真实 LLM** 矩阵 | **未跑**（核验 2 待完成） |
| 冻结文件 | 上一轮 `ALL_FROZEN_INTACT: True`，本轮需重验 |

本轮修补过程中，Antigravity 抓到并修复了 1 个会导致真机直接崩溃的 bug：`live_runner.timed()` 不接受关键字参数，而 `process()` 传入了 `no_question=`，结果**每一句真机发言都会抛 TypeError**，mock 矩阵却测不出来。这说明 **mock 全绿不等于真机能用**，本工单的验收必须包含真实链路。

## 1. 红线（违反任何一条即判不合格）

1. `ie_demo_pilot/policy_v1/*`（6 个冻结文件）、`affective/*`、`ie_demo_pilot/study1/*`、`ie_demo_pilot/study2/exports/*` 零改动。交付时附 SHA-256 与 `git diff --stat`。
2. 代码默认策略保持 `v1.0`，本工单**不切换默认**。
3. 不重跑 Study 1、不做阈值网格搜索、不挑样本。阈值只能按第 3 节给出的证据点修改，并写明前后值。
4. 修改仅限 `ie_demo_pilot/study2/` 及其单测、`docs/`。
5. 真实 LLM 调用只允许用于第 4 节的核验 2，模型固定 `qwen3.6-plus` 并加 `--lock-llm-model`。**需研究者明确授权外发场景原话与额度**；未获授权则停在该步并报告，不得绕过审批。

## 2. 第一部分：Antigravity 已定位、要求 Codex 复现并修复的问题

每条都要做三件事：先写一个能稳定复现的失败单测，再修复，最后说明修改前后的行为差异。

### P0-A　中性脸被误判为"负向反差"（策略 bug，影响核心创新点）
- **证据**：`046d8112#T14` 是研究者 15 秒平静的中性脸，实测 `face_top1=NEUTRAL, face.valence = -0.1892`。而 `policy_bridge.disagreement_kind()` 中 `positive_vs_negative` 的视觉门槛只有 `face_top1 != JOY and face.valence <= -0.18`。
- **风险**：用户面无表情地说"我挺开心的"，文字 joy 和中性脸之间的 C 很容易 ≥ 0.50，系统就会对一个真心开心的人发起"这份开心之外是不是还压着什么"的核对，误伤我们论文的核心卖点。
- **要求**：负向一侧必须要求 `face_top1 ∈ {SADNESS, ANGER, FEAR, DISGUST}`（不包括 NEUTRAL 和 SURPRISE），valence 门槛不低于 `-0.25`。依据只能是已有真机分布（T01 -0.39、T02 -0.44、T14 -0.19），不做网格搜索。补充单测：中性脸配正向文字不触发；T01、T02 型输入仍然触发。

### P0-B　被动静默时，对照组可能连续追问（公平性与连问护栏漏洞）
- **证据**：`decide_snapshot()` 只在 `active and inp.receptive` 时设置 `question_suppressed`。被动静默轮 `active=False`，而 `next_q` 会把 `last_question=True` 带入静默轮。EmotionOnly 在静默时走 DIRECT 并调用真实 LLM（80 轮消融中 `passive_spoken=8`），所以上一轮刚问过问题时，静默轮仍可能再问一次。
- **要求**：只要 `state.last_question == True` 且本轮会发言，不论主动轮还是被动轮都应抑制提问，Ours 与 EmotionOnly 一致。补充单测：两组都覆盖"提问 → 10 秒静默"，回复都不能含问句。

### P0-C　"持续 10 秒悲伤"实际只看了最后 4 秒（策略与规格不一致）
- **证据**：`live_runner._sense()` 在被动静默时使用 `start, end = (now-4., now)`，而第六节 P0-2 规定的是 **10 秒持续高置信悲伤**。
- **要求**：二选一并写进报告。(a) 窗口改为 `now - passive_silence_window_s`，并验证 MPS 推理耗时与 16 帧采样仍然达标；(b) 保持 4 秒，但在规格与论文口径中如实改写为"静默末段 4 秒的视觉悲伤"。Antigravity 倾向 (a)，前提是性能允许。两组必须共用同一窗口。

### P1-D　会话导出没有记录实际使用的 LLM 模型（数据溯源）
- **证据**：`server.py` 只在 `health()` 里返回 `llm_model`，`Session.export()` 和 `started.config_check` 中都没有。由于存在 403 自动换模型的逻辑，回复可能在会话中途由另一个模型生成，事后却无从查证。
- **要求**：`config_check` 写入 `llm_model` 与 `lock_llm_model`；每个 Turn 的 `observation` 写入实际生成该回复的模型名。研究端可见，参与端 `/events` 与 `/` 零泄露（`_PRIVATE` 已覆盖相关字段名，需补测试）。另外评估：`--mode live` 下是否应默认 `lock_llm_model=True`，由研究者裁决。

### P1-E　版本号没有随行为变化更新（数据溯源）
- **证据**：静默窗口已从 15 秒改为 10 秒，Realizer 的提示词、温度 0.55、85 字上限和 20 轮历史也都改了，但 `STUDY2_CONFIG_VERSION` 仍为 `study2-live-v1.0`，`REALIZER_VERSION` 仍为 `realizer-v1.1`。结果是旧导出（15 秒）和新导出（10 秒）的版本标签完全一样。
- **要求**：Realizer 升为 `realizer-v1.2`，配置版本按"v1.0 机制 + 新共享参数"区分（例如 `study2-live-v1.0.1` 与 `study2-live-v1.1.1`）。同步更新单测中的版本断言，并在报告中列出新旧版本对照表。

### P1-F　主动关怀回复没有进入对话历史
- **证据**：`delivered_history()` 要求 `t.transcript.strip()` 非空，但被动关怀轮的 transcript 为空，因此 LLM 不知道自己刚说过关怀，防复读的 `last_reply` 也比对不到这句。
- **要求**：已展示的被动关怀回复以"（用户安静停顿）→ 回复"的形式进入历史，两组规则一致。确认不会因此触发 `can_trigger_proactive_care` 或 `displayed_active` 的连锁变化（被动轮 `user_initiated=False`）。

### P1-G　单测存在异步竞态，可能假通过
- **证据**：`test_stream_to_turn_silence_and_stop` 在窗口改为 10 秒后，`now += 14.95` 仍然通过，因为断言时后台 job 还没提交 turn。Antigravity 已改为 9.95，但同类写法可能还有。
- **要求**：排查所有在 `app.tick()` 之后直接断言 `len(session.turns)` 的测试，统一先等 `live.job.result()`，或断言"无 job 提交"。

## 3. 第二部分：Codex 自主排雷（只读审计 + 有证据才修）

逐条给出结论（"无问题"或"发现问题"），并附文件和行号。凡是发现问题，先报告；第 2 节之外的修复需在报告中单列，等 Any 审核。

1. **策略与状态机边角情况**：`confirm_cap`、`passive_cooldown=2` 按主动轮递减、DEFER 唤醒、`resting/exited`、`C=None` 单模态降级、`high_h_decoupling` 与两类反差的优先级，以及开场还没开口时静默不得触发。要求画出 State 迁移表，覆盖每一种 (last_delivered, last_passive, passive_used, cooldown, last_question) 组合，确认没有死锁（永远不再观察）也没有活锁（不停自动发言）。
2. **语义护栏误报和漏报**：`semantics.interpret` 对否定、反问、转述、结巴、"好"字多义的处理；`_UNMARKED_Q` 新增的间接疑问剥离（如"不知道发生了什么"）是否会放过真正的问句（如"不知道你愿不愿意说说？"有问号能拦住，"你愿不愿意说说"无问号是否还能拦住）；`_SETTLED` 和 `_MILD_REFUSAL` 的误伤（如"我好多事要做""别管我妈怎么说"）。至少给出 30 条正反例表。
3. **并发与竞态**：`generation_id` 与续讲合并、慢 LLM 期间静默计时到期、`seen()` 回执与标签页切到后台、摄像头 HUD 0.75 秒情绪探针和发言窗口推理是否共用 MPS 锁，以及 stop/new/void 的时机。
4. **实验公平性（Ours vs EmotionOnly）**：逐项核对两组是否 100% 共用 VAD、10 秒窗口、20 轮历史、85 字上限、`sky_for`、stage=4 锁、模型锁和摄像头小窗关闭。**重点单列**：EmotionOnly 在静默时会发言（`passive_spoken=8`），而 Ours 静默时多为 WAIT。这一差异来自冻结的 `EmotionOnlyV1Policy`，并不由不确定性驱动。请量化它对 Study 2 主观量表可能造成的混杂，并给出两个选项供研究者裁决：维持现状并在论文中声明，或对照组静默改为与 Ours 共享"10 秒仅在明确受挫后关怀一次"的规则。**只出分析，不改冻结代码**。
5. **导出与数据完整性**：`timing_ms`、`fps_summary`、`token_usage`、`rejected_events`、`continuation_merged`、void/stop/new 存档是否完整，是否有字段在某条路径上缺失或为 NaN。
6. **真机路径与 mock 路径差异**：列出所有只在 live 分支执行的代码（`_cloud_call`、`_sense`、音视频线程），确认每条都有至少一个注入式单测覆盖。`timed()` 这一类问题不允许再次出现。

## 4. 第三部分：验收（全部通过才算交卷）

1. `node --check` 所有 `web/*.js`；`py_compile` 所有 `study2/*.py`。
2. 全量单测 100% 通过（数量 ≥ 94 + 新增）。Study 1 复现 30/30。
3. `verify_phase1b3_matrix --ablation-80 --scenarios-extended --llm-backend mock`：66/66，并附修复 P0-A/B 前后的 7 臂消融差异表。
4. **核验 2（需授权）**：`--llm-backend live --llm-model qwen3.6-plus`，66/66。逐行检查以下各项均为 0：报错、`content_guard` 回退、半句截断、超过 85 字、跨模式连问、文言或疗愈套话（稳稳接住、自然流淌、唤我、便、亦），以及"看你"等感官编造。逐条贴出真实回复原文。
5. **核验 3**：给出多次连续静默与主动轮交替时 `passive_cooldown` 2 → 1 → 0 的完整状态迁移日志，证明没有死锁。
6. 用 `--mode live --no-camera --no-mic --llm-backend mock` 和 `--policy-profile v1.0/v1.1` 做 CLI 冒烟，SIGINT 退出码为 0。另用注入音频流跑通一条完整的"发言 → 回复 → seen → 10 秒静默"真机路径，不能只跑 mock 的 `run_scene`。
7. 冻结校验 `ALL_FROZEN_INTACT: True`，受保护文件指纹一致，新增残留进程为 0（不得停止研究者已经在跑的 8765 服务，除非获准）。

## 5. 交付格式

追加到 `CODEX_ANY_临时对话记录.md` 末尾：
1. 大白话总结（5 行以内）：修了什么、还剩什么、能不能切默认。
2. 第 2 节 P0-A 到 P1-G 逐条给出：复现单测名、修改文件与行号、修改前后行为。
3. 第 3 节六个维度的审计结论表（无问题 / 问题 + 严重度 + 证据）。
4. 第 4 节验收原始输出。
5. 最终裁决，三选一：`ZERO-P0 PASS（可提请切换 v1.1 默认）` / `P0 未清零（列出）` / `被授权阻塞（列出待授权项）`。

停点等待 Any 独立审核，不切默认、不提交 Git。
