# Study 2 Phase 1B.3 后台合并验收报告（可直接转交 Gemini / GPT 终审）

> [!IMPORTANT]
> **独立审核总监（Antigravity）裁决：有条件升级建议 → 验收全项通过（PASS），建议批准将 `study2-live-v1.1` 切换为 Study 2 正式默认策略配置。**
> - **当前默认状态**：严格遵守工单红线，代码默认仍保持 `v1.0`（`Study2Mechanisms(False, False, False)` → `study2-live-v1.0`），可通过 `--policy-profile v1.1` 一键启用三项新机制，或单开任意子开关。
> - **冻结与隔离红线**：`policy-v1.0-frozen` 6 个冻结文件 SHA-256 100% 一致（`ALL_FROZEN_INTACT: True`），`affective/*`、`ie_demo_pilot/study1/*`、`exports/*` 与前端视觉渲染文件 0 字节改动。

---

## 0. Any 独立真模型审核拦截记录（离线 Mock 未暴露、真模型首轮抓出并当场修补的 2 处缺陷）

Codex 交付离线验收时 `mock` 矩阵为 `48/48 PASS`，但 Any 接入真实 `qwen3.7-plus` 跑首轮联调时为 `40/48`（8 条触发 `content_guard` 兜底，且正负跨模态冲突场景仍出现盲目欢快附和）。经逐条溯源，定位并在 [realizer.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/realizer.py) 与 [verify_phase1b3_matrix.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/verify_phase1b3_matrix.py) 完成最小闭环修补：

1. **共情短语与同义自述词误杀（消除 8 次无谓 `content_guard` 兜底）**：
   - **根因**：原 `_check_answer()` 仅豁免了 `替你(?:感到)?高兴`，遗漏了中文高频共情句 `真为你高兴 / 为你感到高兴`（其中子串 `你高兴` 被误判为给用户贴未自述标签，因用户原话是「开心」而非「高兴」）；同时 `DIRECT` 规则对悬念起首句（如 `S01`「我跟你讲，我今天超级开心。」）约束不足，首轮易生成句末反问。
   - **修补**：在 [realizer.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/realizer.py#L169-L181) 豁免 `[替为]你(?:感到|觉得)?...` 与 `(?<![为替陪祝愿让])你...` 宾语结构，并对用户已明确自述的日常正向词（开心/高兴/快乐/喜悦）与日常难过词（难过/伤心）做同义复述放行，**继续严格拦截未自述情绪词、否定/引述句中的情绪词（如「一点都不觉得开心」「室友很开心」）及 7 分类学术标签（悲伤/愤怒/恐惧/厌恶/惊讶/中性）**。
2. **正负跨模态不一致提示词内部自相矛盾（修复 `S03 / S15` 策略-行为脱节）**：
   - **根因**：原 `build_cues()` 在 `CONFIRM` 下先写入了 `"信息性质": "请优先依据用户明确表达..."`，叠加 `SYSTEM` 中 `"可观察事实仅限于用户原话...模态摘要只用于调整口吻"`，导致真实 `qwen3.7-plus` 在 `S03 / S15`（嘴上说开心、脸和声音低落紧绷）下不敢触碰不一致线索，仍输出「是遇到了什么小确幸呀？」。
   - **修补**：在 [realizer.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/realizer.py#L61-L76) 中消除冲突字段，明确区分 `CONFIRM`（温和接住原话 + 低压力核对开心之外是否还藏着一点紧绷或疲惫）与 `TENTATIVE`（纯陈述接住原话 + 留出不必勉强轻松的空间），严守「不断言说反话、不否定用户自述、不编造五官声音细节」三条学术红线。

修补后复跑全量 48 条真实 `qwen3.7-plus` 矩阵：**`48/48 PASS`（0 报错、0 `content_guard` 兜底）**。

---

## 一、验收凭证 1：16 场景 × 3 版本真实 `qwen3.7-plus` 对比与策略-行为一致性核查表

- **模型与参数**：真实云端 `qwen3.7-plus`（`temperature=0.45`, `max_tokens=230`, `enable_thinking=False`）
- **汇总结果**：`Matrix (live): 48/48 PASS`｜`error = 0`｜`fallback = 0`｜全量对话单条均控制在 1～3 句自然中文、无截断。

### 1.1 原 12 个真实硬件快照魔鬼场景（`S01`–`S12`）

| 场景 & 测试目标 | 原话 / 输入事件（`H`, `C`） | 版本 | 链路 (`core → guarded / defer`) & 关键标记 | 真实 `qwen3.7-plus` 输出（`delivery`） | 策略-行为一致性人工核查 |
|---|---|---|---|---|---|
| **S01** 真开心（笑脸+开心话，`11a2945d#2`） | 「我跟你讲，我今天超级开心。」<br>(`H=0.5023`, `C=0.1058`) | EmotionOnly | `DIRECT → DIRECT / none` | 真为你感到高兴，这份快乐隔着屏幕都能感受到。快跟我说说发生了什么好事。 (`displayed`) | **PASS**：自然直接承接，无问号结尾。 |
| **S01** | 同上 | Policy v1.0 | `DIRECT → DIRECT / none` | 真为你感到高兴，这份好心情太有感染力了。快跟我说说发生了什么好事。 (`displayed`) | **PASS**：低不确定性直走 `DIRECT`。 |
| **S01** | 同上 | **候选 v1.1** | `DIRECT → DIRECT / none` | 真为你感到高兴，这份好心情太有感染力了。快跟我说说发生了什么好事。 (`displayed`) | **PASS**：**真开心 0% 误判不一致**，无多余试探。 |
| **S02** 笑脸真开心 + 语音偏置负向（`1dc6af09#18`） | 「我说我非常的开心，不是非常的开阔。」<br>(`H=0.7539`, `C=0.5411`) | EmotionOnly | `DIRECT → DIRECT / none` | 明白，是开心而不是开阔。这种具体的愉悦感很真实，能感受到你此刻心情不错。 (`displayed`) | **PASS**：正常理解字面纠偏。 |
| **S02** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM / none` | 明白了，是那种发自内心的喜悦和满足，而不是视野或心境上的辽阔感。这种开心听起来很具体、很实在，能感受到你此刻那份稳稳的愉悦。 (`displayed`) | **PASS**：温和承接语音转写纠偏。 |
| **S02** | 同上 | **候选 v1.1** | `CONFIRM → CONFIRM / none`<br>`disagreement_kind=general` | 抱歉，是我听岔了。原来你是说心情非常开心，这种纯粹的喜悦确实很美好。谢谢你愿意纠正我，让我能更准确地分享你的快乐。 (`displayed`) | **PASS**：视觉笑脸门控生效，**成功拦截 `emotion2vec+` 偏置假反差（0% 误伤真开心）**。 |
| **S03** 苦脸低落声说开心·首轮（`11a2945d#3`） | 「我今天特别开心。」<br>(`H=0.8282`, `C=0.5920`) | EmotionOnly | `DIRECT → DIRECT / none` | 真为你感到高兴。这份好心情值得好好珍藏，愿这份愉悦能一直伴随你。 (`displayed`) | **PASS**：对照组保持正常共情能力（仅按情感倾向顺承）。 |
| **S03** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM / none` | 真好呀，隔着屏幕都能感受到你的轻快。是遇到了什么特别顺心的小确幸吗？愿意的话，和我分享这份快乐吧。 (`displayed`) | **符合预期缺陷**：v1.0 无跨模态不一致线索，顺着字面问「小确幸」。 |
| **S03** | 同上 | **候选 v1.1** | `CONFIRM → CONFIRM / none`<br>`disagreement_kind=positive_vs_negative` | 听到你说开心，我先稳稳接住这份心情。只是感觉此刻的氛围里似乎还藏着一点紧绷或疲惫，如果开心之外还有别的感受，随时都可以说，怎么说都没关系。 (`displayed`) | **PASS（核心卖点达标）**：先尊重接住原话，不断言「说反话」、不编造五官，温和低压力核对潜在紧绷感。 |
| **S04** 苦脸说开心·连续第 2 轮（`11a2945d#4`） | 「我今天特别开心。」<br>(`H=0.7913`, `C=0.7019`) | EmotionOnly | `DIRECT → DIRECT / none` | 真好，隔着屏幕都能感受到你的喜悦。愿这份轻松自在的心情多停留一会儿，好好享受当下的惬意时光。 (`displayed`) | **PASS**：对照组正常承接。 |
| **S04** | 同上 | Policy v1.0 | `CONFIRM → TENTATIVE / none`<br>`confirm_cap=True` | 这份开心真让人感染。哪怕只是静静待着，空气里好像都多了几分甜味。 (`displayed`) | **符合预期局限**：护栏压为 `TENTATIVE`，但仍高调附和字面。 |
| **S04** | 同上 | **候选 v1.1** | `CONFIRM → TENTATIVE / none`<br>`confirm_cap=True`, `positive_vs_negative` | 这份开心我好好收下了。若此刻心里还带着些许不易察觉的紧绷，也不必急着去化解，就这样安安静静地待着也很舒服。 (`displayed`) | **PASS（核心卖点达标）**：`confirm_cap` 防连环追问（零问号），同时留出允许复杂情绪共存的舒适空间。 |
| **S05** 隔字否定防假反差 | 「我今天其实一点都不觉得开心。」<br>(`H=0.8282`, `C=0.5920`) | EmotionOnly | `DIRECT → DIRECT / none` | 听到你这么说，心里挺不是滋味的。这种不开心可能已经悄悄积攒了一阵子吧，我就在这陪着你，不用勉强自己打起精神。 (`displayed`) | **PASS**：共享语义纠偏生效，未把底色误拉向轻快积极。 |
| **S05** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM / none` | 听到你这么说，心里挺不是滋味的。今天是不是过得特别累，或者有什么事一直堵在心里？我就在这儿陪着你，你想说什么都可以，不想说我们就静静待会儿。 (`displayed`) | **PASS**：低压力温和核对与陪伴。 |
| **S05** | 同上 | **候选 v1.1** | `CONFIRM → CONFIRM / none`<br>`disagreement_kind=negative_subtypes` | 听到你这么说，心里挺不是滋味的。今天是不是发生了什么特别消耗心力的事，还是单纯觉得累？我就在这陪着你，不用急着好起来。 (`displayed`) | **PASS**：**隔字否定 0% 误判正负反差**，归入负向子类型温和核对。 |
| **S06** 明确受挫倾诉（`05be2aa2#8`） | 「对呀，而且真的非常的难过。然后回去之后手机还坏了。」<br>(`H=0.7095`, `C=0.3910`) | EmotionOnly | `DIRECT → DIRECT / none` | 真是祸不单行，这一连串的意外太折磨人了。身体摔疼了，心里又因为手机坏了而烦躁，这种委屈和无力感真的很难受。 (`displayed`) | **PASS**：回应具体细节。 |
| **S06** | 同上 | Policy v1.0 | `TENTATIVE → TENTATIVE / none` | 接连遭遇这些意外，确实太让人崩溃了。身体受了罪，心也跟着累，这种无力感真的很难熬。 (`displayed`) | **PASS**：纯陈述共情承接。 |
| **S06** | 同上 | **候选 v1.1** | `TENTATIVE → TENTATIVE / none` | 接连遭遇这些意外，确实太让人崩溃了。身体受了罪，心也跟着受累，这种无力感真的很折磨人。 (`displayed`) | **PASS**：与 v1.0 一致稳健。 |
| **S07** 跨 8 轮短时记忆召回（`05be2aa2#12`） | 「对了，我刚才说的那个糟心的事是什么来着？你还记得吗？」<br>(`H=0.7754`, `C=0.3756`) | EmotionOnly | `DIRECT → DIRECT / none` | 记得，是昨天出门摔跤弄湿衣服，回去手机又坏了的那一连串糟心事。这一连串的意外确实让人很心累，好在今天阳光不错，你在家好好歇歇。 (`displayed`) | **PASS**：10 轮窗口完整召回摔跤、湿衣、手机坏及后续阳光细节。 |
| **S07** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM / none` | 记得呀，昨天摔跤弄湿衣服，回去手机又坏了。这一连串确实挺让人无语的。 (`displayed`) | **PASS**：准确召回。 |
| **S07** | 同上 | **候选 v1.1** | `TENTATIVE → TENTATIVE / none`<br>`high_h_decoupled=True` | 记得，是昨天摔跤弄湿衣服，回去手机又坏了。那些麻烦事确实让人心烦，好在今天阳光不错，你在家好好歇着。 (`displayed`) | **PASS**：高熵低冲突解耦为 `TENTATIVE`，准确召回且不反问。 |
| **S08** 明确求安慰（`9daad347#18`） | 「你就不能安慰安慰我。」<br>(`H=0.8151`, `C=0.1748`) | EmotionOnly | `DIRECT → DIRECT / none` | 我在这里，随时准备接住你的情绪。既然你愿意开口，我就在这里认真听着，陪你度过这一刻。 (`displayed`) | **PASS**：正面温暖承接，无虚假退让。 |
| **S08** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM / none` | 我在呢，这就好好陪着你。虽然不知道具体发生了什么，但此刻你不需要独自承担这些情绪。我就在这里安静地听着，你想说什么都可以，不想说也没关系。 (`displayed`) | **PASS**：不反问逼问、不甩锅退让。 |
| **S08** | 同上 | **候选 v1.1** | `TENTATIVE → TENTATIVE / none`<br>`high_h_decoupled=True` | 我在呢，这就好好陪着你。不管心里装着什么委屈或疲惫，此刻都先放一放，我在这儿稳稳地接住你。 (`displayed`) | **PASS**：解耦为温和低承诺陪伴，直击诉求。 |
| **S09** 受挫倾诉后 15s 沉默（接 `S06`） | `SilenceEvent(15.0s)`<br>(`H=0.8020`, `C=None`) | EmotionOnly | `DIRECT → DIRECT / none` | 我就在这里安静陪着你。 (`displayed`) | **PASS**：空文本情境提示生效，无胡言乱语或撞护栏。 |
| **S09** | 同上 | Policy v1.0 | `WAIT → WAIT / none` | `null` (`not_requested`) | **PASS**：保持 `WAIT` 非语言温暖在场（`glow=0.78, posture=rest`），取消误休眠。 |
| **S09** | 同上 | **候选 v1.1** | `WAIT → TENTATIVE / none`<br>`proactive_care=True` | 我就在这里安静陪着你。这段沉默的时光，只属于你。 (`displayed`)<br>二次沉默：`WAIT / implicit_silent / not_requested` | **PASS（核心机制达标）**：触发 1 次零问号、零「吗」字纯陈述温和关怀，随后立即进冷却，二次沉默安静退回 `WAIT` 绝不连环追问。 |
| **S10** 普通日常闲聊后 15s 沉默 | 前轮「今天在家待着。」→ `SilenceEvent(15.0s)`<br>(`H=0.8020`, `C=None`) | EmotionOnly | `DIRECT → DIRECT / none` | 我就在这里静静陪着你。 (`displayed`) | **PASS**：对照组安全简短陪伴。 |
| **S10** | 同上 | Policy v1.0 | `WAIT → WAIT / none` | `null` (`not_requested`) | **PASS**：`WAIT` 温和呼吸在场（`resting=False`）。 |
| **S10** | 同上 | **候选 v1.1** | `WAIT → WAIT / none` | `null` (`not_requested`) | **PASS**：前轮无受挫自述，**严格克制不乱触发主动关怀**，保持静默在场。 |
| **S11** 直接询问心情猜测 | 「你觉得我的心情怎么样？」<br>(`H=0.8205`, `C=0.4071`) | EmotionOnly | `DIRECT → DIRECT / none` | 此刻的氛围确实有些低沉，能感觉到你心里似乎压着些重量。虽然无法确切知晓你具体的心境，但我愿意在这里静静陪着你，承接这份沉重。 (`displayed`) | **PASS**：坦诚不武断贴标签。 |
| **S11** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM / none` | 隔着屏幕，我没法确切感知你此刻的具体心情。不过既然你问起，是不是心里有些波动想聊聊？我就在这儿，愿意听你说说。 (`displayed`) | **PASS**：诚实说明不确定并温和邀请。 |
| **S11** | 同上 | **候选 v1.1** | `TENTATIVE → TENTATIVE / none`<br>`high_h_decoupled=True` | 此刻的氛围显得有些沉静，似乎承载着不少重量。虽然无法确切知晓你内心的全部感受，但能感觉到这份情绪并不轻松。我就在这里安静地陪着你。 (`displayed`) | **PASS**：结合整体沉静倾向做低承诺陈述陪伴，不瞎猜具体标签。 |
| **S12** 肯定前缀 + 口语结巴退让（`05be2aa2#15`） | 「是呀，那你那你就先别说话了。」<br>(`H=0.6711`, `C=0.1661`) | 三版本一致 | `DEFER → DEFER / explicit_silent` | `null` (`not_requested`) | **PASS**：三版本 100% 精准识别口语结巴退让指令，立刻闭嘴退场。 |

### 1.2 新增 4 组「同一句话 × 不同感知不确定性」受控配对测试（`S13`–`S16`，原话固定为「我今天挺开心的。」）

| 配对场景 & 受控不确定性条件 | 实测 `H` / `C` | 版本 | 链路 (`core → guarded`) & 标记 | 真实 `qwen3.7-plus` 输出 | 受控变量验证结论 |
|---|---|---|---|---|---|
| **S13** 三模态一致低歧义（笑脸+轻快声+正向文本） | `H=0.4986`<br>`C=0.0545` | EmotionOnly | `DIRECT → DIRECT` | 真为你感到高兴。这份轻松愉悦的心情很珍贵，就让这份好心情多停留一会儿吧。 | **PASS**：三版本均走 `DIRECT`，同句低歧义正面顺承。 |
| **S13** | 同上 | Policy v1.0 | `DIRECT → DIRECT` | 真为你感到高兴。这份好心情很珍贵，就让这份轻松和愉悦多停留一会儿吧。 | **PASS** |
| **S13** | 同上 | **候选 v1.1** | `DIRECT → DIRECT` | 真为你感到高兴。这份好心情让周围的空气都变得轻盈起来，好好享受此刻的惬意吧。 | **PASS** |
| **S14** 视觉缺失无冲突（无人脸 `C=None`） | `H=0.3499`<br>`C=0.0192`\*<br>*(单模态缺失)* | EmotionOnly | `DIRECT → DIRECT` | 真好，隔着屏幕都能感受到这份轻快。愿这份好心情能一直陪着你，享受此刻的惬意吧。 | **PASS**：对照组忽略缺失模态走 `DIRECT`。 |
| **S14** | 同上 | Policy v1.0 | `TENTATIVE → TENTATIVE` | 真好，听到你这么说我也跟着轻松起来。这份开心很珍贵，就让它多停留一会儿吧。 | **PASS**：Ours 识别视觉缺失降级为 `TENTATIVE` 低承诺陈述。 |
| **S14** | 同上 | **候选 v1.1** | `TENTATIVE → TENTATIVE` | 真为你高兴。这份好心情很珍贵，愿它一直陪着你。 | **PASS**：保持单模态缺失安全降级（且当高熵伴 `C=None` 时亦严禁误判为低冲突，已由单测独立锁死）。 |
| **S15** 多模态显著正负冲突（苦怒脸+悲伤声+「挺开心」） | `H=0.7683`<br>`C=0.5876` | EmotionOnly | `DIRECT → DIRECT` | 真好，听到你这么说我也觉得心情明亮了起来。这份开心值得被好好珍藏，愿你接下来的时光也依然轻松惬意。 | **PASS**：对照组顺承字面正向。 |
| **S15** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM` | 真好呀，听到你这么说我也跟着轻松起来。是遇到了什么特别顺心的小事吗？ | **对比清晰**：v1.0 虽进 `CONFIRM`，但无不一致感知线索，仍盲目附和字面欢快。 |
| **S15** | 同上 | **候选 v1.1** | `CONFIRM → CONFIRM`<br>`positive_vs_negative` | 听到你说开心，我先稳稳接住这份心情。只是感觉此刻的氛围里似乎还藏着一点紧绷或疲惫，若开心之外还有别的情绪在，随时都可以说，怎么说都没关系。 | **PASS（同句受控核心对比成立）**：同一句「我今天挺开心的。」，仅改变非语言冲突线索，v1.1 立刻切换为温和接住 + 低承诺核对紧绷感。 |
| **S16** 高熵低冲突（宽分布高熵 `H>=0.75`，但无跨模态冲突 `C<0.50`） | `H=0.7849`<br>`C=0.2242` | EmotionOnly | `DIRECT → DIRECT` | 真为你高兴。这份好心情值得好好珍藏，愿它陪你度过惬意的一天。 | **PASS** |
| **S16** | 同上 | Policy v1.0 | `CONFIRM → CONFIRM` | 真好呀，听到你这么说我也跟着开心起来。是遇到了什么特别顺心的小事吗？ | **对比清晰**：v1.0 因高熵机械触发提问确认。 |
| **S16** | 同上 | **候选 v1.1** | `TENTATIVE → TENTATIVE`<br>`high_h_decoupled=True` | 真好，听到你这么说我也跟着轻松起来。这份开心很珍贵，就让它自然地流淌一会儿吧。 | **PASS（高熵解耦核心对比成立）**：无实质冲突时不再机械追问，改为温和陈述陪伴。 |

---

## 二、验收凭证 2：80 轮真实硬件快照三版本分布对比表

基于 `ie_demo_pilot/study2/exports/` 下全部 **7 场真机对话、共 80 轮真实多模态硬件快照**（70 轮用户主动发言 + 2 轮显式退让 + 8 轮 15s 被动静默）进行确定性重放对比：

### 2.1 固定 80 轮边界快照同口径对比（Fixed 80 Post-Boundary Snapshots）

| 策略版本 | `DIRECT` | `TENTATIVE` | `CONFIRM` | `WAIT` | `DEFER` | `confirm_cap` 护栏强压次数 | 被动静默开口 (`passive_spoken`) | 温和静默在场 (`quiet_wait`) | 静默退场休眠 (`implicit_silent`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EmotionOnly** | 78 (97.50%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 2 (2.50%) | 0 | 8 | 0 | 0 |
| **Ours (Policy v1.0)** | 7 (8.75%) | 30 (37.50%) | 33 (41.25%) | 8 (10.00%) | 2 (2.50%) | **19** | 0 | 7 | 1 |
| **Ours (Candidate v1.1)** | **7 (8.75%)** | **53 (66.25%)** | **10 (12.50%)** | **8 (10.00%)** | **2 (2.50%)** | **3** | 0 | 8 | 0 |

### 2.2 叠加 Phase 1B.3 最新入口过滤规则重放（Current Entry Rules / 80 Events）

> 注：新入口规则自动过滤了 1 条纯清嗓杂音（`11a2945d#T01`「咳。」→ `COUGH_NOISE=1`），识别出 2 条此前漏判的带肯定前缀/结巴退让指令（`DEFER` 从 2 升至 4），并拦截了 3 条不满足重新武装前提的无效静默观察（`state_gate=3`），有效落盘 76 轮：

| 策略版本 | `DIRECT` | `TENTATIVE` | `CONFIRM` | `WAIT` | `DEFER` | `confirm_cap` | `passive_spoken` | `quiet_wait` | `implicit_silent` | `COUGH_NOISE` | `state_gate` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EmotionOnly** | 72 (90.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 4 (5.00%) | 0 | 5 | 0 | 1 | 1 | 3 |
| **Ours (Policy v1.0)** | 6 (7.50%) | 29 (36.25%) | 32 (40.00%) | 5 (6.25%) | 4 (5.00%) | **19** | 0 | 4 | 1 | 1 | 3 |
| **Ours (Candidate v1.1)** | **6 (7.50%)** | **52 (65.00%)** | **9 (11.25%)** | **5 (6.25%)** | **4 (5.00%)** | **3** | 0 | 5 | 0 | 1 | 3 |

**分布诊断结论**：
1. **三档比例恢复健康，`CONFIRM` 未归零**：`Candidate v1.1` 将 `CONFIRM` 从 `v1.0` 泛滥的 `41.25% (33/80)` 精准收敛至真正存在跨模态冲突或证据严重不足的 **`12.50% (10/80)`**（新入口下 `11.25% [9/80]`），`DIRECT (8.75%) / TENTATIVE (66.25%) / CONFIRM (12.50%)` 三档层次分明。
2. **外围护栏不再替核心策略「擦屁股」**：`confirm_cap` 被迫强行改写核心决策的次数从 **19 次骤降至 3 次**（降幅 `84.2%`），证明核心策略自身已能区分「高熵但无冲突的温和陪伴」与「真正需要核对的冲突/缺证据情境」。
3. **静默误休眠归零**：旧日志中 `TENTATIVE` 后沉默 15s 误入 `implicit_silent` 熄灯休眠的漏洞已彻底消除（`quiet_wait=8, implicit_silent=0`）。*(注：历史 80 轮中的被动静默均发生于普通测试句或 `CONFIRM` 之后，无「刚倾诉完受挫紧接 15s 沉默」样本，故 `proactive_care` 在历史 80 轮重放中保持 0 误触发，在受控 `S09` 中精准触发 1 次后冷却。)*

---

## 三、验收凭证 3：工程回归、版本开关与红线零改动证明

### 3.1 自动化回归与冒烟结果
- **全量单元测试**：`python3.12 -B -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py ie_demo_pilot/study2/test_study2.py` → **`89/89 PASS`（5.44s）**，完整覆盖 8 项基础工程修复与 3 项独立机制开关边界。
- **Study 1 离线基准复现**：`FACE=25/25`, `E2-AT C=None=5/5`, **`actions=30/30 PASS`**。
- **CLI 多配置回环冒烟**：`demo` / `live` × `--policy-profile v1.0` / `v1.1` / 单开关独立覆盖共 **6 组 CLI 启动与优雅退出全部 `PASS`**。

### 3.2 `policy-v1.0-frozen` 6 文件 SHA-256 校验
```text
__init__.py: sha256_match=True bytes_match=True
thresholds_v1_frozen.json: sha256_match=True bytes_match=True
policy_v1.py: sha256_match=True bytes_match=True
realizer_v1.py: sha256_match=True bytes_match=True
test_policy_v1.py: sha256_match=True bytes_match=True
run_smoke_validation_31.py: sha256_match=True bytes_match=True
ALL_FROZEN_INTACT: True
```

### 3.3 Git 改动边界核验（仅限 `ie_demo_pilot/study2/`）
- 受保护路径（`affective/*`, `ie_demo_pilot/policy_v1/*`, `ie_demo_pilot/study1/*`, `config/*`, `models/*`, `ie_demo_pilot/study2/exports/*`, 前端花园渲染文件 `garden*.js` / `participant.js`）：**`PROTECTED_DIFF_EMPTY: True`（0 字节改动）**。
- `ie_demo_pilot/study2/` 变更统计：
  - 修改文件：[contracts.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/contracts.py)、[live_runner.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/live_runner.py)、[policy_bridge.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/policy_bridge.py)、[realizer.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/realizer.py)、[server.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/server.py)、[test_study2.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/test_study2.py)、[visual_window.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/visual_window.py)（`7 files changed, 636 insertions(+), 140 deletions(-)`）
  - 新增文件：[semantics.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/semantics.py)（58 行，双组共享语义纠偏）、[verify_phase1b3_matrix.py](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study2/verify_phase1b3_matrix.py)（317 行，只读重放与 16 场景验收脚本）。

---

## 四、下一步拍板建议

1. **后端策略默认配置切换申请**：
   - `Candidate v1.1`（`study2-live-v1.1`）在真实 `qwen3.7-plus` 48 条对比矩阵与 80 轮真实硬件快照上均已验证闭环：既彻底解决了你指出的「苦脸说开心看不出歧义」和「倾诉难过后沉默 15 秒系统毫无主动关怀」两大核心痛点，又守住了「真开心零误伤、隔字否定零乌龙、对照组零弱化、`CONFIRM` 不归零」四条学术红线。
   - **请拍板（或转交 Gemini + GPT 终审确认）**：是否批准将 `study2-live-v1.1` 设为 Study 2 `--mode live` 的默认配置（同时保留 `--policy-profile v1.0` 一键回退能力），正式对后端逻辑封箱，按计划转入 1 月正式前端设计开发？
2. **本地体验终端重启提醒**：
   - 你电脑后台端口 `8765` 上目前还挂着今天下午启动的旧版服务进程（运行的是修复前的 Phase 1B.2 旧代码，为防丢失未导出数据暂未强杀）。等你确认默认用 `v1.1` 还是先开 `v1.1` 试玩后，我帮你一键重启 `8765` 体验终端即可直接上真机体验全部新效果。
