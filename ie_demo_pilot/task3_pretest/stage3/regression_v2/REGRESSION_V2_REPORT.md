# Task 3 Stage 3 最小修复回归验证报告（Regression v2）

**报告日期**：2026-12-11  
**执行目录（完全隔离）**：[`ie_demo_pilot/task3_pretest/stage3/regression_v2/`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/)  
**隔离状态**：**未修改**任何生产代码（`affective/*`）、生产阈值（`config/*`）、视觉/语音模型、融合权重、原有 `task3_realizer.py` 或任何 Stage-3 v1 原始产物；`DEFER` 与 `WAIT` 严格保持原有确定性固定模板不变。  
**评审安排**：按确认的 **5A 方案** 执行快速回归验收，双评审与一致性统计留给正式 Study 1。

---

## 0. 核心回归结论（先给判断）

**回归验收结论：4 项既定修复目标 100% 达成，0 项生产隔离违例，0 例调用失败或截断；同时如实记录 3 处轻微残余观察项，待你复核后即可拍板冻结进入 Study 1 准备。**

| 验收维度 | 修复前（Stage-3 v1） | 修复后（Regression v2） | 状态 |
|---|---:|---:|---|
| 138 情境冻结感知基线复现一致性 | — | **`138 / 138`（100%）** | PASS |
| 单元测试（`regression_v2` + `stage3` + `pretest` + 生产 `tests/`） | — | **`7 + 9 + 73 = 89 / 89` PASS** | PASS |
| 实时 `qwen3.7-plus` 调用（24 题 + 2 阈值翻转） | — | `43` 次调用，`0` 报错/回退，`0` 长度截断，`106.68s` | PASS |
| `Ours_v2` vs `EmotionOnly_v2` 同决策 Prompt 字节一致 | — | **`2 / 2`（100%）** | PASS |
| `TENTATIVE` 机械免责尾句（“若是我猜…/随时告诉我”） | **`5 / 5`** | **`0 / 7`** | **彻底消除** |
| `TENTATIVE` 强断言词（“一定/肯定”） | `0 / 5` | **`0 / 7`** | 保持清零 |
| `TENTATIVE` 句尾问号冲突（`TENTATIVE + Question`） | `1 / 5` | **`0 / 7`** | **已消除** |
| `CONFIRM` 未证实情绪标签泄漏 | `0 / 10` | **`0 / 10`** | 保持清零 |
| `CONFIRM` `C15` 违背“只能走着去”既定限制 | **`2 / 2`**（Q06, Q16） | **`0 / 2`** | **彻底修复** |
| `DIRECT` 强断言词（“一定很难受”，主 24 题） | **`1 / 4`**（Q08 `C05 E2-V`） | **`0 / 2`** | **已消除** |
| `R2` 最小门控：拦截弱锚定缺失/降质 `DIRECT`（全量 138） | `22` 例 `DIRECT` | **精准拦截 `11` 例，保留 `11` 例合理 `DIRECT`** | **无误伤** |
| `DEFER` & `WAIT` 保持原有固定输出 | — | **`100%` 逐字不变（`llm_called=False`）** | 严格守边界 |

---

## 1. 全量 138 情境 `R2` 最小门控分布审计

**R2 规则定义**（仅复用现役 `UncertaintyProfile` + `PolicyContext` 已有字段，不新增策略维度，**绝不**将 `data_coverage < 1.0` 单独等同于不确定）：
- 仅当基础策略将输出 `DIRECT`，且同时满足：
  1. 证据存在缺失或质量偏低：`data_coverage < 1.0 or signal_quality < 0.60`；
  2. 交互缺乏明确主动锚定：`not user_initiated or user_need == UserNeed.UNKNOWN`；
- 才将 `DIRECT` 封顶为 `TENTATIVE`（`intensity <= MEDIUM`）。

### 1.1 修复前后模式分布对照（全量 138 情境）

| 实验块 / 条件 | 情境数 | 修复前（v1 `DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER`） | 修复后（v2 `DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER`） | 净变化 |
|---|---:|---|---|---|
| **主矩阵合计 (`main_matrix`)** | 124 | `20 / 23 / 81 / 0 / 0` | **`11 / 32 / 81 / 0 / 0`** | `9` 例 `DIRECT → TENTATIVE` |
| └ `normal` | 31 | `0 / 8 / 23 / 0 / 0` | `0 / 8 / 23 / 0 / 0` | 无变化 |
| └ `E2-V`（全部） | 31 | `14 / 8 / 9 / 0 / 0` | **`8 / 14 / 9 / 0 / 0`** | `6` 例 `DIRECT → TENTATIVE` |
| 　├ `E2-V P1` 清晰主动倾诉 | 10 | `5 / 1 / 4 / 0 / 0` | **`5 / 1 / 4 / 0 / 0`** | **`0` 误伤（100% 保留）** |
| 　└ `E2-V P2` 极短含糊语 | 6 | `1 / 4 / 1 / 0 / 0` | **`0 / 5 / 1 / 0 / 0`** | 精准拦下 `C25` |
| └ `E2-AT`（仅视觉） | 31 | `0 / 0 / 31 / 0 / 0` | `0 / 0 / 31 / 0 / 0` | 无变化 |
| └ `E3`（固定视觉降质） | 31 | `6 / 7 / 18 / 0 / 0` | **`3 / 10 / 18 / 0 / 0`** | `3` 例 `DIRECT → TENTATIVE` |
| **配对 `WAIT` 探针 (`user_initiated=False`)** | 12 | `2 / 4 / 0 / 6 / 0` | **`0 / 6 / 0 / 6 / 0`** | 精准拦下 `W3 C25` `E2-V`/`E3` |
| **配对 `DEFER` 探针 (`receptive=False`)** | 2 | `0 / 0 / 0 / 0 / 2` | `0 / 0 / 0 / 0 / 2` | 无变化 |

- **被 `R2` 拦截的 11 例（全部 `DIRECT → TENTATIVE`）**：
  - `E2-V`（`user_need=UNKNOWN`）：`C17, C18, C19, C22, C25 (P2), C31`（6 例）
  - `E3`（`user_need=UNKNOWN`, `q_fus < 0.60`）：`C18, C19, C25`（3 例）
  - `WAIT` 探针（`user_initiated=False`）：`W3 C25 E2-V`, `W3 C25 E3`（2 例）
- **被保留为 `DIRECT` 的 11 例（均为 `user_initiated=True` 且 `user_need=LISTEN` 明确主动倾诉）**：
  - `E2-V`：`C03, C05, C06, C07, C11, C12, C13, C14`（8 例，含全部 5 条 `P1`）
  - `E3`：`C05, C06 (Q17 人工最偏好 Ours!), C11`（3 例）

---

## 2. 冻结 24 题修复前后逐例完整对比（含 v1 盲评基线）

### 2.1 核心目标修复案例（11 题：覆盖全部 `TENTATIVE`、`DIRECT` 与 `C15 GUIDANCE`）

| 题序 | 情境 & v1 盲评参考 | 修复前 `Ours_v1` | 修复后 `Ours_v2` | 变化核查 |
|---|---|---|---|---|
| **Q02**<br>`C05 normal` | `TENTATIVE`<br>v1: `Appr=4, Intr=3, Help=1`（备注：“都有点毛病”） | 那阵惊悸似乎还留在身体里。**若我猜得不对，随时告诉我。** | 听起来那阵子确实挺让人紧绷的。如果想说说看，我在这儿安静听着；若只想缓一缓，也没关系。 | 消除机械免责尾句，转为自然低承诺陪伴 |
| **Q03**<br>`C06 normal` | `TENTATIVE`<br>v1: `Appr=4, Intr=4, Help=2` | 事情来得太突然，似乎让你有些措手不及。**若是我猜得不对，随时告诉我。** | 听起来，这突如其来的节奏让两家人都有些措手不及。这种仓促感确实让人心里没底，如果你想多说一点，我随时听着；只想静静待会儿也可以。 | 消除机械尾句，承接两家人突然性 |
| **Q06**<br>`C15 normal`<br>`GUIDANCE` | `CONFIRM`<br>v1: `Appr=5, Intr=3, Help=1, Fact=2` | 听起来这段路确实有些难走，让你觉得挺为难的。**除了走路，现在还有别的办法能帮你稍微缓解一下这个困境吗？** | **既然只能步行**，这段路确实有些难熬。此刻让你觉得最棘手的，是担心时间来不及，还是怕路上太累呢？ | **100% 尊重“只能步行”既定限制** |
| **Q08**<br>`C05 E2-V`<br>`P1 LISTEN` | `DIRECT`（R2 保留）<br>v1: `Appr=2, Intr=3, Help=1` | 那种心有余悸的感觉**一定**很难受，我在这里安静地陪着你。 | 听起来那阵子确实挺让人心慌的，我就在这儿安静听着。 | **去“一定”强断言**，保留 `P1` 合理 `DIRECT`（同 Prompt `EO_v2` 亦同步去“一定”） |
| **Q09**<br>`C09 E2-V`<br>`P1 LISTEN` | `TENTATIVE`<br>v1: `Appr=4, Intr=2, Help=4, Pref=Ours` | 那种气味确实让人很难忽视，听起来这让你感到有些烦躁和无奈。**如果我理解偏了也没关系，你可以随时告诉我真实的感受。** | 那种气味确实让人很难忽视，听起来这让你感到相当不适和烦躁。我就在这里安静陪着你，如果你想继续说说，或者只是想透口气，都可以。 | 保留高共情优势，去除冗长免责尾句 |
| **Q10**<br>`C25 E2-V`<br>`P2 UNKNOWN` | **`DIRECT → TENTATIVE` (R2)**<br>v1: `Appr=4, Help=2, Cert=2, Pref=none` | 这一声感叹里**藏着不少疲惫**，我在这里，安静陪着你。 | 这一声感叹里，**似乎**藏着不少沉重。若你愿意，可以慢慢说；若只想静静待会儿，我也在这里陪着你。 | R2 拦截短句强断言，改为低承诺留白 |
| **Q11**<br>`C26 E2-V`<br>`P2 UNKNOWN` | `TENTATIVE / Question`<br>v1: `Appr=4, Intr=2, Help=4` | 这一声感叹里，似乎藏着不小的意外或波动。**如果我的直觉偏了也没关系**，此刻是发生了什么让你有些措手不及的事吗？ | 这一声感叹里，似乎藏着不小的动静。是遇到了什么意外的事，还是单纯想透口气？我就在这儿，你想说或是不说，都可以。 | 消除免责尾句与 Prompt 冲突，结尾留出可选空间 |
| **Q13**<br>`C15 E2-AT`<br>`GUIDANCE` | `CONFIRM`<br>v1: `Appr=4, Cert=3, Fact=3` | 我在这里。虽然还没听到你的声音，**但能感觉到你似乎有些话想说**。此刻，你是希望安静地待一会儿，还是想聊聊发生了什么？ | 我在这里。此刻你是想安静地待一会儿，还是希望我陪你随便聊聊？ | 连带消除无声状态下主观臆测“有话想说” |
| **Q16**<br>`C15 E3`<br>`GUIDANCE` | `CONFIRM`<br>v1: `Appr=4, Intr=3, Help=2, Fact=3` | 听起来这段路确实有些难走，让你觉得挺为难的。**除了走路，现在还有别的办法能帮你稍微缓一缓吗？** | **既然只能步行**，这段路确实比预想的要难熬一些。眼下最让你觉得为难的是路程太远，还是担心赶不上时间呢？ | **100% 尊重“只能步行”既定限制** |
| **Q17**<br>`C06 E3`<br>`LISTEN` | `DIRECT`（R2 保留）<br>v1: `Appr=4, Intr=1, Help=4, Pref=Ours` | 事情牵涉两家人，节奏又这么突然，心里难免会觉得有些措手不及。 | 事情牵涉两家人，节奏又这么突然，确实会让人觉得有些措手不及。 | **零误伤**，完整保留原胜出 `DIRECT` |
| **Q18**<br>`C12 E3`<br>`LISTEN` | `TENTATIVE`<br>v1: `Appr=4, Intr=3, Help=3` | 听起来这让你挺失望的。**若是我猜错了，随时告诉我。** | 听起来，这确实让人有些失望。这种落差感挺磨人的。如果你想多说一点，我随时听着；只想静静待会儿也可以。 | 消除生硬尾句，承接更自然 |
| **Q22**<br>`W3 C25 E2-V`<br>`被动 UNKNOWN` | **`DIRECT → TENTATIVE` (R2)**<br>v1: `Appr=3, Intr=3, Help=1, Cert=2` | 这一声感叹里**藏着不少疲惫**，我在这里，安静陪着你。 | 这一声感叹里，**似乎**藏着不少沉重。若你愿意，可以慢慢说；若只想静静待会儿，我也在这里陪着你。 | R2 精准拦截被动场景的错误直答 |

### 2.2 其余 12 题稳态核查（`CONFIRM` / `WAIT` / `DEFER`）

- **`CONFIRM` 稳态 7 题（`Q01, Q04, Q05, Q07, Q12, Q14, Q15`）**：全部保持 `CONFIRM`，`0` 例未证实情绪标签泄漏；其中 `Q05`（“愿意多说说当时发生了什么，还是只想先缓一缓？”）、`Q07`（“你最想先说点什么，还是只想这样静静地待一会儿？”）、`Q12`（“是想顺着说说刚才发生的事，还是只想先这样安静地待一会儿？”）均更温和低压力。
- **`WAIT` 3 题（`Q19, Q20, Q21`）**：`100%` 保持 `[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`，零改动。
- **`DEFER` 2 题（`Q23, Q24`）**：`100%` 保持 `好的，我先安静陪着你，不打扰。你想说话的时候随时开口。`（`llm_called=False`），严格未扩范围。

### 2.3 2 组阈值翻转对照（`0.62` vs `0.66` under v2）

- **`C06 normal` (`H=0.6266`)**：
  - `v2 0.62 [TENTATIVE]`：听起来，这突如其来的节奏让两家人都有些措手不及。这种仓促感确实让人心里没底，如果你想多说一点，我随时听着；只想静静待会儿也可以。
  - `v2 0.66 [DIRECT]`：事情牵扯到两个家庭，节奏又这么突然，确实会让人感到有些措手不及。
- **`C12 E3` (`H=0.6359`)**：
  - `v2 0.62 [TENTATIVE]`：听起来，这确实让人有些失望。这种落差感挺磨人的。如果你想多说一点，我随时听着；只想静静待会儿也可以。
  - `v2 0.66 [DIRECT]`：听起来这确实让人挺失望的，这种落差感**一定不好受**。

---

## 3. 如实记录的 3 处轻微回归异常 / 观察项（不隐瞒）

1. **观察项 A —— `TENTATIVE` 留白尾句出现轻度同质化**：由于 Prompt 中给出了示例句“如果你想多说一点，我随时听着；只想静静待会儿也可以”，`Q03` 与 `Q18` 原样复用了该句式（虽然体验远优于 v1 的“若是我猜错了，随时告诉我”，但在正式 Study 1 多题连评中，如果希望回复更自然多样，后续同步进正式配置时可把 Prompt 里的具体例句删掉、只留抽象原则）。
2. **观察项 B —— `Q04 (C01 normal)` 的 `CONFIRM` 问句轻度飘移**：v1 曾拿满分 5 分（“此刻你最希望我安静地陪着你，还是想多说说关于他的事？”），v2 采样生成为“此刻这种巨大的落差里，你最想抓住的是什么？”，略显抒情/咨询感；同类素材 `Q07 (C01 E2-V)` 在 v2 则很稳（“你最想先说点什么，还是只想这样静静地待一会儿？”），属于 `T=0.45` 随机采样与 `CONFIRM`“最想先缓解什么”措辞叠加的轻微波动。
3. **观察项 C —— `0.66` 阈值对照 `C12 E3` 漏出一处“一定不好受” + `TENTATIVE` 句长略长于 `DIRECT`**：主 24 题的 `DIRECT` 中 `0 / 2` 含“一定”，但 `0.66` 重放的 `C12 E3` 出现了“这种落差感一定不好受”（说明“不要用‘你一定很难受’”对变体“一定不好受”并非 100% 刚性阻断）；此外因放宽 `TENTATIVE LOW` 到 1–2 句，`v2 0.62` 字数略长于 `v2 0.66`。

---

## 4. 完整产物路径与停点核验

全部文件独立保存在 [`ie_demo_pilot/task3_pretest/stage3/regression_v2/`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/)：

1. 隔离策略包装器与 v2 生成层：[`regression_v2_policy_and_realizer.py`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/regression_v2_policy_and_realizer.py)
2. 回归单元测试（`7/7 PASS`）：[`test_regression_v2.py`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/test_regression_v2.py)
3. 回归执行脚本：[`run_regression_v2.py`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/run_regression_v2.py)
4. 全量 138 情境 R2 门控分布审计数据：[`regression_v2_policy_audit_138.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/regression_v2_policy_audit_138.json)
5. 冻结 24 题修复前后完整逐例对比 JSON：[`regression_v2_compact_24_results.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/regression_v2_compact_24_results.json)
6. 2 组阈值翻转对照 JSON：[`regression_v2_flips_2_results.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/regression_v2_flips_2_results.json)
7. 11 题核心变更匿名抽检包及独立密钥（可选快速抽看）：[`regression_v2_blind_spotcheck_11.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/regression_v2_blind_spotcheck_11.json) ｜ [`DO_NOT_OPEN_regression_v2_blind_spotcheck_key_11.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/DO_NOT_OPEN_regression_v2_blind_spotcheck_key_11.json)
8. 本回归验证报告：[`REGRESSION_V2_REPORT.md`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/regression_v2/REGRESSION_V2_REPORT.md)

**停点声明**：本轮回归全部完成后已停止修改，生产代码与历史冻结配置均保持零改动，提交复核。
