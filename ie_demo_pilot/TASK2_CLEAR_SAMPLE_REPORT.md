# 任务 2：低不确定性真实样本顺序筛查与配对策略对照报告

## 1. 复现配置与核心结论

**结论**：在 EmotionTalk 全部 19,250 条标注中筛出 11,698 条 5/5 人类离散情绪一致样本（含 `neutral`），以 `seed=42` 固定顺序逐条实跑后，前 16 条均因音画主导不一致与高不确定性被排除，**第 17 条（`G00007_02_11_002`，人工 5/5 `happy`）首次同时满足全部清晰条件**。对该冻结感知结果执行 Real-sample Paired Policy Comparison 后，**A 组与 B 组输出完全一致（`DIRECT → Affirmation and Reassurance`，`medium`，`certain`）**。本轮仅验证“清晰条件下两组可保持一致”的策略边界，**不代表策略阈值已获实证校准**。

- **代码提交（Commit SHA）**：`35e0c865d415bd728295e21f6322b6ff35c3e375`
- **随机种子与纳入范围**：`seed = 42`，包含全部 7 类情绪（含 `neutral`，不跳过 `neutral`）
- **标注索引位置**：`/Users/appleg/datasets/EmotionTalk/json_index/Multimodal/json/`（从原 `Multimodal.tar` 只读抽取全部 19,250 个 JSON，原始 TAR 未修改）
- **候选池统计**：总扫描 `19,250` 条 → 5/5 一致候选 `11,698` 条（`neutral`: 4202, `angry`: 2830, `happy`: 2436, `sad`: 760, `surprised`: 737, `fearful`: 402, `disgusted`: 331）
- **策略阈值文件**：`config/policy_thresholds.json`（`0.3-pilot-draft` / `PILOT_DRAFT_NOT_VALIDATED`，未改动、未新增阈值）
- **原始日志与产物**：
  - 完整候选顺序清单：`ie_demo_pilot/outputs/task2_unanimous_candidates_seed42.json`
  - 全部 17 次筛查逐条日志：`ie_demo_pilot/outputs/task2_screening_log.jsonl`
  - 首条通过样本全量感知日志：`ie_demo_pilot/outputs/emotiontalk_G00007_02_11_002_log.json`
  - A/B 对照日志：`ie_demo_pilot/outputs/real_sample_ab_G00007_02_11_002.json`
  - 汇总文件：`ie_demo_pilot/outputs/task2_summary.json`

---

## 2. 顺序筛查全记录（Rank 1 – Rank 17，无跳过、全部留档）

清晰门槛沿用既有策略中度边界：`visual/audio 有效`、`音画主导一致`、`conflict < 0.35`、`margin > 0.32`、`entropy < 0.50`、`signal_quality >= 0.45`、`data_coverage >= 0.50`、`ensemble_variance < 0.35`、`temporal_instability < 0.55`。

| Rank | Sample ID | 人工 5/5 | 视觉主导 | 音频主导 | 文本主导 | 熵 (<0.50) | Margin (>0.32) | 冲突 (<0.35) | 结果 | 排除原因摘要 |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `G00004_65_05_009` | angry | sadness | anger | anger | 0.6323 | 0.2199 | 0.5792 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 2 | `G00008_44_11_021` | angry | surprise | anger | neutral | 0.8800 | 0.1585 | 0.5340 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 3 | `G00007_35_11_029` | happy | joy | disgust | neutral | 0.7504 | 0.1820 | 0.3239 | 排除 | 音画不一致; Margin/熵不达标 |
| 4 | `G00003_19_13_027` | angry | disgust | neutral | anger | 0.8066 | 0.0939 | 0.4072 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 5 | `G00005_08_10_016` | happy | joy | anger | neutral | 0.8117 | 0.2465 | 0.4565 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 6 | `G00006_35_07_031` | angry | sadness | anger | anger | 0.7511 | 0.3955 | 0.3657 | 排除 | 音画不一致; 冲突/熵不达标 |
| 7 | `G00004_08_05_003` | happy | joy | neutral | neutral | 0.7374 | 0.0633 | 0.4847 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 8 | `G00009_45_14_024` | angry | fear | anger | anger | 0.8391 | 0.2412 | 0.4771 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 9 | `G00009_50_14_017` | angry | sadness | anger | anger | 0.6694 | 0.2755 | 0.4997 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 10 | `G00006_26_07_027` | surprised | disgust | surprise | neutral | 0.7907 | 0.2978 | 0.5413 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 11 | `G00005_46_06_004` | sad | sadness | neutral | neutral | 0.7918 | 0.0551 | 0.3378 | 排除 | 音画不一致; Margin/熵不达标 |
| 12 | `G00001_31_01_010` | angry | sadness | surprise | neutral | 0.8282 | 0.1503 | 0.6339 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 13 | `G00008_55_07_015` | angry | sadness | surprise | neutral | 0.7635 | 0.2127 | 0.7166 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 14 | `G00005_08_06_046` | happy | joy | neutral | neutral | 0.7180 | 0.2191 | 0.3962 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| 15 | `G00007_38_14_029` | neutral | sadness | neutral | neutral | 0.7454 | 0.3337 | 0.2688 | 排除 | 音画不一致; 熵不达标 |
| 16 | `G00009_19_12_024` | neutral | surprise | anger | neutral | 0.8126 | 0.0733 | 0.6894 | 排除 | 音画不一致; 冲突/Margin/熵不达标 |
| **17** | **`G00007_02_11_002`** | **happy** | **joy (0.8449)** | **joy (1.0000)** | **joy (0.5500)** | **0.4140** | **0.7241** | **0.1469** | **通过** | **全部 10 项指标通过** |

---

## 3. 首条通过样本的 A/B 配对策略对照（`G00007_02_11_002`）

沿用与任务 1 完全相同的受控上下文（预设实验条件，非 EmotionTalk 原始标注）：`user_initiated=true`、`privacy=private`、`receptive=true`、`interaction_stage=supporting`、`user_need=UNKNOWN`、`time_pressure=low`、`safety_allows_intervention=true`、`history=HistoryRecord()`；零重新推理、零 LLM 调用。

- **输入指纹校验**：`shared_input_sha256 = a65ded2c0eeb9d3a063873ef0f0f8853a378d9ee3c3ef1e62f4f5c0d582130d1`（A 执行前后 = B 执行前后，`ab_input_identical = true`，`input_mutated = false`）。
- **融合状态**：主导 `joy (0.8017)`、`valence = +0.5768`、`arousal = 0.5445`（≥ `0.45`，基础强度 `medium`）、`signal_quality = 0.6534`、`data_coverage = 1.0`、`ensemble_variance = 0.0`、`temporal_instability = 0.0`。

| 维度 | A 组（`UncertaintyAwarePolicy` / `0.3-pilot-draft`） | B 组（`EmotionOnlyPolicy` / `0.3-baseline`） | 是否变化 |
| --- | --- | --- | --- |
| `mode` | `DIRECT` | `DIRECT` | 否 |
| `support_action` | `Affirmation and Reassurance` | `Affirmation and Reassurance` | 否 |
| `intensity` | `medium` | `medium` | 否 |
| `epistemic_style` | `certain` | `certain` | 否 |
| `reasons` | `positive affect favors affirmation`; `the affect estimate is sufficiently clear for direct support` | `positive affect favors affirmation`; `baseline intentionally ignores perceptual uncertainty` | — |

---

## 4. 任务 1 vs 任务 2 对比与筛查暴露的真实问题

| 样本 | 感知状态 | 熵 / Margin / 冲突 | A 组决策 | B 组决策 | A/B 是否分叉 |
| --- | --- | --- | --- | --- | --- |
| 任务 1：`G00001_02_01_002` | 音画冲突（视觉 `sadness` vs 音频 `neutral`） | `0.6843 / 0.0244 / 0.4862` | `CONFIRM → Question (low, confirmatory)` | `DIRECT → Reflection of Feelings (low, certain)` | **是** |
| 任务 2：`G00007_02_11_002` | 音画一致（三路均为 `joy`） | `0.4140 / 0.7241 / 0.1469` | `DIRECT → Affirmation and Reassurance (medium, certain)` | `DIRECT → Affirmation and Reassurance (medium, certain)` | **否（完全一致）** |

**筛查过程暴露的 2 个重要实证现象（供任务 3 与任务 4 重点分析）**：
1. **高排除率（16/17 样本存在音画主导不一致）**：在 17 条 5/5 人类一致样本中，音频模型对 `angry/neutral/surprise` 较敏感，但视觉 `HSEmotion` 对动态说话人脸上的 `angry`（7/7 条）与 `neutral`（2/2 条）均未输出一致主导类，而是频繁判为 `sadness / fear / disgust / surprise`。这说明当前真实系统下的感知不确定性很大一部分来源于跨模态模型偏差。
2. **标注内离散与连续分歧再次出现**：`G00007_02_11_002` 的 5 位标注员全部给离散标签 `happy`（4 人信心 9，1 人信心 7），但其中 4 人连续极性给了 `-1`（均分 `-0.4`，ASR 转录为“放天在看那个贞子。”），提示 EmotionTalk 的连续极性受谈论话题影响，不能与离散表情标签简单划等号。
