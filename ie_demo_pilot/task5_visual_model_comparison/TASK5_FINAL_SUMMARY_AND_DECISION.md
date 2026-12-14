# Task 5 终版总结与 Task 3 预测试配置锁定

> **定位与边界声明**：本文汇总阶段 0 视觉模型对比（Checkpoint 0 → 53 条 A/B/C → 35 条真人静音视频盲审 → Group D FERV39k 四组对照 → Task 5C 单变量反事实消融）的全部证据，并锁定即将启动的 **Task 3 预测试专用配置**。**生产默认配置（HSEmotion P0 RGB、`config/policy_thresholds.json`、`affective/perception/audio_detector.py` 中的中文词典“讨厌”归类）全部保持原样，暂不做生产替换。**

---

## 1. 全链路研究推进与核心证据汇总

### 1.1 Checkpoint 0：Apple M5 工程可行性（通过）
- 硬件与软件：Apple Silicon M5（16 GB）、`Python 3.12.13`、`PyTorch 2.15.0`（MPS 可用）、`onnxruntime 1.24.4`、`OpenCV 4.13.0`。
- `MAE-DFER`（16 层 LGI-Former，84.88M 参数，纯 PyTorch 实现，零 `timm`/`einops`/`decord` 额外依赖，`strict=True` 加载 519 张量无缺无余）：
  - **MPS `fp32` 实测**：单段 16 帧纯前向 P50 `57.0 ms`（53 条批跑 P50 `75.8 ms` / P95 `94.6 ms`），快于 16 帧 HSEmotion ONNX CPU（P50 `90.8 ms`）；显存稳态 `323.8 MB`；与 CPU `fp32` 数值误差 `max_abs_diff = 0.0`、`cos = 1.0`。

### 1.2 四组视觉模型全量对照（旧诊断 18 条双盲 + 新分层 35 条单人盲审）

53 条样本全部 `100%` 有效（零失败、零人脸漏检）；Group B / C / D 经 `SHA-256` 校验使用完全相同的 16 帧索引与 YuNet 裁剪图，且四组共享完全相同的音频、文本、融合函数与受控上下文。

| 评估基准与核心子集 | Group A (HSE 5f RGB) | Group B (HSE 16f RGB) | **Group C (MAE-DFER DFEW Fold 1)** | Group D (MAE-DFER FERV39k) |
| --- | :---: | :---: | :---: | :---: |
| **旧 18 条 — S2 静音双盲共识 (`n=13`)** | `5/13 (38.5%)` / Brier `0.913` | `5/13 (38.5%)` / Brier `0.876` | `7/13 (53.8%)` / Brier `0.572` | `8/13 (61.5%)` / Brier `0.525` |
| **旧 18 条 — 已知视觉伪冲突 (`n=5`) 伪追问消除** | `0/5` | `0/5` | **`4/5`** (`rank_02/08/09/task1`) | `3/5` (`task1_pilot` 退回 `anger`) |
| **新 35 条 — 全量 vs 真人静音盲审 (`n=35`)** | `13/35 (37.1%)` / F1 `0.295` | `13/35 (37.1%)` / F1 `0.298` | `12/35 (34.3%)` / F1 `0.270` | `11/35 (31.4%)` / F1 `0.237` ❌ |
| **新 35 条 — 视觉清晰 (`clarity>=4`, `n=24`)** | `10/24 (41.7%)` | `10/24 (41.7%)` | `9/24 (37.5%)` | `6/24 (25.0%)` ❌ |
| **新 35 条 — 清晰且音画一致 (`n=8`, 最该直答)** | `2/8 (25.0%)` / `0 DIR` | `2/8 (25.0%)` / `0 DIR` | **`5/8 (62.5%)` / F1 `0.708` / `2 DIR`** | `3/8 (37.5%)` / `2 DIR` |
| **新 35 条 — 可信歧义 (`n=27`, 应守谨慎)** | `0 DIR / 0 TENT / 27 CONF` | `0 DIR / 1 TENT / 26 CONF` | `1 DIR (new_27) / 9 TENT / 17 CONF` | `0 DIR / 9 TENT / 18 CONF` |
| **新 35 条 — 真实校准 10-bin ECE / Brier** | `0.1301` / `0.7587` | `0.1907` / `0.7506` | `0.3556` / `0.9629`（原始） | `0.2941` / `0.8803` |
| **新 35 条 — 预测类别偏置诊断** | `82.9%` 坍缩 `sad+dis` | `77.1%` 坍缩 `sad+dis` | `17/35` 判 `anger`（`13` 误报），`neutral=5` | `18/35` 判 `anger`（`14` 误报），**`neutral=0`** ❌ |

*(新 35 条真人静音视频盲审由 1 名独立评审完成，`35/35` 完播率 `1.0`、零拖拽，与 EmotionTalk 整段多模态标注一致率为 `21/35 = 60.0%`，证实整段标注不可等同于纯视觉真值，如 `new_30_disgust_maj` 真人盲审即为 `anger` 清晰度 4/5。)*

### 1.3 Task 5C 单变量反事实隔离关键结论
在固定同一条视觉与音频的条件下逐一改动单一变量，得到四条硬结论：
1. **现役 HSEmotion 无法通过调权重或放宽熵门槛解锁清晰 `DIRECT`**：无论将视觉权重降至 `0.70 / 0.50 / 0.35` 或将 `moderate_entropy` 放宽至 `0.65`，HSE 5f 在新 35 条清晰一致子集上始终 **`0/8 DIRECT`**（根因是音画仍不一致，未加权 JS 冲突持续超限）。
2. **`FERV39k` 明确淘汰**：未缓解 `anger` 过预测（`18/35`），且在全部 53 条中 `0` 次预测 `neutral`，新 35 条清晰子集仅 `6/24`。
3. **平缓文本分布起到关键安全刹车作用，不可删除或硬拉尖**：仅将文本拉尖到 `0.85` 并不能让 `task1_pilot` / `new_11_anger_5of5` 通过 `H<0.50`；而移除文本（纯音画）会使新 35 条歧义组误放 `DIRECT` 从 `1` 条暴涨至 `8` 条。
4. **有效且可解释的校准组合**：
   - 对 **MAE-DFER DFEW Fold 1** 应用统一温度缩放 **`T=1.5`**，可将新 35 条真实 10-bin **ECE 直接砍半（`0.3556 → 0.1815`）**、过度自信缺口砍半（`+0.298 → +0.136`）、Brier 从 `0.9629` 降至 `0.8507`，同时将歧义组 `CONFIRM` 守卫由 `17/27` 提回 **`19/27`**；
   - 单独放宽 `moderate_entropy` 至 `0.62` 可使未缩放 C 组清晰直答翻倍且零新增歧义漏放；与 `T=1.5` 配合构成兼顾校准与直答能力的预测试起点。
   - **视觉权重备注**：YuNet 人脸框置信度（`~0.93`）与表情识别可靠度存在概念混用，但单变量将视觉权重硬砍半会导致歧义组 `CONFIRM` 明显下降（`17→12`）与融合命中轻微下跌，因此本轮暂不激进砍半，仅记录为后续独立消融项。

---

## 2. 拍板锁定的 Task 3 预测试专用配置（非生产默认）

| 配置项 | 本轮 Task 3 预测试锁定值 | 与生产默认的关系 |
| --- | --- | --- |
| **视觉模型** | `MAE-DFER`（官方 DFEW Fold 1，`strict=True`，16 帧 YuNet 裁剪，**MPS `fp32`**） | **仅用于 Task 3 独立接入试验**；生产默认保持 HSEmotion P0 RGB 不变 |
| **温度校准** | **`T = 1.5`**（仅对 7 类 logits 做统一温度缩放） | 独立配置参数，零类别先验微调 |
| **策略阈值** | `moderate_entropy = 0.62`（其余沿用 `0.3-pilot-draft`；另跑邻近阈值对照如 `0.58 / 0.62 / 0.66`） | 保存于独立预测试配置文件 `config/task3_pilot_thresholds.json`；生产 `config/policy_thresholds.json` 零改动 |
| **中文文本词典** | **保持原样（`"讨厌"` 暂不改动）** | 严格控制变量；先在真实生成回复中检验实际效果，若要改词典后续单独对照 |
| **实验材料与定版原则** | **12 个全新未见情境 × 3 组（`Ours` / `EmotionOnly` / `Direct-LLM`）真实回复对比** | 跑完后看实际回复质量再决定是否定版替换生产；若本轮后再调参数，正式 Study 1 必须使用另一批全新材料验证 |

---

## 3. Task 5 全量产物索引

- Checkpoint 0 测速报告：[checkpoint0_mae_dfer_dfew_fold1_benchmark.json](file:///Users/appleg/.gemini/antigravity/brain/db74da2c-78c9-42d5-bac4-614933a5fa33/scratch/checkpoint0_mae_dfer_dfew_fold1_benchmark.json)
- 锁定 53 条样本清单与配置快照：[task5_manifest_53.json](outputs/task5_manifest_53.json) / [task5_frozen_config_snapshot.json](outputs/task5_frozen_config_snapshot.json)
- 53 条三组对比报告与数据：[TASK5_VISUAL_MODEL_COMPARISON_REPORT.md](TASK5_VISUAL_MODEL_COMPARISON_REPORT.md) / [task5_summary.json](outputs/task5_summary.json)
- 新 35 条真人静音视频盲审原始记录与解盲分析：[reviewer_1_blind_review_35.csv](blind_review_35/results/real/reviewer_1/reviewer_1_blind_review_35.csv) / [task5_new_35_blind_review_analysis.json](outputs/task5_new_35_blind_review_analysis.json)
- Group D (FERV39k) 四组对照汇总：[task5_4way_comparison_summary.json](outputs/task5_4way_comparison_summary.json)
- Task 5C 单变量反事实消融数据：[task5c_counterfactual_ablation.json](outputs/task5c_counterfactual_ablation.json)
