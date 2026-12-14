# EmotionTalk 单样本真实接入报告（`G00001_02_01_002`）

## 1. 运行概览与文件路径

**结论**：EmotionTalk 第一条真实样本（`G00001_02_01_002`）已在不改模型、不改 Policy、不改 GUI、不调阈值的前提下端到端跑通视觉、音频、文本与多模态融合，零异常缺失；模型在真实音画分歧上输出了高跨模态冲突（`0.4862`）与极低前二概率差（`0.0244`），与事后核对的 5 人标注分歧方向吻合。

- **执行脚本与日志**：`ie_demo_pilot/run_emotiontalk_sample.py` → `ie_demo_pilot/outputs/emotiontalk_G00001_02_01_002_log.json`
- **视频路径**：`/Users/appleg/datasets/EmotionTalk/pilot_sample/Multimodal/mp4/G00001/G00001_02/G00001_02_01/G00001_02_01_002.mp4`（1080×1920，30 FPS，108 帧，3.60 秒）
- **音频路径**：`/Users/appleg/datasets/EmotionTalk/pilot_sample/G00001_02_01_002.m4a`（`AudioEmotionDetector.analyze_audio` 通过 `afconvert` 自动转为同目录 `.wav` 后推理）
- **事后比对标注**：`/Users/appleg/datasets/EmotionTalk/pilot_sample/Multimodal/json/G00001/G00001_02/G00001_02_01/G00001_02_01_002.json`（仅在融合完成后读取，`annotation_used_as_model_input = false`）
- **运行耗时**：音频+ASR+SER `6341.84 ms`（含本地模型首次冷加载）、视频 5 帧+聚合 `328.84 ms`、融合 `0.13 ms`、总推理 `6670.94 ms`。
- **代码改动范围**：仅在 `affective/perception/stream_coordinator.py` 为 `aggregate_visual_records()` 增加向后兼容的可选参数 `source: PerceptionSource = PerceptionSource.CAMERA`，以在离线实验中保留 `OFFLINE_DATASET` 来源。

---

## 2. 三模态实测输出

### 2.1 视频通道（均匀抽取 5 帧，`source = dataset`）

| 抽样序号 | 帧号 | 时间点（秒） | 检出人脸 | 信号质量 | 耗时（ms） | 主导情绪（概率） | 次高情绪（概率） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0.0000 | 是 | 0.9286 | 36.49 | `sadness` (0.9258) | `disgust` (0.0331) |
| 2 | 27 | 0.9000 | 是 | 0.9383 | 25.24 | `sadness` (0.6997) | `fear` (0.2342) |
| 3 | 54 | 1.8000 | 是 | 0.9361 | 26.32 | `sadness` (0.7090) | `fear` (0.2318) |
| 4 | 80 | 2.6667 | 是 | 0.9364 | 25.86 | `sadness` (0.9011) | `fear` (0.0602) |
| 5 | 107 | 3.5667 | 是 | 0.9369 | 26.27 | `sadness` (0.8716) | `fear` (0.0846) |
| **聚合结果** | **5/5 有效** | — | **是** | **0.9352** | — | **`sadness` (0.8212)** | **`fear` (0.1261)** |

### 2.2 音频与文本通道

| 通道 | 模型 | `source` | 可用 | 信号质量 | 主导情绪（概率） | 关键详情 |
| --- | --- | --- | --- | --- | --- | --- |
| 音频 SER | `iic/emotion2vec_plus_base` | `dataset` | 是 | 0.5000 | `neutral` (0.9021) | 次高 `surprise` (0.0960)，其余 < 0.002 |
| 文本 ASR+词典 | `iic/SenseVoiceSmall+zh_lexicon_v1` | `asr` | 是 | 0.5000 | `neutral` (0.5800) | ASR 转录：**“能接啊当然能接，为什么不接啊？”**；词典命中 `0`，回落中性先验（其余 6 类各 0.0700） |

---

## 3. 融合结果与不确定性指标

| 指标 | 实测值 | 说明 |
| --- | --- | --- |
| 融合主导情绪 | `sadness` (0.4154) | 与第二名 `neutral` (0.3910) 仅差 `0.0244` |
| 完整融合分布 | `sadness`: 0.4154, `neutral`: 0.3910, `fear`: 0.0790, `surprise`: 0.0472, `disgust`: 0.0279, `anger`: 0.0207, `joy`: 0.0187 | — |
| Valence / Arousal | `-0.3188` / `0.3792` | 融合效价偏负，低中唤醒 |
| 预测熵 (`predictive_entropy`) | `0.6843` | 处于中等偏高区间 |
| 前二概率差 (`top_two_margin`) | `0.0244` | 极窄间隔，前两名几乎持平 |
| 跨模态冲突 (`cross_modal_disagreement`) | `0.4862` | 视觉（`sadness` 0.82）与音频/文本（`neutral` 0.90/0.58）存在显著分歧 |
| 综合信号质量 / 模态覆盖率 | `0.6451` / `1.0000` | 3/3 模态均可用，`missingness = 0.0` |
| 异常与缺失 | 无（`[]`） | 全链路无报错 |

---

## 4. 事后人工标注比对（仅在推理完成后读取）

- **人工标注原文**：
  - 5 位标注员：A=`neutral`(信心9, 连续`-1`)、B=`angry`(信心9, 连续`-1`)、C=`sad`(信心5, 连续`-1`)、D=`neutral`(信心7, 连续`0`)、E=`neutral`(信心9, 连续`0`)。
  - 汇总标签：`emotion_result = "neutral"`，`Continuous label_result = -0.6`（偏负面）。
- **客观比对结果**：
  1. **离散多数票 vs 融合 Top-1**：人类多数票为 `neutral`（3/5），与音频（`neutral` 0.9021）和文本（`neutral` 0.5800）一致；融合 Top-1 为 `sadness`（0.4154），略高于 `neutral`（0.3910）。
  2. **效价方向一致**：人类连续情感分 `-0.6`（3 名标注员给 `-1`），融合效价 `-0.3188`，均偏向负面。
  3. **不确定性与人工分歧对应**：5 名人类标注员对该句同样存在分歧（`neutral / angry / sad`），而系统算出了极窄 `top_two_margin = 0.0244` 与显著 `cross_modal_disagreement = 0.4862`，没有把该句当作高确定性样本。

---

## 5. 观察到的技术问题与注意事项

1. **不同模态的 `signal_quality` 尺度尚未对齐**：视觉人脸检测置信度（`0.9352`）几乎是音频/文本（`0.5000`）的两倍，在加权融合中视觉占约 48.3% 权重，导致融合 Top-1 被视觉 `sadness` 拉过 `neutral`。
2. **音频转码缓存副作用**：`AudioEmotionDetector.analyze_audio()` 在直接传入 `.m4a` 时会在原音频同目录写入 `G00001_02_01_002.wav`。
3. **本报告仅基于单条样本**：不构成整体准确率、阈值合理性或策略优劣的统计结论。
