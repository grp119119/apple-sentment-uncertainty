# Task 4 人工视觉盲审方案与模拟导出——第三方独立审核材料包

## 1. 本材料包定位与盲审边界

本审核包用于正式发放给两位人类评审前的**实验设计与导出可复算性预审**（Task 4 探索性人工视觉诊断，18 条 EmotionTalk 匿名样本 `B01–B18`，`schema_version = task4_blind_review_v2`）。

- **已留在本地、未包含在本审核包中的敏感材料**：
  - 评审访问码与哈希注册表（`PRIVATE_REVIEWER_CODES.txt`、`access_registry.json`）；
  - 样本解盲映射表（`blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`）；
  - 模型预测输出与原始数据集人工标注日志（`task4_visual_per_frame_audit.jsonl`、`task2_screening_log.jsonl`）。
  - *注：上述映射与模型输出仅在两位正式评审完成提交并终态锁定后，再单独提供用于复算“人工 vs 模型”分歧。*
- **当前验收状态如实说明**：
  - **后端自动化安全、隔离与双评审全流程验收**：`18 / 18` 通过，见 `acceptance_verification_log.json`；
  - **真实 Chrome 实机验收（C1–C5）**：已于 `2026-12-10` 在 `Google Chrome 158.0.8127.108` 下完成模拟账号全流程实机验收，**`5 / 5` 项全部通过**（附 C2 自定义进度条 `<div>` 自动化点击工具限制的透明说明），详见 `chrome_live_verification_record.md`、`ACCEPTANCE_REPORT.md` 第 3 节及真实 Chrome 端到端导出副本 `chrome_live_sim_reviewer_1_blind_review_v2.{csv,json}`；正式目录 `results/real/` 严格保持 `0` 个文件。

---

## 2. 本审核包文件清单

| 文件名 | 内容说明 |
| --- | --- |
| `THIRD_PARTY_REVIEW_BRIEF.md` | 本审核说明与两道请独立回答的核查问题 |
| `PROTOCOL.md` | 正式实验协议（两阶段锁定流程、题序随机化、播放单次连续校验与覆盖门槛、方法学边界） |
| `ACCEPTANCE_REPORT.md` | 验收总报告（含后端 18/18 自动化验收与真实 Chrome 158 C1–C5 实机验收结果） |
| `chrome_live_verification_record.md` | 真实 Chrome 158 实机验收独立记录（C1–C5 逐项实测证据、播放遥测分布与工具限制说明） |
| `acceptance_verification_log.json` | 后端 18/18 自动化验收与安全测试机器日志 |
| `sim_reviewer_1_blind_review_v2.csv` | 双评审复算模拟样例 1（UTF-8-BOM CSV，按 `B01–B18` 排序，对应 `acceptance_verification_log.json`） |
| `sim_reviewer_1_blind_review_v2.json` | 双评审复算模拟样例 1（完整 JSON，含两阶段独立题序与播放遥测） |
| `sim_reviewer_2_blind_review_v2.csv` | 双评审复算模拟样例 2（UTF-8-BOM CSV，按 `B01–B18` 排序，对应 `acceptance_verification_log.json`） |
| `sim_reviewer_2_blind_review_v2.json` | 双评审复算模拟样例 2（完整 JSON，含两阶段独立题序与播放遥测） |
| `chrome_live_sim_reviewer_1_blind_review_v2.csv` | 真实 Chrome 158 端到端模拟导出副本（UTF-8-BOM CSV，含真实浏览器 `<video>` 播放遥测） |
| `chrome_live_sim_reviewer_1_blind_review_v2.json` | 真实 Chrome 158 端到端模拟导出副本（完整 JSON，含 18 条静音视频真实播放耗时与覆盖率） |

---

## 3. 请第三方独立回答的两个核心核查问题

1. **固定阶段顺序与论文结论边界**：
   固定**先看静态五帧拼图、锁定后再看静音视频**的顺序，能合理支持哪些论文/诊断结论？哪些结论不能由此得出？请检查 `PROTOCOL.md` 是否已经明确、充分地说明了“阶段差异可能同时受到素材形式（静 vs 动）、重复观看熟悉度和疲劳影响”这一方法学边界。
2. **仅凭模拟导出的独立可复算性**：
   仅凭本包中的两份双评审模拟导出（`sim_reviewer_1_blind_review_v2.{csv,json}` 与 `sim_reviewer_2_blind_review_v2.{csv,json}`），能否在不依赖任何私有代码的前提下，逐阶段独立复算：
   - 评审间原始一致数 / 原始一致率；
   - 「无法判断」（`cannot_judge`）的评审人数与样本条数；
   - 逐条评审分歧清单（及描述性 Cohen's κ）？
   请回复您的独立复算结果，并指出导出字段、命名或边界声明上是否仍有缺失或口径风险。
