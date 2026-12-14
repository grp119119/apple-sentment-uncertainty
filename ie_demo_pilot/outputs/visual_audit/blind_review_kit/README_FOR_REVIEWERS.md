# Task 4 独立人工视觉盲审指南（两名独立审核者）

## 盲审原则
1. **切勿提前打开**上级目录中的 `blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json`（含原始样本号、人工标签与模型预测）。
2. 两名审核者**独立完成**，分别填写 `reviewer_1_blind_sheet.csv` 与 `reviewer_2_blind_sheet.csv`，完成后再交叉比对一致性（Cohen's κ / 原始一致率）。
3. 全部 18 条静音视频均已剥离音轨，**请仅依据视觉信息作答**。

## 逐条审查步骤（每条建议按顺序完成）
1. 先打开 `contact_sheets_blind/Bxx.jpg`（5 张均匀抽样帧，白框标出系统实际裁剪的目标人脸）：
   - `target_face_ok`：`是` / `切到旁人` / `多人选错` / `无人脸` / `无法判断`
   - `visual_quality_issue`：`正常` / `模糊` / `闭眼` / `大侧脸` / `遮挡` / `裁剪切掉眉眼嘴` / `其他`
   - `emotion_from_5frames`（仅看静态 5 帧）：`anger` / `disgust` / `fear` / `joy` / `sadness` / `surprise` / `neutral` / **`无法判断`**
2. 再播放 `muted_videos_blind/Bxx.mp4`（完整静音视频）：
   - `emotion_from_muted_video`（看完静音动态视频）：`anger` / `disgust` / `fear` / `joy` / `sadness` / `surprise` / `neutral` / **`无法判断`**
3. 填写 `confidence_1_to_5`（1=极不确定，5=非常确定）及简短 `notes`（例如“嘴一直在说话但看不出生气”“只看图看不出来，看视频微表情明显生气”）。

> **特别提醒**：如果纯看视觉确实无法区分情绪（例如说话口型干扰或缺乏明显面部表情），**请直接填写 `无法判断`**，不要硬猜！`无法判断` 本身就是区分“模型偏差”与“真实视觉歧义/标签粒度差异”的关键科学证据。
