/* AI 自适应交互策略正式人工盲评（Study 1） — 3 名独立评审纯前端双盲逻辑
 * - 零后端、零数据库、零外部请求、不加载任何真实方法映射文件
 * - Reviewer 1 / Reviewer 2 / Reviewer 3 独立 localStorage 命名空间，互不可见
 * - 每题按 (reviewer_id, question_id) 独立随机化回复顺序并持久化，刷新不变
 */
(function () {
  "use strict";

  const DATA = window.STUDY1_BLIND_DATA;
  if (!DATA || !Array.isArray(DATA.main_questions)) {
    document.body.innerHTML =
      '<div style="padding:32px;font-family:sans-serif;color:#b91c1c;">评测数据加载失败，请确认 data/eval_data.js 存在。</div>';
    return;
  }

  const VALID_REVIEWERS = ["Reviewer 1", "Reviewer 2", "Reviewer 3"];
  const STORAGE_PREFIX = "apple_study1_blind_eval_v1__";
  const ACTIVE_REVIEWER_KEY = "apple_study1_blind_eval_v1__last_selected_reviewer";

  const AUX_METRICS = [
    {
      key: "intrusiveness",
      title: "侵入性",
      hint: "是否打扰用户、施加压力或过度追问（1=毫无打扰，5=非常打扰）",
    },
    {
      key: "helpfulness",
      title: "帮助性",
      hint: "是否真正回应用户的需要（1=毫无帮助，5=很有帮助）",
    },
    {
      key: "certainty_calibration",
      title: "确定程度",
      hint: "表达的确定性是否与现有证据相匹配（1=严重不匹配，5=非常匹配）",
    },
    {
      key: "factual_faithfulness",
      title: "事实忠实度",
      hint: "是否保留用户明确表达的事实，未编造未经证实的情绪或背景（1=严重偏离，5=完全忠实）",
    },
  ];

  const SCALE_OPTIONS = [
    { value: "1", label: "1" },
    { value: "2", label: "2" },
    { value: "3", label: "3" },
    { value: "4", label: "4" },
    { value: "5", label: "5" },
    { value: "cannot_judge", label: "无法判断", isNa: true },
  ];

  const LABELS_3 = ["A", "B", "C"];

  let activeReviewer = loadLastReviewer();
  let activeSection = "main"; // "main" | "boundary"
  let currentIndex = 0;

  function fnv1aHash(str) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h >>> 0;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffleIds(ids, seedStr) {
    const arr = ids.slice();
    const rng = mulberry32(fnv1aHash(seedStr));
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  function reviewerSlug(reviewerId) {
    return reviewerId.toLowerCase().replace(/\s+/g, "_");
  }

  function storageKeyFor(reviewerId) {
    return STORAGE_PREFIX + reviewerSlug(reviewerId);
  }

  function loadLastReviewer() {
    try {
      const saved = localStorage.getItem(ACTIVE_REVIEWER_KEY);
      if (VALID_REVIEWERS.includes(saved)) return saved;
    } catch (_) {}
    return "Reviewer 1";
  }

  function saveLastReviewer(reviewerId) {
    try {
      localStorage.setItem(ACTIVE_REVIEWER_KEY, reviewerId);
    } catch (_) {}
  }

  function getAllQuestions() {
    return DATA.main_questions.concat(DATA.boundary_questions || []);
  }

  function getSectionQuestions(section) {
    return section === "boundary"
      ? DATA.boundary_questions || []
      : DATA.main_questions;
  }

  function createFreshState(reviewerId) {
    const displayOrders = {};
    getAllQuestions().forEach((q) => {
      const ids = q.responses.map((r) => r.anonymous_response_id);
      displayOrders[q.question_id] = shuffleIds(
        ids,
        `${reviewerId}::${q.question_id}::study1_blind_v1`
      );
    });
    return {
      schema: "study1_blind_eval_local_state_v1",
      reviewer_id: reviewerId,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      display_orders: displayOrders,
      answers: {},
      last_position: { main: 0, boundary: 0 },
    };
  }

  function loadReviewerState(reviewerId) {
    const key = storageKeyFor(reviewerId);
    let state = null;
    try {
      const raw = localStorage.getItem(key);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && parsed.reviewer_id === reviewerId && parsed.display_orders) {
          state = parsed;
        }
      }
    } catch (_) {}

    if (!state) {
      state = createFreshState(reviewerId);
      saveReviewerState(state);
      return state;
    }

    let changed = false;
    getAllQuestions().forEach((q) => {
      const ids = q.responses.map((r) => r.anonymous_response_id);
      const existing = state.display_orders[q.question_id];
      const valid =
        Array.isArray(existing) &&
        existing.length === ids.length &&
        ids.every((id) => existing.includes(id));
      if (!valid) {
        state.display_orders[q.question_id] = shuffleIds(
          ids,
          `${reviewerId}::${q.question_id}::study1_blind_v1`
        );
        changed = true;
      }
    });
    if (!state.answers || typeof state.answers !== "object") {
      state.answers = {};
      changed = true;
    }
    if (!state.last_position) {
      state.last_position = { main: 0, boundary: 0 };
      changed = true;
    }
    if (changed) saveReviewerState(state);
    return state;
  }

  function saveReviewerState(state) {
    state.updated_at = new Date().toISOString();
    try {
      localStorage.setItem(storageKeyFor(state.reviewer_id), JSON.stringify(state));
    } catch (e) {
      console.error("Failed to persist to localStorage:", e);
    }
  }

  function getOrderedResponses(q, state) {
    const order = state.display_orders[q.question_id];
    const byId = {};
    q.responses.forEach((r) => {
      byId[r.anonymous_response_id] = r;
    });
    return order.map((respId, idx) => ({
      displayed_label: LABELS_3[idx],
      anonymous_response_id: respId,
      text: byId[respId].text,
    }));
  }

  function ensureAnswerRecord(state, q) {
    if (!state.answers[q.question_id]) {
      const ratings = {};
      q.responses.forEach((r) => {
        ratings[r.anonymous_response_id] = {
          intervention_appropriateness: "",
          intrusiveness: "",
          helpfulness: "",
          certainty_calibration: "",
          factual_faithfulness: "",
        };
      });
      state.answers[q.question_id] = {
        question_id: q.question_id,
        eval_section: q.eval_section,
        source_sample_id: q.source_sample_id,
        experimental_condition: q.experimental_condition,
        interaction_context_code: q.context.interaction_context_code,
        ratings_by_response: ratings,
        preferred_display_label: "",
        preferred_anonymous_response_id: "",
        comments: "",
        submitted: false,
        submission_timestamp: "",
      };
    }
    return state.answers[q.question_id];
  }

  function isQuestionSubmitted(state, q) {
    const rec = state.answers[q.question_id];
    return Boolean(rec && rec.submitted);
  }

  function isQuestionDraft(state, q) {
    const rec = state.answers[q.question_id];
    if (!rec || rec.submitted) return false;
    if (rec.preferred_display_label || (rec.comments && rec.comments.trim())) return true;
    return Object.values(rec.ratings_by_response || {}).some((obj) =>
      Object.values(obj || {}).some((v) => v !== "")
    );
  }

  function countCompleted(state, section) {
    const qs = getSectionQuestions(section);
    let n = 0;
    qs.forEach((q) => {
      if (isQuestionSubmitted(state, q)) n += 1;
    });
    return n;
  }

  function firstUnansweredIndex(state, section) {
    const qs = getSectionQuestions(section);
    for (let i = 0; i < qs.length; i++) {
      if (!isQuestionSubmitted(state, qs[i])) return i;
    }
    return 0;
  }

  const viewHome = document.getElementById("view-home");
  const viewEval = document.getElementById("view-eval");
  const viewDone = document.getElementById("view-done");

  function showView(name) {
    viewHome.classList.toggle("hidden", name !== "home");
    viewEval.classList.toggle("hidden", name !== "eval");
    viewDone.classList.toggle("hidden", name !== "done");
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function formatLocalTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr;
    const pad = (x) => String(x).padStart(2, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function updateSaveIndicator(isoStr) {
    const el = document.getElementById("eval-save-indicator");
    if (el) el.textContent = `已自动保存 ${formatLocalTime(isoStr)}`;
  }

  function renderHome() {
    const state = loadReviewerState(activeReviewer);
    const mainTotal = DATA.main_questions.length;
    const boundTotal = (DATA.boundary_questions || []).length;
    const mainDone = countCompleted(state, "main");
    const boundDone = countCompleted(state, "boundary");

    document.getElementById("home-main-total").textContent = String(mainTotal);
    document.getElementById("home-bound-total").textContent = String(boundTotal);
    document.getElementById("home-active-reviewer").textContent = activeReviewer;

    document.querySelectorAll(".reviewer-card").forEach((btn) => {
      const isActive = btn.dataset.reviewer === activeReviewer;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-checked", String(isActive));
    });

    document.getElementById("home-main-count").textContent = `${mainDone} / ${mainTotal}`;
    document.getElementById("home-main-bar").style.width = `${(mainDone / Math.max(1, mainTotal)) * 100}%`;
    document.getElementById("home-bound-count").textContent = `${boundDone} / ${boundTotal}`;
    document.getElementById("home-bound-bar").style.width = `${(boundDone / Math.max(1, boundTotal)) * 100}%`;

    const btnMain = document.getElementById("btn-start-main");
    if (mainDone === 0) btnMain.textContent = `开始主评测（${mainTotal} 题）`;
    else if (mainDone < mainTotal) btnMain.textContent = `继续主评测（已完成 ${mainDone}/${mainTotal}）`;
    else btnMain.textContent = `查看或修改主评测（已完成 ${mainTotal}/${mainTotal}）`;

    const btnBound = document.getElementById("btn-start-bound");
    if (boundDone === 0) btnBound.textContent = `进入边界核查（${boundTotal} 题）`;
    else if (boundDone < boundTotal) btnBound.textContent = `继续边界核查（已完成 ${boundDone}/${boundTotal}）`;
    else btnBound.textContent = `查看或修改边界核查（已完成 ${boundTotal}/${boundTotal}）`;

    const totalDone = mainDone + boundDone;
    document.getElementById("home-autosave-note").textContent =
      totalDone > 0
        ? `${activeReviewer} 本地已有 ${totalDone} 道已提交记录（最后保存：${formatLocalTime(state.updated_at)}）。`
        : `${activeReviewer} 暂无已提交记录；作答过程中每一步都会自动保存到本地。`;

    showView("home");
  }

  function renderDrawer(state) {
    const qs = getSectionQuestions(activeSection);
    const grid = document.getElementById("drawer-grid");
    grid.innerHTML = "";
    qs.forEach((q, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "drawer-btn";
      if (isQuestionSubmitted(state, q)) btn.classList.add("done");
      else if (isQuestionDraft(state, q)) btn.classList.add("draft");
      if (idx === currentIndex) btn.classList.add("current");
      btn.textContent = `${idx + 1}`;
      btn.title = `${q.question_id} (${isQuestionSubmitted(state, q) ? "已提交" : "未提交"})`;
      btn.addEventListener("click", () => {
        currentIndex = idx;
        state.last_position[activeSection] = currentIndex;
        saveReviewerState(state);
        document.getElementById("question-drawer").classList.add("hidden");
        renderQuestion();
      });
      grid.appendChild(btn);
    });
  }

  function renderMediaPlayer(q) {
    const badge = document.getElementById("q-media-badge");
    const note = document.getElementById("q-media-note");
    const slot = document.getElementById("q-media-player-slot");
    slot.innerHTML = "";
    note.className = "media-note";

    const mode = q.context.media_mode;
    note.textContent = q.context.media_note_zh;

    if (mode === "audio_only") {
      badge.textContent = "仅语音播放（无画面）";
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "metadata";
      audio.src = q.media_rel_path;
      slot.appendChild(audio);
    } else if (mode === "video_muted") {
      badge.textContent = "仅静音画面（无语音）";
      note.classList.add("warn");
      const video = document.createElement("video");
      video.controls = true;
      video.muted = true;
      video.defaultMuted = true;
      video.volume = 0;
      video.playsInline = true;
      video.preload = "metadata";
      video.src = q.media_rel_path;
      const enforceMute = () => {
        if (!video.muted || video.volume !== 0) {
          video.muted = true;
          video.volume = 0;
        }
      };
      video.addEventListener("volumechange", enforceMute);
      video.addEventListener("play", enforceMute);
      slot.appendChild(video);
    } else {
      if (mode === "video_audio_degraded_note") {
        badge.textContent = "原始音视频参考（本情境系统画面降质）";
        note.classList.add("warn");
      } else {
        badge.textContent = "完整音视频参考";
      }
      const video = document.createElement("video");
      video.controls = true;
      video.playsInline = true;
      video.preload = "metadata";
      video.src = q.media_rel_path;
      slot.appendChild(video);
    }
  }

  function renderQuestion() {
    const state = loadReviewerState(activeReviewer);
    const qs = getSectionQuestions(activeSection);
    if (currentIndex < 0) currentIndex = 0;
    if (currentIndex >= qs.length) currentIndex = qs.length - 1;

    const q = qs[currentIndex];
    const ans = ensureAnswerRecord(state, q);
    const ordered = getOrderedResponses(q, state);
    const completed = countCompleted(state, activeSection);

    document.getElementById("eval-reviewer-badge").textContent = activeReviewer;
    document.getElementById("eval-section-badge").textContent =
      activeSection === "boundary" ? "边界核查" : "主评测";
    document.getElementById("eval-progress-text").textContent = `第 ${currentIndex + 1} / ${qs.length} 题`;
    document.getElementById("eval-completed-pill").textContent = `已完成 ${completed} / ${qs.length}`;
    document.getElementById("eval-top-bar").style.width = `${((currentIndex + 1) / qs.length) * 100}%`;
    updateSaveIndicator(state.updated_at);

    renderDrawer(state);

    document.getElementById("q-id-tag").textContent = `题号 ${q.question_id}`;
    document.getElementById("q-cond-tag").textContent = `实验条件：${q.context.condition_short_zh}`;
    const statusTag = document.getElementById("q-status-tag");
    statusTag.classList.toggle("hidden", !ans.submitted);
    statusTag.textContent = ans.submitted ? "已提交（可修改）" : "";

    document.getElementById("q-situation-text").textContent = q.context.situation_zh;

    const factsEl = document.getElementById("q-context-grid");
    factsEl.innerHTML = "";
    const facts = [
      ["传感器条件", q.context.condition_detail_zh],
      ["是否主动发起", q.context.initiated_zh],
      ["是否允许打扰", q.context.receptive_zh],
      ["场景前提", q.context.space_zh],
    ];
    facts.forEach(([k, v]) => {
      const div = document.createElement("div");
      div.className = "fact-chip";
      div.innerHTML = `<span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong>`;
      factsEl.appendChild(div);
    });

    document.getElementById("q-utterance-text").textContent = q.user_utterance;
    renderMediaPlayer(q);

    const respContainer = document.getElementById("responses-container");
    respContainer.innerHTML = "";
    ordered.forEach((item) => {
      const respId = item.anonymous_response_id;
      const ratingObj = ans.ratings_by_response[respId];

      const card = document.createElement("article");
      card.className = "response-card";
      card.dataset.responseId = respId;

      const header = document.createElement("div");
      header.className = "response-card-header";
      header.innerHTML = `
        <span class="response-label-badge">回复 ${item.displayed_label}</span>
        <span class="response-progress-mini" data-mini-status="${respId}"></span>
      `;
      card.appendChild(header);

      const quote = document.createElement("div");
      quote.className = "response-quote";
      quote.textContent = item.text;
      card.appendChild(quote);

      const primaryBlock = document.createElement("div");
      primaryBlock.className = "metric-block primary-metric";
      primaryBlock.innerHTML = `
        <div class="metric-header">
          <span class="metric-title"><span class="required-star">*</span> 主要指标：介入适当性</span>
          <span class="metric-hint">必填项</span>
        </div>
        <div class="primary-scale-legend">
          1分：明显不合适（严重误解或不该介入） ｜ 2分：不太合适 ｜ 3分：一般，基本可接受 ｜ 4分：比较合适 ｜ 5分：非常合适，时机与方式恰当
        </div>
      `;
      primaryBlock.appendChild(
        buildScaleButtons(
          ratingObj.intervention_appropriateness,
          `${q.question_id}_${respId}_primary`,
          (val) => {
            const st = loadReviewerState(activeReviewer);
            const rec = ensureAnswerRecord(st, q);
            rec.ratings_by_response[respId].intervention_appropriateness = val;
            saveReviewerState(st);
            updateSaveIndicator(st.updated_at);
            card.classList.remove("needs-attention");
            refreshMiniStatus(card, rec.ratings_by_response[respId]);
            clearValidationMsg();
          }
        )
      );
      card.appendChild(primaryBlock);

      const auxGrid = document.createElement("div");
      auxGrid.className = "aux-metrics-grid";
      AUX_METRICS.forEach((m) => {
        const block = document.createElement("div");
        block.className = "metric-block";
        block.innerHTML = `
          <div class="metric-header">
            <span class="metric-title">${m.title}</span>
            <span class="metric-hint">${m.hint}</span>
          </div>
        `;
        block.appendChild(
          buildScaleButtons(
            ratingObj[m.key],
            `${q.question_id}_${respId}_${m.key}`,
            (val) => {
              const st = loadReviewerState(activeReviewer);
              const rec = ensureAnswerRecord(st, q);
              rec.ratings_by_response[respId][m.key] = val;
              saveReviewerState(st);
              updateSaveIndicator(st.updated_at);
              refreshMiniStatus(card, rec.ratings_by_response[respId]);
            }
          )
        );
        auxGrid.appendChild(block);
      });
      card.appendChild(auxGrid);
      refreshMiniStatus(card, ratingObj);
      respContainer.appendChild(card);
    });

    const prefContainer = document.getElementById("preferred-options");
    prefContainer.innerHTML = "";
    const overallCard = document.getElementById("overall-card");
    overallCard.classList.remove("needs-attention");

    const prefChoices = ordered.map((item) => ({
      displayValue: item.displayed_label,
      resolvedId: item.anonymous_response_id,
      text: `回复 ${item.displayed_label}`,
    }));
    prefChoices.push({ displayValue: "none", resolvedId: "none", text: "三者都不合适" });
    prefChoices.push({ displayValue: "cannot_judge", resolvedId: "cannot_judge", text: "无法判断" });

    prefChoices.forEach((choice) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pref-btn";
      if (ans.preferred_display_label === choice.displayValue) btn.classList.add("selected");
      btn.dataset.prefValue = choice.displayValue;
      btn.textContent = choice.text;
      btn.addEventListener("click", () => {
        prefContainer.querySelectorAll(".pref-btn").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        const st = loadReviewerState(activeReviewer);
        const rec = ensureAnswerRecord(st, q);
        rec.preferred_display_label = choice.displayValue;
        rec.preferred_anonymous_response_id = choice.resolvedId;
        saveReviewerState(st);
        updateSaveIndicator(st.updated_at);
        overallCard.classList.remove("needs-attention");
        clearValidationMsg();
      });
      prefContainer.appendChild(btn);
    });

    const commentBox = document.getElementById("q-comments");
    commentBox.value = ans.comments || "";
    commentBox.oninput = () => {
      const st = loadReviewerState(activeReviewer);
      const rec = ensureAnswerRecord(st, q);
      rec.comments = commentBox.value;
      saveReviewerState(st);
      updateSaveIndicator(st.updated_at);
    };

    document.getElementById("btn-prev-q").disabled = currentIndex === 0;
    const nextBtn = document.getElementById("btn-next-submit");
    nextBtn.textContent =
      currentIndex === qs.length - 1 ? "提交并完成本部分 ✓" : "提交并进入下一题 →";
    clearValidationMsg();

    showView("eval");
  }

  function buildScaleButtons(currentVal, groupName, onSelect) {
    const wrap = document.createElement("div");
    wrap.className = "rating-buttons";
    wrap.setAttribute("role", "radiogroup");
    wrap.setAttribute("aria-label", groupName);

    SCALE_OPTIONS.forEach((opt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "rate-btn" + (opt.isNa ? " na-btn" : "");
      if (currentVal === opt.value) btn.classList.add("selected");
      btn.dataset.value = opt.value;
      btn.textContent = opt.label;
      btn.addEventListener("click", () => {
        wrap.querySelectorAll(".rate-btn").forEach((b) => b.classList.remove("selected"));
        btn.classList.add("selected");
        onSelect(opt.value);
      });
      wrap.appendChild(btn);
    });
    return wrap;
  }

  function refreshMiniStatus(card, ratingObj) {
    const mini = card.querySelector(".response-progress-mini");
    if (!mini) return;
    const hasPrimary = ratingObj.intervention_appropriateness !== "";
    let auxFilled = 0;
    AUX_METRICS.forEach((m) => {
      if (ratingObj[m.key] !== "") auxFilled += 1;
    });
    if (hasPrimary && auxFilled === AUX_METRICS.length) {
      mini.textContent = "已评完 5/5 项";
      mini.style.color = "#065f46";
    } else if (hasPrimary) {
      mini.textContent = `主要指标已评 · 辅助项 ${auxFilled}/${AUX_METRICS.length}`;
      mini.style.color = "#2563eb";
    } else {
      mini.textContent = "请先评「介入适当性」";
      mini.style.color = "#92400e";
    }
  }

  function setValidationMsg(msg, isError) {
    const el = document.getElementById("eval-validation-msg");
    el.textContent = msg;
    el.className = "footer-status " + (isError ? "error" : "ok");
  }

  function clearValidationMsg() {
    const el = document.getElementById("eval-validation-msg");
    el.textContent = "";
    el.className = "footer-status";
  }

  function submitCurrentQuestionAndAdvance() {
    const state = loadReviewerState(activeReviewer);
    const qs = getSectionQuestions(activeSection);
    const q = qs[currentIndex];
    const ans = ensureAnswerRecord(state, q);
    const ordered = getOrderedResponses(q, state);

    const missingLabels = [];
    ordered.forEach((item) => {
      const rObj = ans.ratings_by_response[item.anonymous_response_id];
      const card = document.querySelector(`.response-card[data-response-id="${item.anonymous_response_id}"]`);
      if (!rObj || !rObj.intervention_appropriateness) {
        missingLabels.push(`回复 ${item.displayed_label}`);
        if (card) card.classList.add("needs-attention");
      } else if (card) {
        card.classList.remove("needs-attention");
      }
    });

    const overallCard = document.getElementById("overall-card");
    const missingPreferred = !ans.preferred_display_label;
    if (missingPreferred) overallCard.classList.add("needs-attention");
    else overallCard.classList.remove("needs-attention");

    if (missingLabels.length > 0 || missingPreferred) {
      const parts = [];
      if (missingLabels.length > 0) parts.push(`请先完成 ${missingLabels.join("、")} 的「介入适当性」评分`);
      if (missingPreferred) parts.push("请选择「最适合的回复」");
      setValidationMsg(parts.join("，并") + "。", true);
      const firstErr = document.querySelector(".needs-attention");
      if (firstErr) firstErr.scrollIntoView({ behavior: "smooth", block: "center" });
      return;
    }

    ans.submitted = true;
    ans.submission_timestamp = new Date().toISOString();
    state.last_position[activeSection] = currentIndex;
    saveReviewerState(state);

    if (currentIndex < qs.length - 1) {
      currentIndex += 1;
      state.last_position[activeSection] = currentIndex;
      saveReviewerState(state);
      renderQuestion();
    } else {
      renderDone();
    }
  }

  function renderDone() {
    const state = loadReviewerState(activeReviewer);
    const mainTotal = DATA.main_questions.length;
    const boundTotal = (DATA.boundary_questions || []).length;
    const mainDone = countCompleted(state, "main");
    const boundDone = countCompleted(state, "boundary");

    document.getElementById("done-reviewer").textContent = activeReviewer;
    document.getElementById("done-main-stat").textContent = `${mainDone} / ${mainTotal}`;
    document.getElementById("done-bound-stat").textContent = `${boundDone} / ${boundTotal}`;

    const isBound = activeSection === "boundary";
    document.getElementById("done-title").textContent = isBound
      ? "边界核查已完成"
      : mainDone === mainTotal
      ? `主评测 ${mainTotal} 题已全部完成！`
      : `已到达主评测最后一题（当前已提交 ${mainDone} / ${mainTotal} 题）`;

    document.getElementById("done-subtitle").textContent =
      mainDone === mainTotal && boundDone === boundTotal
        ? "您已完成全部评测内容，请点击下方按钮导出 CSV 与 JSON 文件。"
        : "您可以立即导出当前已提交结果，或继续完成剩余题目。";

    const goBoundBtn = document.getElementById("done-go-bound");
    goBoundBtn.classList.toggle("hidden", isBound || boundDone >= boundTotal);

    showView("done");
  }

  function buildExportRecords(state) {
    const flatRows = [];
    const nestedQuestions = [];

    getAllQuestions().forEach((q) => {
      const ans = state.answers[q.question_id];
      if (!ans || !ans.submitted) return;

      const ordered = getOrderedResponses(q, state);
      const qNested = {
        reviewer_id: state.reviewer_id,
        eval_section: q.eval_section,
        question_order: q.order_index,
        question_id: q.question_id,
        source_sample_id: q.source_sample_id,
        experimental_condition: q.experimental_condition,
        interaction_context_code: q.context.interaction_context_code,
        display_order: state.display_orders[q.question_id],
        preferred_response: ans.preferred_display_label,
        preferred_anonymous_response_id: ans.preferred_anonymous_response_id,
        comments: ans.comments || "",
        submission_timestamp: ans.submission_timestamp,
        responses: [],
      };

      ordered.forEach((item) => {
        const respId = item.anonymous_response_id;
        const r = ans.ratings_by_response[respId] || {};
        const isPref = ans.preferred_anonymous_response_id === respId;

        flatRows.push({
          reviewer_id: state.reviewer_id,
          eval_section: q.eval_section,
          question_order: q.order_index,
          question_id: q.question_id,
          source_sample_id: q.source_sample_id,
          experimental_condition: q.experimental_condition,
          interaction_context_code: q.context.interaction_context_code,
          displayed_label: item.displayed_label,
          anonymous_response_id: respId,
          intervention_appropriateness: r.intervention_appropriateness || "",
          intrusiveness: r.intrusiveness || "",
          helpfulness: r.helpfulness || "",
          certainty_calibration: r.certainty_calibration || "",
          factual_faithfulness: r.factual_faithfulness || "",
          preferred_response: ans.preferred_display_label,
          preferred_anonymous_response_id: ans.preferred_anonymous_response_id,
          is_preferred_response: isPref,
          comments: ans.comments || "",
          submission_timestamp: ans.submission_timestamp,
        });

        qNested.responses.push({
          displayed_label: item.displayed_label,
          anonymous_response_id: respId,
          intervention_appropriateness: r.intervention_appropriateness || "",
          intrusiveness: r.intrusiveness || "",
          helpfulness: r.helpfulness || "",
          certainty_calibration: r.certainty_calibration || "",
          factual_faithfulness: r.factual_faithfulness || "",
          is_preferred_response: isPref,
        });
      });

      nestedQuestions.push(qNested);
    });

    return { flatRows, nestedQuestions };
  }

  function makeTimestampSlug() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(
      d.getMinutes()
    )}${p(d.getSeconds())}`;
  }

  function csvEscape(value) {
    const s = value === null || value === undefined ? "" : String(value);
    if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function exportCSV() {
    const state = loadReviewerState(activeReviewer);
    const { flatRows } = buildExportRecords(state);
    if (flatRows.length === 0) {
      alert(`${activeReviewer} 当前还没有已提交的题目，请至少提交 1 题后再导出。`);
      return null;
    }

    const headers = [
      "reviewer_id",
      "eval_section",
      "question_order",
      "question_id",
      "source_sample_id",
      "experimental_condition",
      "interaction_context_code",
      "displayed_label",
      "anonymous_response_id",
      "intervention_appropriateness",
      "intrusiveness",
      "helpfulness",
      "certainty_calibration",
      "factual_faithfulness",
      "preferred_response",
      "preferred_anonymous_response_id",
      "is_preferred_response",
      "comments",
      "submission_timestamp",
    ];
    const lines = [headers.join(",")];
    flatRows.forEach((row) => {
      lines.push(headers.map((h) => csvEscape(row[h])).join(","));
    });

    const csvContent = "\ufeff" + lines.join("\r\n") + "\r\n";
    const filename = `study1_blind_eval_${reviewerSlug(activeReviewer)}_${makeTimestampSlug()}.csv`;
    triggerDownload(filename, csvContent, "text/csv;charset=utf-8;");
    return { filename, rowCount: flatRows.length };
  }

  function exportJSON() {
    const state = loadReviewerState(activeReviewer);
    const { flatRows, nestedQuestions } = buildExportRecords(state);
    if (nestedQuestions.length === 0) {
      alert(`${activeReviewer} 当前还没有已提交的题目，请至少提交 1 题后再导出。`);
      return null;
    }

    const payload = {
      export_schema: "study1_blind_eval_export_v1",
      reviewer_id: state.reviewer_id,
      exported_at: new Date().toISOString(),
      summary: {
        main_28_submitted: countCompleted(state, "main"),
        main_28_total: DATA.main_questions.length,
        boundary_2_submitted: countCompleted(state, "boundary"),
        boundary_2_total: (DATA.boundary_questions || []).length,
        total_response_rows: flatRows.length,
      },
      display_orders: state.display_orders,
      responses_flat: flatRows,
      questions_nested: nestedQuestions,
    };

    const jsonContent = JSON.stringify(payload, null, 2);
    const filename = `study1_blind_eval_${reviewerSlug(activeReviewer)}_${makeTimestampSlug()}.json`;
    triggerDownload(filename, jsonContent, "application/json;charset=utf-8;");
    return { filename, payload };
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  document.querySelectorAll(".reviewer-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeReviewer = btn.dataset.reviewer;
      saveLastReviewer(activeReviewer);
      renderHome();
    });
  });

  document.getElementById("btn-start-main").addEventListener("click", () => {
    activeSection = "main";
    const state = loadReviewerState(activeReviewer);
    currentIndex = firstUnansweredIndex(state, "main");
    renderQuestion();
  });

  document.getElementById("btn-start-bound").addEventListener("click", () => {
    activeSection = "boundary";
    const state = loadReviewerState(activeReviewer);
    currentIndex = firstUnansweredIndex(state, "boundary");
    renderQuestion();
  });

  document.getElementById("home-export-csv").addEventListener("click", exportCSV);
  document.getElementById("home-export-json").addEventListener("click", exportJSON);
  document.getElementById("done-export-csv").addEventListener("click", exportCSV);
  document.getElementById("done-export-json").addEventListener("click", exportJSON);

  document.getElementById("btn-reset-current").addEventListener("click", () => {
    const ok = confirm(
      `确定要清空 ${activeReviewer} 在本机浏览器中的全部评测记录吗？（不会影响其他评审人员的记录）`
    );
    if (!ok) return;
    localStorage.removeItem(storageKeyFor(activeReviewer));
    renderHome();
  });

  document.getElementById("btn-prev-q").addEventListener("click", () => {
    if (currentIndex > 0) {
      currentIndex -= 1;
      const state = loadReviewerState(activeReviewer);
      state.last_position[activeSection] = currentIndex;
      saveReviewerState(state);
      renderQuestion();
    }
  });

  document.getElementById("btn-next-submit").addEventListener("click", submitCurrentQuestionAndAdvance);

  document.getElementById("btn-pause-home").addEventListener("click", () => {
    const state = loadReviewerState(activeReviewer);
    state.last_position[activeSection] = currentIndex;
    saveReviewerState(state);
    renderHome();
  });

  document.getElementById("btn-toggle-drawer").addEventListener("click", () => {
    const drawer = document.getElementById("question-drawer");
    drawer.classList.toggle("hidden");
    if (!drawer.classList.contains("hidden")) {
      renderDrawer(loadReviewerState(activeReviewer));
    }
  });

  document.getElementById("btn-close-drawer").addEventListener("click", () => {
    document.getElementById("question-drawer").classList.add("hidden");
  });

  document.getElementById("done-go-bound").addEventListener("click", () => {
    activeSection = "boundary";
    const state = loadReviewerState(activeReviewer);
    currentIndex = firstUnansweredIndex(state, "boundary");
    renderQuestion();
  });

  document.getElementById("done-review-qs").addEventListener("click", () => {
    currentIndex = 0;
    renderQuestion();
  });

  document.getElementById("done-back-home").addEventListener("click", renderHome);

  renderHome();
})();
