(() => {
  "use strict";

  const TOKEN_KEY = "task4_blind_review_access_token_v2";

  const appState = {
    token: null,
    session: null,
    currentPosition: 1,
    selectedEmotion: null,
    selectedConfidence: null,
    itemOpenedAtMs: 0,
    pendingSubmissionId: null,
    isSubmitting: false,
    playback: null,
  };

  // DOM references
  const els = {
    reviewerBadge: document.getElementById("reviewer-badge"),
    simBadge: document.getElementById("sim-badge"),
    sessionControls: document.getElementById("session-controls"),
    stagePill: document.getElementById("stage-pill"),
    progressText: document.getElementById("progress-text"),
    logoutBtn: document.getElementById("logout-btn"),
    globalAlert: document.getElementById("global-alert"),

    loginView: document.getElementById("login-view"),
    loginForm: document.getElementById("login-form"),
    accessCodeInput: document.getElementById("access-code-input"),
    loginSubmitBtn: document.getElementById("login-submit-btn"),

    reviewView: document.getElementById("review-view"),
    itemHeading: document.getElementById("item-heading"),
    stageSubtitle: document.getElementById("stage-subtitle"),
    progressBarFill: document.getElementById("progress-bar-fill"),
    progressCaption: document.getElementById("progress-caption"),
    navDots: document.getElementById("nav-dots"),

    stage1MediaWrap: document.getElementById("stage1-media-wrap"),
    stage1Img: document.getElementById("stage1-img"),
    sheetFrame: document.getElementById("sheet-frame"),
    zoomBtn: document.getElementById("zoom-btn"),

    stage2MediaWrap: document.getElementById("stage2-media-wrap"),
    stage2Video: document.getElementById("stage2-video"),
    playStatusPill: document.getElementById("play-status-pill"),
    playPauseBtn: document.getElementById("play-pause-btn"),
    replayBtn: document.getElementById("replay-btn"),
    scrubTrack: document.getElementById("scrub-track"),
    scrubWatched: document.getElementById("scrub-watched"),
    scrubCurrent: document.getElementById("scrub-current"),
    timeReadout: document.getElementById("time-readout"),
    videoGuardMsg: document.getElementById("video-guard-msg"),

    emotionGrid: document.getElementById("emotion-grid"),
    cannotJudgeWrap: document.getElementById("cannot-judge-wrap"),
    confidenceRow: document.getElementById("confidence-row"),
    notesInput: document.getElementById("notes-input"),
    prevBtn: document.getElementById("prev-btn"),
    saveIndicator: document.getElementById("save-indicator"),
    submitNextBtn: document.getElementById("submit-next-btn"),
    stageFinishBtn: document.getElementById("stage-finish-btn"),

    completedView: document.getElementById("completed-view"),
    completionSummary: document.getElementById("completion-summary"),
    completedLogoutBtn: document.getElementById("completed-logout-btn"),

    zoomModal: document.getElementById("zoom-modal"),
    zoomImg: document.getElementById("zoom-img"),
    zoomCloseBtn: document.getElementById("zoom-close-btn"),

    confirmModal: document.getElementById("confirm-modal"),
    confirmTitle: document.getElementById("confirm-title"),
    confirmBody: document.getElementById("confirm-body"),
    confirmCancelBtn: document.getElementById("confirm-cancel-btn"),
    confirmOkBtn: document.getElementById("confirm-ok-btn"),
  };

  function generateUuid() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return `sub_${Date.now()}_${Math.random().toString(16).slice(2, 10)}`;
  }

  function showAlert(msg, kind = "error") {
    els.globalAlert.textContent = msg;
    els.globalAlert.className = `alert alert-${kind}`;
    els.globalAlert.classList.remove("hidden");
  }

  function clearAlert() {
    els.globalAlert.classList.add("hidden");
    els.globalAlert.textContent = "";
  }

  async function apiFetch(path, options = {}) {
    const headers = Object.assign({ "Content-Type": "application/json" }, options.headers || {});
    if (appState.token) {
      headers["X-Review-Token"] = appState.token;
    }
    const resp = await fetch(path, Object.assign({}, options, { headers, cache: "no-store" }));
    let data = {};
    try {
      data = await resp.json();
    } catch (_) {
      data = {};
    }
    if (!resp.ok) {
      const err = new Error(data.detail || data.error || `HTTP ${resp.status}`);
      err.status = resp.status;
      err.code = data.error || "HTTP_ERROR";
      err.payload = data;
      throw err;
    }
    return data;
  }

  // ---- Playback Tracker for Stage 2 (Anti-Seek & Full Coverage Verification) ----

  function resetPlaybackTracker() {
    appState.playback = {
      videoDurationSec: 0,
      videoDurationMs: 0,
      maxAllowedSec: 0,
      lastTimeUpdateWallMs: null,
      playCount: 0,
      endedCount: 0,
      seekForwardBlockedCount: 0,
      isPlaying: false,
      playSegmentStartMs: null,
      actualPlayElapsedMs: 0,
      watchedCoverageRatio: 0,
      // Single continuous pass tracking (start <= 0.25s -> ended with zero forward skips)
      currentPassValid: false,
      currentPassElapsedMs: 0,
      bestValidSinglePassElapsedMs: 0,
      singleContinuousPassCompleted: false,
      completedFullPlay: false,
      activeCycleStarted: false,
    };
    els.videoGuardMsg.classList.add("hidden");
    els.videoGuardMsg.textContent = "";
    updatePlaybackUi();
  }

  function flushPlayElapsed() {
    const pb = appState.playback;
    if (!pb || !pb.isPlaying || pb.playSegmentStartMs === null) return;
    const now = performance.now();
    const delta = Math.max(0, now - pb.playSegmentStartMs);
    pb.actualPlayElapsedMs += delta;
    if (pb.currentPassValid) {
      pb.currentPassElapsedMs += delta;
    }
    pb.playSegmentStartMs = now;
  }

  function computeMergedPlayedRatio(video) {
    const dur = video.duration;
    if (!Number.isFinite(dur) || dur <= 0) return 0;
    const ranges = [];
    for (let i = 0; i < video.played.length; i += 1) {
      const s = Math.max(0, video.played.start(i));
      const e = Math.min(dur, video.played.end(i));
      if (e > s) ranges.push([s, e]);
    }
    if (ranges.length === 0) return 0;
    ranges.sort((a, b) => a[0] - b[0]);
    const merged = [ranges[0]];
    for (let i = 1; i < ranges.length; i += 1) {
      const prev = merged[merged.length - 1];
      const curr = ranges[i];
      if (curr[0] <= prev[1] + 0.05) {
        prev[1] = Math.max(prev[1], curr[1]);
      } else {
        merged.push(curr);
      }
    }
    const covered = merged.reduce((acc, seg) => acc + (seg[1] - seg[0]), 0);
    return Math.min(1, covered / dur);
  }

  function computeTimingToleranceMs(durationMs, rules) {
    const ratio = rules.timing_tolerance_ratio ?? 0.08;
    const minMs = rules.timing_tolerance_min_ms ?? 150;
    const maxMs = rules.timing_tolerance_max_ms ?? 300;
    return Math.min(maxMs, Math.max(minMs, Math.round(durationMs * ratio)));
  }

  function evaluatePlaybackCompletion() {
    const pb = appState.playback;
    const rules = (appState.session && appState.session.playback_rules) || {
      min_watched_coverage_threshold: 0.95,
      timing_tolerance_ratio: 0.08,
      timing_tolerance_min_ms: 150,
      timing_tolerance_max_ms: 300,
      min_single_pass_floor_ms: 450,
    };
    if (!pb || pb.videoDurationMs <= 0) return false;
    const tolMs = computeTimingToleranceMs(pb.videoDurationMs, rules);
    const minPassMs = Math.max(rules.min_single_pass_floor_ms ?? 450, pb.videoDurationMs - tolMs);
    const covThreshold = rules.min_watched_coverage_threshold ?? 0.95;
    const passed =
      pb.singleContinuousPassCompleted &&
      pb.endedCount >= 1 &&
      pb.playCount >= 1 &&
      pb.watchedCoverageRatio >= covThreshold &&
      pb.bestValidSinglePassElapsedMs >= minPassMs;
    if (passed) {
      pb.completedFullPlay = true;
    }
    return pb.completedFullPlay;
  }

  function showVideoGuardMessage(msg) {
    els.videoGuardMsg.textContent = msg;
    els.videoGuardMsg.classList.remove("hidden");
  }

  function updatePlaybackUi() {
    const video = els.stage2Video;
    const pb = appState.playback;
    if (!pb) return;

    const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
    const cur = Number.isFinite(video.currentTime) ? video.currentTime : 0;
    const curPct = dur > 0 ? Math.min(100, (cur / dur) * 100) : 0;
    const maxPct = dur > 0 ? Math.min(100, (pb.maxAllowedSec / dur) * 100) : 0;

    els.scrubCurrent.style.width = `${curPct.toFixed(1)}%`;
    els.scrubWatched.style.width = `${maxPct.toFixed(1)}%`;
    els.timeReadout.textContent = `${cur.toFixed(1)}s / ${dur.toFixed(1)}s`;
    els.playPauseBtn.textContent = video.paused || video.ended ? "播放视频" : "暂停";

    if (pb.completedFullPlay) {
      els.playStatusPill.textContent = `已完成完整播放（已播 ${pb.playCount} 次，可重播或提交）`;
      els.playStatusPill.className = "play-status-pill status-ready";
    } else if (pb.playCount > 0) {
      const pct = Math.round(pb.watchedCoverageRatio * 100);
      els.playStatusPill.textContent = `播放中（已完整覆盖 ${pct}%，需播完 1 次）`;
      els.playStatusPill.className = "play-status-pill status-pending";
    } else {
      els.playStatusPill.textContent = "尚未完成完整播放（请点击播放）";
      els.playStatusPill.className = "play-status-pill status-pending";
    }

    updateSubmitButtonStates();
  }

  function bindVideoEvents() {
    const video = els.stage2Video;

    video.addEventListener("loadedmetadata", () => {
      if (!appState.playback) return;
      if (Number.isFinite(video.duration) && video.duration > 0) {
        appState.playback.videoDurationSec = video.duration;
        appState.playback.videoDurationMs = Math.round(video.duration * 1000);
      }
      updatePlaybackUi();
    });

    video.addEventListener("playing", () => {
      const pb = appState.playback;
      if (!pb) return;
      video.muted = true;
      if (video.playbackRate !== 1.0) {
        video.playbackRate = 1.0;
      }
      if (!pb.activeCycleStarted) {
        pb.playCount += 1;
        pb.activeCycleStarted = true;
        pb.currentPassValid = video.currentTime <= 0.25;
        pb.currentPassElapsedMs = 0;
      }
      pb.isPlaying = true;
      pb.playSegmentStartMs = performance.now();
      pb.lastTimeUpdateWallMs = performance.now();
      updatePlaybackUi();
    });

    video.addEventListener("ratechange", () => {
      if (video.playbackRate !== 1.0) {
        video.playbackRate = 1.0;
      }
    });

    video.addEventListener("pause", () => {
      const pb = appState.playback;
      if (!pb) return;
      flushPlayElapsed();
      pb.isPlaying = false;
      pb.playSegmentStartMs = null;
      pb.watchedCoverageRatio = Math.max(pb.watchedCoverageRatio, computeMergedPlayedRatio(video));
      evaluatePlaybackCompletion();
      updatePlaybackUi();
    });

    video.addEventListener("waiting", () => {
      const pb = appState.playback;
      if (!pb) return;
      flushPlayElapsed();
      pb.isPlaying = false;
      pb.playSegmentStartMs = null;
    });

    video.addEventListener("timeupdate", () => {
      const pb = appState.playback;
      if (!pb) return;
      const now = performance.now();
      const wallStepSec = pb.lastTimeUpdateWallMs !== null ? Math.max(0, (now - pb.lastTimeUpdateWallMs) / 1000) : 0.5;
      pb.lastTimeUpdateWallMs = now;
      if (pb.isPlaying) {
        flushPlayElapsed();
      }
      const allowedAdvance = Math.max(0.6, wallStepSec + 0.5);
      // Enforce anti-seek-forward guard even if currentTime was manipulated externally
      if (!video.seeking && video.currentTime <= pb.maxAllowedSec + allowedAdvance) {
        pb.maxAllowedSec = Math.max(pb.maxAllowedSec, video.currentTime);
      } else if (video.currentTime > pb.maxAllowedSec + allowedAdvance) {
        pb.seekForwardBlockedCount += 1;
        pb.currentPassValid = false;
        video.currentTime = pb.maxAllowedSec;
        showVideoGuardMessage("请完整观看静音视频后再提交，暂不支持快进跳过。");
      }
      pb.watchedCoverageRatio = Math.max(pb.watchedCoverageRatio, computeMergedPlayedRatio(video));
      evaluatePlaybackCompletion();
      updatePlaybackUi();
    });

    video.addEventListener("seeking", () => {
      const pb = appState.playback;
      if (!pb) return;
      if (video.currentTime > pb.maxAllowedSec + 0.35) {
        pb.seekForwardBlockedCount += 1;
        pb.currentPassValid = false;
        video.currentTime = pb.maxAllowedSec;
        showVideoGuardMessage("请完整观看静音视频后再提交，暂不支持拖动快进。");
        updatePlaybackUi();
      }
    });

    video.addEventListener("ended", () => {
      const pb = appState.playback;
      if (!pb) return;
      flushPlayElapsed();
      pb.isPlaying = false;
      pb.playSegmentStartMs = null;
      pb.activeCycleStarted = false;
      if (Number.isFinite(video.duration) && video.duration > 0) {
        pb.maxAllowedSec = Math.max(pb.maxAllowedSec, video.duration);
        pb.videoDurationSec = video.duration;
        pb.videoDurationMs = Math.round(video.duration * 1000);
      }
      pb.watchedCoverageRatio = Math.max(pb.watchedCoverageRatio, computeMergedPlayedRatio(video));
      pb.endedCount += 1;
      if (pb.currentPassValid) {
        pb.bestValidSinglePassElapsedMs = Math.max(pb.bestValidSinglePassElapsedMs, pb.currentPassElapsedMs);
        const rules = (appState.session && appState.session.playback_rules) || {};
        const tolMs = computeTimingToleranceMs(pb.videoDurationMs, rules);
        const minPassMs = Math.max(rules.min_single_pass_floor_ms ?? 450, pb.videoDurationMs - tolMs);
        if (pb.bestValidSinglePassElapsedMs >= minPassMs) {
          pb.singleContinuousPassCompleted = true;
        }
      }
      const ok = evaluatePlaybackCompletion();
      if (!ok) {
        showVideoGuardMessage("尚未完成单次连续播放或未达到播放覆盖门槛，请点击「从头重播」完整观看一次。");
      } else {
        els.videoGuardMsg.classList.add("hidden");
      }
      updatePlaybackUi();
    });

    els.playPauseBtn.addEventListener("click", () => {
      if (video.paused || video.ended) {
        if (video.ended) {
          video.currentTime = 0;
        }
        video.muted = true;
        video.play().catch(() => {
          showVideoGuardMessage("浏览器阻止了播放，请再次点击「播放视频」。");
        });
      } else {
        video.pause();
      }
    });

    els.replayBtn.addEventListener("click", () => {
      const pb = appState.playback;
      if (pb) {
        flushPlayElapsed();
        pb.activeCycleStarted = false;
      }
      video.pause();
      video.currentTime = 0;
      video.muted = true;
      video.play().catch(() => {});
    });

    els.scrubTrack.addEventListener("click", (evt) => {
      const pb = appState.playback;
      if (!pb || !Number.isFinite(video.duration) || video.duration <= 0) return;
      const rect = els.scrubTrack.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
      const targetSec = ratio * video.duration;
      if (targetSec > pb.maxAllowedSec + 0.35) {
        pb.seekForwardBlockedCount += 1;
        showVideoGuardMessage("暂不支持拖动快进跳过，仅支持回看已播放部分。");
        updatePlaybackUi();
        return;
      }
      video.currentTime = targetSec;
      updatePlaybackUi();
    });
  }

  // ---- Emotion & Confidence Controls ----

  function buildEmotionButtons(options) {
    els.emotionGrid.innerHTML = "";
    els.cannotJudgeWrap.innerHTML = "";

    options.forEach((opt) => {
      if (opt.code === "cannot_judge") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "emo-btn-uncertain";
        btn.dataset.emotion = opt.code;
        btn.textContent = opt.label;
        btn.addEventListener("click", () => selectEmotion(opt.code));
        els.cannotJudgeWrap.appendChild(btn);

        const note = document.createElement("span");
        note.className = "uncertain-note";
        note.textContent = "若仅凭画面确实无法分辨情绪，请直接选择「无法判断」，无需勉强猜测。";
        els.cannotJudgeWrap.appendChild(note);
      } else {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "emo-btn";
        btn.dataset.emotion = opt.code;
        btn.textContent = opt.label;
        btn.addEventListener("click", () => selectEmotion(opt.code));
        els.emotionGrid.appendChild(btn);
      }
    });
  }

  function selectEmotion(code) {
    appState.selectedEmotion = code;
    appState.pendingSubmissionId = null;
    document.querySelectorAll("[data-emotion]").forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.emotion === code);
    });
    updateSubmitButtonStates();
  }

  function selectConfidence(val) {
    appState.selectedConfidence = val;
    appState.pendingSubmissionId = null;
    els.confidenceRow.querySelectorAll(".conf-btn").forEach((btn) => {
      btn.classList.toggle("selected", Number(btn.dataset.value) === val);
    });
    updateSubmitButtonStates();
  }

  function clearSelections() {
    appState.selectedEmotion = null;
    appState.selectedConfidence = null;
    appState.pendingSubmissionId = null;
    document.querySelectorAll("[data-emotion]").forEach((b) => b.classList.remove("selected"));
    els.confidenceRow.querySelectorAll(".conf-btn").forEach((b) => b.classList.remove("selected"));
    els.notesInput.value = "";
    els.saveIndicator.textContent = "";
  }

  function updateSubmitButtonStates() {
    const sess = appState.session;
    if (!sess) return;
    const isStage2 = sess.current_stage === "stage2";
    const hasCore = Boolean(appState.selectedEmotion && appState.selectedConfidence);
    const playbackReady = !isStage2 || Boolean(appState.playback && appState.playback.completedFullPlay);

    els.submitNextBtn.disabled = appState.isSubmitting || !hasCore || !playbackReady;
    els.prevBtn.disabled = appState.isSubmitting || appState.currentPosition <= 1;

    if (sess.current_stage === "stage1") {
      const allDone = sess.stage1_completed_count === sess.total_items;
      els.stageFinishBtn.classList.toggle("hidden", !allDone);
      els.stageFinishBtn.textContent = "锁定第一阶段并进入第二阶段";
      els.stageFinishBtn.disabled = appState.isSubmitting;
      els.submitNextBtn.textContent =
        appState.currentPosition < sess.total_items ? "保存并下一题" : "保存当前题";
    } else if (sess.current_stage === "stage2") {
      const allDone = sess.stage2_completed_count === sess.total_items;
      els.stageFinishBtn.classList.toggle("hidden", !allDone);
      els.stageFinishBtn.textContent = "完成评测并自动导出结果";
      els.stageFinishBtn.disabled = appState.isSubmitting;
      els.submitNextBtn.textContent =
        appState.currentPosition < sess.total_items ? "保存并下一题" : "保存当前题";
    }
  }

  // ---- View Rendering ----

  function renderTopBar() {
    const sess = appState.session;
    if (!sess) {
      els.reviewerBadge.classList.add("hidden");
      els.simBadge.classList.add("hidden");
      els.sessionControls.classList.add("hidden");
      return;
    }
    els.reviewerBadge.textContent = sess.display_label;
    els.reviewerBadge.classList.remove("hidden");
    els.simBadge.classList.toggle("hidden", sess.data_pool !== "simulated");
    els.sessionControls.classList.remove("hidden");

    if (sess.current_stage === "stage1") {
      els.stagePill.textContent = "第一阶段：静态五帧";
      els.progressText.textContent = `${sess.stage1_completed_count} / ${sess.total_items}`;
    } else if (sess.current_stage === "stage2") {
      els.stagePill.textContent = "第二阶段：静音视频";
      els.progressText.textContent = `${sess.stage2_completed_count} / ${sess.total_items}`;
    } else {
      els.stagePill.textContent = "评测已完成";
      els.progressText.textContent = `${sess.total_items} / ${sess.total_items}`;
    }
  }

  function renderNavDots() {
    const sess = appState.session;
    if (!sess) return;
    const answered = new Set(
      sess.current_stage === "stage1" ? sess.stage1_answered_positions : sess.stage2_answered_positions
    );
    els.navDots.innerHTML = "";
    for (let pos = 1; pos <= sess.total_items; pos += 1) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "nav-dot";
      if (answered.has(pos)) btn.classList.add("answered");
      if (pos === appState.currentPosition) btn.classList.add("current");
      btn.textContent = String(pos);
      btn.addEventListener("click", () => {
        if (pos !== appState.currentPosition) {
          loadItem(pos);
        }
      });
      els.navDots.appendChild(btn);
    }
  }

  function loadItem(pos) {
    const sess = appState.session;
    if (!sess) return;
    clearAlert();
    appState.currentPosition = pos;
    appState.itemOpenedAtMs = performance.now();
    clearSelections();

    const isStage1 = sess.current_stage === "stage1";
    const doneCount = isStage1 ? sess.stage1_completed_count : sess.stage2_completed_count;
    const pct = Math.round((doneCount / sess.total_items) * 100);

    els.itemHeading.textContent = `${isStage1 ? "第一阶段（静态五帧）" : "第二阶段（静音视频）"} · 第 ${pos} / ${sess.total_items} 题`;
    els.stageSubtitle.textContent = isStage1
      ? "请先依据 5 帧静态画面作出判断；完成全部 18 题并锁定后再进入静音视频阶段。"
      : "第一阶段已锁定。请完整观看静音视频后作出独立判断。";
    els.progressBarFill.style.width = `${pct}%`;
    els.progressCaption.textContent = `已保存 ${doneCount} / ${sess.total_items}`;

    const answersMap = isStage1 ? sess.stage1_answers : sess.stage2_answers;
    const prevAns = answersMap ? answersMap[String(pos)] : null;
    if (prevAns) {
      selectEmotion(prevAns.emotion);
      selectConfidence(prevAns.confidence);
      els.notesInput.value = prevAns.notes || "";
      els.saveIndicator.textContent = isStage1
        ? "本题已保存（锁定前可修改）"
        : "本题已保存（如需修改请重新完整观看视频后再保存）";
    }

    const tokenParam = encodeURIComponent(appState.token);
    if (isStage1) {
      els.stage2Video.pause();
      els.stage2Video.removeAttribute("src");
      els.stage2MediaWrap.classList.add("hidden");
      els.stage1MediaWrap.classList.remove("hidden");
      const imgUrl = `/api/media/stage1/${pos}?token=${tokenParam}&_t=${Date.now()}`;
      els.stage1Img.src = imgUrl;
      els.zoomImg.src = imgUrl;
    } else {
      els.stage1MediaWrap.classList.add("hidden");
      els.stage2MediaWrap.classList.remove("hidden");
      resetPlaybackTracker();
      const videoUrl = `/api/media/stage2/${pos}?token=${tokenParam}&_t=${Date.now()}`;
      els.stage2Video.pause();
      els.stage2Video.muted = true;
      els.stage2Video.src = videoUrl;
      els.stage2Video.load();
    }

    renderTopBar();
    renderNavDots();
    updateSubmitButtonStates();
  }

  function renderSessionView(preservePosition = false) {
    const sess = appState.session;
    renderTopBar();

    if (!sess) {
      els.loginView.classList.remove("hidden");
      els.reviewView.classList.add("hidden");
      els.completedView.classList.add("hidden");
      return;
    }

    els.loginView.classList.add("hidden");

    if (sess.current_stage === "completed") {
      els.stage2Video.pause();
      els.stage2Video.removeAttribute("src");
      els.reviewView.classList.add("hidden");
      els.completedView.classList.remove("hidden");
      const filesText = Array.isArray(sess.exported_filenames)
        ? sess.exported_filenames.join(" / ")
        : "已自动生成";
      els.completionSummary.innerHTML = `
        <div><strong>评审身份：</strong>${sess.display_label}（${sess.data_pool === "simulated" ? "模拟验收目录" : "正式评测目录"}）</div>
        <div><strong>第一阶段锁定时间 (UTC)：</strong>${sess.stage1_locked_at_utc || "-"}</div>
        <div><strong>全部完成时间 (UTC)：</strong>${sess.completed_at_utc || "-"}</div>
        <div><strong>自动导出文件：</strong>${filesText}</div>
      `;
      return;
    }

    els.completedView.classList.add("hidden");
    els.reviewView.classList.remove("hidden");
    buildEmotionButtons(sess.emotion_options || []);

    const targetPos = preservePosition ? appState.currentPosition : sess.next_position;
    loadItem(targetPos);
  }

  // ---- Actions ----

  async function handleLogin(accessCode) {
    clearAlert();
    els.loginSubmitBtn.disabled = true;
    try {
      const resp = await fetch("/api/auth", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ access_code: accessCode.trim() }),
        cache: "no-store",
      });
      const data = await resp.json();
      if (!resp.ok) {
        showAlert("访问码无效，请检查后重试。", "error");
        return;
      }
      appState.token = accessCode.trim();
      sessionStorage.setItem(TOKEN_KEY, appState.token);
      appState.session = data.session;
      els.accessCodeInput.value = "";
      renderSessionView(false);
    } catch (err) {
      showAlert(`连接本地服务失败：${err.message}`, "error");
    } finally {
      els.loginSubmitBtn.disabled = false;
    }
  }

  function handleLogout() {
    if (els.stage2Video) {
      els.stage2Video.pause();
      els.stage2Video.removeAttribute("src");
      els.stage2Video.load();
    }
    els.stage1Img.removeAttribute("src");
    els.zoomImg.removeAttribute("src");
    sessionStorage.removeItem(TOKEN_KEY);
    appState.token = null;
    appState.session = null;
    appState.currentPosition = 1;
    appState.playback = null;
    clearSelections();
    clearAlert();
    renderSessionView(false);
  }

  async function submitCurrentItem() {
    const sess = appState.session;
    if (!sess || appState.isSubmitting) return;
    if (!appState.selectedEmotion || !appState.selectedConfidence) {
      showAlert("请先选择情绪类别和 1–5 分判断信心。", "warn");
      return;
    }

    const isStage2 = sess.current_stage === "stage2";
    if (isStage2) {
      flushPlayElapsed();
      appState.playback.watchedCoverageRatio = Math.max(
        appState.playback.watchedCoverageRatio,
        computeMergedPlayedRatio(els.stage2Video)
      );
      if (!evaluatePlaybackCompletion()) {
        showAlert("请先完整播放完本条静音视频（不可快进跳过），再提交判断。", "warn");
        return;
      }
    }

    clearAlert();
    appState.isSubmitting = true;
    updateSubmitButtonStates();

    // Reuse pendingSubmissionId on retry so server deduplicates idempotently
    if (!appState.pendingSubmissionId) {
      appState.pendingSubmissionId = generateUuid();
    }

    const rtMs = Math.max(0, Math.round(performance.now() - appState.itemOpenedAtMs));
    const payload = {
      position: appState.currentPosition,
      emotion: appState.selectedEmotion,
      confidence: appState.selectedConfidence,
      notes: els.notesInput.value.trim(),
      response_time_ms: rtMs,
      client_submission_id: appState.pendingSubmissionId,
    };

    if (isStage2) {
      const pb = appState.playback;
      payload.playback = {
        single_continuous_pass_completed: pb.singleContinuousPassCompleted,
        completed_full_play: true,
        play_count: pb.playCount,
        ended_count: pb.endedCount,
        watched_coverage_ratio: Number(pb.watchedCoverageRatio.toFixed(4)),
        video_duration_ms: pb.videoDurationMs,
        single_pass_elapsed_ms: Math.round(pb.bestValidSinglePassElapsedMs),
        actual_play_elapsed_ms: Math.round(pb.actualPlayElapsedMs),
        seek_forward_blocked_count: pb.seekForwardBlockedCount,
      };
    }

    const endpoint = isStage2 ? "/api/stage2/submit" : "/api/stage1/submit";
    try {
      const data = await apiFetch(endpoint, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      appState.pendingSubmissionId = null;
      appState.session = data.session;
      renderTopBar();
      renderNavDots();

      const answered = new Set(
        isStage2 ? data.session.stage2_answered_positions : data.session.stage1_answered_positions
      );
      const nextUnanswered = (() => {
        for (let p = appState.currentPosition + 1; p <= data.session.total_items; p += 1) {
          if (!answered.has(p)) return p;
        }
        for (let p = 1; p <= data.session.total_items; p += 1) {
          if (!answered.has(p)) return p;
        }
        return null;
      })();

      if (nextUnanswered !== null) {
        loadItem(nextUnanswered);
      } else {
        els.saveIndicator.textContent = "已全部保存！请点击右侧绿色按钮进入下一步。";
        const pct = 100;
        els.progressBarFill.style.width = `${pct}%`;
        els.progressCaption.textContent = `已保存 ${data.session.total_items} / ${data.session.total_items}`;
        updateSubmitButtonStates();
      }
    } catch (err) {
      showAlert(`保存失败（可点击重试，不会重复记录）：${err.message}`, "error");
    } finally {
      appState.isSubmitting = false;
      updateSubmitButtonStates();
    }
  }

  function openConfirmModal(title, body, onConfirm) {
    els.confirmTitle.textContent = title;
    els.confirmBody.textContent = body;
    els.confirmModal.classList.remove("hidden");

    const cleanup = () => {
      els.confirmModal.classList.add("hidden");
      els.confirmOkBtn.onclick = null;
      els.confirmCancelBtn.onclick = null;
    };
    els.confirmCancelBtn.onclick = cleanup;
    els.confirmOkBtn.onclick = async () => {
      cleanup();
      await onConfirm();
    };
  }

  async function handleStageFinishClick() {
    const sess = appState.session;
    if (!sess) return;

    if (sess.current_stage === "stage1") {
      openConfirmModal(
        "锁定第一阶段并进入第二阶段",
        "第一阶段全部 18 组静态五帧已保存。锁定后将无法再查看或修改第一阶段的任何答案，确认进入第二阶段（静音视频）吗？",
        async () => {
          appState.isSubmitting = true;
          updateSubmitButtonStates();
          try {
            const data = await apiFetch("/api/stage1/lock", { method: "POST", body: "{}" });
            appState.session = data.session;
            showAlert("第一阶段已锁定，现在进入第二阶段（静音视频）。", "ok");
            renderSessionView(false);
          } catch (err) {
            showAlert(`锁定失败：${err.message}`, "error");
          } finally {
            appState.isSubmitting = false;
            updateSubmitButtonStates();
          }
        }
      );
    } else if (sess.current_stage === "stage2") {
      openConfirmModal(
        "完成全部评测并导出结果",
        "第二阶段全部 18 条静音视频已保存。确认最终提交并自动生成您的独立 CSV 与 JSON 评测结果吗？提交后不可再修改。",
        async () => {
          appState.isSubmitting = true;
          updateSubmitButtonStates();
          try {
            const data = await apiFetch("/api/stage2/finalize", { method: "POST", body: "{}" });
            appState.session = data.session;
            clearAlert();
            renderSessionView(false);
          } catch (err) {
            showAlert(`最终提交失败：${err.message}`, "error");
          } finally {
            appState.isSubmitting = false;
            updateSubmitButtonStates();
          }
        }
      );
    }
  }

  // ---- Init & Event Wiring ----

  function init() {
    els.loginForm.addEventListener("submit", (e) => {
      e.preventDefault();
      handleLogin(els.accessCodeInput.value);
    });

    els.logoutBtn.addEventListener("click", handleLogout);
    els.completedLogoutBtn.addEventListener("click", handleLogout);

    els.confidenceRow.querySelectorAll(".conf-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectConfidence(Number(btn.dataset.value)));
    });

    els.notesInput.addEventListener("input", () => {
      appState.pendingSubmissionId = null;
    });

    els.prevBtn.addEventListener("click", () => {
      if (appState.currentPosition > 1) {
        loadItem(appState.currentPosition - 1);
      }
    });

    els.submitNextBtn.addEventListener("click", submitCurrentItem);
    els.stageFinishBtn.addEventListener("click", handleStageFinishClick);

    const openZoom = () => els.zoomModal.classList.remove("hidden");
    const closeZoom = () => els.zoomModal.classList.add("hidden");
    els.zoomBtn.addEventListener("click", openZoom);
    els.sheetFrame.addEventListener("click", openZoom);
    els.zoomCloseBtn.addEventListener("click", closeZoom);
    els.zoomModal.addEventListener("click", (e) => {
      if (e.target === els.zoomModal) closeZoom();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeZoom();
    });

    bindVideoEvents();

    // Auto-resume within same browser tab if already authenticated
    const savedToken = sessionStorage.getItem(TOKEN_KEY);
    if (savedToken) {
      appState.token = savedToken;
      apiFetch("/api/session", { method: "GET" })
        .then((data) => {
          appState.session = data.session;
          renderSessionView(false);
        })
        .catch(() => {
          handleLogout();
        });
    } else {
      renderSessionView(false);
    }
  }

  init();
})();
