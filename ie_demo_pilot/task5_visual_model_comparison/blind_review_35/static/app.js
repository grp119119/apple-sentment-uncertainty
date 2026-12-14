(() => {
  let appState = null;
  let currentIdx = 0; // 0-based index into appState.items
  let selectedEmotion = null;
  let selectedConf = null;
  let selectedTags = new Set();
  let itemOpenedAt = Date.now();

  // Per-item playback verification tracker
  let playback = {
    maxReachedSec: 0,
    lastTimeSec: 0,
    playCount: 0,
    seekBlocked: 0,
    endedOnce: false,
    watchedCoverage: 0,
    inPlayPass: false,
    playStartedAtMs: 0,
    accumulatedPlayMs: 0,
  };

  const els = {
    loginView: document.getElementById("login-view"),
    reviewView: document.getElementById("review-view"),
    codeInput: document.getElementById("code-input"),
    loginBtn: document.getElementById("login-btn"),
    loginError: document.getElementById("login-error"),
    userBadge: document.getElementById("user-badge"),
    progressLabel: document.getElementById("progress-label"),
    currentLabel: document.getElementById("current-label"),
    progressFill: document.getElementById("progress-bar-fill"),
    navGrid: document.getElementById("nav-grid"),
    lockedBanner: document.getElementById("locked-banner"),
    savedCsvPath: document.getElementById("saved-csv-path"),
    itemCard: document.getElementById("item-card"),
    clipTitle: document.getElementById("clip-title"),
    watchStatus: document.getElementById("watch-status"),
    video: document.getElementById("clip-video"),
    videoBar: document.getElementById("video-bar"),
    videoTime: document.getElementById("video-time"),
    playBtn: document.getElementById("play-btn"),
    pauseBtn: document.getElementById("pause-btn"),
    replayBtn: document.getElementById("replay-btn"),
    emotionGrid: document.getElementById("emotion-grid"),
    confRow: document.getElementById("conf-row"),
    tagsRow: document.getElementById("tags-row"),
    notesInput: document.getElementById("notes-input"),
    submitError: document.getElementById("submit-error"),
    prevBtn: document.getElementById("prev-btn"),
    submitBtn: document.getElementById("submit-btn"),
    finalizeBtn: document.getElementById("finalize-btn"),
  };

  const CONF_LABELS = ["1 非常模糊", "2 偏模糊", "3 一般", "4 较清晰", "5 非常明确"];

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `请求失败 (${res.status})`);
    }
    return data;
  }

  function resetPlaybackForItem(item) {
    const alreadyDone = Boolean(item.completed && item.response);
    playback = {
      maxReachedSec: 0,
      lastTimeSec: 0,
      playCount: alreadyDone ? Math.max(1, item.response.playback.play_count || 1) : 0,
      seekBlocked: alreadyDone ? (item.response.playback.seek_blocked_count || 0) : 0,
      endedOnce: alreadyDone ? Boolean(item.response.playback.ended_once) : false,
      watchedCoverage: alreadyDone ? Number(item.response.playback.watched_coverage_ratio || 1.0) : 0,
      inPlayPass: false,
      playStartedAtMs: 0,
      accumulatedPlayMs: 0,
    };
  }

  function isWatchReady() {
    return playback.endedOnce || playback.watchedCoverage >= 0.95;
  }

  function updateSubmitButton() {
    const ready = isWatchReady();
    if (ready) {
      els.watchStatus.textContent = "已完整观看，可提交";
      els.watchStatus.className = "pill ready";
    } else {
      const pct = Math.round(playback.watchedCoverage * 100);
      els.watchStatus.textContent = `需完整观看 1 遍（${pct}%）`;
      els.watchStatus.className = "pill pending";
    }

    const canSubmit = ready && Boolean(selectedEmotion) && Boolean(selectedConf) && !appState.locked;
    els.submitBtn.disabled = !canSubmit;
    if (!ready) {
      els.submitBtn.textContent = "看完视频后可提交";
    } else if (!selectedEmotion || !selectedConf) {
      els.submitBtn.textContent = "请选择情绪与清晰度";
    } else {
      const item = appState.items[currentIdx];
      els.submitBtn.textContent = item.completed ? "更新本题并继续" : "提交并进入下一题";
    }
  }

  function renderNavAndProgress() {
    const done = appState.completed_count;
    const total = appState.total_items;
    els.progressLabel.textContent = `已完成 ${done} / ${total}`;
    els.currentLabel.textContent = `当前：第 ${currentIdx + 1} / ${total} 题`;
    els.progressFill.style.width = `${(done / total) * 100}%`;

    els.navGrid.innerHTML = "";
    appState.items.forEach((it, idx) => {
      const btn = document.createElement("button");
      btn.className = "nav-pill";
      if (it.completed) btn.classList.add("done");
      if (idx === currentIdx) btn.classList.add("active");
      btn.textContent = String(idx + 1);
      btn.title = `${it.blind_id}${it.completed ? " (已完成)" : ""}`;
      btn.onclick = () => loadItem(idx);
      els.navGrid.appendChild(btn);
    });

    if (appState.locked) {
      els.lockedBanner.classList.remove("hidden");
      els.savedCsvPath.textContent = appState.csv_rel_path;
      els.itemCard.classList.add("hidden");
    } else {
      els.lockedBanner.classList.add("hidden");
      els.itemCard.classList.remove("hidden");
      if (done === total) {
        els.finalizeBtn.classList.remove("hidden");
      } else {
        els.finalizeBtn.classList.add("hidden");
      }
    }
  }

  function renderChoiceControls() {
    els.emotionGrid.innerHTML = "";
    appState.emotion_options.forEach((opt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "choice-btn" + (selectedEmotion === opt.value ? " selected" : "");
      btn.textContent = opt.label;
      btn.onclick = () => {
        selectedEmotion = opt.value;
        renderChoiceControls();
        updateSubmitButton();
      };
      els.emotionGrid.appendChild(btn);
    });

    els.confRow.innerHTML = "";
    CONF_LABELS.forEach((label, i) => {
      const val = i + 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "conf-btn" + (selectedConf === val ? " selected" : "");
      btn.textContent = label;
      btn.onclick = () => {
        selectedConf = val;
        renderChoiceControls();
        updateSubmitButton();
      };
      els.confRow.appendChild(btn);
    });

    els.tagsRow.innerHTML = "";
    appState.tag_options.forEach((tag) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "tag-chip" + (selectedTags.has(tag) ? " selected" : "");
      chip.textContent = tag;
      chip.onclick = () => {
        if (selectedTags.has(tag)) selectedTags.delete(tag);
        else selectedTags.add(tag);
        renderChoiceControls();
      };
      els.tagsRow.appendChild(chip);
    });
  }

  function loadItem(idx) {
    currentIdx = Math.max(0, Math.min(appState.items.length - 1, idx));
    const item = appState.items[currentIdx];
    itemOpenedAt = Date.now();
    els.submitError.classList.add("hidden");

    els.clipTitle.textContent = `盲审样本 ${item.blind_id}（第 ${currentIdx + 1} / ${appState.total_items} 题）`;
    resetPlaybackForItem(item);

    if (item.completed && item.response) {
      selectedEmotion = item.response.emotion;
      selectedConf = item.response.clarity_confidence;
      selectedTags = new Set(item.response.visual_tags || []);
      els.notesInput.value = item.response.notes || "";
    } else {
      selectedEmotion = null;
      selectedConf = null;
      selectedTags = new Set();
      els.notesInput.value = "";
    }

    els.video.pause();
    els.video.src = item.video_url;
    els.video.load();
    els.videoBar.style.width = "0%";
    els.videoTime.textContent = `0.0s / ${(item.duration_ms / 1000).toFixed(1)}s`;
    els.prevBtn.disabled = currentIdx === 0;

    renderNavAndProgress();
    renderChoiceControls();
    updateSubmitButton();
  }

  // Anti-seek & coverage tracking on video element
  els.video.addEventListener("play", () => {
    if (!playback.inPlayPass) {
      playback.playCount += 1;
      playback.inPlayPass = true;
    }
    playback.playStartedAtMs = Date.now();
  });

  els.video.addEventListener("pause", () => {
    if (playback.playStartedAtMs > 0) {
      playback.accumulatedPlayMs += Date.now() - playback.playStartedAtMs;
      playback.playStartedAtMs = 0;
    }
  });

  els.video.addEventListener("seeking", () => {
    const cur = els.video.currentTime || 0;
    if (cur > playback.maxReachedSec + 0.65 && !playback.endedOnce) {
      playback.seekBlocked += 1;
      els.video.currentTime = playback.maxReachedSec;
    }
  });

  els.video.addEventListener("timeupdate", () => {
    const dur = els.video.duration || 0;
    const cur = els.video.currentTime || 0;
    if (dur > 0) {
      if (cur > playback.maxReachedSec + 0.65 && !playback.endedOnce) {
        playback.seekBlocked += 1;
        els.video.currentTime = playback.maxReachedSec;
        return;
      }
      if (cur > playback.maxReachedSec) {
        playback.maxReachedSec = cur;
      }
      playback.lastTimeSec = cur;
      const ratio = Math.min(1.0, playback.maxReachedSec / dur);
      if (ratio > playback.watchedCoverage) {
        playback.watchedCoverage = ratio;
      }
      els.videoBar.style.width = `${Math.min(100, (cur / dur) * 100)}%`;
      els.videoTime.textContent = `${cur.toFixed(1)}s / ${dur.toFixed(1)}s`;
      updateSubmitButton();
    }
  });

  els.video.addEventListener("ended", () => {
    if (playback.playStartedAtMs > 0) {
      playback.accumulatedPlayMs += Date.now() - playback.playStartedAtMs;
      playback.playStartedAtMs = 0;
    }
    playback.inPlayPass = false;
    const dur = els.video.duration || 0;
    // Allow short clips (~1.0s) where timeupdate cadence (~250ms) fires before 85%,
    // as long as real wall-clock play duration matches >= 70% of clip duration.
    const wallOk = dur > 0 && playback.accumulatedPlayMs >= dur * 700;
    const timeOk = dur > 0 && playback.maxReachedSec >= dur * 0.8;
    if (dur > 0 && (wallOk || timeOk)) {
      playback.maxReachedSec = dur;
      playback.endedOnce = true;
      playback.watchedCoverage = 1.0;
    }
    els.videoBar.style.width = "100%";
    els.videoTime.textContent = `${dur.toFixed(1)}s / ${dur.toFixed(1)}s`;
    updateSubmitButton();
  });

  els.playBtn.onclick = () => {
    els.video.play().catch(() => {});
  };
  els.pauseBtn.onclick = () => {
    els.video.pause();
  };
  els.replayBtn.onclick = () => {
    els.video.currentTime = 0;
    playback.lastTimeSec = 0;
    playback.inPlayPass = false;
    els.video.play().catch(() => {});
  };

  els.prevBtn.onclick = () => {
    if (currentIdx > 0) loadItem(currentIdx - 1);
  };

  els.submitBtn.onclick = async () => {
    const item = appState.items[currentIdx];
    els.submitError.classList.add("hidden");
    els.submitBtn.disabled = true;
    try {
      const res = await api("/api/submit", {
        method: "POST",
        body: JSON.stringify({
          blind_id: item.blind_id,
          emotion: selectedEmotion,
          clarity_confidence: selectedConf,
          visual_tags: Array.from(selectedTags),
          notes: els.notesInput.value.trim(),
          response_time_ms: Date.now() - itemOpenedAt,
          playback: {
            watched_coverage_ratio: playback.watchedCoverage,
            play_count: Math.max(1, playback.playCount),
            seek_blocked_count: playback.seekBlocked,
            ended_once: playback.endedOnce,
          },
        }),
      });
      appState = res.state;
      // Jump to next incomplete item if any
      const nextTodo = appState.items.findIndex((it, i) => i > currentIdx && !it.completed);
      const anyTodo = appState.items.findIndex((it) => !it.completed);
      if (nextTodo !== -1) {
        loadItem(nextTodo);
      } else if (anyTodo !== -1) {
        loadItem(anyTodo);
      } else {
        loadItem(currentIdx);
      }
    } catch (err) {
      els.submitError.textContent = err.message;
      els.submitError.classList.remove("hidden");
      updateSubmitButton();
    }
  };

  els.finalizeBtn.onclick = async () => {
    if (!confirm("确认已完成全部 35 题并最终锁定提交吗？锁定后将不可修改。")) return;
    try {
      const res = await api("/api/finalize", { method: "POST", body: "{}" });
      appState = res.state;
      renderNavAndProgress();
    } catch (err) {
      els.submitError.textContent = err.message;
      els.submitError.classList.remove("hidden");
    }
  };

  function enterReview(state) {
    appState = state;
    els.loginView.classList.add("hidden");
    els.reviewView.classList.remove("hidden");
    els.userBadge.textContent = `${state.display_name} (${state.reviewer_id})`;
    els.userBadge.classList.remove("hidden");
    const firstTodo = state.items.findIndex((it) => !it.completed);
    loadItem(firstTodo === -1 ? 0 : firstTodo);
  }

  async function doLogin() {
    els.loginError.classList.add("hidden");
    const code = els.codeInput.value.trim();
    if (!code) {
      els.loginError.textContent = "请输入访问码。";
      els.loginError.classList.remove("hidden");
      return;
    }
    try {
      const res = await api("/api/login", {
        method: "POST",
        body: JSON.stringify({ access_code: code }),
      });
      enterReview(res.state);
    } catch (err) {
      els.loginError.textContent = err.message;
      els.loginError.classList.remove("hidden");
    }
  }

  els.loginBtn.onclick = doLogin;
  els.codeInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") doLogin();
  });

  // Auto-resume existing session cookie if present
  api("/api/state")
    .then((state) => enterReview(state))
    .catch(() => {});
})();
