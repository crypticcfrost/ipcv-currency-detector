(() => {
  const video = document.getElementById("video");
  const workCanvas = document.getElementById("workCanvas");
  const frozenView = document.getElementById("frozenView");
  const freezeOverlay = document.getElementById("freezeOverlay");
  const freezeDenomText = document.getElementById("freezeDenomText");
  const freezeSubText = document.getElementById("freezeSubText");
  const videoWrap = document.getElementById("videoWrap");
  const panelVideoTitle = document.querySelector(".panel-video .panel-head h2");
  const preview = document.getElementById("preview");
  const btnStart = document.getElementById("btnStart");
  const btnStop = document.getElementById("btnStop");
  const btnScanAgain = document.getElementById("btnScanAgain");
  const chkScan = document.getElementById("chkScan");
  const currencySel = document.getElementById("currencySel");
  const livePill = document.getElementById("livePill");
  const backendPill = document.getElementById("backendPill");

  const denom = document.getElementById("denom");
  const confFill = document.getElementById("confFill");
  const confText = document.getElementById("confText");
  const legit = document.getElementById("legit");
  const legitHint = document.getElementById("legitHint");
  const lockStatus = document.getElementById("lockStatus");
  const latencyEl = document.getElementById("latency");
  const fpsEl = document.getElementById("fps");
  const streakEl = document.getElementById("streak");
  const mColorLabel = document.getElementById("mColorLabel");
  const mGreen = document.getElementById("mGreen");
  const mLap = document.getElementById("mLap");
  const mEdge = document.getElementById("mEdge");
  const mTex = document.getElementById("mTex");
  const mAspect = document.getElementById("mAspect");
  const mModel = document.getElementById("mModel");

  const workCtx = workCanvas.getContext("2d", { alpha: false });
  const frozenCtx = frozenView.getContext("2d", { alpha: false });

  const CONFIRM_NEED = 3;
  const MIN_CONF_TICK = 0.38;
  const CONF_DECAY_ON_MISS = 1;
  const EMA_HIT = 0.18;
  const EMA_MISS = 0.12;

  let stream = null;
  let raf = 0;
  let busy = false;
  let lastDetectAt = performance.now() - 9999;
  const detectIntervalMs = 300;
  let lastTs = performance.now();
  let fpsAcc = 0;
  let fpsCount = 0;

  let isFrozen = false;
  let confirmCount = 0;
  let emaConfidence = 0;
  /** Same denomination must repeat to build lock (important for €5 vs €50). */
  let alignDenom = null;

  function getCurrency() {
    return currencySel && currencySel.value === "EUR" ? "EUR" : "INR";
  }

  function hintForScan() {
    return getCurrency() === "EUR"
      ? "Show €5 or €50 — large numeral visible and flat (not colour-only)."
      : "Show a ₹20 note to lock";
  }

  function updateMetricLabels() {
    if (!mColorLabel) return;
    mColorLabel.textContent =
      getCurrency() === "EUR" ? "EUR orange / cool" : "Green ratio (₹20)";
  }

  function formatColorMetric(m) {
    if (!m) return "—";
    if (getCurrency() === "EUR") {
      const o = m.euro_orange_ratio;
      const c = m.euro_cool_ratio;
      if (o === undefined && c === undefined) return "—";
      return `${o ?? "—"} / ${c ?? "—"}`;
    }
    return m.green_pixel_ratio ?? "—";
  }

  function applyMetricsToDom(data) {
    mGreen.textContent = formatColorMetric(data.metrics);
    mLap.textContent = data.metrics?.laplacian_variance ?? "—";
    mEdge.textContent = data.metrics?.edge_density ?? "—";
    mTex.textContent = data.metrics?.texture_clarity ?? "—";
    mAspect.textContent =
      data.metrics?.aspect_ratio != null ? String(data.metrics.aspect_ratio) : "—";
    mModel.textContent = data.metrics?.model ?? "—";
  }

  async function pingBackend() {
    try {
      const r = await fetch("/api/health");
      const j = await r.json();
      backendPill.textContent = j.ok ? "Backend ready" : "Backend issue";
    } catch {
      backendPill.textContent = "Run: python app.py";
    }
  }

  function setLive(on) {
    livePill.classList.toggle("on", on);
  }

  function captureFrameDataUrl(scale = 0.55) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return null;
    const tw = Math.round(vw * scale);
    const th = Math.round(vh * scale);
    workCanvas.width = tw;
    workCanvas.height = th;
    workCtx.drawImage(video, 0, 0, tw, th);
    return workCanvas.toDataURL("image/jpeg", 0.72);
  }

  function freezeLiveFrame() {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return;
    frozenView.width = vw;
    frozenView.height = vh;
    frozenCtx.drawImage(video, 0, 0, vw, vh);
    frozenView.classList.remove("hidden");
    video.classList.add("behind-frozen");
    freezeOverlay.classList.remove("hidden");
    if (videoWrap) videoWrap.classList.add("is-frozen");
    if (panelVideoTitle) panelVideoTitle.textContent = "Captured frame";
  }

  function clearFreeze() {
    frozenView.classList.add("hidden");
    video.classList.remove("behind-frozen");
    freezeOverlay.classList.add("hidden");
    if (videoWrap) videoWrap.classList.remove("is-frozen");
    if (panelVideoTitle) panelVideoTitle.textContent = "Live feed";
    preview.classList.add("hidden");
  }

  function applyLockUI(data) {
    const label = data.denomination || (getCurrency() === "EUR" ? "Euro" : "₹20");
    freezeDenomText.textContent = label;
    denom.textContent = label;
    const pct = Math.round((emaConfidence || data.confidence || 0) * 100);
    confFill.style.width = `${pct}%`;
    confText.textContent = `Locked — confidence ${pct}%`;
    legit.textContent = `${data.legitimacy_score}`;
    lockStatus.textContent = "CAPTURED";
    legitHint.textContent = "Frame frozen; scan again for another capture.";
    streakEl.textContent = `${CONFIRM_NEED} / ${CONFIRM_NEED}`;
    freezeSubText.textContent =
      data.freeze_subtitle || "Note captured from your camera";
  }

  function enterFrozenState(data) {
    isFrozen = true;
    emaConfidence = Math.max(emaConfidence, data.confidence || 0);
    freezeLiveFrame();
    applyLockUI(data);
    btnScanAgain.disabled = false;
    chkScan.disabled = true;
    if (currencySel) currencySel.disabled = true;
  }

  function exitFrozenState() {
    isFrozen = false;
    confirmCount = 0;
    emaConfidence = 0;
    alignDenom = null;
    clearFreeze();
    btnScanAgain.disabled = true;
    chkScan.disabled = false;
    if (currencySel) currencySel.disabled = false;
    denom.textContent = "Scanning…";
    confFill.style.width = "0%";
    confText.textContent = "Confidence —";
    lockStatus.textContent = "Scanning";
    streakEl.textContent = `0 / ${CONFIRM_NEED}`;
    legitHint.textContent = hintForScan();
    freezeSubText.textContent = "Frame saved from your camera";
  }

  async function startCamera() {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    btnStart.disabled = true;
    btnStop.disabled = false;
    updateMetricLabels();
    exitFrozenState();
    setLive(true);
    loop();
  }

  function stopCamera() {
    cancelAnimationFrame(raf);
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    btnStart.disabled = false;
    btnStop.disabled = true;
    exitFrozenState();
    setLive(false);
  }

  async function detectOnce() {
    if (isFrozen) return;
    const dataUrl = captureFrameDataUrl();
    if (!dataUrl) return;
    busy = true;
    const t0 = performance.now();
    try {
      const res = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl, currency: getCurrency() }),
      });
      const data = await res.json();
      const t1 = performance.now();
      if (!data.ok) {
        lockStatus.textContent = data.error || "Error";
        return;
      }

      const serverMs = data.metrics?.processing_ms ?? Math.round(t1 - t0);
      latencyEl.textContent = `${serverMs} ms`;

      const rawConf = typeof data.confidence === "number" ? data.confidence : 0;
      const hit = Boolean(data.denomination) && rawConf >= MIN_CONF_TICK;

      if (hit) {
        if (data.denomination !== alignDenom) {
          alignDenom = data.denomination;
          confirmCount = 1;
        } else {
          confirmCount = Math.min(CONFIRM_NEED, confirmCount + 1);
        }
        emaConfidence = emaConfidence * (1 - EMA_HIT) + rawConf * EMA_HIT;
      } else {
        confirmCount = Math.max(0, confirmCount - CONF_DECAY_ON_MISS);
        if (confirmCount === 0) alignDenom = null;
        emaConfidence *= 1 - EMA_MISS;
      }

      const pct = Math.round(emaConfidence * 100);
      confFill.style.width = `${pct}%`;

      if (confirmCount >= CONFIRM_NEED) {
        enterFrozenState(data);
        applyMetricsToDom(data);
        if (data.preview) {
          preview.src = data.preview;
          preview.classList.add("hidden");
        }
        return;
      }

      if (data.denomination && confirmCount > 0) {
        denom.textContent = data.denomination;
        confText.textContent = `Stabilizing… ${confirmCount} / ${CONFIRM_NEED}`;
        lockStatus.textContent = "BUILDING LOCK";
        legit.textContent = `${data.legitimacy_score}`;
        legitHint.textContent = "Hold steady — same denomination must repeat.";
      } else if (data.denomination) {
        denom.textContent = data.denomination;
        confText.textContent = `Confidence ${pct}%`;
        lockStatus.textContent = data.metrics?.status || "TRACKING";
        legit.textContent = `${data.legitimacy_score}`;
        legitHint.textContent =
          data.legitimacy_score >= 72
            ? "Strong print-like texture"
            : data.legitimacy_score >= 50
              ? "Moderate — keep steady"
              : "Low signal — move closer";
      } else {
        denom.textContent = "Scanning…";
        confText.textContent = pct > 8 ? `Confidence ${pct}% (decaying)` : "Confidence —";
        legit.textContent = `${data.legitimacy_score}`;
        lockStatus.textContent = data.metrics?.status || "NO NOTE LOCK";
        legitHint.textContent = hintForScan();
      }

      streakEl.textContent = `${confirmCount} / ${CONFIRM_NEED}`;
      applyMetricsToDom(data);

      if (data.preview && !isFrozen) {
        preview.src = data.preview;
        preview.classList.remove("hidden");
      }
    } catch {
      backendPill.textContent = "API unreachable";
      lockStatus.textContent = "Network error";
    } finally {
      busy = false;
    }
  }

  function loop(ts) {
    raf = requestAnimationFrame(loop);
    if (!stream) return;
    if (ts) {
      fpsAcc += 1000 / (ts - lastTs);
      fpsCount += 1;
      lastTs = ts;
      if (fpsCount >= 24) {
        fpsEl.textContent = (fpsAcc / fpsCount).toFixed(1);
        fpsAcc = 0;
        fpsCount = 0;
      }
    }
    if (isFrozen) return;
    if (!chkScan.checked || busy) return;
    if (ts - lastDetectAt < detectIntervalMs) return;
    lastDetectAt = ts;
    detectOnce();
  }

  btnStart.addEventListener("click", () => {
    startCamera().catch(() => {
      lockStatus.textContent = "Camera blocked";
    });
  });
  btnStop.addEventListener("click", stopCamera);
  btnScanAgain.addEventListener("click", () => {
    if (!stream) return;
    exitFrozenState();
    lastDetectAt = performance.now() - 9999;
  });

  currencySel.addEventListener("change", () => {
    updateMetricLabels();
    if (isFrozen) return;
    confirmCount = 0;
    emaConfidence = 0;
    alignDenom = null;
    streakEl.textContent = `0 / ${CONFIRM_NEED}`;
    legitHint.textContent = hintForScan();
    lastDetectAt = performance.now() - 9999;
  });

  updateMetricLabels();
  pingBackend();
})();
