/**
 * Canvas Charting, Simulator Arena Renderer, & Corner-Reticle Calibration VFX (no water ripples).
 */
window.RLSim = (() => {
  let fxEnabled = true;
  const reticles = [];
  let fxActive = false;

  function sizeHiDPI(canvas, minH = 260) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width || canvas.clientWidth || 640));
    const h = Math.max(minH, Math.floor(rect.height || canvas.clientHeight || minH));
    const tw = Math.floor(w * dpr);
    const th = Math.floor(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function themeTokens() {
    const cs = getComputedStyle(document.documentElement);
    return {
      ink: cs.getPropertyValue("--ink").trim() || "#1c1c18",
      muted: cs.getPropertyValue("--ink-muted").trim() || "#4b4e54",
      navy: cs.getPropertyValue("--navy").trim() || "#1e3a5f",
      brass: cs.getPropertyValue("--brass").trim() || "#b45309",
      crimson: cs.getPropertyValue("--crimson").trim() || "#9f1239",
      paperLow: cs.getPropertyValue("--paper-low").trim() || "#f4f1ea",
      paperCard: cs.getPropertyValue("--paper-card").trim() || "#ffffff",
      rule: cs.getPropertyValue("--rule").trim() || "#1c1c18",
    };
  }

  /* Bespoke VFX: Tactical Architectural Corner-Bracket Reticle (zero ripples) */
  function spawnReticle(x, y) {
    if (!fxEnabled) return;
    reticles.push({ x, y, start: performance.now(), duration: 380 });
    if (!fxActive) {
      fxActive = true;
      requestAnimationFrame(drawReticles);
    }
  }

  function drawReticles(now) {
    const c = document.getElementById("reticle-fx-canvas");
    if (!c) { fxActive = false; return; }
    const { ctx, w, h } = sizeHiDPI(c, window.innerHeight);
    ctx.clearRect(0, 0, w, h);
    const tok = themeTokens();

    for (let i = reticles.length - 1; i >= 0; i--) {
      const rt = reticles[i];
      const t = (now - rt.start) / rt.duration;
      if (t >= 1) { reticles.splice(i, 1); continue; }
      const ease = 1 - Math.pow(1 - t, 3);
      const half = 6 + ease * 18;
      const arm = 7;
      const alpha = (1 - t) * 0.85;

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = tok.brass;
      ctx.lineWidth = 1.6;

      // 4 square bracket corners around pointer
      const corners = [
        [-1, -1], [1, -1], [-1, 1], [1, 1],
      ];
      for (const [sx, sy] of corners) {
        const cx = rt.x + sx * half;
        const cy = rt.y + sy * half;
        ctx.beginPath();
        ctx.moveTo(cx - sx * arm, cy);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx, cy - sy * arm);
        ctx.stroke();
      }

      // Faint hairline cross tick
      ctx.strokeStyle = tok.navy;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(rt.x - 5, rt.y);
      ctx.lineTo(rt.x + 5, rt.y);
      ctx.moveTo(rt.x, rt.y - 5);
      ctx.lineTo(rt.x, rt.y + 5);
      ctx.stroke();
      ctx.restore();
    }

    if (reticles.length > 0) requestAnimationFrame(drawReticles);
    else { ctx.clearRect(0, 0, w, h); fxActive = false; }
  }

  function initFX() {
    document.addEventListener("pointerdown", (e) => {
      spawnReticle(e.clientX, e.clientY);
    });
  }

  /* Horizontal Drafting Shutter Transition (replaces circular water reveal) */
  function triggerThemeShutter(_event, onToggle) {
    if (!fxEnabled) { onToggle(); return; }
    if (typeof document.startViewTransition === "function") {
      const vt = document.startViewTransition(onToggle);
      vt.ready.then(() => {
        document.documentElement.animate(
          { clipPath: ["inset(0 100% 0 0)", "inset(0 0% 0 0)"] },
          { duration: 420, easing: "cubic-bezier(0.16, 1, 0.3, 1)", pseudoElement: "::view-transition-new(root)" }
        );
      }).catch(() => {});
      return;
    }
    onToggle();
  }

  function drawSeriesChart(canvas, seriesList) {
    if (!canvas) return;
    const { ctx, w, h } = sizeHiDPI(canvas, 290);
    ctx.clearRect(0, 0, w, h);
    const tok = themeTokens();

    const pad = { top: 18, right: 20, bottom: 28, left: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const valid = (seriesList || []).filter((s) => s.values && s.values.length > 0);
    if (!valid.length) {
      ctx.fillStyle = tok.muted;
      ctx.font = "12px 'Space Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillText("NO TELEMETRY RECORDED — START A RUN ON THE LEFT BENCH", w / 2, h / 2);
      return;
    }

    let minY = Infinity, maxY = -Infinity, maxPoints = 0;
    for (const s of valid) {
      maxPoints = Math.max(maxPoints, s.values.length);
      for (const v of s.values) {
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    }
    if (Math.abs(maxY - minY) < 1e-6) { maxY += 1; minY -= 1; }
    const spanY = maxY - minY;
    minY -= spanY * 0.08;
    maxY += spanY * 0.08;

    ctx.font = "10px 'Space Mono', monospace";
    ctx.fillStyle = tok.muted;
    ctx.textAlign = "right";

    for (let g = 0; g <= 4; g++) {
      const yVal = minY + ((maxY - minY) * g) / 4;
      const yPx = pad.top + ph - (g / 4) * ph;
      ctx.strokeStyle = g === 0 ? tok.rule : "rgba(128, 128, 128, 0.24)";
      ctx.lineWidth = g === 0 ? 1.2 : 0.8;
      if (g > 0) ctx.setLineDash([3, 3]);
      else ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(pad.left, yPx);
      ctx.lineTo(pad.left + pw, yPx);
      ctx.stroke();
      ctx.fillText(yVal.toFixed(2), pad.left - 8, yPx + 3);
    }
    ctx.setLineDash([]);

    // Vertical Y axis line
    ctx.strokeStyle = tok.rule;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + ph);
    ctx.stroke();

    // X-axis sample ticks
    if (maxPoints > 1) {
      ctx.fillStyle = tok.muted;
      ctx.textAlign = "center";
      ctx.fillText("1", pad.left, pad.top + ph + 16);
      ctx.fillText(String(Math.ceil(maxPoints / 2)), pad.left + pw / 2, pad.top + ph + 16);
      ctx.fillText(String(maxPoints), pad.left + pw, pad.top + ph + 16);
    }

    for (const s of valid) {
      const vals = s.values;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      ctx.globalAlpha = s.alpha ?? 1.0;
      ctx.beginPath();
      for (let i = 0; i < vals.length; i++) {
        const x = pad.left + (vals.length === 1 ? pw / 2 : (i / (vals.length - 1)) * pw);
        const y = pad.top + ph - ((vals[i] - minY) / (maxY - minY)) * ph;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function renderEnvironmentFrame(canvas, rollout, stepIdx) {
    if (!canvas || !rollout || !rollout.frames?.length) return;
    const { ctx, w, h } = sizeHiDPI(canvas, 390);
    ctx.clearRect(0, 0, w, h);
    const tok = themeTokens();

    const frame = rollout.frames[Math.max(0, Math.min(rollout.frames.length - 1, stepIdx))];
    const envId = rollout.env_id || "";

    if (envId.startsWith("FrozenLake") && rollout.grid) {
      const grid = rollout.grid;
      const rows = grid.length;
      const cols = grid[0].length;
      const cell = Math.min((w - 90) / cols, (h - 70) / rows, 84);
      const ox = (w - cell * cols) / 2;
      const oy = (h - cell * rows) / 2 + 12;
      const pos = Number(frame.obs || 0);
      const pr = Math.floor(pos / cols);
      const pc = pos % cols;

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ch = grid[r][c];
          const x = ox + c * cell;
          const y = oy + r * cell;
          ctx.fillStyle = ch === "H" ? "#ffd9dc" : ch === "G" ? tok.brass : ch === "S" ? "#d5e3ff" : tok.paperCard;
          ctx.strokeStyle = tok.rule;
          ctx.lineWidth = 1.4;
          ctx.fillRect(x + 2, y + 2, cell - 4, cell - 4);
          ctx.strokeRect(x + 2, y + 2, cell - 4, cell - 4);

          ctx.fillStyle = ch === "H" ? tok.crimson : ch === "G" ? "#ffffff" : tok.ink;
          ctx.font = `700 ${Math.max(11, Math.floor(cell * 0.22))}px 'Space Mono', monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(ch === "G" ? "GOAL" : ch === "H" ? "HOLE" : ch, x + cell / 2, y + cell / 2);
        }
      }

      const ax = ox + pc * cell + cell / 2;
      const ay = oy + pr * cell + cell / 2;
      ctx.fillStyle = tok.navy;
      ctx.fillRect(ax - cell * 0.19, ay - cell * 0.19, cell * 0.38, cell * 0.38);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.strokeRect(ax - cell * 0.19, ay - cell * 0.19, cell * 0.38, cell * 0.38);
      return;
    }

    if (envId.startsWith("CartPole")) {
      const obs = Array.isArray(frame.obs) ? frame.obs : [0, 0, 0, 0];
      const cartX = obs[0] || 0;
      const theta = obs[2] || 0;
      const trackY = h * 0.72;
      const scale = Math.min(w / 5.4, 120);
      const cx = w / 2 + cartX * scale;

      ctx.strokeStyle = tok.rule;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(w / 2 - 2.4 * scale, trackY);
      ctx.lineTo(w / 2 + 2.4 * scale, trackY);
      ctx.stroke();

      ctx.fillStyle = tok.navy;
      ctx.strokeStyle = tok.rule;
      ctx.fillRect(cx - 34, trackY - 22, 68, 32);
      ctx.strokeRect(cx - 34, trackY - 22, 68, 32);

      const poleLen = 135;
      const tipX = cx + Math.sin(theta) * poleLen;
      const tipY = trackY - 22 - Math.cos(theta) * poleLen;
      ctx.strokeStyle = tok.brass;
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.moveTo(cx, trackY - 22);
      ctx.lineTo(tipX, tipY);
      ctx.stroke();

      ctx.fillStyle = tok.crimson;
      ctx.fillRect(cx - 4, trackY - 26, 8, 8);
      return;
    }

    if (envId.startsWith("MountainCar")) {
      const obs = Array.isArray(frame.obs) ? frame.obs : [-0.5, 0];
      const pos = obs[0] ?? -0.5;
      const mapX = (x) => ((x + 1.2) / 1.8) * (w - 80) + 40;
      const mapY = (x) => h * 0.56 - Math.sin(3 * x) * (h * 0.25);

      ctx.strokeStyle = tok.navy;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let x = -1.2; x <= 0.601; x += 0.02) {
        const px = mapX(x), py = mapY(x);
        if (x === -1.2) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      const fx = mapX(0.5), fy = mapY(0.5);
      ctx.strokeStyle = tok.crimson;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      ctx.lineTo(fx, fy - 42);
      ctx.stroke();
      ctx.fillStyle = tok.crimson;
      ctx.fillRect(fx, fy - 42, 22, 13);

      const cx = mapX(pos), cy = mapY(pos);
      ctx.fillStyle = tok.brass;
      ctx.strokeStyle = tok.rule;
      ctx.fillRect(cx - 12, cy - 18, 24, 14);
      ctx.strokeRect(cx - 12, cy - 18, 24, 14);
      return;
    }

    const obs = Array.isArray(frame.obs) ? frame.obs : [1, 0, 1, 0];
    const cx = w / 2, cy = h * 0.48, L = 82;
    const x1 = cx + L * (obs[1] || 0);
    const y1 = cy + L * (obs[0] || 1);
    const th1 = Math.atan2(obs[1] || 0, obs[0] || 1);
    const th2 = Math.atan2(obs[3] || 0, obs[2] || 1);
    const x2 = x1 + L * Math.sin(th1 + th2);
    const y2 = y1 + L * Math.cos(th1 + th2);

    ctx.strokeStyle = tok.crimson;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(40, cy - L);
    ctx.lineTo(w - 40, cy - L);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = tok.navy;
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.fillStyle = tok.brass;
    ctx.fillRect(x2 - 6, y2 - 6, 12, 12);
  }

  return {
    initFX,
    setFX: (v) => { fxEnabled = Boolean(v); },
    isFX: () => fxEnabled,
    triggerThemeShutter,
    drawSeriesChart,
    renderEnvironmentFrame,
  };
})();
