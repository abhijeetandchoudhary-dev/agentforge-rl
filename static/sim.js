/**
 * Canvas simulators, HiDPI chart renderers, and fluid water-ripple FX for AgentForge RL.
 */
window.RLSim = (() => {
  let fxEnabled = true;
  const ripples = [];
  let rippleLoop = false;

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

  function spawnRipple(x, y, maxR = 72, rings = 3, duration = 660) {
    if (!fxEnabled) return;
    const now = performance.now();
    for (let i = 0; i < rings; i++) {
      ripples.push({
        x, y, maxR: maxR * (1 - i * 0.14),
        start: now + i * 65,
        duration: duration + i * 90,
        rgb: i % 2 === 0 ? "56, 189, 248" : "245, 158, 11",
        lineWidth: Math.max(1.0, 2.3 - i * 0.45),
      });
    }
    if (!rippleLoop) {
      rippleLoop = true;
      requestAnimationFrame(drawRipples);
    }
  }

  function drawRipples(now) {
    const c = document.getElementById("water-ripple-canvas");
    if (!c) { rippleLoop = false; return; }
    const { ctx, w, h } = sizeHiDPI(c, window.innerHeight);
    ctx.clearRect(0, 0, w, h);

    for (let i = ripples.length - 1; i >= 0; i--) {
      const rp = ripples[i];
      if (now < rp.start) continue;
      const t = (now - rp.start) / rp.duration;
      if (t >= 1) { ripples.splice(i, 1); continue; }
      const ease = 1 - Math.pow(1 - t, 4);
      const radius = Math.max(1, rp.maxR * ease);
      const fadeIn = t < 0.18 ? Math.sin((t / 0.18) * (Math.PI / 2)) : 1;
      const alpha = fadeIn * Math.pow(1 - t, 1.8) * 0.55;

      ctx.strokeStyle = `rgba(${rp.rgb}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = Math.max(0.7, rp.lineWidth * (1 - t * 0.45));
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, radius, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (ripples.length > 0) requestAnimationFrame(drawRipples);
    else { ctx.clearRect(0, 0, w, h); rippleLoop = false; }
  }

  function initFX() {
    document.addEventListener("pointerdown", (e) => {
      spawnRipple(e.clientX, e.clientY, 68, 3, 620);
    });
  }

  function triggerThemeReveal(event, onToggle) {
    if (!fxEnabled || !event) { onToggle(); return; }
    const x = event.clientX ?? window.innerWidth / 2;
    const y = event.clientY ?? window.innerHeight / 2;
    const maxR = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    spawnRipple(x, y, maxR * 0.92, 4, 820);
    if (typeof document.startViewTransition === "function") {
      const vt = document.startViewTransition(onToggle);
      vt.ready.then(() => {
        document.documentElement.animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${maxR}px at ${x}px ${y}px)`] },
          { duration: 700, easing: "cubic-bezier(0.16, 1, 0.3, 1)", pseudoElement: "::view-transition-new(root)" }
        );
      }).catch(() => {});
      return;
    }
    onToggle();
  }

  function drawSeriesChart(canvas, seriesList) {
    if (!canvas) return;
    const { ctx, w, h } = sizeHiDPI(canvas, 280);
    ctx.clearRect(0, 0, w, h);

    const pad = { top: 18, right: 20, bottom: 28, left: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const valid = (seriesList || []).filter((s) => s.values && s.values.length > 0);
    if (!valid.length) {
      ctx.fillStyle = "#8ea6c9";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No data points yet — run an experiment or select a saved run.", w / 2, h / 2);
      return;
    }

    let minY = Infinity, maxY = -Infinity, maxLen = 1;
    for (const s of valid) {
      maxLen = Math.max(maxLen, s.values.length);
      for (const v of s.values) {
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    }
    if (Math.abs(maxY - minY) < 1e-6) { maxY += 1; minY -= 1; }
    const spanY = maxY - minY;
    minY -= spanY * 0.08;
    maxY += spanY * 0.08;

    ctx.strokeStyle = "rgba(142, 166, 201, 0.16)";
    ctx.lineWidth = 1;
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#8ea6c9";
    ctx.textAlign = "right";
    for (let g = 0; g <= 4; g++) {
      const yVal = minY + ((maxY - minY) * g) / 4;
      const yPx = pad.top + ph - (g / 4) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, yPx);
      ctx.lineTo(pad.left + pw, yPx);
      ctx.stroke();
      ctx.fillText(yVal.toFixed(1), pad.left - 8, yPx + 4);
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
    const { ctx, w, h } = sizeHiDPI(canvas, 380);
    ctx.clearRect(0, 0, w, h);

    const frame = rollout.frames[Math.max(0, Math.min(rollout.frames.length - 1, stepIdx))];
    const envId = rollout.env_id || "";

    if (envId.startsWith("FrozenLake") && rollout.grid) {
      const grid = rollout.grid;
      const rows = grid.length;
      const cols = grid[0].length;
      const cell = Math.min((w - 80) / cols, (h - 60) / rows, 84);
      const ox = (w - cell * cols) / 2;
      const oy = (h - cell * rows) / 2 + 12;
      const pos = Number(frame.obs || 0);
      const pr = Math.floor(pos / cols);
      const pc = pos % cols;

      const tileColors = {
        S: "rgba(56, 189, 248, 0.28)",
        F: "rgba(148, 163, 184, 0.16)",
        H: "rgba(244, 63, 94, 0.28)",
        G: "rgba(16, 185, 129, 0.34)",
      };
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ch = grid[r][c];
          const x = ox + c * cell;
          const y = oy + r * cell;
          ctx.fillStyle = tileColors[ch] || tileColors.F;
          ctx.strokeStyle = "rgba(56, 189, 248, 0.28)";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.roundRect(x + 2, y + 2, cell - 4, cell - 4, 10);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#e2f1ff";
          ctx.font = `700 ${Math.max(12, Math.floor(cell * 0.24))}px Inter, sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(ch === "G" ? "★ GOAL" : ch === "H" ? "✕ HOLE" : ch, x + cell / 2, y + cell / 2);
        }
      }

      // Agent beacon
      const ax = ox + pc * cell + cell / 2;
      const ay = oy + pr * cell + cell / 2;
      ctx.fillStyle = "#f59e0b";
      ctx.shadowColor = "#f59e0b";
      ctx.shadowBlur = 16;
      ctx.beginPath();
      ctx.arc(ax, ay, cell * 0.24, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      return;
    }

    if (envId.startsWith("CartPole")) {
      const obs = Array.isArray(frame.obs) ? frame.obs : [0, 0, 0, 0];
      const cartX = obs[0] || 0;
      const theta = obs[2] || 0;
      const trackY = h * 0.72;
      const scale = Math.min(w / 5.4, 120);
      const cx = w / 2 + cartX * scale;

      ctx.strokeStyle = "rgba(142, 166, 201, 0.45)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(w / 2 - 2.4 * scale, trackY);
      ctx.lineTo(w / 2 + 2.4 * scale, trackY);
      ctx.stroke();

      ctx.fillStyle = "#0ea5e9";
      ctx.beginPath();
      ctx.roundRect(cx - 36, trackY - 22, 72, 34, 8);
      ctx.fill();

      const poleLen = 135;
      const tipX = cx + Math.sin(theta) * poleLen;
      const tipY = trackY - 22 - Math.cos(theta) * poleLen;
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 8;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(cx, trackY - 22);
      ctx.lineTo(tipX, tipY);
      ctx.stroke();

      ctx.fillStyle = "#fff";
      ctx.beginPath();
      ctx.arc(cx, trackY - 22, 6, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    if (envId.startsWith("MountainCar")) {
      const obs = Array.isArray(frame.obs) ? frame.obs : [-0.5, 0];
      const pos = obs[0] ?? -0.5;
      const mapX = (x) => ((x + 1.2) / 1.8) * (w - 80) + 40;
      const mapY = (x) => h * 0.56 - Math.sin(3 * x) * (h * 0.25);

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let x = -1.2; x <= 0.601; x += 0.02) {
        const px = mapX(x), py = mapY(x);
        if (x === -1.2) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Goal flag
      const fx = mapX(0.5), fy = mapY(0.5);
      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(fx, fy);
      ctx.lineTo(fx, fy - 42);
      ctx.stroke();
      ctx.fillStyle = "#10b981";
      ctx.fillRect(fx, fy - 42, 22, 14);

      // Car
      const cx = mapX(pos), cy = mapY(pos);
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(cx, cy - 10, 14, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    // Generic / Acrobot double pendulum
    const obs = Array.isArray(frame.obs) ? frame.obs : [1, 0, 1, 0];
    const cx = w / 2, cy = h * 0.48, L = 82;
    const x1 = cx + L * (obs[1] || 0);
    const y1 = cy + L * (obs[0] || 1);
    const th1 = Math.atan2(obs[1] || 0, obs[0] || 1);
    const th2 = Math.atan2(obs[3] || 0, obs[2] || 1);
    const x2 = x1 + L * Math.sin(th1 + th2);
    const y2 = y1 + L * Math.cos(th1 + th2);

    ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(40, cy - L);
    ctx.lineTo(w - 40, cy - L);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(x2, y2, 8, 0, Math.PI * 2);
    ctx.fill();
  }

  return {
    initFX,
    setFX: (v) => { fxEnabled = Boolean(v); },
    isFX: () => fxEnabled,
    triggerThemeReveal,
    drawSeriesChart,
    renderEnvironmentFrame,
  };
})();
