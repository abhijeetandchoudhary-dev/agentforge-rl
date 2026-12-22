/**
 * AgentForge RL Studio — Swiss Blueprint Workbench Controller
 */
(() => {
  const PALETTE = ["#1e3a5f", "#b45309", "#9f1239", "#0f766e", "#4338ca", "#1c1c18"];
  const ARROWS = ["←", "↓", "→", "↑"];

  const state = {
    theme: "light",
    config: null,
    runs: [],
    activeRun: null,
    compareSelected: new Set(),
    compareCache: {},
    rollout: null,
    playTimer: null,
    playIndex: 0,
    liveSeries: { rewards: [], ma: [], success: [] },
  };

  const $ = (id) => document.getElementById(id);

  function setActiveTab(tab) {
    document.querySelectorAll(".rail-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tab}`));
    if (tab === "lab" && state.liveSeries.rewards.length) renderLiveChart();
    if (tab === "compare") renderCompareOverlay();
    if (tab === "playback" && state.rollout) window.RLSim.renderEnvironmentFrame($("sim-canvas"), state.rollout, state.playIndex);
  }

  function buildSegmentedGroup(containerId, hiddenId, items, defaultVal, onSelect) {
    const box = $(containerId);
    const hidden = $(hiddenId);
    hidden.value = defaultVal;
    box.innerHTML = "";

    items.forEach(([val, label]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn" + (val === defaultVal ? " active" : "");
      btn.dataset.value = val;
      btn.textContent = label;
      btn.addEventListener("click", () => {
        hidden.value = val;
        box.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.value === val));
        if (onSelect) onSelect(val);
      });
      box.appendChild(btn);
    });
  }

  async function loadConfigAndRuns() {
    const cfgRes = await fetch("/api/config");
    state.config = await cfgRes.json();
    $("device-text").textContent = `${state.config.device.toUpperCase()} / PyTorch ${state.config.torch_version.split("+")[0]}`;

    const envSel = $("cfg-env");
    envSel.innerHTML = Object.entries(state.config.environments)
      .map(([k, v]) => `<option value="${k}">${v.label}</option>`)
      .join("");

    buildSegmentedGroup(
      "seg-algo",
      "cfg-algo",
      [
        ["q_learning", "Q-Learning"],
        ["sarsa", "SARSA"],
        ["dqn", "DQN"],
        ["double_dqn", "Double DQN"],
      ],
      "q_learning",
      syncEnvDefaults
    );

    buildSegmentedGroup(
      "seg-exp",
      "cfg-exp",
      state.config.explorations.map((k) => [k, k.replace("_", "-")]),
      "epsilon_greedy"
    );

    buildSegmentedGroup(
      "seg-shaping",
      "cfg-shaping",
      state.config.shaping_modes.map((k) => [k, k]),
      "none"
    );

    syncEnvDefaults();
    await refreshRuns();
  }

  function syncEnvDefaults() {
    if (!state.config) return;
    const envId = $("cfg-env").value;
    const algo = $("cfg-algo").value;
    const meta = state.config.environments[envId];
    if (!meta) return;
    $("env-paradigm-badge").textContent = String(meta.paradigm).toUpperCase();
    $("slippery-wrap").classList.toggle("hidden", !envId.startsWith("FrozenLake"));
    $("cfg-episodes").value = meta.default_episodes;
    $("cfg-lr").value = algo === "dqn" || algo === "double_dqn" ? "0.001" : "0.10";
  }

  async function refreshRuns() {
    const res = await fetch("/api/runs");
    const d = await res.json();
    state.runs = d.runs || [];
    if (state.compareSelected.size === 0 && state.runs.length) {
      state.runs.slice(0, 2).forEach((r) => state.compareSelected.add(r.run_name));
    }
    updateRunSelectors();
    renderRunsGrid();
    renderCompareList();
    if (!state.activeRun && state.runs.length) {
      await selectRunForLab(state.runs[0].run_name);
    }
  }

  function updateRunSelectors() {
    const opts = state.runs.length
      ? state.runs.map((r) => `<option value="${r.run_name}">${r.run_name}</option>`).join("")
      : `<option value="">No saved runs</option>`;
    $("play-run-select").innerHTML = opts;
    $("gen-run-select").innerHTML = opts;
  }

  async function selectRunForLab(runName) {
    const res = await fetch(`/api/runs/${encodeURIComponent(runName)}`);
    if (!res.ok) return;
    const data = await res.json();
    state.activeRun = runName;
    state.liveSeries = {
      rewards: data.series.rewards,
      ma: data.series.moving_avg,
      success: data.series.success_curve,
    };
    state.compareCache[runName] = data;

    $("main-chart-title").textContent = `LEARNING CURVE — ${runName.toUpperCase()}`;
    $("main-chart-sub").textContent = `${(data.meta?.config?.env_id || "ENV").toUpperCase()} • ${(data.meta?.config?.algorithm || "RL").toUpperCase()}`;
    $("kpi-episodes").textContent = String(data.summary.count || 0);
    $("kpi-mean").textContent = Number(data.summary.final_window_mean ?? data.summary.mean ?? 0).toFixed(2);
    $("kpi-success").textContent = `${(Number(data.summary.success_rate || 0) * 100).toFixed(1)}%`;
    $("kpi-solve").textContent = data.summary.episodes_to_solve
      ? `EP ${data.summary.episodes_to_solve}`
      : `${Number(data.summary.auc || 0).toFixed(1)} AUC`;

    renderLiveChart();
    renderPolicyGrid(data.meta?.policy_map);
  }

  function renderLiveChart() {
    const cs = getComputedStyle(document.documentElement);
    const navy = cs.getPropertyValue("--navy").trim() || "#1e3a5f";
    const brass = cs.getPropertyValue("--brass").trim() || "#b45309";
    window.RLSim.drawSeriesChart($("learning-chart"), [
      { values: state.liveSeries.rewards, color: "rgba(30, 58, 95, 0.30)", width: 1.2 },
      { values: state.liveSeries.ma, color: navy, width: 2.5 },
      { values: state.liveSeries.success, color: brass, width: 1.9 },
    ]);
  }

  function renderPolicyGrid(policyMap) {
    const container = $("policy-grid-container");
    if (!policyMap || !policyMap.grid) {
      container.style.gridTemplateColumns = "1fr";
      container.innerHTML = `<div class="matrix-empty">Discrete Q-Value Policy Vector Matrix renders for FrozenLake environments.</div>`;
      return;
    }
    const cols = policyMap.cols;
    container.style.maxWidth = cols > 4 ? "460px" : "340px";
    container.style.gridTemplateColumns = `repeat(${cols}, minmax(${cols > 4 ? 32 : 48}px, 1fr))`;
    container.innerHTML = "";
    policyMap.grid.flat().forEach((tile, idx) => {
      const val = policyMap.values[idx] || 0;
      const act = policyMap.actions[idx] || 0;
      const div = document.createElement("div");
      const kind = tile === "H" ? "hazard" : tile === "G" ? "goal" : tile === "S" ? "start" : "";
      div.className = `matrix-cell ${kind}`;
      div.innerHTML = `
        <span class="mono-muted" style="align-self:flex-start; font-size:0.6rem;">${tile}</span>
        <div class="matrix-arrow">${tile === "H" ? "✕" : tile === "G" ? "★" : ARROWS[act]}</div>
        <div class="mono" style="font-size:0.62rem;">${val.toFixed(2)}</div>
      `;
      container.appendChild(div);
    });
  }

  async function streamSSE(url, payload, onEvent) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Request failed" }));
      throw new Error(err.detail || "Request failed");
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const chunks = buf.split("\n\n");
      buf = chunks.pop() || "";
      for (const ch of chunks) {
        if (!ch.startsWith("data: ")) continue;
        onEvent(JSON.parse(ch.slice(6)));
      }
    }
  }

  async function startSingleTraining(e) {
    e.preventDefault();
    const btn = $("btn-start-train");
    const progWrap = $("train-progress-wrap");
    btn.disabled = true;
    progWrap.classList.remove("hidden");
    $("ticker-live-tag").textContent = "LIVE";
    state.liveSeries = { rewards: [], ma: [], success: [] };

    const payload = {
      env_id: $("cfg-env").value,
      algorithm: $("cfg-algo").value,
      exploration: $("cfg-exp").value,
      reward_shaping: $("cfg-shaping").value,
      episodes: Number($("cfg-episodes").value),
      learning_rate: Number($("cfg-lr").value),
      discount_factor: Number($("cfg-gamma").value),
      epsilon_decay: Number($("cfg-decay").value),
      seed: Number($("cfg-seed").value),
      is_slippery: $("cfg-slippery").checked,
      run_name: $("cfg-name").value.trim(),
    };

    try {
      await streamSSE("/api/train/stream", payload, async (ev) => {
        if (ev.type === "started") {
          $("train-progress-label").textContent = `RUNNING ${ev.run_name.toUpperCase()}`;
          $("train-progress-pct").textContent = "0%";
          $("train-progress-fill").style.width = "0%";
        } else if (ev.type === "progress") {
          const pct = Math.round((ev.episode / ev.episodes) * 100);
          $("train-progress-label").textContent = `EP ${ev.episode}/${ev.episodes} (ε=${ev.epsilon.toFixed(3)})`;
          $("train-progress-pct").textContent = `${pct}%`;
          $("train-progress-fill").style.width = `${pct}%`;
          state.liveSeries.rewards.push(ev.reward);
          state.liveSeries.ma.push(ev.moving_avg);
          state.liveSeries.success.push(ev.success_rate);
          $("kpi-episodes").textContent = `${ev.episode} / ${ev.episodes}`;
          $("kpi-mean").textContent = Number(ev.moving_avg).toFixed(2);
          $("kpi-success").textContent = `${(ev.success_rate * 100).toFixed(1)}%`;
          renderLiveChart();
        } else if (ev.type === "completed") {
          $("ticker-live-tag").textContent = "DONE";
          await refreshRuns();
          await selectRunForLab(ev.run_name);
          $("play-run-select").value = ev.run_name;
          $("gen-run-select").value = ev.run_name;
          state.compareSelected.add(ev.run_name);
          renderCompareList();
        } else if (ev.type === "error") {
          alert(ev.detail);
        }
      });
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
    }
  }

  function setBusy(btn, busy, idleText, busyText) {
    if (!btn) return;
    btn.disabled = busy;
    btn.textContent = busy ? busyText : idleText;
  }

  async function runCompareSweep(specs) {
    const envId = $("sweep-env").value;
    const episodes = Number($("sweep-episodes").value);
    const sweepBtns = [$("btn-sweep-explore"), $("btn-sweep-shaping"), $("btn-sweep-algo")];
    sweepBtns.forEach((b) => { if (b) b.disabled = true; });
    setActiveTab("lab");
    $("train-progress-wrap").classList.remove("hidden");
    $("ticker-live-tag").textContent = "SWEEP";
    const newRuns = [];
    try {
      await streamSSE(
        "/api/compare/stream",
        { env_id: envId, episodes, seed: 42, is_slippery: envId !== "FrozenLake-v1", specs },
        async (ev) => {
          if (ev.type === "sweep_step") {
            $("train-progress-label").textContent = `SWEEP ${ev.index}/${ev.total}: ${ev.label.toUpperCase()}`;
            state.liveSeries = { rewards: [], ma: [], success: [] };
          } else if (ev.type === "progress") {
            const pct = Math.round((ev.episode / ev.episodes) * 100);
            $("train-progress-pct").textContent = `${pct}%`;
            $("train-progress-fill").style.width = `${pct}%`;
            state.liveSeries.rewards.push(ev.reward);
            state.liveSeries.ma.push(ev.moving_avg);
            state.liveSeries.success.push(ev.success_rate);
            renderLiveChart();
          } else if (ev.type === "completed") {
            newRuns.push(ev.run_name);
          } else if (ev.type === "sweep_completed") {
            $("ticker-live-tag").textContent = "DONE";
            await refreshRuns();
            state.compareSelected = new Set(ev.run_names || newRuns);
            setActiveTab("compare");
          }
        }
      );
    } catch (err) {
      alert(err.message);
    } finally {
      sweepBtns.forEach((b) => { if (b) b.disabled = false; });
    }
  }

  function renderCompareList() {
    const list = $("compare-run-list");
    if (!state.runs.length) {
      list.innerHTML = `<div class="mono-muted">NO RUNS YET</div>`;
      return;
    }
    list.innerHTML = "";
    state.runs.forEach((r) => {
      const lbl = document.createElement("label");
      lbl.className = "cmp-item";
      const checked = state.compareSelected.has(r.run_name) ? "checked" : "";
      lbl.innerHTML = `
        <input type="checkbox" value="${r.run_name}" ${checked} />
        <div>
          <div class="mono" style="font-weight:700; font-size:0.72rem;">${r.run_name}</div>
          <div class="mono-muted">${r.config?.algorithm || ""} • ${r.config?.exploration || ""} • ${r.config?.reward_shaping || "none"}</div>
        </div>
      `;
      lbl.querySelector("input").addEventListener("change", (e) => {
        if (e.target.checked) state.compareSelected.add(r.run_name);
        else state.compareSelected.delete(r.run_name);
        renderCompareOverlay();
      });
      list.appendChild(lbl);
    });
  }

  async function renderCompareOverlay() {
    const names = [...state.compareSelected];
    const tbody = $("compare-table-body");
    const legend = $("compare-legend");
    tbody.innerHTML = "";
    legend.innerHTML = "";

    const series = [];
    for (let i = 0; i < names.length; i++) {
      const name = names[i];
      if (!state.compareCache[name]) {
        const res = await fetch(`/api/runs/${encodeURIComponent(name)}`);
        if (res.ok) state.compareCache[name] = await res.json();
      }
      const d = state.compareCache[name];
      if (!d) continue;
      const color = PALETTE[i % PALETTE.length];
      series.push({ values: d.series.moving_avg, color, width: 2.4 });
      legend.innerHTML += `<span class="leg"><i class="bar" style="background:${color};"></i>${name}</span>`;

      const cfg = d.meta?.config || {};
      const sum = d.summary || {};
      tbody.innerHTML += `
        <tr>
          <td class="mono">${name}</td>
          <td>${cfg.env_id || "—"}</td>
          <td class="mono">${cfg.algorithm || "—"}</td>
          <td class="mono">${cfg.exploration || "—"}</td>
          <td class="mono">${cfg.reward_shaping || "none"}</td>
          <td class="mono">${Number(sum.mean || 0).toFixed(2)}</td>
          <td class="mono">${Number(sum.auc || 0).toFixed(1)}</td>
          <td class="mono">${sum.episodes_to_solve ?? "—"}</td>
          <td class="mono">${(Number(sum.success_rate || 0) * 100).toFixed(1)}%</td>
        </tr>
      `;
    }
    window.RLSim.drawSeriesChart($("compare-chart"), series);
  }

  function renderRunsGrid() {
    const wrap = $("runs-cards");
    if (!state.runs.length) {
      wrap.innerHTML = `<div class="mono-muted">NO SAVED RUNS YET.</div>`;
      return;
    }
    wrap.innerHTML = "";
    state.runs.forEach((r) => {
      const card = document.createElement("div");
      card.className = "run-tile";
      const sum = r.summary || {};
      card.innerHTML = `
        <div class="section-bar">
          <strong class="mono" style="font-size:0.74rem;">${r.run_name}</strong>
          <span class="ticker-tag">${r.config?.algorithm || "q_learning"}</span>
        </div>
        <div class="mono-muted">${r.config?.env_id || ""} • ${r.config?.episodes || 0} EPS • MEAN ${Number(sum.mean || 0).toFixed(2)} • WIN ${(Number(sum.success_rate || 0) * 100).toFixed(1)}%</div>
        <img class="run-thumb" src="/api/runs/${encodeURIComponent(r.run_name)}/asset/rewards.png" alt="Reward plot" onerror="this.style.display='none'" />
        <div class="toolbar-row">
          <button type="button" class="btn-outline small" data-act="inspect">INSPECT</button>
          <button type="button" class="btn-outline small" data-act="play">SIMULATE</button>
          <button type="button" class="btn-outline small" data-act="del">DELETE</button>
        </div>
      `;
      card.querySelector('[data-act="inspect"]').addEventListener("click", async () => {
        await selectRunForLab(r.run_name);
        setActiveTab("lab");
      });
      card.querySelector('[data-act="play"]').addEventListener("click", async () => {
        $("play-run-select").value = r.run_name;
        setActiveTab("playback");
        await loadRollout();
      });
      card.querySelector('[data-act="del"]').addEventListener("click", async () => {
        await fetch(`/api/runs/${encodeURIComponent(r.run_name)}`, { method: "DELETE" });
        state.compareSelected.delete(r.run_name);
        delete state.compareCache[r.run_name];
        await refreshRuns();
      });
      wrap.appendChild(card);
    });
  }

  async function loadRollout() {
    const runName = $("play-run-select").value;
    if (!runName) return alert("Train or select a saved run first.");
    const btn = $("btn-run-rollout");
    setBusy(btn, true, "RUN ROLLOUT", "SIMULATING...");
    stopPlayback();
    const regime = $("play-regime-select").value;
    const seed = $("play-seed").value || 101;
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(runName)}/rollout?seed=${seed}&regime=${encodeURIComponent(regime)}`);
      if (!res.ok) return alert("Failed to run rollout");
      state.rollout = await res.json();
      state.playIndex = 0;
      const maxStep = Math.max(0, state.rollout.frames.length - 1);
      const scrub = $("play-scrubber");
      scrub.max = String(maxStep);
      scrub.value = "0";
      updatePlaybackFrame(0);
      togglePlayback(true);
    } finally {
      setBusy(btn, false, "RUN ROLLOUT", "SIMULATING...");
    }
  }

  function updatePlaybackFrame(idx) {
    if (!state.rollout) return;
    state.playIndex = idx;
    const frame = state.rollout.frames[idx];
    const maxStep = state.rollout.frames.length - 1;
    $("play-scrubber").value = String(idx);
    $("play-step-badge").textContent = `${idx} / ${maxStep}`;
    $("sim-hud").textContent = `ENV: ${state.rollout.env_id} (${state.rollout.regime}) • STEP: ${idx}/${maxStep} • REWARD: ${frame.total_reward} • ${state.rollout.success ? "SOLVED" : "RUN"}`;
    window.RLSim.renderEnvironmentFrame($("sim-canvas"), state.rollout, idx);
  }

  function stopPlayback() {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
  }

  function togglePlayback(forcePlay = false) {
    if (!state.rollout) return;
    if (state.playTimer && !forcePlay) {
      stopPlayback();
      return;
    }
    stopPlayback();
    const speed = parseFloat($("play-speed").value || "1");
    const delay = state.rollout.env_id.startsWith("FrozenLake") ? 260 / speed : 42 / speed;
    state.playTimer = setInterval(() => {
      if (state.playIndex >= state.rollout.frames.length - 1) {
        stopPlayback();
        return;
      }
      updatePlaybackFrame(state.playIndex + 1);
    }, delay);
  }

  async function runGeneralizationEval() {
    const runName = $("gen-run-select").value;
    if (!runName) return alert("Select a saved run first.");
    const btn = $("btn-run-gen");
    const box = $("gen-results");
    setBusy(btn, true, "EVALUATE SHIFT", "EVALUATING...");
    box.innerHTML = `<div class="mono-muted">EVALUATING PERTURBED REGIMES...</div>`;
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(runName)}/generalize`, { method: "POST" });
      if (!res.ok) { box.innerHTML = `<div class="mono-muted">GENERALIZATION EVALUATION FAILED.</div>`; return; }
      const data = await res.json();
      box.innerHTML = "";
      data.regimes.forEach((item) => {
        const rate = (Number(item.summary.success_rate || 0) * 100).toFixed(1);
        const card = document.createElement("div");
        card.className = "gen-cell";
        card.innerHTML = `
          <div class="section-bar" style="padding-bottom:6px;">
            <strong class="mono" style="font-size:0.74rem;">${item.regime.toUpperCase()}</strong>
            <span class="ticker-tag">${rate}% WIN</span>
          </div>
          <div class="mono-muted" style="margin-top:6px;">MEAN REWARD: ${Number(item.summary.mean || 0).toFixed(2)}</div>
          <div class="gen-track"><div class="gen-bar" style="width:${rate}%"></div></div>
        `;
        box.appendChild(card);
      });
    } finally {
      setBusy(btn, false, "EVALUATE SHIFT", "EVALUATING...");
    }
  }

  function setGuideVisible(show) {
    const card = $("guide-card");
    const btn = $("btn-guide");
    if (card) card.classList.toggle("hidden", !show);
    if (btn) btn.classList.toggle("active", show);
    try { localStorage.setItem("af_rl_guide_visible", show ? "1" : "0"); } catch {}
  }

  function bindEvents() {
    document.querySelectorAll(".rail-item").forEach((btn) =>
      btn.addEventListener("click", () => setActiveTab(btn.dataset.tab))
    );
    document.querySelectorAll(".guide-step[data-jump]").forEach((step) =>
      step.addEventListener("click", () => setActiveTab(step.dataset.jump))
    );
    $("btn-hide-guide")?.addEventListener("click", () => setGuideVisible(false));
    $("btn-guide")?.addEventListener("click", () => {
      setActiveTab("lab");
      const hidden = $("guide-card")?.classList.contains("hidden");
      setGuideVisible(Boolean(hidden));
    });
    try {
      if (localStorage.getItem("af_rl_guide_visible") === "0") setGuideVisible(false);
    } catch {}
    $("cfg-env").addEventListener("change", syncEnvDefaults);
    $("train-form").addEventListener("submit", startSingleTraining);
    $("btn-refresh-runs").addEventListener("click", refreshRuns);

    $("btn-run-rollout").addEventListener("click", loadRollout);
    $("btn-play-pause").addEventListener("click", () => togglePlayback(false));
    $("play-scrubber").addEventListener("input", (e) => {
      stopPlayback();
      updatePlaybackFrame(parseInt(e.target.value, 10));
    });
    $("btn-run-gen").addEventListener("click", runGeneralizationEval);

    $("btn-clear-compare").addEventListener("click", () => {
      state.compareSelected.clear();
      renderCompareList();
      renderCompareOverlay();
    });

    $("btn-sweep-explore").addEventListener("click", () =>
      runCompareSweep([
        { label: "eps_greedy", algorithm: "q_learning", exploration: "epsilon_greedy", reward_shaping: "none" },
        { label: "boltzmann", algorithm: "q_learning", exploration: "boltzmann", reward_shaping: "none" },
        { label: "ucb", algorithm: "q_learning", exploration: "ucb", reward_shaping: "none" },
      ])
    );
    $("btn-sweep-shaping").addEventListener("click", () =>
      runCompareSweep([
        { label: "raw_reward", algorithm: "q_learning", exploration: "epsilon_greedy", reward_shaping: "none" },
        { label: "potential_pbrs", algorithm: "q_learning", exploration: "epsilon_greedy", reward_shaping: "potential" },
        { label: "dense_shaping", algorithm: "q_learning", exploration: "epsilon_greedy", reward_shaping: "dense" },
      ])
    );
    $("btn-sweep-algo").addEventListener("click", () =>
      runCompareSweep([
        { label: "dqn", algorithm: "dqn", exploration: "epsilon_greedy", reward_shaping: "none" },
        { label: "double_dqn", algorithm: "double_dqn", exploration: "epsilon_greedy", reward_shaping: "none" },
      ])
    );

    $("btn-theme").addEventListener("click", (e) => {
      const next = state.theme === "light" ? "dark" : "light";
      window.RLSim.triggerThemeShutter(e, () => {
        state.theme = next;
        document.documentElement.setAttribute("data-theme", next);
        $("theme-label").textContent = next === "light" ? "Mode: Paper Light" : "Mode: Drafting Dark";
        if (state.liveSeries.rewards.length) renderLiveChart();
        if (state.compareSelected.size) renderCompareOverlay();
        if (state.rollout) window.RLSim.renderEnvironmentFrame($("sim-canvas"), state.rollout, state.playIndex);
      });
    });

    $("btn-fx").addEventListener("click", (e) => {
      const next = !window.RLSim.isFX();
      window.RLSim.setFX(next);
      e.currentTarget.classList.toggle("active", next);
      $("fx-label").textContent = next ? "Reticle FX: ON" : "Reticle FX: OFF";
    });

    window.addEventListener("resize", () => {
      if (state.liveSeries.rewards.length) renderLiveChart();
      if (state.compareSelected.size) renderCompareOverlay();
      if (state.rollout) window.RLSim.renderEnvironmentFrame($("sim-canvas"), state.rollout, state.playIndex);
    });
  }

  window.RLSim.initFX();
  bindEvents();
  loadConfigAndRuns();
})();
