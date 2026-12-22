/**
 * AgentForge RL Studio — Frontend Logic & Streaming Experiment Orchestrator
 */
(() => {
  const PALETTE = ["#38bdf8", "#f59e0b", "#10b981", "#c084fc", "#fb7185", "#22d3ee"];
  const ARROWS = ["←", "↓", "→", "↑"];

  const state = {
    theme: "dark",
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
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tab}`));
    if (tab === "lab" && state.liveSeries.rewards.length) renderLiveChart();
    if (tab === "compare") renderCompareOverlay();
    if (tab === "playback" && state.rollout) window.RLSim.renderEnvironmentFrame($("sim-canvas"), state.rollout, state.playIndex);
  }

  async function loadConfigAndRuns() {
    const cfgRes = await fetch("/api/config");
    state.config = await cfgRes.json();
    $("device-text").textContent = `${state.config.device.toUpperCase()} • PyTorch ${state.config.torch_version}`;

    const envSel = $("cfg-env");
    envSel.innerHTML = Object.entries(state.config.environments)
      .map(([k, v]) => `<option value="${k}">${v.label}</option>`)
      .join("");

    const algoSel = $("cfg-algo");
    algoSel.innerHTML = Object.entries(state.config.algorithms)
      .map(([k, label]) => `<option value="${k}">${label}</option>`)
      .join("");

    $("cfg-exp").innerHTML = state.config.explorations
      .map((k) => `<option value="${k}">${k}</option>`)
      .join("");

    $("cfg-shaping").innerHTML = state.config.shaping_modes
      .map((k) => `<option value="${k}">${k}</option>`)
      .join("");

    syncEnvDefaults();
    await refreshRuns();
  }

  function syncEnvDefaults() {
    if (!state.config) return;
    const envId = $("cfg-env").value;
    const algo = $("cfg-algo").value;
    const meta = state.config.environments[envId];
    if (!meta) return;
    $("env-paradigm-badge").textContent = meta.paradigm;
    $("slippery-wrap").classList.toggle("hidden", !envId.startsWith("FrozenLake"));
    $("cfg-episodes").value = meta.default_episodes;
    $("cfg-lr").value = algo === "dqn" || algo === "double_dqn" ? "0.001" : "0.1";
  }

  async function refreshRuns() {
    const res = await fetch("/api/runs");
    const d = await res.json();
    state.runs = d.runs || [];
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

    $("main-chart-title").textContent = `Learning Curve — ${runName}`;
    $("main-chart-sub").textContent = `${data.meta?.config?.env_id || ""} • ${data.meta?.config?.algorithm || ""}`;
    $("kpi-episodes").textContent = String(data.summary.count || 0);
    $("kpi-mean").textContent = Number(data.summary.final_window_mean ?? data.summary.mean ?? 0).toFixed(2);
    $("kpi-success").textContent = `${(Number(data.summary.success_rate || 0) * 100).toFixed(1)}%`;
    $("kpi-solve").textContent = `${Number(data.summary.auc || 0).toFixed(1)} / ${data.summary.episodes_to_solve ?? "—"}`;

    renderLiveChart();
    renderPolicyGrid(data.meta?.policy_map);
  }

  function renderLiveChart() {
    window.RLSim.drawSeriesChart($("learning-chart"), [
      { values: state.liveSeries.rewards, color: "rgba(56, 189, 248, 0.30)", width: 1.4 },
      { values: state.liveSeries.ma, color: "#38bdf8", width: 2.6 },
      { values: state.liveSeries.success, color: "#f59e0b", width: 2.0 },
    ]);
  }

  function renderPolicyGrid(policyMap) {
    const card = $("policy-card");
    const container = $("policy-grid-container");
    if (!policyMap || !policyMap.grid) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    const cols = policyMap.cols;
    container.style.gridTemplateColumns = `repeat(${cols}, minmax(48px, 1fr))`;
    const maxV = Math.max(0.01, ...policyMap.values);
    container.innerHTML = "";
    policyMap.grid.flat().forEach((tile, idx) => {
      const val = policyMap.values[idx] || 0;
      const act = policyMap.actions[idx] || 0;
      const div = document.createElement("div");
      div.className = "policy-cell";
      const alpha = Math.min(0.65, Math.max(0.06, (val / maxV) * 0.55));
      if (tile === "H") div.style.background = "rgba(244, 63, 94, 0.25)";
      else if (tile === "G") div.style.background = "rgba(16, 185, 129, 0.32)";
      else div.style.background = `rgba(56, 189, 248, ${alpha.toFixed(2)})`;
      div.innerHTML = `
        <div class="policy-arrow">${tile === "H" ? "✕" : tile === "G" ? "★" : ARROWS[act]}</div>
        <div class="mono muted">${val.toFixed(2)}</div>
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
          $("train-progress-label").textContent = `Training ${ev.run_name}...`;
          $("train-progress-pct").textContent = "0%";
          $("train-progress-fill").style.width = "0%";
        } else if (ev.type === "progress") {
          const pct = Math.round((ev.episode / ev.episodes) * 100);
          $("train-progress-label").textContent = `Episode ${ev.episode} / ${ev.episodes} (ε=${ev.epsilon.toFixed(3)})`;
          $("train-progress-pct").textContent = `${pct}%`;
          $("train-progress-fill").style.width = `${pct}%`;
          state.liveSeries.rewards.push(ev.reward);
          state.liveSeries.ma.push(ev.moving_avg);
          state.liveSeries.success.push(ev.success_rate);
          $("kpi-episodes").textContent = String(ev.episode);
          $("kpi-mean").textContent = Number(ev.moving_avg).toFixed(2);
          $("kpi-success").textContent = `${(ev.success_rate * 100).toFixed(1)}%`;
          renderLiveChart();
        } else if (ev.type === "completed") {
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

  async function runCompareSweep(specs) {
    const envId = $("sweep-env").value;
    const episodes = Number($("sweep-episodes").value);
    setActiveTab("lab");
    $("train-progress-wrap").classList.remove("hidden");
    const newRuns = [];
    try {
      await streamSSE(
        "/api/compare/stream",
        { env_id: envId, episodes, seed: 42, is_slippery: envId === "FrozenLake-v1" ? false : true, specs },
        async (ev) => {
          if (ev.type === "sweep_step") {
            $("train-progress-label").textContent = `Sweep ${ev.index}/${ev.total}: ${ev.label}`;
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
            await refreshRuns();
            state.compareSelected = new Set(ev.run_names || newRuns);
            setActiveTab("compare");
          }
        }
      );
    } catch (err) {
      alert(err.message);
    }
  }

  function renderCompareList() {
    const list = $("compare-run-list");
    if (!state.runs.length) {
      list.innerHTML = `<div class="empty-msg">Train runs first to compare them.</div>`;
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
          <div style="font-weight:600;">${r.run_name}</div>
          <div class="muted">${r.config?.algorithm || ""} • ${r.config?.exploration || ""} • ${r.config?.reward_shaping || "none"}</div>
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
      series.push({ values: d.series.moving_avg, color, width: 2.5 });
      legend.innerHTML += `<span class="leg-item"><i class="swatch" style="background:${color};"></i> ${name}</span>`;

      const cfg = d.meta?.config || {};
      const sum = d.summary || {};
      tbody.innerHTML += `
        <tr>
          <td class="mono">${name}</td>
          <td>${cfg.env_id || "—"}</td>
          <td>${cfg.algorithm || "—"}</td>
          <td>${cfg.exploration || "—"}</td>
          <td>${cfg.reward_shaping || "none"}</td>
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
      wrap.innerHTML = `<div class="empty-msg">No saved runs yet. Start training in Train &amp; Lab!</div>`;
      return;
    }
    wrap.innerHTML = "";
    state.runs.forEach((r) => {
      const card = document.createElement("div");
      card.className = "run-card";
      const sum = r.summary || {};
      card.innerHTML = `
        <div class="panel-head">
          <strong class="mono">${r.run_name}</strong>
          <span class="badge">${r.config?.algorithm || "q_learning"}</span>
        </div>
        <div class="muted">${r.config?.env_id || ""} • ${r.config?.episodes || 0} eps • mean ${Number(sum.mean || 0).toFixed(2)} • win ${(Number(sum.success_rate || 0) * 100).toFixed(1)}%</div>
        <img class="run-thumb" src="/api/runs/${encodeURIComponent(r.run_name)}/asset/rewards.png" alt="Reward plot" onerror="this.style.display='none'" />
        <div class="run-card-actions">
          <button class="btn-subtle" data-act="inspect">Inspect</button>
          <button class="btn-subtle" data-act="play">Simulate</button>
          <button class="btn-subtle" data-act="del">Delete</button>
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
    if (!runName) return;
    stopPlayback();
    const regime = $("play-regime-select").value;
    const seed = $("play-seed").value || 101;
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
  }

  function updatePlaybackFrame(idx) {
    if (!state.rollout) return;
    state.playIndex = idx;
    const frame = state.rollout.frames[idx];
    const maxStep = state.rollout.frames.length - 1;
    $("play-scrubber").value = String(idx);
    $("play-step-badge").textContent = `${idx} / ${maxStep}`;
    $("sim-hud").textContent = `Env: ${state.rollout.env_id} (${state.rollout.regime}) • Step: ${idx}/${maxStep} • Reward: ${frame.total_reward} • ${state.rollout.success ? "SOLVED" : "RUN"}`;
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
    if (!runName) return;
    const box = $("gen-results");
    box.innerHTML = `<div class="empty-msg">Evaluating across perturbed physics/slippery regimes...</div>`;
    const res = await fetch(`/api/runs/${encodeURIComponent(runName)}/generalize`, { method: "POST" });
    if (!res.ok) { box.innerHTML = `<div class="empty-msg">Generalization run failed.</div>`; return; }
    const data = await res.json();
    box.innerHTML = "";
    data.regimes.forEach((item) => {
      const rate = (Number(item.summary.success_rate || 0) * 100).toFixed(1);
      const card = document.createElement("div");
      card.className = "gen-card";
      card.innerHTML = `
        <div class="panel-head">
          <strong class="mono">${item.regime}</strong>
          <span class="badge">${rate}% win</span>
        </div>
        <div class="muted" style="margin-top:6px;">Mean reward: <span class="mono">${Number(item.summary.mean || 0).toFixed(2)}</span></div>
        <div class="gen-bar-track"><div class="gen-bar-fill" style="width:${rate}%"></div></div>
      `;
      box.appendChild(card);
    });
  }

  function bindEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) =>
      btn.addEventListener("click", () => setActiveTab(btn.dataset.tab))
    );
    $("cfg-env").addEventListener("change", syncEnvDefaults);
    $("cfg-algo").addEventListener("change", syncEnvDefaults);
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
      const next = state.theme === "dark" ? "light" : "dark";
      window.RLSim.triggerThemeReveal(e, () => {
        state.theme = next;
        document.documentElement.setAttribute("data-theme", next);
        e.currentTarget.textContent = next === "dark" ? "☀️ Light" : "🌙 Dark";
      });
    });

    $("btn-fx").addEventListener("click", (e) => {
      const next = !window.RLSim.isFX();
      window.RLSim.setFX(next);
      e.currentTarget.classList.toggle("active", next);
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
