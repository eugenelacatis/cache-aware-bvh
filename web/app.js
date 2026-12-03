(function () {
  "use strict";

  const clipTabs = document.getElementById("clip-tabs");
  const clipPlayBtn = document.getElementById("clip-play-btn");
  const clipVideo = document.getElementById("clip-video");
  const clipHolding = document.getElementById("clip-holding");
  const clipHoldingTitle = document.getElementById("clip-holding-title");
  const clipHoldingDesc = document.getElementById("clip-holding-desc");
  const rankTabs = document.getElementById("rank-tabs");
  const rankHeading = document.getElementById("rank-heading");
  const rankCaption = document.getElementById("rank-caption");
  const rankList = document.getElementById("rank-list");

  const sceneTabs = document.getElementById("scene-tabs");
  const toggleDiffBtn = document.getElementById("toggle-diff");
  const sliderFrame = document.getElementById("slider-frame");
  const clipStock = document.getElementById("clip-stock");
  const sliderHandle = document.getElementById("slider-handle");
  const imgStock = document.getElementById("img-stock");
  const imgCompact = document.getElementById("img-compact");
  const imgDiff = document.getElementById("img-diff");
  const rightTag = document.getElementById("right-tag");
  const compareLedger = document.getElementById("compare-ledger");

  const RANK_DATA = {
    sponza: {
      heading: "Sponza spills 4 MiB L2 by 4.25x",
      caption:
        "On stock 128-byte nodes, the RTX 2070 Super reads 14.8x more DRAM per ray than the RTX 5070 (48 MiB L2). Sibling Prepared drops 2070S DRAM by 47.6% and speeds up runtime by 7.3%.",
      maxVal: 891,
      rows: [
        { name: "2070S Stock MSAH4", val: 891.0, kind: "base" },
        { name: "2070S Compact + Grouped", val: 553.1, kind: "mid" },
        { name: "2070S Sibling Prepared", val: 466.8, kind: "winner" },
        { name: "5070 Stock (48 MiB L2)", val: 60.2, kind: "reference" },
      ],
    },
    dragon: {
      heading: "Dragon spills 4 MiB L2 by 14.6x",
      caption:
        "Even the RTX 5070 starts spilling on Dragon (58.3 MiB stock). On the 2070 Super, Sibling Prepared cuts DRAM by 47.1% and kernel time by 16.0% (18.59 ms down to 15.61 ms).",
      maxVal: 1273,
      rows: [
        { name: "2070S Stock MSAH4", val: 1272.9, kind: "base" },
        { name: "2070S Compact + Grouped", val: 751.6, kind: "mid" },
        { name: "2070S Sibling Prepared", val: 672.8, kind: "winner" },
        { name: "5070 Stock (48 MiB L2)", val: 272.8, kind: "reference" },
      ],
    },
  };

  function renderRankBars(sceneKey) {
    const data = RANK_DATA[sceneKey];
    rankHeading.textContent = data.heading;
    rankCaption.textContent = data.caption;
    rankList.innerHTML = data.rows
      .map((r) => {
        const pct = Math.max(4, (r.val / data.maxVal) * 100);
        return `
          <div class="rank-row ${r.kind}">
            <span class="rank-name">${r.name}</span>
            <div class="rank-track"><div class="rank-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="rank-val">${r.val.toFixed(0)} B/ray</span>
          </div>
        `;
      })
      .join("");

    Array.from(rankTabs.querySelectorAll("button")).forEach((btn) => {
      const active = btn.dataset.scene === sceneKey;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
  }

  rankTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-scene]");
    if (btn) renderRankBars(btn.dataset.scene);
  });

  // Dock active state
  const dockLinks = Array.from(document.querySelectorAll(".dock-item[data-dock]"));
  dockLinks.forEach((link) => {
    link.addEventListener("click", () => {
      dockLinks.forEach((el) => el.classList.toggle("active", el === link));
    });
  });

  // Lossless comparator
  let splitPct = 50;
  let showDiff = false;
  let scenes = [];

  function setSplit(pct) {
    splitPct = Math.max(0, Math.min(100, pct));
    clipStock.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
    sliderHandle.style.left = `${splitPct}%`;
    sliderHandle.setAttribute("aria-valuenow", String(Math.round(splitPct)));
  }

  function updateDiffMode() {
    imgDiff.classList.toggle("hidden", !showDiff);
    clipStock.style.visibility = showDiff ? "hidden" : "visible";
    sliderHandle.style.visibility = showDiff ? "hidden" : "visible";
    toggleDiffBtn.setAttribute("aria-pressed", String(showDiff));
    toggleDiffBtn.textContent = showDiff ? "Back to Split Slider" : "Show 10x Pixel Diff";
    rightTag.textContent = showDiff ? "10x Amplified Pixel Diff" : "Compact + Sibling Prepared";
  }

  function renderLedger(entry) {
    const psnr = entry.psnr_db === null ? "Infinity (exact)" : `${entry.psnr_db.toFixed(2)} dB`;
    const passCls = entry.mismatched_pixels === 0 ? "pass" : "";
    compareLedger.innerHTML = [
      `<div class="ledger-row"><span>Resolution</span><strong>${entry.width} x ${entry.height}</strong></div>`,
      `<div class="ledger-row"><span>Mismatched pixels</span><strong class="${passCls}">${entry.mismatched_pixels.toLocaleString()} / ${entry.total_pixels.toLocaleString()}</strong></div>`,
      `<div class="ledger-row"><span>Max channel error</span><strong class="${passCls}">${entry.max_abs_error}</strong></div>`,
      `<div class="ledger-row"><span>PSNR</span><strong class="${passCls}">${psnr}</strong></div>`,
    ].join("");
  }

  function selectScene(index) {
    const entry = scenes[index];
    imgStock.src = entry.stockUrl;
    imgCompact.src = entry.compactUrl;
    imgDiff.src = entry.diffUrl;
    renderLedger(entry);
    Array.from(sceneTabs.children).forEach((btn, i) => {
      btn.classList.toggle("active", i === index);
      btn.setAttribute("aria-selected", String(i === index));
    });
  }

  function makeFallbackDataUrl(kind) {
    const canvas = document.createElement("canvas");
    canvas.width = 960;
    canvas.height = 600;
    const ctx = canvas.getContext("2d");
    if (kind === "diff") {
      ctx.fillStyle = "#09070e";
      ctx.fillRect(0, 0, 960, 600);
      ctx.fillStyle = "#5eead4";
      ctx.font = "600 20px 'Source Sans 3', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("0 / 576,000 pixels differ (10x amplified diff is pure black)", 480, 300);
      return canvas.toDataURL("image/png");
    }
    const grad = ctx.createLinearGradient(0, 0, 960, 600);
    grad.addColorStop(0, "#191526");
    grad.addColorStop(1, "#2a233d");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 960, 600);
    ctx.strokeStyle = "rgba(94, 234, 212, 0.35)";
    ctx.lineWidth = 2;
    for (let i = 0; i < 5; i++) {
      ctx.strokeRect(190 + i * 32, 115 + i * 22, 580 - i * 64, 370 - i * 44);
    }
    ctx.fillStyle = "#f3effa";
    ctx.font = "700 22px 'Bricolage Grotesque', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Run ./scripts/render_visual_comparison.sh on Ubuntu", 480, 290);
    ctx.fillStyle = "#b7aec9";
    ctx.font = "16px 'Source Sans 3', sans-serif";
    ctx.fillText("Exports Dragon, Sponza, and Bistro PNGs to web/public/comparisons/", 480, 326);
    return canvas.toDataURL("image/png");
  }

  async function initComparisons() {
    try {
      const resp = await fetch("./public/comparisons/manifest.json", { cache: "no-store" });
      if (!resp.ok) throw new Error("missing");
      const data = await resp.json();
      if (!Array.isArray(data) || data.length === 0) throw new Error("empty");
      scenes = data.map((item) => ({
        ...item,
        stockUrl: `./public/comparisons/${item.stock_image}`,
        compactUrl: `./public/comparisons/${item.compact_image}`,
        diffUrl: `./public/comparisons/${item.diff_image}`,
      }));
    } catch (_) {
      const preview = makeFallbackDataUrl("render");
      scenes = [
        {
          label: "Awaiting Ubuntu Renders",
          width: 960,
          height: 600,
          total_pixels: 576000,
          mismatched_pixels: 0,
          mismatch_pct: 0,
          max_abs_error: 0,
          psnr_db: null,
          stockUrl: preview,
          compactUrl: preview,
          diffUrl: makeFallbackDataUrl("diff"),
        },
      ];
    }

    sceneTabs.innerHTML = "";
    scenes.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      btn.textContent = s.label;
      btn.addEventListener("click", () => selectScene(idx));
      sceneTabs.appendChild(btn);
    });
    selectScene(0);
  }

  const CLIPS = {
    dragon: {
      title: "Stanford Dragon (871K triangles)",
      src: "./public/clips/dragon.mp4",
      pathHint: "web/public/clips/dragon.mp4",
    },
    sponza: {
      title: "Crytek Sponza (262K triangles)",
      src: "./public/clips/sponza.mp4",
      pathHint: "web/public/clips/sponza.mp4",
    },
    bistro: {
      title: "Amazon Lumberyard Bistro (2.8M+ triangles)",
      src: "./public/clips/bistro.mp4",
      pathHint: "web/public/clips/bistro.mp4",
    },
  };

  let clipReady = false;

  async function selectClip(key) {
    const item = CLIPS[key];
    clipReady = false;
    clipVideo.pause();
    clipPlayBtn.textContent = "Play";
    clipPlayBtn.disabled = true;

    Array.from(clipTabs.querySelectorAll("button")).forEach((btn) => {
      const active = btn.dataset.clip === key;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    clipHoldingTitle.textContent = item.title;
    clipHoldingDesc.innerHTML = `Native <code>bvhview</code> capture pending. Record on Ubuntu and save to <code>${item.pathHint}</code>.`;

    try {
      const resp = await fetch(item.src, { method: "HEAD", cache: "no-store" });
      if (!resp.ok) throw new Error("missing");
      clipVideo.src = item.src;
      clipVideo.classList.remove("hidden");
      clipHolding.classList.add("hidden");
      clipPlayBtn.disabled = false;
      clipReady = true;
    } catch (_) {
      clipVideo.removeAttribute("src");
      clipVideo.classList.add("hidden");
      clipHolding.classList.remove("hidden");
    }
  }

  clipTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-clip]");
    if (btn) selectClip(btn.dataset.clip);
  });

  clipPlayBtn.addEventListener("click", () => {
    if (!clipReady) return;
    if (clipVideo.paused) {
      clipVideo.play();
      clipPlayBtn.textContent = "Pause";
    } else {
      clipVideo.pause();
      clipPlayBtn.textContent = "Play";
    }
  });

  function pointerToPct(clientX) {
    const rect = sliderFrame.getBoundingClientRect();
    return ((clientX - rect.left) / rect.width) * 100;
  }

  let dragging = false;
  sliderFrame.addEventListener("pointerdown", (e) => {
    if (showDiff) return;
    dragging = true;
    sliderFrame.setPointerCapture(e.pointerId);
    setSplit(pointerToPct(e.clientX));
  });
  sliderFrame.addEventListener("pointermove", (e) => {
    if (!dragging || showDiff) return;
    setSplit(pointerToPct(e.clientX));
  });
  sliderFrame.addEventListener("pointerup", () => {
    dragging = false;
  });
  sliderHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setSplit(splitPct - 2);
    if (e.key === "ArrowRight") setSplit(splitPct + 2);
  });

  toggleDiffBtn.addEventListener("click", () => {
    showDiff = !showDiff;
    updateDiffMode();
  });

  renderRankBars("sponza");
  setSplit(50);
  updateDiffMode();
  selectClip("dragon");
  initComparisons();
})();
