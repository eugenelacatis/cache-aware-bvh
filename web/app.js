(function () {
  "use strict";

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  function positionHighlight(tabs) {
    const active = tabs.querySelector(".active");
    if (!active) return;
    const { offsetLeft, offsetTop, offsetWidth, offsetHeight } = active;
    tabs.style.setProperty("--tab-x", offsetLeft + "px");
    tabs.style.setProperty("--tab-y", offsetTop + "px");
    tabs.style.setProperty("--tab-width", offsetWidth + "px");
    tabs.style.setProperty("--tab-height", offsetHeight + "px");
    tabs.classList.add("has-highlight");
  }

  // Buttons can wrap onto another row or change width when fonts load.
  const tabResize = new ResizeObserver((entries) => {
    for (const entry of entries) positionHighlight(entry.target);
  });

  function selectTab(tabs, matches) {
    tabs.querySelectorAll("button").forEach((btn, i) => {
      const active = matches(btn, i);
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    positionHighlight(tabs);
  }

  const highlightGroups = document.querySelectorAll(".segmented, .floating-dock");
  highlightGroups.forEach((group) => tabResize.observe(group));
  document.fonts.ready.then(() => highlightGroups.forEach(positionHighlight));

  const clipTabs = document.getElementById("clip-tabs");
  const clipPlayBtn = document.getElementById("clip-play-btn");
  let clipVideo = document.getElementById("clip-video");
  const bvhCanvas = document.getElementById("bvh-canvas");
  const stageSceneBadge = document.getElementById("stage-scene-badge");
  const stageTriBadge = document.getElementById("stage-tri-badge");

  const rankTabs = document.getElementById("rank-tabs");
  const rankHeading = document.getElementById("rank-heading");
  const rankCaption = document.getElementById("rank-caption");
  const rankList = document.getElementById("rank-list");

  const sceneTabs = document.getElementById("scene-tabs");
  const viewTabs = document.getElementById("view-tabs");
  const memoryLegend = document.getElementById("memory-legend");
  const legendTicks = document.getElementById("legend-ticks");
  const sliderFrame = document.getElementById("slider-frame");
  const clipStock = document.getElementById("clip-stock");
  const sliderHandle = document.getElementById("slider-handle");
  let imgStock = document.getElementById("img-stock");
  let imgCompact = document.getElementById("img-compact");
  const compareLedger = document.getElementById("compare-ledger");

  // ---------------------------------------------------------------------------
  // Figure 2: DRAM Traffic Rank Bars (Nsight Compute, 1M bounce rays)
  // ---------------------------------------------------------------------------
  // Nsight dram__bytes_read.sum for 1M closest-hit bounce rays.
  // matched: docs/data/{rtx2070s_v2,rtx5070_v2}/ncu_metrics.csv (MSAH4).
  // Layouts: method_ncu.csv in rtx2070s_v2, rtx5070 and rtx5070-bistro.
  // Each layout series follows LAYOUTS order and has its own stock capture.
  const LAYOUTS = ["Stock MSAH4", "Compact + Grouped", "Sibling Prepared", "Sibling Direct"];
  const RANK_DATA = {
    sponza: {
      heading: "Sponza (17.0 MiB stock BVH)",
      caption: "The original BVH fits within the RTX 5070’s 48 MiB L2 cache but exceeds the 4 MiB available on the RTX 2070 Super. In the matched test, the RTX 2070 Super read 11.9 times as many bytes per ray.",
      matched: [882717600, 74255360],
      turing: [882600128, 550143872, 461145952, 419991872],
      blackwell: [69508608, 52286976, 56995072, 46473472],
    },
    dragon: {
      heading: "Dragon (58.3 MiB stock BVH)",
      caption: "Compression reduced the BVH to 31.3 MiB, bringing it within the RTX 5070’s L2 capacity. On that GPU, Sibling Direct reduced DRAM traffic by 75.4%, the largest reduction among the three scenes.",
      matched: [1265828480, 276439296],
      turing: [1265976896, 750474240, 665783488, 634619616],
      blackwell: [274834432, 91998464, 68619520, 67604480],
    },
    bistro: {
      heading: "Bistro (181.4 MiB stock BVH)",
      caption: "At 102.6 MiB, the compact BVH still exceeds twice the L2 capacity of the RTX 5070. With Sibling Direct, DRAM reads on that GPU fell from 882.9 to 287.5 bytes per ray.",
      matched: [4043003104, 884762624],
      turing: [3923707296, 2733635776, 2369350624, 2213726144],
      blackwell: [882898688, 435941632, 306398976, 287548160],
    },
  };

  const barFormats = {
    ray: (v) => v.toFixed(1),
    mib: (v) => `${(v / 1048576).toFixed(1)} MiB`,
    bytes: (v) => `${Math.round(v).toLocaleString()} B`,
  };

  function animateBars(chart) {
    if (reducedMotion.matches) return;

    const bars = Array.from(chart.querySelectorAll("[data-bar-value]"), (label) => ({
      label,
      fill: label.closest(".rank-row, .ledger-bar").querySelector(".rank-track, .ledger-fill"),
      savings: label.closest(".rank-row")?.querySelector(".rank-saving"),
      value: Number(label.dataset.barValue),
      format: barFormats[label.dataset.format],
    }));
    function draw(progress) {
      for (const { fill, label, savings, value, format } of bars) {
        if (format === barFormats.ray) fill.style.setProperty("--progress", progress);
        else fill.style.transform = progress === 1 ? "" : `scaleX(${progress})`;
        const text = format(value * progress);
        if (label.textContent !== text) label.textContent = text;
        if (savings) savings.textContent = (Number(savings.dataset.percent) * progress).toFixed(1);
      }
    }

    let frame;
    draw(0);
    const observer = new IntersectionObserver((entries) => {
      if (!entries.some((entry) => entry.intersectionRatio >= 0.15)) return;
      observer.disconnect();
      const start = performance.now();
      function tick(now) {
        const t = reducedMotion.matches ? 1 : Math.min(1, Math.max(0, (now - start) / 850));
        draw(1 - (1 - t) ** 3);
        if (t < 1) frame = requestAnimationFrame(tick);
      }
      frame = requestAnimationFrame(tick);
    }, { threshold: 0.15 });
    observer.observe(chart);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }

  let stopRankAnimation;
  let stopLedgerAnimations = [];

  function rankBar(gpu, total, maximum, baseline) {
    const value = total / 1e6;
    const saved = baseline ? (100 * (1 - total / baseline)).toFixed(1) : null;
    return `
      <div class="rank-row">
        <div class="rank-track" style="--share: ${100 * total / maximum}%"></div>
        <div class="rank-val" role="img" aria-label="${gpu}, ${barFormats.ray(value)} bytes per ray${saved ? ", " + saved + "% less than stock" : ""}">
          <span class="rank-count" data-bar-value="${value}" data-format="ray">${barFormats.ray(value)}</span> B/ray
        </div>
        ${saved ? `<span class="rank-sub" aria-hidden="true">−<span class="rank-saving" data-percent="${saved}">${saved}</span>%</span>` : ""}
      </div>`;
  }

  function renderRankBars(sceneKey) {
    stopRankAnimation?.();
    const { heading, caption, matched, turing, blackwell } = RANK_DATA[sceneKey];
    rankHeading.textContent = heading;
    rankCaption.textContent = caption;
    const maximum = Math.max(...matched, ...turing, ...blackwell);
    function pair(label, first, second, showSavings = false) {
      return `
        <div class="rank-pair" role="group" aria-label="${label}">
          <div class="rank-name">${label}</div>
          <div>
            ${rankBar("RTX 2070 Super", first, maximum, showSavings && turing[0])}
            ${rankBar("RTX 5070", second, maximum, showSavings && blackwell[0])}
          </div>
        </div>`;
    }
    rankList.innerHTML = `
      <div class="rank-group">
        <div class="rank-legend"><span>RTX 2070 Super</span><span>RTX 5070</span></div>
        ${pair("Matched baseline", matched[0], matched[1])}
        ${LAYOUTS.map((label, i) => pair(label, turing[i], blackwell[i], i > 0)).join("")}
      </div>`;
    stopRankAnimation = animateBars(rankList);
    selectTab(rankTabs, (btn) => btn.dataset.scene === sceneKey);
  }

  rankTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-scene]");
    if (btn && !btn.classList.contains("active")) renderRankBars(btn.dataset.scene);
  });

  // ---------------------------------------------------------------------------
  // Figure 1: Clip Player + Procedural 4-Wide BVH Traversal Preview Fallback
  // ---------------------------------------------------------------------------
  const CLIPS = {
    dragon: {
      name: "Stanford Dragon",
      tris: "871K triangles",
      src: "./public/clips/dragon.mp4",
      seed: 1,
    },
    sponza: {
      name: "Crytek Sponza",
      tris: "262K triangles",
      src: "./public/clips/sponza.mp4",
      seed: 2,
    },
    bistro: {
      name: "Lumberyard Bistro",
      tris: "2.8M triangles",
      src: "./public/clips/bistro.mp4",
      seed: 3,
    },
  };

  let usingVideo = false;
  let simPlaying = !reducedMotion.matches;
  let simTime = 0;
  let lastFrameTs = 0;

  function makeBvhHierarchy(seed) {
    // Deterministic 4-wide nested bounding boxes in normalized [-1, 1]^3 space
    const boxes = [];
    function subdivide(cx, cy, cz, sx, sy, sz, depth, idx) {
      boxes.push({ cx, cy, cz, sx, sy, sz, depth, idx });
      if (depth >= 2) return;
      const offsets =
        seed === 1
          ? [
              [-0.45, 0.25, -0.35],
              [0.42, 0.35, 0.25],
              [-0.35, -0.38, 0.32],
              [0.45, -0.32, -0.28],
            ]
          : seed === 2
          ? [
              [-0.52, 0.0, -0.4],
              [0.52, 0.0, -0.4],
              [-0.52, 0.0, 0.4],
              [0.52, 0.0, 0.4],
            ]
          : [
              [-0.48, 0.28, -0.42],
              [0.46, 0.12, -0.36],
              [-0.4, -0.34, 0.42],
              [0.48, -0.22, 0.38],
            ];
      offsets.forEach((o, i) => {
        subdivide(
          cx + o[0] * sx * 0.52,
          cy + o[1] * sy * 0.52,
          cz + o[2] * sz * 0.52,
          sx * 0.46,
          sy * 0.46,
          sz * 0.46,
          depth + 1,
          idx * 4 + i + 1
        );
      });
    }
    subdivide(0, 0, 0, 1.35, 0.92, 1.15, 0, 0);
    return boxes;
  }

  let currentBoxes = makeBvhHierarchy(1);

  function projectPoint(x, y, z, angleY, angleX, w, h) {
    const cosY = Math.cos(angleY);
    const sinY = Math.sin(angleY);
    const x1 = x * cosY - z * sinY;
    const z1 = x * sinY + z * cosY;

    const cosX = Math.cos(angleX);
    const sinX = Math.sin(angleX);
    const y2 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;

    const fov = Math.min(w, h) * 0.92;
    const dist = 3.2;
    const scale = fov / (dist + z2);
    return [w * 0.5 + x1 * scale, h * 0.5 - y2 * scale];
  }

  const EDGES = [
    [0, 1], [1, 3], [3, 2], [2, 0],
    [4, 5], [5, 7], [7, 6], [6, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];

  function drawBox(ctx, box, angleY, angleX, w, h, stroke, lineWidth, fill) {
    const pts = [];
    for (let dx = -1; dx <= 1; dx += 2) {
      for (let dy = -1; dy <= 1; dy += 2) {
        for (let dz = -1; dz <= 1; dz += 2) {
          pts.push(
            projectPoint(
              box.cx + dx * box.sx * 0.5,
              box.cy + dy * box.sy * 0.5,
              box.cz + dz * box.sz * 0.5,
              angleY,
              angleX,
              w,
              h
            )
          );
        }
      }
    }
    if (fill) {
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineTo(pts[3][0], pts[3][1]);
      ctx.lineTo(pts[2][0], pts[2][1]);
      ctx.closePath();
      ctx.fill();
    }
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    for (const [a, b] of EDGES) {
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
    }
    ctx.stroke();
  }

  let canvasFrame;
  function scheduleCanvas() {
    cancelAnimationFrame(canvasFrame);
    if (!usingVideo) canvasFrame = requestAnimationFrame(renderBvhCanvas);
  }

  function renderBvhCanvas(ts) {
    if (!usingVideo) {
      if (lastFrameTs && simPlaying) {
        simTime += Math.min(0.05, (ts - lastFrameTs) / 1000);
      }
      lastFrameTs = ts;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = bvhCanvas.getBoundingClientRect();
      const w = Math.max(320, Math.round(rect.width));
      const h = Math.max(200, Math.round(rect.height));
      const pixelWidth = Math.round(w * dpr);
      const pixelHeight = Math.round(h * dpr);
      if (bvhCanvas.width !== pixelWidth || bvhCanvas.height !== pixelHeight) {
        bvhCanvas.width = pixelWidth;
        bvhCanvas.height = pixelHeight;
      }

      const ctx = bvhCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Subtle warm espresso radial stage background
      const grad = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
      grad.addColorStop(0, "#1d1611");
      grad.addColorStop(1, "#0f0b08");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      // Quiet architectural grid on floor
      ctx.strokeStyle = "rgba(245, 239, 232, 0.04)";
      ctx.lineWidth = 1;
      for (let gx = 40; gx < w; gx += 48) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }
      for (let gy = 40; gy < h; gy += 48) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      const angleY = 0.55 + simTime * 0.24;
      const angleX = 0.32 + Math.sin(simTime * 0.35) * 0.08;
      const activeLeafIdx = 5 + (Math.floor(simTime * 1.4) % (currentBoxes.length - 5));
      const activeParentIdx = Math.floor((activeLeafIdx - 1) / 4);

      // Draw boxes back-to-front by depth
      currentBoxes.forEach((box, idx) => {
        if (idx === activeLeafIdx) {
          drawBox(ctx, box, angleY, angleX, w, h, "#f26419", 2.2, "rgba(242, 100, 25, 0.14)");
        } else if (idx === activeParentIdx) {
          drawBox(ctx, box, angleY, angleX, w, h, "rgba(245, 184, 122, 0.65)", 1.5);
        } else if (box.depth === 0) {
          drawBox(ctx, box, angleY, angleX, w, h, "rgba(245, 239, 232, 0.22)", 1.1);
        } else if (box.depth === 1) {
          drawBox(ctx, box, angleY, angleX, w, h, "rgba(245, 239, 232, 0.12)", 0.9);
        } else {
          drawBox(ctx, box, angleY, angleX, w, h, "rgba(122, 162, 196, 0.16)", 0.75);
        }
      });

      // Draw ray piercing toward active leaf
      const target = currentBoxes[activeLeafIdx];
      const rayStart = projectPoint(-1.55, 0.65, -1.25, angleY, angleX, w, h);
      const rayEnd = projectPoint(target.cx, target.cy, target.cz, angleY, angleX, w, h);
      ctx.strokeStyle = "#f5efe8";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(rayStart[0], rayStart[1]);
      ctx.lineTo(rayEnd[0], rayEnd[1]);
      ctx.stroke();

      ctx.fillStyle = "#f26419";
      ctx.beginPath();
      ctx.arc(rayEnd[0], rayEnd[1], 4.5, 0, Math.PI * 2);
      ctx.fill();
    }

    if (simPlaying && !usingVideo) canvasFrame = requestAnimationFrame(renderBvhCanvas);
  }

  function syncPlaybackControl() {
    const playing = usingVideo ? !clipVideo.paused : simPlaying;
    clipPlayBtn.classList.toggle("is-playing", playing);
    const label = playing ? "Pause traversal" : "Play traversal";
    clipPlayBtn.setAttribute("aria-label", label);
    clipPlayBtn.title = label;
  }

  let pendingClip;
  function selectClip(key) {
    const item = CLIPS[key];
    selectTab(clipTabs, (btn) => btn.dataset.clip === key);

    // Keep the current frame visible until the next clip can paint.
    const next = document.createElement("video");
    if (pendingClip) pendingClip.removeAttribute("src");
    pendingClip = next;
    next.id = "clip-video";
    next.className = "clip-video";
    next.muted = next.loop = next.playsInline = true;
    next.preload = "auto";

    function showClip() {
      if (pendingClip !== next) return;
      pendingClip = null;
      stageSceneBadge.textContent = item.name;
      stageTriBadge.textContent = item.tris;
      usingVideo = !next.error;
      clipVideo.pause();
      if (usingVideo) {
        clipVideo.replaceWith(next);
        clipVideo = next;
        bvhCanvas.classList.add("hidden");
        next.addEventListener("play", syncPlaybackControl);
        next.addEventListener("pause", syncPlaybackControl);
        if (!reducedMotion.matches) next.play().catch(syncPlaybackControl);
      } else {
        clipVideo.classList.add("hidden");
        bvhCanvas.classList.remove("hidden");
        currentBoxes = makeBvhHierarchy(item.seed);
        lastFrameTs = 0;
      }
      scheduleCanvas();
      syncPlaybackControl();
    }
    next.addEventListener("loadeddata", showClip, { once: true });
    next.addEventListener("error", showClip, { once: true });
    next.src = item.src;
  }

  reducedMotion.addEventListener("change", () => {
    if (!reducedMotion.matches) return;
    simPlaying = false;
    clipVideo.pause();
    syncPlaybackControl();
  });

  clipTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-clip]");
    if (btn && !btn.classList.contains("active")) selectClip(btn.dataset.clip);
  });

  clipPlayBtn.addEventListener("click", () => {
    if (!usingVideo) {
      simPlaying = !simPlaying;
      lastFrameTs = 0;
      scheduleCanvas();
      syncPlaybackControl();
    } else if (clipVideo.paused) {
      clipVideo.play().catch(syncPlaybackControl);
    } else {
      clipVideo.pause();
    }
  });

  // ---------------------------------------------------------------------------
  // Figure 3: Lossless Compaction Split Comparator (render and memory views)
  // ---------------------------------------------------------------------------
  let splitPct = 50;
  let view = "memory";
  let scenes = [];
  let activeScene = 0;

  function setSplit(pct) {
    splitPct = Math.max(0, Math.min(100, pct));
    clipStock.style.clipPath = `inset(0 ${100 - splitPct}% 0 0)`;
    sliderHandle.style.left = `${splitPct}%`;
    sliderHandle.setAttribute("aria-valuenow", String(Math.round(splitPct)));
  }

  let viewRequest = 0;
  async function updateView() {
    const entry = scenes[activeScene];
    if (!entry) return;
    const request = ++viewRequest;
    const memory = view === "memory" && Boolean(entry.stockSectorsUrl);
    viewTabs.querySelector('[data-view="memory"]').disabled = !entry.stockSectorsUrl;
    selectTab(viewTabs, (btn) => btn.dataset.view === (memory ? "memory" : "render"));

    // Decode both sides before replacing either half of the comparison.
    const stock = imgStock.cloneNode(false);
    const compact = imgCompact.cloneNode(false);
    stock.src = memory ? entry.stockSectorsUrl : entry.stockUrl;
    compact.src = memory ? entry.compactSectorsUrl : entry.compactUrl;
    const description = memory ? "Memory requests per pixel" : "Rendered image";
    stock.alt = `${description} for ${entry.label} with the original BVH`;
    compact.alt = `${description} for ${entry.label} with the compact BVH`;
    await Promise.allSettled([stock.decode(), compact.decode()]);
    if (request !== viewRequest) return;
    imgStock.replaceWith(stock);
    imgCompact.replaceWith(compact);
    imgStock = stock;
    imgCompact = compact;
    memoryLegend.classList.toggle("hidden", !memory);
    if (memory) {
      const maxBytes = entry.sectors_scale_max * 32;
      const ticks = [0, maxBytes / 2, maxBytes].map((v) => `${v.toLocaleString()} B`);
      ticks[2] += " or more";
      Array.from(legendTicks.children).forEach((span, i) => (span.textContent = ticks[i]));
    }
  }

  function ledgerBars(title, stock, compact, format) {
    const max = Math.max(stock, compact);
    const row = (name, kind, value) =>
      `<div class="ledger-bar ${kind}"><span>${name}</span>` +
      `<div class="ledger-track"><div class="ledger-fill" style="width:${((value / max) * 100).toFixed(1)}%"></div></div>` +
      `<strong data-bar-value="${value}" data-format="${format}">${barFormats[format](value)}</strong></div>`;
    return `<div class="ledger-bars"><h4>${title}</h4>${row("Stock", "stock", stock)}${row("Compact", "compact", compact)}</div>`;
  }

  function renderLedger(entry) {
    stopLedgerAnimations.forEach((stop) => stop?.());
    if (entry.total_pixels == null) {
      compareLedger.textContent = "Comparison data unavailable.";
      return;
    }
    const psnr = entry.psnr_db === null ? "∞ (exact match)" : `${entry.psnr_db.toFixed(2)} dB`;
    const passCls = entry.mismatched_pixels === 0 ? "pass" : "";
    compareLedger.innerHTML = [
      `<div class="ledger-row"><span>Resolution</span><strong>${entry.width} × ${entry.height}</strong></div>`,
      `<div class="ledger-row"><span>Mismatched pixels</span><strong class="${passCls}">${entry.mismatched_pixels.toLocaleString()} / ${entry.total_pixels.toLocaleString()}</strong></div>`,
      `<div class="ledger-row"><span>Maximum channel error</span><strong class="${passCls}">${entry.max_abs_error}</strong></div>`,
      `<div class="ledger-row"><span>PSNR</span><strong class="${passCls}">${psnr}</strong></div>`,
      entry.stock_bytes && entry.compact_bytes
        ? ledgerBars("BVH size", entry.stock_bytes, entry.compact_bytes, "mib")
        : "",
      entry.stock_sectors_per_pixel && entry.compact_sectors_per_pixel
        ? ledgerBars("Average bytes requested per pixel", entry.stock_sectors_per_pixel * 32,
            entry.compact_sectors_per_pixel * 32, "bytes")
        : "",
    ].join("");
    stopLedgerAnimations = Array.from(compareLedger.querySelectorAll(".ledger-bars"), animateBars);
  }

  function selectScene(index) {
    const entry = scenes[index];
    activeScene = index;
    sliderFrame.style.aspectRatio = `${entry.width} / ${entry.height}`;
    renderLedger(entry);
    updateView();
    selectTab(sceneTabs, (_, i) => i === index);
  }

  function makeFallbackDataUrl() {
    const canvas = document.createElement("canvas");
    canvas.width = 960;
    canvas.height = 600;
    const ctx = canvas.getContext("2d");

    const grad = ctx.createLinearGradient(0, 0, 960, 600);
    grad.addColorStop(0, "#17120e");
    grad.addColorStop(1, "#241c15");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 960, 600);

    // Subtle concentric BVH bounding frames
    ctx.strokeStyle = "rgba(242, 100, 25, 0.28)";
    ctx.lineWidth = 1.5;
    for (let i = 0; i < 5; i++) {
      ctx.strokeRect(180 + i * 34, 110 + i * 24, 600 - i * 68, 380 - i * 48);
    }
    ctx.fillStyle = "#f5efe8";
    ctx.font = "400 34px 'Instrument Serif', Georgia, serif";
    ctx.textAlign = "center";
    ctx.fillText("Images unavailable", 480, 205);
    ctx.fillStyle = "#c2b7aa";
    ctx.font = "400 16px 'Source Sans 3', sans-serif";
    ctx.fillText("Reload the page to try again.", 480, 240);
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
        stockSectorsUrl: item.stock_sectors_image ? `./public/comparisons/${item.stock_sectors_image}` : null,
        compactSectorsUrl: item.compact_sectors_image ? `./public/comparisons/${item.compact_sectors_image}` : null,
      }));
    } catch (_) {
      const preview = makeFallbackDataUrl();
      scenes = [
        {
          label: "Preview",
          width: 960,
          height: 600,
          stockUrl: preview,
          compactUrl: preview,
        },
      ];
    }

    sceneTabs.innerHTML = "";
    scenes.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      btn.textContent = s.label;
      btn.addEventListener("click", () => {
        if (idx !== activeScene) selectScene(idx);
      });
      sceneTabs.appendChild(btn);
    });
    selectScene(0);
  }

  function pointerToPct(clientX) {
    const rect = sliderFrame.getBoundingClientRect();
    return ((clientX - rect.left) / rect.width) * 100;
  }

  sliderFrame.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    sliderFrame.setPointerCapture(e.pointerId);
    setSplit(pointerToPct(e.clientX));
  });
  sliderFrame.addEventListener("pointermove", (e) => {
    if (!sliderFrame.hasPointerCapture(e.pointerId)) return;
    setSplit(pointerToPct(e.clientX));
  });
  sliderHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") e.preventDefault();
    if (e.key === "ArrowLeft") setSplit(splitPct - 2);
    if (e.key === "ArrowRight") setSplit(splitPct + 2);
  });

  viewTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-view]");
    if (!btn || btn.disabled || btn.classList.contains("active")) return;
    view = btn.dataset.view;
    updateView();
  });

  // ---------------------------------------------------------------------------
  // Floating Dock Scrollspy
  // ---------------------------------------------------------------------------
  const dock = document.querySelector(".floating-dock");
  const dockLinks = Array.from(dock.querySelectorAll(".dock-link"));
  const sections = dockLinks.map((link) => document.getElementById(link.dataset.dock));

  function highlightSection(index) {
    if (dockLinks[index].classList.contains("active")) return;
    dockLinks.forEach((link, i) => link.classList.toggle("active", i === index));
    positionHighlight(dock);
  }

  // Glide straight to the clicked link while the page scrolls past other sections.
  let destination = null;
  let scrollTimer;
  function releaseDestination() {
    destination = null;
    syncDock();
  }
  dockLinks.forEach((link, index) => {
    link.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      clearTimeout(scrollTimer);
      scrollTimer = setTimeout(releaseDestination, 200);
      destination = index;
      highlightSection(index);
    });
  });

  function syncDock() {
    const marker = window.innerHeight * 0.4;
    const current = sections.findLastIndex((section) => section.getBoundingClientRect().top <= marker);
    if (destination !== null && current !== destination) {
      clearTimeout(scrollTimer);
      scrollTimer = setTimeout(releaseDestination, 200);
      return;
    }
    destination = null;
    highlightSection(Math.max(0, current));
  }

  window.addEventListener("scroll", syncDock, { passive: true });
  window.addEventListener("resize", syncDock);
  syncDock();

  renderRankBars("sponza");
  setSplit(50);
  selectClip("dragon");
  initComparisons();
  new ResizeObserver(scheduleCanvas).observe(bvhCanvas);
})();
