(function () {
  "use strict";

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const clipTabs = document.getElementById("clip-tabs");
  const clipPlayBtn = document.getElementById("clip-play-btn");
  const clipVideo = document.getElementById("clip-video");
  const bvhCanvas = document.getElementById("bvh-canvas");
  const stageSceneBadge = document.getElementById("stage-scene-badge");
  const stageTriBadge = document.getElementById("stage-tri-badge");
  const clipStatusText = document.getElementById("clip-status-text");
  const stageReadout = document.getElementById("stage-readout");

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
  const imgStock = document.getElementById("img-stock");
  const imgCompact = document.getElementById("img-compact");
  const compareLedger = document.getElementById("compare-ledger");

  // ---------------------------------------------------------------------------
  // Figure 2: DRAM Traffic Rank Bars (Nsight Compute, 1M bounce rays)
  // ---------------------------------------------------------------------------
  const RANK_DATA = {
    sponza: {
      heading: "Sponza spills 4 MiB L2 by 4.25x",
      caption:
        "On stock 128-byte nodes, the RTX 2070 Super reads 13x to 16x more DRAM per ray than the RTX 5070 (48 MiB L2). Sibling Prepared drops 2070S DRAM by 47.8% and speeds up runtime by 7.5%.",
      maxVal: 882.6,
      rows: [
        { name: "2070S Stock MSAH4", sub: "128 B nodes, 48 B triangles", val: 882.6, kind: "base" },
        { name: "2070S Compact + Grouped", sub: "64 B quantized AABBs", val: 550.1, kind: "mid" },
        { name: "2070S Sibling Prepared", sub: "-47.8% DRAM, -7.5% runtime", val: 461.1, kind: "winner" },
        { name: "5070 Stock (48 MiB L2)", sub: "Hardware cache reference", val: 60.2, kind: "reference" },
      ],
    },
    dragon: {
      heading: "Dragon spills 4 MiB L2 by 14.6x",
      caption:
        "Even the RTX 5070 starts spilling on Dragon (58.3 MiB stock). On the 2070 Super, Sibling Prepared cuts DRAM by 47.4% and kernel time by 12.5% (18.64 ms down to 16.22 ms).",
      maxVal: 1266.0,
      rows: [
        { name: "2070S Stock MSAH4", sub: "128 B nodes, 48 B triangles", val: 1266.0, kind: "base" },
        { name: "2070S Compact + Grouped", sub: "64 B quantized AABBs", val: 750.5, kind: "mid" },
        { name: "2070S Sibling Prepared", sub: "-47.4% DRAM, -12.5% runtime", val: 665.8, kind: "winner" },
        { name: "5070 Stock (48 MiB L2)", sub: "Hardware cache reference", val: 272.8, kind: "reference" },
      ],
    },
    bistro: {
      heading: "Bistro spills 4 MiB L2 by 45.3x",
      caption:
        "Bistro's 181.4 MiB tree overflows even the RTX 5070's 48 MiB L2, by 3.8x. On the 2070 Super, Sibling Prepared cuts DRAM by 39.6% and kernel time by 12.1%. RTX 5070 Bistro numbers are not in yet.",
      maxVal: 3923.7,
      rows: [
        { name: "2070S Stock MSAH4", sub: "128 B nodes, 48 B triangles", val: 3923.7, kind: "base" },
        { name: "2070S Compact + Grouped", sub: "64 B quantized AABBs", val: 2733.6, kind: "mid" },
        { name: "2070S Sibling Prepared", sub: "-39.6% DRAM, -12.1% runtime", val: 2369.4, kind: "winner" },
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
            <div class="rank-name">
              ${r.name}
              <span class="rank-sub">${r.sub}</span>
            </div>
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

  // ---------------------------------------------------------------------------
  // Figure 1: Clip Player + Procedural 4-Wide BVH Traversal Preview Fallback
  // ---------------------------------------------------------------------------
  const CLIPS = {
    dragon: {
      name: "Stanford Dragon",
      tris: "871K triangles",
      src: "./public/clips/dragon.mp4",
      pathHint: "web/public/clips/dragon.mp4",
      seed: 1,
      depth: 14,
    },
    sponza: {
      name: "Crytek Sponza",
      tris: "262K triangles",
      src: "./public/clips/sponza.mp4",
      pathHint: "web/public/clips/sponza.mp4",
      seed: 2,
      depth: 11,
    },
    bistro: {
      name: "Lumberyard Bistro",
      tris: "2.8M+ triangles",
      src: "./public/clips/bistro.mp4",
      pathHint: "web/public/clips/bistro.mp4",
      seed: 3,
      depth: 17,
    },
  };

  let activeClipKey = "dragon";
  let usingVideo = false;
  let simPlaying = !reducedMotion;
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
      if (bvhCanvas.width !== w * dpr || bvhCanvas.height !== h * dpr) {
        bvhCanvas.width = w * dpr;
        bvhCanvas.height = h * dpr;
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

      const clip = CLIPS[activeClipKey];
      stageReadout.textContent = `64 B node #${activeLeafIdx} / depth ${clip.depth}`;
    }

    window.requestAnimationFrame(renderBvhCanvas);
  }

  async function selectClip(key) {
    activeClipKey = key;
    const item = CLIPS[key];
    currentBoxes = makeBvhHierarchy(item.seed);
    stageSceneBadge.textContent = item.name;
    stageTriBadge.textContent = item.tris;

    Array.from(clipTabs.querySelectorAll("button")).forEach((btn) => {
      const active = btn.dataset.clip === key;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    clipVideo.pause();
    usingVideo = false;

    try {
      const resp = await fetch(item.src, { method: "HEAD", cache: "no-store" });
      if (!resp.ok) throw new Error("missing");
      clipVideo.src = item.src;
      clipVideo.classList.remove("hidden");
      bvhCanvas.classList.add("hidden");
      usingVideo = true;
      clipStatusText.innerHTML = `Native <code>bvhview</code> capture loaded from <code>${item.pathHint}</code>`;
      stageReadout.textContent = "Native MP4 playback";
      if (!reducedMotion) {
        clipVideo.play().catch(() => {});
        clipPlayBtn.textContent = "Pause";
      } else {
        clipPlayBtn.textContent = "Play";
      }
    } catch (_) {
      clipVideo.removeAttribute("src");
      clipVideo.classList.add("hidden");
      bvhCanvas.classList.remove("hidden");
      usingVideo = false;
      clipStatusText.innerHTML = `Interactive 4-wide traversal preview — awaiting <code>${item.pathHint}</code>`;
      clipPlayBtn.textContent = simPlaying ? "Pause" : "Play";
    }
  }

  clipTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-clip]");
    if (btn) selectClip(btn.dataset.clip);
  });

  clipPlayBtn.addEventListener("click", () => {
    if (usingVideo) {
      if (clipVideo.paused) {
        clipVideo.play();
        clipPlayBtn.textContent = "Pause";
      } else {
        clipVideo.pause();
        clipPlayBtn.textContent = "Play";
      }
    } else {
      simPlaying = !simPlaying;
      clipPlayBtn.textContent = simPlaying ? "Pause" : "Play";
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

  function updateView() {
    const entry = scenes[activeScene];
    // Scenes without heatmaps (or the fallback preview) show the render instead.
    const shown = view === "memory" && !(entry && entry.stockSectorsUrl) ? "render" : view;
    if (entry) {
      imgStock.src = shown === "memory" ? entry.stockSectorsUrl : entry.stockUrl;
      imgCompact.src = shown === "memory" ? entry.compactSectorsUrl : entry.compactUrl;
    }
    memoryLegend.classList.toggle("hidden", shown !== "memory");
    if (shown === "memory") {
      const maxBytes = entry.sectors_scale_max * 32;
      const ticks = [0, maxBytes / 2, maxBytes].map((v) => `${v.toLocaleString()} B`);
      ticks[2] += " or more";
      Array.from(legendTicks.children).forEach((span, i) => (span.textContent = ticks[i]));
    }
    Array.from(viewTabs.querySelectorAll("button")).forEach((btn) => {
      const active = btn.dataset.view === shown;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
      if (btn.dataset.view === "memory") btn.disabled = !(entry && entry.stockSectorsUrl);
    });
  }

  function ledgerBars(title, stock, compact, format) {
    const max = Math.max(stock, compact);
    const row = (name, kind, value) =>
      `<div class="ledger-bar ${kind}"><span>${name}</span>` +
      `<div class="ledger-track"><div class="ledger-fill" style="width:${((value / max) * 100).toFixed(1)}%"></div></div>` +
      `<strong>${format(value)}</strong></div>`;
    return `<div class="ledger-bars"><h4>${title}</h4>${row("Stock", "stock", stock)}${row("Compact", "compact", compact)}</div>`;
  }

  function renderLedger(entry) {
    const psnr = entry.psnr_db === null ? "Infinity (exact)" : `${entry.psnr_db.toFixed(2)} dB`;
    const passCls = entry.mismatched_pixels === 0 ? "pass" : "";
    compareLedger.innerHTML = [
      `<div class="ledger-row"><span>Resolution</span><strong>${entry.width} x ${entry.height}</strong></div>`,
      `<div class="ledger-row"><span>Mismatched pixels</span><strong class="${passCls}">${entry.mismatched_pixels.toLocaleString()} / ${entry.total_pixels.toLocaleString()}</strong></div>`,
      `<div class="ledger-row"><span>Max channel error</span><strong class="${passCls}">${entry.max_abs_error}</strong></div>`,
      `<div class="ledger-row"><span>PSNR</span><strong class="${passCls}">${psnr}</strong></div>`,
      entry.stock_bytes && entry.compact_bytes
        ? ledgerBars("BVH size", entry.stock_bytes, entry.compact_bytes, (v) => `${(v / 1048576).toFixed(1)} MiB`)
        : "",
      entry.stock_sectors_per_pixel && entry.compact_sectors_per_pixel
        ? ledgerBars("Bytes requested per pixel", entry.stock_sectors_per_pixel * 32,
            entry.compact_sectors_per_pixel * 32, (v) => `${Math.round(v).toLocaleString()} B`)
        : "",
    ].join("");
  }

  function selectScene(index) {
    const entry = scenes[index];
    activeScene = index;
    sliderFrame.style.aspectRatio = `${entry.width} / ${entry.height}`;
    renderLedger(entry);
    updateView();
    Array.from(sceneTabs.children).forEach((btn, i) => {
      btn.classList.toggle("active", i === index);
      btn.setAttribute("aria-selected", String(i === index));
    });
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
    ctx.fillText("Awaiting Ubuntu render captures", 480, 205);
    ctx.fillStyle = "#c2b7aa";
    ctx.font = "400 16px 'Source Sans 3', sans-serif";
    ctx.fillText("Run ./scripts/render_visual_comparison.sh to export PNGs to web/public/comparisons/", 480, 240);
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
          label: "Verification Preview",
          width: 960,
          height: 600,
          total_pixels: 576000,
          mismatched_pixels: 0,
          mismatch_pct: 0,
          max_abs_error: 0,
          psnr_db: null,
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
      btn.addEventListener("click", () => selectScene(idx));
      sceneTabs.appendChild(btn);
    });
    selectScene(0);
  }

  function pointerToPct(clientX) {
    const rect = sliderFrame.getBoundingClientRect();
    return ((clientX - rect.left) / rect.width) * 100;
  }

  let dragging = false;
  sliderFrame.addEventListener("pointerdown", (e) => {
    dragging = true;
    sliderFrame.setPointerCapture(e.pointerId);
    setSplit(pointerToPct(e.clientX));
  });
  sliderFrame.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    setSplit(pointerToPct(e.clientX));
  });
  sliderFrame.addEventListener("pointerup", () => {
    dragging = false;
  });
  sliderHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setSplit(splitPct - 2);
    if (e.key === "ArrowRight") setSplit(splitPct + 2);
  });

  viewTabs.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-view]");
    if (!btn || btn.disabled) return;
    view = btn.dataset.view;
    updateView();
  });

  // ---------------------------------------------------------------------------
  // Floating Dock Scrollspy
  // ---------------------------------------------------------------------------
  const dockLinks = Array.from(document.querySelectorAll(".dock-link[data-dock]"));
  const sections = ["overview", "figure-1", "figure-2", "figure-3"]
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  if ("IntersectionObserver" in window && sections.length) {
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            dockLinks.forEach((el) => el.classList.toggle("active", el.dataset.dock === id));
          }
        });
      },
      { rootMargin: "-35% 0px -50% 0px" }
    );
    sections.forEach((sec) => io.observe(sec));
  }

  renderRankBars("sponza");
  setSplit(50);
  updateView();
  selectClip("dragon");
  initComparisons();
  window.requestAnimationFrame(renderBvhCanvas);
})();
