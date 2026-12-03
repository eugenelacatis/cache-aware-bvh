# Cache-Aware BVH Web Showcase (Vercel)

Zero-build static site combining Harsha's 3D BVH/ray-tracing visualizer with the lossless BVH compaction comparison slider (`Stock MSAH4` vs. `Compact + Sibling Prepared` + `10x Pixel Diff`).

## Deploy to Vercel

1. Import `eugenelacatis/cache-aware-bvh` in Vercel.
2. Set **Root Directory** to `web`, **Framework Preset** to `Other`, and leave **Build Command** empty.
3. Click **Deploy**.

## Drop in assets before final deploy

- **Lossless render comparisons:** Run `./scripts/render_visual_comparison.sh` on Ubuntu. It writes `web/public/comparisons/*` and `manifest.json` automatically, which `web/app.js` loads on page load.
- **Harsha's 3D BVH visualizer:** Copy his built static visualizer into `web/public/visualizer/` (with `index.html` at `web/public/visualizer/index.html`). The page detects it automatically and mounts it in the visualizer frame.

## Local preview

```sh
python3 -m http.server 8000 --directory web
```
