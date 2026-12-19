# Cache-Aware BVH Web Showcase (Vercel)

The site shows BVH clips from Dragon, Sponza, and Bistro. It also compares DRAM reads and lets visitors view stock and compact renders side by side.

## Deploy to Vercel

[Live showcase](https://cache-aware-bvh.vercel.app)

```sh
cd web && vercel deploy --prod --yes
```

## Update clips and renders

- **Viewer clips.** Record clips with `./build/bvhview` on Ubuntu and save them in these paths.
  - `web/public/clips/dragon.mp4`
  - `web/public/clips/sponza.mp4`
  - `web/public/clips/bistro.mp4`
- **Render comparisons.** Run `./scripts/render_visual_comparison.sh` from the repo root on Ubuntu. It writes the images and `manifest.json` to `web/public/comparisons/`.

## Local preview

```sh
python3 -m http.server 8000 --directory web
```
