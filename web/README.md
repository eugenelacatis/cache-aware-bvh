# Cache-Aware BVH Web Showcase (Vercel)

Static showcase combining HD `bvhview` playback clips of our real benchmark scenes (Stanford Dragon, Crytek Sponza, Amazon Lumberyard Bistro), proportional DRAM Rank Bars, and the lossless compaction split comparator.

## Deploy to Vercel

Live URL: https://cache-aware-bvh.vercel.app

```sh
cd web && vercel deploy --prod --yes
```

## Drop in Ubuntu assets before final deploy

- **Native `bvhview` clips:** Record HD loops from `./build/bvhview` on Ubuntu and place them at:
  - `web/public/clips/dragon.mp4`
  - `web/public/clips/sponza.mp4`
  - `web/public/clips/bistro.mp4`
- **Lossless render comparisons:** Run `./scripts/render_visual_comparison.sh` on Ubuntu. It writes `web/public/comparisons/*` and `manifest.json` automatically.

## Local preview

```sh
python3 -m http.server 8000 --directory web
```
