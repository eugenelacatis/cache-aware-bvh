# Representative short screen for CUDA vertex-payload scoring

The CUDA scorer counts distinct bitwise FP32 vertices in each proposed leaf, estimates the prototype’s aligned dictionary footprint, and maintains the triangle-test limit on an independent offline sample. The experiment compares that score with the existing sibling pass while using the same shared-sector starting layout and vertex decoder. Each scene used the first 262,144 rays of its shuffled million-ray stream. All variants passed exact geometry coverage and the 32,768-ray hit check.

| Scene | CUDA search in the vertex-packed tree | DRAM change vs dense MSAH | Kernel-time change vs dense MSAH | DRAM change vs vertex-packed MSAH |
| --- | --- | ---: | ---: | ---: |
| Dragon | Existing sibling score | −18.72% | +4.35% | +170.46% |
| Dragon | Vertex-payload score | −69.11% | +4.29% | +17.76% |
| Sponza 2×2×1 | Existing sibling score | −38.62% | +0.64% | −10.48% |
| Sponza 2×2×1 | Vertex-payload score | −25.62% | +1.28% | −16.11% |

Values are median paired changes over three rounds. The new score reduced the GPU allocation by 2,112 bytes on Dragon and 2,624 bytes on tiled Sponza relative to the existing packed sibling pass. It also read 21.16% more than that pass on tiled Sponza. Packing slowed both Dragon candidates beyond the 1% limit. On tiled Sponza, the existing sibling pass met the median timing threshold, with one pair at +1.48%. Its traffic savings ranged from 1.27% to 62.38% against dense MSAH. The next tiled Sponza check uses the existing sibling score with a fresh million-ray sample. [Matched measurements](matched.csv) · [Per-launch DRAM values](profile-launches.csv) · [Run settings](run.json)
