# RTX 5070 benchmark refresh

These results measure CUDA traversal on one RTX 5070. Positive savings mean less time or storage. Tree size measures storage, so it cannot establish a change in DRAM traffic.

Track 1 includes 384 separate Nsight Compute captures. The other suites in this refresh use timings only.

## Track 1

All 384 timings cover one million rays each. Each cell compares a tree with the same scene and workload on MSAH4. The runner averages five timed launches after two warmups. One run per cell makes small differences tentative. Only SAH2 isotropic all-hit traversal receives the full CPU comparison on each scene.

![Time savings across eight scenes and four workloads](track1.png)

### Bistro Exterior

| Workload | MSAH4 ms | Lowest observed ms | Tree |
|---|---:|---:|---|
| Isotropic · all hits | 11.9407 | 11.9407 | msah4 |
| Isotropic · closest | 3.2174 | 3.2108 | SA 0.1 |
| Bounce · closest | 17.1071 | 16.8192 | SA 0.1 |
| Camera · closest | 0.7694 | 0.7209 | SA 0.03 |

### Nsight Compute

The [Track 1 archive](../../data/rtx5070_v2/) contains the timings and counters. Each 32-byte DRAM sector count agrees with the byte counter. L2 and long-scoreboard stall rates are percentages. Each case has one capture.

![DRAM read savings across eight scenes and four workloads](track1_dram.png)

Bistro Exterior with stock MSAH4

| Workload | B/ray | L2 hit | Long scoreboard | Lowest B/ray | Tree |
|---|---:|---:|---:|---:|---|
| Isotropic · all hits | 187.58 | 95.16% | 59.37% | 186.93 | SA 0.003 |
| Isotropic · closest | 59.65 | 95.61% | 58.58% | 56.71 | sah4 |
| Bounce · closest | 881.53 | 92.49% | 67.99% | 881.53 | msah4 |
| Camera · closest | 35.99 | 94.38% | 52.06% | 34.94 | SA 0.003 |

On Bistro bounce rays, switching from SAH4 to MSAH4 reduced DRAM reads by 5.39% and time by 3.53%. Small differences need repeated runs.

## Track 2

The seven-scene method run compares 32 configurations. Layouts include tuned build costs, breadth-first order and traversal options. Each uses one million bounce rays after a separate 32,768-ray CPU check.

![Layout comparisons](method.png)

### Sibling repeatability

Three additional fixed-order passes on the two heavy scenes give the following paired time savings against Stock MSAH4. Each pass uses five warmups and twenty timed launches.

| Scene | Layout | Median time saved | Min to max |
|---|---|---:|---:|
| Dragon 2×2×2 | Grouped | 21.58% | 21.13% to 22.43% |
| Dragon 2×2×2 | Prepared | 21.19% | 20.45% to 21.75% |
| Dragon 2×2×2 | Direct | 27.88% | 27.25% to 29.44% |
| Dragon 2×2×2 | Mem4 Direct | 29.01% | 27.79% to 29.14% |
| Sponza 4×4×2 | Grouped | 12.89% | 12.65% to 13.06% |
| Sponza 4×4×2 | Prepared | 11.06% | 10.74% to 13.95% |
| Sponza 4×4×2 | Direct | 23.62% | 23.61% to 24.24% |
| Sponza 4×4×2 | Mem4 Direct | 23.80% | 22.73% to 25.00% |

### Size sweep

Stock and Grouped switch order between passes on the three heavy scenes. Other sizes run once. Tiling changes ray paths as well as tree size.

![Time by tree size](sizes.png)

| Heavy scene | Median time saved | Range over five passes | Wins |
|---|---:|---:|---:|
| Dragon 2×2×2 | 21.28% | 19.80% to 21.84% | 5/5 |
| Sponza 4×4×2 | 12.56% | 11.31% to 13.71% | 5/5 |
| Dragon 3×3×2 | 25.07% | 24.54% to 26.28% | 5/5 |

## Compression and collapse

The separate three-scene sweep runs 17 configurations in three randomized passes per scene. These builds and their baselines differ from the tuned Track 2 method run.

The [full-resolution checks](../../../results/rtx5070-refresh/images.csv) compare the CPU Stock reference with CUDA Stock, Prepared and Direct under identical CPU shading. All nine images matched byte for byte across three 1920 × 1080 views. These views cannot prove equality for every camera or material.

![Comparison figure](../plot5_visual_quality_comparison.png)

![Compression trade-offs](compression_tradeoffs.png)

![Collapse costs](compression_collapse.png)

[Paired changes](compression_summary.csv) use negative values for decreases.

## Exploratory suites

The matched grid compares both leaf caps, two probability sources and six Mem4 thresholds against MSAH4 with surface-area probabilities and a leaf cap of eight. The CUDA leaf experiment uses its own MSAH control. Both use three rounds. The four grouping experiments each use five rounds with their own baseline on checksum-verified archived inputs. The shared experiment uses indexed vertices, shared-next uses sibling reuse, and branches and overlap use grouped leaves. The measurements are fresh. These exploratory comparisons do not establish a confirmed winner.

The grouping runner skips duplicate tree hashes and traversal flags. Dashes indicate that no distinct timing was collected. See the [input hashes and flags](../../../results/rtx5070-refresh/grouping_inputs.csv).

![Paired experiments](experiments.png)

[Medians and ranges](experiment_summary.csv)

## Reproduction

Run `python3 scripts/report_5070_refresh.py` from the repository root to regenerate the figures and tables with Matplotlib and NumPy from the [archived CSVs](../../../results/rtx5070-refresh/). The [device record](../../../results/rtx5070-refresh/device.csv) and [file hashes](../../../results/rtx5070-refresh/checksums.csv) identify the GPU, driver, binaries and ray files. No GPU is needed to regenerate them. See the [runner instructions](../../../README.md#rtx-5070-benchmark-refresh) for fresh measurements.
