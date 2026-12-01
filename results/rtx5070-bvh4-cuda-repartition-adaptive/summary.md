# Quarter-size Bistro screen with variable leaf counts

CUDA repartitioning redistributed triangles between sibling leaves before shared-sector placement. The cache-reuse arm changed the counts of 634 pairs out of 769 accepted edits. Its modeled triangle-test reduction on the offline selection rays was 7,099. All five arms passed exact primitive coverage, bounds, and CUDA hit checks.

| Variant | Median DRAM change vs tuned MSAH | Median kernel-time change |
| --- | ---: | ---: |
| Shared-sector MSAH | −1.57% | −0.63% |
| CUDA repartition with variable leaf counts | +1.44% | +0.72% |
| CUDA repartition with variable leaf counts and shared-sector placement | −2.57% | −0.04% |
| Variable leaf counts without inter-group reuse, then shared-sector placement | +0.04% | −0.49% |

The combined warm variant was 0.43 percentage points short of the 3% screen and was 2.60% slower in one pair. The driver exited with a shell parsing error after the final completed pair because its file was edited during the run. All 15 measurements, saved input hashes, and verification records were present and checked. [Matched measurements](matched.csv) · [Run settings](run.json) · [Hit verification](bistro_exterior/verification.log)
