# RTX 5070 leaf-order scale comparison

The four arms kept the original MSAH topology, leaf membership, triangle data, and grouped GPU allocation. The 512-leaf co-access arm reused the exact saved tree. The 4,096-leaf arms used the same archived ranking trace and timing input. All arms passed hit and geometry verification. [Paired measurements](matched.csv) · [Run manifest](run.json) · [Bistro geometry check](bistro_exterior/geometry-validation.log)

| Scene | 512-leaf co-access DRAM / time | 4,096-leaf frequency DRAM / time | 4,096-leaf co-access DRAM / time |
| --- | ---: | ---: | ---: |
| T8 small | +2.10% / +0.02% | +0.55% / +0.11% | +3.35% / +0.06% |
| T8 large | +3.03% / +0.08% | +1.67% / −0.01% | +1.31% / +0.03% |
| Bistro Exterior | −1.41% / +0.18% | −2.47% / −0.18% | −1.35% / +0.01% |

The table gives medians of three direct paired ratios against spatial order. On Bistro, the 4,096-leaf co-access order used 1.03% more DRAM than frequency order and 0.16% more than the unchanged 512-leaf arm. The 512-leaf arm's previously observed 2.73% DRAM saving fell to 1.41% in this repeat on identical inputs. No arm reached the 3% traffic screen. [Previous 512-leaf comparison](../rtx5070-bvh4-leaf-order-512/summary.md)

## Lossless leaf payload estimate

A CPU scan of the same spatial MSAH leaves counted distinct bitwise FP32 vertex triples within each leaf. The estimated lossless payload for a leaf with `n` triangles and `v` distinct vertices is `round_up_to_8(12v + 7n + 4)`. That counts 12 bytes per vertex, three byte-sized indices and a four-byte ID per triangle, and a four-byte header. The estimate keeps the existing 40-byte records where they are smaller.

On Bistro, 896,659 of 1,076,373 leaves would shrink. The triangle payload estimate fell from 113,488,360 to 90,721,480 bytes, or 20.06%. Weighting each leaf by its visits in the archived ranking trace gave a 30.90% reduction in estimated payload bytes per sample. Neither T8 scene had an eligible leaf. These are payload estimates. GPU transactions, decoder cost, and timing still require measurement. [Bistro trace and source checksums](bistro_exterior/inputs.json)
