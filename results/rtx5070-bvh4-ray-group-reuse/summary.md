# RTX 5070 BVH4 builder with ray-group reuse

The calibration tested two node-only discounts in the 4-wide builder. A closest-hit trace of 262,144 separate bounce rays counted one fetch per binary node entry touched by each group of 32 consecutive rays. The builder applied 25% or 50% of the implied reuse discount and kept surface-area probabilities for leaf traffic and traversal work. The run reused the saved MSAH and threshold trees, the reuse sample and the same one-million-ray profiling sample by checksum. All matched arms used the same compact, grouped and lazy traversal binary. [Run manifest](run.json) · [Bistro inputs](bistro_exterior/inputs.json)

| Scene | Saved threshold DRAM / time | 25% discount DRAM / time | 50% discount DRAM / time |
| --- | ---: | ---: | ---: |
| T8 small | +0.29% / −0.02% | −0.49% / +0.36% | −0.13% / +0.86% |
| T8 large | −0.11% / +0.04% | +0.89% / 0.00% | +0.31% / −0.13% |
| Bistro Exterior | +0.13% / −0.68% | −0.18% / +1.44% | −0.03% / +0.48% |

The table gives medians of the three direct paired ratios versus tuned MSAH. All Bistro traffic effects were within 0.45% in each round. The 25% discount missed the direct paired timing screen on Bistro. The 50% discount stayed within +1% on all three calibration scenes and missed the 3% traffic screen. The stock-normalized selector also found that neither candidate reached 3%. Neither setting advanced to held-out evaluation. [Paired measurements](matched.csv)

All arms passed CPU/GPU hit verification on 32,768 rays and the 256-ray brute-force check. The separate geometry check confirmed exact primitive coverage and matching vertex bits for each matched arm, including all 2,837,209 Bistro triangles. The two new builds changed the uploaded Bistro BVH size by less than 0.01%. [Bistro verification](bistro_exterior/verification.log) · [Bistro geometry check](bistro_exterior/geometry-validation.log)
