| GPU | Scene | Stock BVH / L2 | Stock B/ray | Compact B/ray | Stock ms | Compact ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2070S | dragon | 14.6× | 1272.9 | 751.6 | 18.588 | 15.724 |
| 2070S | sponza_2x2x1 | 17.0× | 1234.3 | 788.0 | 19.214 | 17.841 |
| 5070 | dragon_2x2x2 | 9.7× | 921.7 | 488.3 | 8.189 | 6.316 |
| 5070 | sponza_4x4x2 | 11.3× | 751.4 | 424.8 | 8.558 | 7.496 |
| 5070 | dragon_3x3x2 | 21.9× | 1206.0 | 639.2 | 9.062 | 7.020 |

One million closest-hit bounce rays per configuration. Compact uses compact_grouped.
RTX 2070 Super values use the rounded portable BVH4 results in docs/rtx2070s_wsl_findings.md.
