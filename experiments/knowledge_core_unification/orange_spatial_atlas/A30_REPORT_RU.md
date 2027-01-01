# A30 · Bounded full-vocabulary lazy candidate competition

Canonical source rows streamed in bounded blocks, retain top score and
runner (near ties explicit), no target IDs in scorer or source gate.
Three actual owners9401..9403, 95 total held known-role queries, all
50,257 tokens, 3 widths×2 chunks =570 exact winner/uniqueness comparisons,
scores and margins identical (0 delta). Correct ranks 9/95 at64,88/95
at256,95/95 at512. 512D resident FP32 score table102926336B; streaming
canonical source2141352B +512×512×4 candidate buffer1048576B, plus
temporary source decode and score arrays (not RSS claim). At chunk512
512D ~188ms vs dense ~43ms per ~32 query batch. At64D ~150ms vs ~8ms
because initially generates all512 harmonic coordinates. Chunk2048
slower on this CPU. Memory tradeoff, not native acceleration; A31 direct
prefix optimization.
