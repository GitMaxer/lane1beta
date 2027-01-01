# Y148 blockwise full-vocabulary source calibration
Y143 source-only inverse scalar calibration computes four large
full-vocabulary matrix products; Y145 joint alpha/beta uses three
full 36×50,257 score tables plus candidate copies. Implement exact
represented FP64 blockwise rival maxima across 100% of columns,
reuse base/component matrix products in each block (2 or3 products,
not 4 or16), retain only target and largest rival per candidate/source.
No shortlist, approximation or output-token restriction. Compare
direct coupled Y143 and full-table joint Y145 margins and selected
scales exactly up to represented FP64 accumulation roundoff, same
source-only decision threshold and tie order. Use two already
qualified actual Y108 W/paired source owners. Benchmark direct
and blockwise in alternating order, single BLAS thread, measured
scratch allocation separate from owner and W, full product count.
Test boundaries, tied rival/target, invalid target, finite input,
block size and complete vocabulary. Optimizer isolated research-only;
not native default or full organism speed claim.
