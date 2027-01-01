# Y201 continuous source-only inverse correction calibration
Existing native grid alpha 0,.25,.5,1 maximizes full-rival margin.
For fixed actual qualified source pair (post Y, drift D=prior−post),
corrected margin m(a)=min_{j≠t}[(Y@W)_t−(Y@W)_j+
a((D@W)_t−(D@W)_j)] is concave piecewise-linear. Optimize a∈[0,1]
by monotonic active slope bisection and independent two-variable LP
over every original rival. Source-only original targets; no wrapper
target/outcome used in choice; keep original grid on ties or less
than .0001 improvement. Use two already qualified actual Y143 cohorts,
validate all recorded grid alphas/margins/delta bytes; post hoc compare
detached actual wrapper base full first-score winner with source target.
No new physical generation, no proof of better complete native speech.
Reject added complexity if source gain small/does not translate or
introduces regression. Unit tests brute breakpoints/ties/endpoints.
