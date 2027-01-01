# Y189 incremental verified compact snapshot open
Y187 compact retained18.88MB at32k synthetic rows but open
temporarily materializes full Record Bank (peak66.9MB including
blob). Reuse identical canonical V1/V2 trusted digest/expected
Binding parser as streaming iterator: validate each immutable
record and its payload error/exact metadata once, build only
row/offset arrays, discard Record immediately. Publish compact
object only after all count/content/size/capacity checks.
Regular Bank restore remains compatible, no relaxation of
scope or malformed/corruption requirements. Compare exact
actual 72 score/read parity after new open (Y187/Y178),
same synthetic 2k/16k/32k rows paired old materialized vs
streaming constructor, peak temporary allocations inclusive
of immutable blob, open time. No native/default or main/shared.
