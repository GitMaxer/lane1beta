# HDC40 — bounded source-confirmed progressive bank read

Complete 4 fresh seeds × 6 panels × 32 × 4 modes=3072 decisions. All released pointer commitments exact; none incorrect. Full3, progressive, and first3 each use ≤3 distinct proof attempts. Current revision/owner must be valid; synchronous research-only scope, no concurrent mutation claim. Counts /128 and mean per-query timing including bank reads and proof:

| Load/V | Full1 | Full3 | Progressive | First3 | Progressive reads (max4) | Full3 ms | Progressive ms |
|---|---:|---:|---:|---:|---:|---:|---:|
|256/128|114|125|118|51|2.477|1.144|.643|
|256/4096|82|99|88|14|3.406|3.299|3.260|
|1024/128|49|71|60|21|3.594|.978|1.003|
|1024/4096|4|15|7|1|3.953|3.186|3.752|
|4096/128|14|29|21|13|3.781|1.036|1.092|
|4096/4096|1|1|1|0|4|2.919|3.790|

Only low-load small-vocab regime benefits meaningfully in CPU (roughly 44% less than full3) at cost of 7 missed correct results. Under realistic high load the early guesses consume proof budget more than they save bank reads, often slower. Reject default policy. Consider *adaptive* admission only where source-local load and vocabulary predict good early reliability, or when latency priority explicitly outweighs recall. If exact full-top3 recall is mandatory, preserve those three proof attempts; do not silently substitute progressive. No native speech or hardware energy claim.
