# HDC63 — compact canonical directory vs ordinary zlib

32 completed panels (4 seeds×2 loads×2 vocabularies×2 path families); 1,081,344 exact full-book scores, 2,048 stale refusals, every continuation exact, reconstructed source v1 bytes exact. Complete full digest per active pointer, maximal prefix canonical unsigned varints, sorted unique paths, monotone revisions/tombstones, external frame pin and independent source digest, bounded v2 read; strict original v1 receiver reused. Tests reject overlong/noncanonical/invalid/reordered/truncated/tampered and foreign source. No source truth or current owner claim.

Median file sizes (bytes, all four seeds and two vocabularies):

| M | path family | v1 raw | v2 raw | v1 zlib | v2 zlib |
|---:|---|---:|---:|---:|---:|
|1024|cluster|91579|44340|47703|39341|
|1024|random|106611|55200|59116|51261|
|4096|cluster|349147|154980|176814|145809|
|4096|random|410605|198802|223745|192458|

Raw compact v2 is ~48–56% smaller than v1, 7–12% smaller than ordinary compressed v1; v2+zlib even smaller but no new bounded compressed-loader claim (zlib comparison only). V2 checked restore slower: 26→56 ms/27→80 ms at M1024, 85→183/109→306 ms at M4096. Includes conversion and original strict receiver. No arm-specific RSS metrology; byte sizes only. Candidate for offline archival/transfer when storage matters, not default latency-sensitive runtime. Keep v1 contract; refactor extracts same byte parser and all old tests still pass.
