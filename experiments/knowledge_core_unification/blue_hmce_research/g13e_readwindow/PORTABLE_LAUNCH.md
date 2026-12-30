# Published package and portable launch

The original 11 staged files and original SHA manifest are byte-for-byte unchanged. No experimental source, fixed panel, guard or threshold changed. `launch_readwindow.sh` is the historical staging-layout launcher retained to preserve the original manifest. Use the additive `launch_portable.sh` in Blue or a staging copy. It discovers the workspace root with pinned sibling checkout `lane1-shared-md4`, `lane1-multidimensional-blue`, and the CPU Python environment, and validates the original manifest before any check or execution. The original source-only BPE asset path remains `/tmp/lane1-ask-assets` and donor's native manifest still applies.

The launcher verifies the original actual full raw via SHA-256 if the existing external donor `lane1-hmce-g13e/results/3665.v2.jsonl` is present. If not, it reconstructs the exact published donor raw only, from four read-only parts and frozen index in sibling research results, into a newly created private temporary folder. All part byte lengths, individual SHA, combined gzip SHA, output bytes/lines/SHA, and a decompression bound are enforced; it never edits donor data. It removes its temporary folder on exit. A mismatching existing original raw refuses, instead of silently substituting bytes. `G13E_RECONSTRUCT_PRIOR=1` selects the exact reconstruction fallback for its code-only test; both paths were tested.

```bash
sha256sum -c PORTABLE_SHA256SUMS
./launch_portable.sh --check
G13E_RECONSTRUCT_PRIOR=1 ./launch_portable.sh --check
# Only with explicitly approved native owner slot
./launch_portable.sh /absolute/path/fresh_result.jsonl
./launch_portable.sh --audit /absolute/path/fresh_result.jsonl --out /absolute/path/audit.json
```

Both check paths compile the exact private single-ordered donor clone and run detached component/API fixtures, without creating an organism owner. No native study result from this package is claimed.
