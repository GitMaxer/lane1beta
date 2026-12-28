# Optional durable isolated owner archive: acceptance and reproducibility

This is an experimental data-only API in the research branch, not enabled by
default. It is intended for an isolated CPU GenesisSynapse runtime owner with an
explicit caller-attested owner/run scope. It must not be used as a claim about
whole-organism memory, private checkpoint size, GPU speed or hardware energy.

## API boundary

- Capture an actual isolated owner with
  [resource_owner_checkpoint.capture](../../ziwago/research/resource_owner_checkpoint.py)
  and its explicit scope. The original source full state, partial state,
  resource archive, and receipt are all bound to exact digests.
- Pack ordered checkpoints with
  [durable_owner_history.pack](../../ziwago/research/durable_owner_history.py).
  Choose full tree for simpler restore/seek latency, or split resource series
  plus partial tree for storage. Depth3 exact tensor XOR reference is an
  explicit option; default remains independent content-dedup payload encoding.
  No lossy transform, no inferred neuron/connection state.
- The receiver must possess a separately trusted archive SHA and expected
  owner scope. The reader does not authenticate the caller's ownership of a
  scope or treat a content hash as a signature. A foreign scope, unsupported
  shared-storage alias, offset, overlap, malformed metadata, bounded
  size/depth/node/record violation, or wrong component digest is refused.
- Publish a new immutable local artifact with publish_atomic(path, blob, sha),
  in a directory under the caller's exclusive control. This writes and fsyncs
  a same-directory temporary file, publishes via no-overwrite link and fsyncs
  the directory. Identical existing artifact is idempotent; different one is
  refused, never replaced. Crash/power-loss and hostile concurrent directory
  behavior have not been qualified.
- A frame restores only the authenticated data tree. The isolated native
  receiver's normal load_runtime_tree path is used in the verification probe.
  No new native memory route, no automatic live checkpoint replacement.

## Reproduce the actual independent-process test

Use the repository's normal Python/PyTorch dependencies and the public official
N-MNIST and SHD archives; the inventories below pin asset and record hashes. No
pretrained language weights or private Lane checkpoint needed.

    # From the repository root, set ASSETS to the directory containing official
    # Train.zip and Test.zip, and WORK to a new writable directory.
    ASSETS=/path/to/n-mnist
    WORK=/path/to/new-local-archive
    OUT=/path/to/new-result
    INVENTORY=reports/research/fresh_durable_inventory_v488/inventory.json
    python tools/probes/deep_research_v_durable_owner_history.py \
      --assets "$ASSETS" --matched-inventory "$INVENTORY" \
      --work "$WORK" --output-dir "$OUT" --records 20 --atomic --delta-depth 3
    # This SHA is conveyed from the trusted producer to the separate verifier.
    MANIFEST_SHA=$(sha256sum "$WORK/trusted_manifest.json" | cut -d' ' -f1)
    python tools/probes/deep_research_v_durable_owner_history.py \
      --assets "$ASSETS" --matched-inventory "$INVENTORY" \
      --work "$WORK" --output-dir "$OUT" --records 20 --atomic --delta-depth 3 \
      --verify --expected-manifest-sha256 "$MANIFEST_SHA"

For the independent acoustic experiment use --acoustic, official decompressed
shd_train.h5 and shd_test.h5 with matching official archive metadata, and
reports/research/shd_fresh_durable_inventory_v489/inventory.json. A new
destination directory is required; the writer does not overwrite previous
results. Omit --atomic or --delta-depth for the explicit control variants.
No OS page cache is flushed; first read includes file read, receipts, metadata
and requested frame, not process startup or physical disk latency.

## Evidence and recommended approval order

1. Original exact layout and morphology: [visual V475](resource_tensor_history_layout_v475/README.md)
   and [acoustic V476](shd_resource_tensor_history_layout_v476/README.md).
2. Unsupported alias refusal and pinned main: [V477](tensor_history_shared_storage_v477/README.md)
   and [V480](main_resource_tensor_history_shared_storage_v480/README.md).
3. Separate-process archived state and future drives: [V481](durable_owner_history_v481/README.md)
   and [V482](shd_durable_owner_history_v482/README.md). Finite tensor codec
   search gives marginal storage savings at extra encode cost; keep optional.
4. Bounded exact tensor XOR references: [V486](durable_tensor_delta_v486/README.md)
   and [V487](shd_durable_tensor_delta_v487/README.md). Confirmed independent
   reserve [V492](fresh_durable_tensor_delta_v492/README.md) and
   [V493](shd_fresh_durable_tensor_delta_v493/README.md).
5. Actual atomic publication plus independent restart:
   [V495 visual](atomic_durable_owner_history_v495/README.md),
   [V496 acoustic](shd_atomic_durable_owner_history_v496/README.md); requalified
   against exact pinned main [V497](main_atomic_durable_owner_history_v497/README.md)
   and [V498](main_shd_atomic_durable_owner_history_v498/README.md).
6. Actual wrong receipt/corruption and resource limits: [V503](durable_corruption_v503/README.md),
   [V504](shd_durable_corruption_v504/README.md), final structural guard and
   native continuation [V505](guarded_durable_restart_v505/README.md),
   [V506](shd_guarded_durable_restart_v506/README.md).

Recommended next gate: an explicit opt-in integration review for the isolated
owner only; independent full-organism G3/real private corpus only under a
separate authorized environment. Profile peak RSS and target hardware before
making any memory/runtime/energy claim. Keep the current native dense runtime
and current main behavior as baseline.

## Streaming alternative

[StreamingOwnerHistory](../../ziwago/research/streaming_owner_history.py)
accepts individual authenticated native checkpoints from an exclusive caller,
without retaining prior full native exported tensor trees. The explicit
LiveOwnerArchiveSession wraps one actual GenesisSynapse instance and run ID,
refuses other owner instances, and can seal or atomically publish a portable
artifact. It is not a default runtime path.

The default records exact aggregate byte length and digest after each
append. An explicit exact_receipt_each_append=False option uses a conservative
raw metadata upper bound and bounded previous-frame payload. A byte-exact
check is performed when the bound reaches the cap. Until seal (unless the
near-cap exact check was required), the append response deliberately has no
exact archive digest or final serialized length, only a safe upper bound.
The final seal is byte-identical to batch and requires the same trusted digest
and scope as the ordinary reader. Structural, alias and source guards remain.

Actual separate paired source arms V532–539 stored exactly the same durable
archives as batch, independently restarted and verified future native
drive/state. On fresh acoustic width128, 20 owners: batch-retained logical
partial tensors plus resource archive 74,150,060 B vs stream split final
serialized envelope plus bounded previous raw 4,858,005 B (not peak RSS).
The final conservative bound mode median split encode+seal 99.26 ms vs batch
82.44 ms, an explicit latency tradeoff; exact-main repeat has same byte hashes.
No live-race or full organism qualification.

[Streaming V532](streaming_owner_history_v532/README.md),
[fast acoustic V537](shd_fast_streaming_owner_history_v537/README.md),
[exact pinned main V539](main_shd_fast_streaming_owner_history_v539/README.md).
