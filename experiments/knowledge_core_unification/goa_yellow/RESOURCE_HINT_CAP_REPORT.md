# GY24 adversarial current dispatcher stress and resource-cap admission fix

Exact current base GY24 d1a23866a1e4b7d9763e5a573be59cdcf943da18.
Actual pinned HKB core SHA256 68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.
No HKB/physical writes, solver changes, new model, native actions or
packaging dependency change. Scratch patch RESOURCE_HINT_CAP_GY24.patch
SHA256 fea8b5d2c6c1c7390971529bfcd484ba7ec431b55b0d8b44d476f0da6c04275e,
git apply --check passes on exact GY24. Source pins
RESOURCE_HINT_CAP_SOURCE_PINS.json. The same four relevant files were
byte-identical GY23→GY24 before this patch.

## Real reproducible cap and invalid label defects

Public cognitive_menu and opt-in fast_menu accepted any isinstance
(ResourceHint), invoking its caller-controlled bound limit(). On actual
pinned immutable Map and typed lawless current relation, a ResourceHint
subclass overriding limit(base,...)->base+1024 with caller budget=0
returned observed fact, effective=1024, charged22 in BOTH menus.
A forged actual exact ResourceHint instance with injected limit method
also did this. Custom equality object in declared owner field bypassed
owner label comparison and returned fact at budget128. The fact itself
was real current observation; defect is honoring invalid resource
input and exceeding explicit caller cap, not fabricated observation.

Resource shadow feedback already required exact ResourceHint type, but
still invoked bound instance method and did not verify effective cap
before actual independent arm dispatch. At actual per-arm caller cap32
(resource fee32, resource fields imply zero availability), forged exact
instance limit->100000 granted BOTH arms100000 and only afterwards
raised AssertionError resource shadow budget exceeded. Not a native
resource or actual stock energy bypass; existing detached external-hint
logical work contract violated. Reproduced on current GY24 unmodified
snapshot in resource_hint_attack_repro.py and RESOURCE_HINT_ATTACK_REPRO.json.

Minimal fix exact ResourceHint type in both public menus, unbound
ResourceHint.limit(resources,base,owner,generation) (never instance
override), immediately require exact integer 0<=effective<=base;
invalid input uses existing invalid_resource_hint refusal. Shared
ResourceHint.limit requires exact string owner/generation fields and
current labels before equality, normal Q8 formula unchanged. Shadow
external hint path also calls unbound method and independently bounds
effective before either arm. No hostile same-process sandbox claim;
the exact API type and hard cap cannot depend on a caller override.
Adversarial class-wide monkeypatch post-cap test confirms bound is
checked even if resource method returns invalid numeric shape. Valid
public class/module identity, fields, fingerprints and digests unchanged.

Patched exact same attack harness: subclass and spoof owner refuse zero,
forged instance override ignored (genuine zero hint, unresolved zero);
zero positive and zero work. Shadow no actual arm calls, no receipt,
charged64=two declared admission fees, within total64 caller cap.
No other operation class or epistemic behavior changed.

## Fresh differential panel and scope

DISPATCH_STRESS_PROTOCOL.md preregistered GY23 seeds 373101..373106,
cap lattice0,1,16,64,256,1024,4096,16384,65536,262144, valid full/half/
zero resource hints plus actual current-scope/Map/source/catalog/law/
selection/nav/binding revision/tamper. Context comparison current named
scope slots, compact groups/explicit pair outputs; selected-batch logical
alternatives normal/shared; actual nested and recursive source cuts with
independent small literal source-set fixed point; fast lawless strict,
explicit observation-only, actual HKB-visible Answer as distinct contract;
current competing-law refinement selection tamper and adversarial prior hints.
Direct actual module result checked exactly at independently computed
resource cap, no guessed facts/hidden geometry. Wrapper stale/resource/
missing binding gate explicitly zero-work refusal. Independent literal
oracle limited to applicable semantics, no pooled epistemic score.
Context stale individual scope permits independently current other scopes,
incomplete requests remain explicit. Recursive implicit/exhaustive cut
receipts not full footprint families.

Initial GY23 V1 harness mistakenly expected a full footprint family from
nested exhaustive cut control (by contract exhaustive certifies cuts only,
does not materialize family); 48 harness-only assertions and old raw
preserved, corrected only oracle expectation. GY23 V2 full9132 attempts,
8754 exact direct parity,378 wrapper gates, zero errors. GY24 includes
independent request metadata binding fixes from extraction agent, so
absolute costs differ vs GY23. Rerun same frozen panel with fixed
PYTHONHASHSEED=0 on exact GY24 before and after this cap patch:
**9132/9132 identical normal/adversarial valid public results per build,
8754 direct module exact equality +378 wrapper gates, 2520 full/fast
exact parity, zero errors. Full canonical nested public result digest
identical a11e6169d2ce95638b0b7f330346bbc3098cc7d33018ecbd00dc04a1cb65fbf5.**
No hiding unqualified/refused/partial rows. The added malicious resource
attack tests are separate from normal panel, intentionally differ
before/after as detailed above.

| family | actual requests | qualified for that declared contract | incomplete among direct calls |
|---|---:|---:|---:|
| sequential logical alternatives |1362|120|1206|
| shared sequential logical alternatives |1362|140|1186|
| full context pairs |234|40|158|
| compact context groups |468|80|316|
| requested context pairs |234|40|158|
| fast observation |1008|393|579|
| fast strict path |972|408|564|
| fast HKB-visible |540|216 actual upstream Answer matches|270|
| nested source cuts |1116|165|915|
| recursive source cuts |1116|172|908|
| competing law refinement |720|174 actual upstream status/value matches|546|

Above counts are not cross-row comparable and incomplete excludes explicit
wrapper-level gate refusals; status/refusal counts retained in raw. Partial
individual results verified separately (774 selected logical candidates,
context slots9099 across context variants; 4557 exact context pairs;
337 independently literal complete cut sets; 24 omitted cut replay
rejections; 354 individually verified refinement candidates, even when
aggregate incomplete). No false invariant/identity/authority/positive
promotion found on this finite panel beyond resource input defect.

Five new actual unittest methods (all relevant modes15 through both
menus, subclass, forged exact instance, field spoof, post-cap invalid,
valid exact full/fast, shadow forged instance and valid receipt) + seven
prior resource shadow + prior facade/strict/menu =31/31 on current GY24
patched snapshot. No full root branch suite claimed.

Artifacts: benchmark_dispatch_stress.py final source
4f54336da9cc8880ea31c0f012e635a699dec01f0574d161358098535199bd90,
DISPATCH_STRESS_GY24_BASE_FINAL.json, DISPATCH_STRESS_GY24_PATCH_FINAL.json,
RESOURCE_HINT_ATTACK_REPRO.json, resource_hint_attack_repro.py,
DISPATCH_STRESS_PROTOCOL.md, test_resource_hint_admission.py in patch.
Original GY23 V1/V2 source/raw kept separately with corrected harness note.
Recommendation integrate minimal cap fix in GY25, rerun full branch
suite. No default capability or learned/native activation.
