# Hyperdimensional knowledge, orientation and context

> **Research snapshot:** 1 January 2027 · Lane 1 Beta / SDO Lab. Experimental status is tied to the cited revision, not the moving branch head.

## Three different kinds of memory

| System | Intended responsibility | Current boundary |
|---|---|---|
| HKB | Persistent structured knowledge, source identity and local revision | NKB typed pages, 256/512 FP32 coordinates; Ultimate is separate research |
| GOA (Geometry Orientation Atlas) | Learn how to navigate and interpret stable facts in different contexts | Local directional regression, bounded proposals; not fully learned autonomous semantics |
| Context mini-map | Transient working context, recent roles and reversible local coordinates | Orthogonal local chart plus residual; not a new durable knowledge bank |

This separation is deliberate. Changing perspective need not rewrite a fact. Making a new combination of existing facts need not store every combination permanently. Evidence of a relation should remain distinct from an inferred proposal.

## NKB page representation

A page contains h64 plus three separately stored interaction ranges. For 256D, the pair ranges are 64/64/64; for 512D, 128/160/160. Payload memory is 1,024/2,048 bytes per FP32 page, excluding provenance, indexing and controller overhead. A local revision changes the selected role and dependent pair ranges; protected unrelated payload bytes can remain fixed. Capacity and ambiguity are explicit conditions, not permission to invent a fact.

`RoleAddress` and `CoordinateLease` bind the physical use of an existing field to its page, revision, owner, context and source. An invalid or superseded address is rejected. Hash identity provides an integrity contract inside the trusted process, not proof of truth.

## Geometry Orientation Atlas

In NKB-2, a local direction model fits signed displacement from relation to object. On two independent synthetic seeds, it found 16/16 held directions compared with 7/16 for a matched directional sham. The same 64D geometry is reused across tested page widths, so those width repeats are not new independent seeds.

NKB-3 introduces a reversible context chart using an orthonormal basis plus FP64 residual. It reconstructs the source exactly under the pinned context. It is not a compression claim or a second HKB.

## HKB Ultimate research

The long-term goal is durable knowledge geometry rather than a bag of all possible combinations, with evidence-qualified revisions and autonomous use of context. Ultimate studies this separately. The U06 report fixes a known U05 admission failure on the same observations; on old targets at a 16-question budget it reports 47 confirmed, 36 unresolved and zero false admissions. On new targets, useful nested-rule transfer is not established (at budget 32, four directed nested admissions were false). This is a detached knowledge experiment, not evidence of native language or a deployed HKB replacement.

**Sources:** [NKB1](https://github.com/GitMaxer/lane1beta/blob/b22c96fe537a6635ec2b9d9e8571e33ce9abc07b/experiments/knowledge_core_unification/native_knowledge_consolidation/REPORT_RU.md) · [NKB2](https://github.com/GitMaxer/lane1beta/blob/aa05ed1a466d3bafdaa805b7366ef921a59d864a/experiments/knowledge_core_unification/nkb2_coordinate/REPORT_RU.md) · [NKB3](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/experiments/knowledge_core_unification/nkb3_unified/REPORT_RU.md) · [coordinate implementation](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/ziwago/memory/native_knowledge_coordinates.py) · [geometry interface](https://github.com/GitMaxer/lane1beta/blob/8325e886c05e8b71e3806da6f34b66c3790f7a7e/ziwago/memory/native_geometric_cognition.py) · [Ultimate U06](https://github.com/GitMaxer/lane1beta/blob/ea2e615c8dd89dce662b071d668dd63ca0c5cbc5/docs/U06_RESULTS.md).

[Home](Home.md) · [Architecture](Architecture.md) · [Evidence atlas](Evidence-Atlas.md) · [Roadmap](Roadmap.md)
