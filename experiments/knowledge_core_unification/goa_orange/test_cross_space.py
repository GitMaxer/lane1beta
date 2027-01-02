"""Contract tests through the existing true HKB observation and read APIs."""
from dataclasses import replace
import unittest

import numpy as np

from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT, QUERY, LABELS, encode
from .cross_space import (Atlas, RegionSpec, SubregionSpec, _SIMPLEX, extract, align, derive_subregions,
                          project_current, project_batch_current, requalify)


def packet(ctx, left, *, scope="scope", time=1, reverse=False,
           uncertain=False, second=False):
    role = dict(predicate="loc", from_role="object" if reverse else "observer",
                identity=left, to_role="observer" if reverse else "object",
                confidence=.9)
    return encode(dict(version=QUERY, scope=scope, context=ctx, time=time,
                       provenance="fixture", cue64=[0.] * 64, micro={},
                       uncertain=uncertain, orientations=[role] * (2 if second else 1)))


def witness(context, left, target, point, group, *,
            labels=(LABELS[0],), time=1, revision=0, source=None,
            present=True, event=None):
    points = np.asarray(point).reshape(-1, 2)
    weights = points @ _SIMPLEX.T + 1 / 3
    assert (weights >= 0).all() and (weights <= 1).all()
    after = {l: list(map(float, w)) for l, w in zip(labels, weights, strict=True)}
    return encode(dict(version=EVENT, origin="external", source=source or f"{left}:{group}",
                       revision=revision, group=group, event=event or left,
                       scope="scope", context=context, time=time, predicate="loc",
                       left=left, right=target, present=present, before={},
                       after=after if present else {}, intervals={}))


def world(seed=11, *, width=2, nfit=None, ncal=3, nhold=8,
          degenerate=False, contradiction=False, repeated_groups=False,
          noise=0., target_training_only=False, block_rotation=False,
          fit_exceptions=0, held_exceptions=0, fit_exception_facet=None,
          held_exception_facet=None, extra_origins=()):
    rng = np.random.default_rng(seed)
    nfit = width + 3 if nfit is None else nfit
    n = nfit + ncal + nhold
    labels = tuple(LABELS[:width // 2])
    radius = .09 if fit_exceptions or held_exceptions else .12
    x = rng.uniform(-radius, radius, (n, width))
    if degenerate:
        x[:, 1:] = 0.
    rot, _ = np.linalg.qr(rng.normal(size=(width, width)))
    if block_rotation:
        rot = np.zeros((width,width))
        for i in range(0,width,2):
            rot[i:i+2,i:i+2] = np.linalg.qr(rng.normal(size=(2,2)))[0]
    t = rng.uniform(-.035, .035, width)
    y = x @ rot + t
    if noise:
        y = y + rng.normal(0., noise, y.shape)
    if contradiction:
        y[nfit:nfit + ncal, 0] += .08
    if fit_exceptions:
        # A true local effect differs by context, not a bad HKB witness.
        # Magnitude exceeds fit tolerance; location predetermined by fixture.
        offsets=rng.normal(size=(fit_exceptions,width))
        if fit_exception_facet is not None:
            i=2*fit_exception_facet
            mask=np.ones(width,bool);mask[i:i+2]=False
            offsets[:,mask]=0.
        offsets*=.13/np.linalg.norm(offsets,axis=1,keepdims=True)
        y[:fit_exceptions]+=offsets
    if held_exceptions:
        offsets=rng.normal(size=(held_exceptions,width))
        if held_exception_facet is not None:
            i=2*held_exception_facet
            mask=np.ones(width,bool);mask[i:i+2]=False
            offsets[:,mask]=0.
        offsets*=.13/np.linalg.norm(offsets,axis=1,keepdims=True)
        y[nfit+ncal:nfit+ncal+held_exceptions]+=offsets
    contexts = ("left", "right", "other")
    entities = tuple(f"entity{i:04d}" for i in range(n))
    ids = (*entities, "new-target", "extra-origin", "duplicate-origin",
           *(f"{ctx}:{i}" for ctx in contexts for i in range(n)),*extra_origins)
    body = KnowledgeBody(f"goa-world-{seed}", ids,
                         {"loc": ("observer", "object")})
    data = {}
    packets = {}
    for ctx, coords, lim in zip(contexts, (x, y, x), (n, n, 1), strict=True):
        query = []
        for i in range(lim):
            left = f"{ctx}:{i}"
            for g in range(2):
                group = f"{ctx}:{i}:{g}" if not repeated_groups else f"{ctx}:{g}"
                raw = witness(ctx, left, entities[i], coords[i], group, labels=labels)
                body.write(raw)
                data[ctx, i, g] = raw
            query.append(packet(ctx, left))
        packets[ctx] = tuple(query)
    specs = tuple(RegionSpec(c, "scope", c, 1, labels, packets[c]) for c in contexts)
    build_specs = (specs[0], replace(specs[1], packets=specs[1].packets[:nfit+ncal]),
                   specs[2]) if target_training_only else specs
    atlas = extract(body, build_specs)
    byname = {p.identity: p.anchor for p in atlas.region("left").points}
    fit = tuple(byname[id] for id in entities[:nfit])
    cal = tuple(byname[id] for id in entities[nfit:nfit + ncal])
    held = tuple(byname[id] for id in entities[nfit + ncal:])
    return body, specs, atlas, fit, cal, held, x, y, rot, t, data


class AtlasTests(unittest.TestCase):
    def test_exact_simplex_geometry_and_held_orientation(self):
        for width in (2, 4):
            body, specs, atlas, fit, cal, hold, x, y, r, t, data = world(width=width)
            before = body.dumps()
            m = align(atlas, "left", "right", fit_anchors=fit, validation_anchors=cal,
                      tolerance=1e-8)
            self.assertEqual(m.status, "candidate_only")
            np.testing.assert_allclose(m.candidate.rotation, r, atol=1e-13)
            np.testing.assert_allclose(m.candidate.translation, t, atol=1e-13)
            left, right = atlas.region("left"), atlas.region("right")
            for k in hold:
                p = project_current(body, atlas, m.candidate, k)
                self.assertEqual(p.status, "candidate_only")
                self.assertFalse(p.execution_permitted)
                self.assertEqual(p.atlas_digest, atlas.digest)
                self.assertEqual(p.map_digest, m.candidate.digest)
                np.testing.assert_allclose(p.coordinate, right.point(k).coordinate, atol=1e-13)
                self.assertIn(left.point(k).pins[0], p.pins)
                self.assertNotIn(right.point(k).pins[0], p.pins)
                self.assertEqual(len(p.pins), 2 + 4*(len(fit)+len(cal)))
                self.assertEqual(p.hkb_calls, len(left.receipts) + len(right.receipts))
                self.assertTrue(all(role[0] == "scope" and role[4] == "observer"
                                    and role[6] == "object" for role in p.typed_roles))
            self.assertEqual(before, body.dumps())

    def test_batch_same_lineage_and_target_held_unread(self):
        body, specs, atlas, fit, cal, hold, x, y, r, t, data = world(
            target_training_only=True)
        a, b = atlas.region("left"), atlas.region("right")
        self.assertFalse(set(hold) & {p.anchor for p in b.points})
        m = align(atlas, "left", "right", fit_anchors=fit, validation_anchors=cal).candidate
        batch = project_batch_current(body, atlas, m, hold)
        self.assertEqual(batch.status, "candidate_only")
        self.assertEqual(batch.hkb_calls, len(a.receipts)+len(b.receipts))
        self.assertEqual(len(batch.points), len(hold))
        for k, point in zip(hold, batch.points, strict=True):
            solo = project_current(body, atlas, m, k)
            self.assertEqual(point, replace(solo, hkb_calls=0, hkb_inspected=0))
        with self.assertRaises(ValueError):
            project_batch_current(body, atlas, m, (hold[0], hold[0]))
        bad = project_batch_current(body, atlas, m, (hold[0], "unknown-anchor"))
        self.assertEqual(bad.status, "partially_admitted")
        self.assertEqual(bad.points[1].status, "unverified_source_anchor")
        self.assertFalse(bad.points[1].pins)
        with self.assertRaises(ValueError):
            project_current(body, atlas, m, hold[0], min_rank_ratio=1e-7)


    def test_explicit_nested_subspace_no_unmeasured_axes(self):
        body, specs, atlas, fit, cal, hold, x, y, r, t, data = world(
            width=4, block_rotation=True)
        a,b = atlas.region("left"),atlas.region("right")
        nested = derive_subregions(atlas, (
            SubregionSpec("left", "left-overlap", (a.spec.labels[0],)),
            SubregionSpec("right", "right-overlap", (b.spec.labels[0],)),
        ))
        self.assertEqual(nested.hkb_calls, 0)
        self.assertEqual(nested.region("left").digest,a.digest)
        self.assertEqual(nested.region("right").digest,b.digest)
        with self.assertRaises(ValueError):
            align(nested,"left","right-overlap",fit_anchors=fit,validation_anchors=cal)
        m = align(nested,"left-overlap","right-overlap",fit_anchors=fit,
                  validation_anchors=cal,tolerance=1e-8).candidate
        p = project_current(body,nested,m,hold[0])
        self.assertEqual(p.source_labels,(a.spec.labels[0],))
        self.assertEqual(p.target_labels,(b.spec.labels[0],))
        self.assertEqual(len(p.coordinate),2)
        np.testing.assert_allclose(p.coordinate,b.point(hold[0]).coordinate[:2],atol=1e-13)
        self.assertNotEqual(p.coordinate,b.point(hold[0]).coordinate)
        with self.assertRaises(ValueError):
            derive_subregions(atlas,(SubregionSpec("left","bad",(LABELS[4],)),))

    def test_region_overlap_budget_and_dedup(self):
        body, specs, atlas, *rest = world()
        s = specs[0]
        overlap = replace(s, key="smaller", packets=s.packets[:5])
        new = extract(body, (s, overlap), max_requests=len(s.packets)+5)
        self.assertEqual(new.hkb_calls, len(s.packets))
        self.assertEqual(len(new.region("smaller").points), 5)
        self.assertEqual(new.coordinate_bytes, (len(s.packets)+5)*2*8)
        with self.assertRaises(ValueError):
            extract(body, (s, overlap), max_requests=1)
        with self.assertRaises(ValueError):
            extract(body, (replace(s, context="wrong"),))
        with self.assertRaises(ValueError):
            extract(body, (replace(s, packets=(packet("left", "left:0", second=True),)),))
        self.assertFalse(new.execution_permitted)

    def test_revisions_revocations_and_unrelated_region(self):
        body, specs, atlas, fit, cal, hold, x, y, r, t, data = world()
        m = align(atlas, "left", "right", fit_anchors=fit, validation_anchors=cal).candidate
        other = atlas.region("other").points[0]
        body.revoke(other.pins[0])
        self.assertFalse(requalify(body, atlas).current)
        self.assertTrue(requalify(body, atlas, regions=("left", "right")).current)
        self.assertEqual(project_current(body, atlas, m, hold[0]).status, "candidate_only")
        p = atlas.region("left").point(fit[0])
        body.revoke(p.pins[0])
        self.assertEqual(project_current(body, atlas, m, hold[0]).status, "stale_hkb_regions")

    def test_new_relevant_fact_invalidates_refused_region(self):
        body, specs, atlas, *rest = world()
        s = replace(specs[0], packets=specs[0].packets + (packet("left", "extra-origin"),))
        old = extract(body, (s,))
        self.assertIn("unknown", [status for _, status in old.regions[0].refusals])
        for i in range(2):
            body.write(witness("left", "extra-origin", "new-target", [.02, .03],
                               f"extra:{i}", labels=s.labels))
        self.assertFalse(requalify(body, old).current)
        new = extract(body, (s,))
        self.assertEqual(len(new.regions[0].points), len(old.regions[0].points)+1)

    def test_conflicting_facets_and_duplicate_local_anchor(self):
        body, specs, atlas, *rest = world()
        s = specs[0]
        # Two individually observed relations with incompatible geometry for
        # the same target identity in a single region: remove *both*.
        p = atlas.region("left").points[0]
        for i in range(2):
            body.write(witness("left", "duplicate-origin", p.identity, [.22, .10],
                               f"duplicate:{i}", labels=s.labels))
        conflict = extract(body, (replace(s, packets=s.packets +
                                         (packet("left", "duplicate-origin"),)),))
        self.assertNotIn(p.anchor, [o.anchor for o in conflict.regions[0].points])
        self.assertEqual([status for _, status in conflict.regions[0].refusals].count(
            "conflicting_local_anchor"), 2)
        # A conflicting HKB facet, despite verified identity, cannot become a
        # neutral or averaged coordinate.
        target = atlas.region("left").points[1]
        q = target.evidence[0].roles[5]
        for i in (0,):
            group = f"conflicting:{i}"
            body.write(witness("left", q, target.identity, [.20, .04], group,
                               labels=s.labels))
        out = extract(body, (s,))
        self.assertNotIn(target.anchor, [o.anchor for o in out.regions[0].points])
        self.assertIn("incomplete_or_conflicting_facets", [status for _, status in out.regions[0].refusals])

    def test_refuse_insufficient_rank_overlap_and_nonindependent_validation(self):
        b, s, a, fit, cal, hold, *_ = world(degenerate=True)
        self.assertEqual(align(a, "left", "right", fit_anchors=fit,
                               validation_anchors=cal).status, "rank_deficient_overlap")
        self.assertEqual(align(a, "left", "right", fit_anchors=fit[:2],
                               validation_anchors=cal).status, "insufficient_anchors")
        self.assertEqual(align(a, "left", "right", fit_anchors=fit[:-1]+("forged",),
                               validation_anchors=cal).status, "unverified_overlap")
        b, s, a, fit, cal, hold, *_ = world(repeated_groups=True)
        self.assertEqual(align(a, "left", "right", fit_anchors=fit,
                               validation_anchors=cal).status, "nonindependent_validation_groups")

    def test_inconsistent_context_rejected_and_forged_map(self):
        b, s, a, fit, cal, hold, *_ = world(contradiction=True)
        self.assertEqual(align(a, "left", "right", fit_anchors=fit,
                               validation_anchors=cal, tolerance=.02).status,
                         "inconsistent_context_geometry")
        b, s, a, fit, cal, hold, *_ = world()
        m = align(a, "left", "right", fit_anchors=fit, validation_anchors=cal).candidate
        self.assertEqual(project_current(b, a, replace(m, translation=(0., 0.)),
                                         hold[0]).status, "unqualified_transform")
        region = a.region("left")
        corrupted = replace(region.points[0], coordinate=(.42, .42))
        altered = replace(region, points=(corrupted,) + region.points[1:])
        forged = replace(a, regions=tuple(altered if r.spec.key=="left" else r for r in a.regions))
        self.assertFalse(requalify(b, forged).current)


if __name__ == "__main__":
    unittest.main()
