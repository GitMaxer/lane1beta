"""Independent HKB-09 guards; synthetic fixtures, no physical qualification."""
import copy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_error as e
from experiments.knowledge_core_unification.hkb import mesh_error_benchmark as benchmark
from experiments.knowledge_core_unification.hkb import mesh_error_capture as native
from experiments.knowledge_core_unification.hkb.mesh_attention_capture import verify_probe
from experiments.knowledge_core_unification.hkb.mesh_capture import ASSETS, MODES, TICKS, digest, verify
from experiments.knowledge_core_unification.hkb.mesh_memory import Forecast
from experiments.knowledge_core_unification.hkb.test_mesh_error import build
from experiments.knowledge_core_unification.hkb.test_mesh_attention import HIGH, LOW, panel


class DirectionGuard(unittest.TestCase):
    def test_conditional_math_and_group_metadata(self):
        rng=np.random.default_rng(14001)
        for _ in range(512):
            v=rng.normal(size=(5,256));radius=float(rng.uniform(0.,2.))
            z=rng.normal(size=v.shape);z *= radius/max(float(np.linalg.norm(z)),1e-12)
            true=v+z
            lo=e.conditional_lower(v,radius)
            self.assertGreaterEqual(float(np.sum(v*true))+1e-10,lo)
            if e.conditional_positive(v,radius):self.assertGreater(float(np.sum(v*true)),1e-10)
        self.assertFalse(e.conditional_positive(np.array([1.]),1.))
        self.assertFalse(e.conditional_positive(np.array([0.]),0.))
        self.assertTrue(e.conditional_positive(np.array([1.]),.2))
        with self.assertRaises(ValueError):e.conditional_lower(np.array([1.]),True)
        pred=np.zeros((8,1,1));truth=np.arange(8,dtype=float).reshape(8,1,1)
        b=e.SignEnvelope.observed(pred,truth,tuple(k for k in "abcd" for _ in (0,1)))
        self.assertEqual(b.group_maxima,tuple(zip("abcd",(1.,3.,5.,7.))))
        self.assertEqual(b.radius,7.)
        m=b.metadata();self.assertEqual(m['groups'],4);self.assertEqual(m['samples'],8)
        self.assertAlmostEqual(m['exchangeable_marginal_rank_if_continuous'],.8)
        self.assertFalse(m['coverage_established']);self.assertFalse(m['exchangeability_established'])
        self.assertFalse(e.Gate(.01,None,.1).passed)

    def test_opt_in_sign_guard_cannot_change_schedule_or_expand_issuance(self):
        rows=panel();memory,base=build(rows)
        alternative=e.ErrorAttention(memory,'lab',3,expected=memory.generation,conditional_sign=True)
        self.assertEqual(base._reg,alternative._reg)
        self.assertEqual(base._threshold,alternative._threshold)
        self.assertEqual(base._model.routes,alternative._model.routes)
        self.assertEqual(base._gates,alternative._gates)
        self.assertEqual(base._signs,alternative._signs)
        for w in rows[::2]:
            z=w.array()[:2]
            a=base.capture('lab',3,z,w.source,expected=memory.generation)
            b=alternative.capture('lab',3,z,w.source,expected=memory.generation)
            out=a.advance(HIGH,expected_pin=a.pin);other=b.advance(HIGH,expected_pin=b.pin)
            self.assertEqual(out.measured,other.measured);self.assertEqual(out.decision,other.decision)
            self.assertEqual((out.forecasts[1].status,out.forecasts[1].frames),
                             (other.forecasts[1].status,other.forecasts[1].frames))
            if out.forecasts[0].status=='inferred':
                delta=np.asarray(out.forecasts[0].frames)-np.asarray(out.forecasts[1].frames)
                allowed=e.conditional_positive(delta,base.observed_radius(out.decision.action))
                self.assertEqual(other.forecasts[0].status,'inferred' if allowed else 'conditional_direction_refusal')
            else:self.assertEqual(other.forecasts[0].status,out.forecasts[0].status)
            self.assertFalse(any(f.execution_permitted for f in other.forecasts))
        with self.assertRaises(ValueError):e.ErrorAttention(memory,'lab',3,expected=memory.generation,conditional_sign=1)

    def test_derived_tamper_refuses_before_new_measurement(self):
        rows=panel();memory,reader=build(rows)
        s=reader.capture('lab',3,rows[0].array()[:2],'source',expected=memory.generation)
        reader._gates['policy','effect']=e.Gate(0.,1.,1.)
        self.assertFalse(reader.current())
        self.assertEqual(s.advance(HIGH,expected_pin=s.pin).status,'stale')
        self.assertFalse(s._cursor.indices)
        memory,reader=build(rows)
        s=reader.capture('lab',3,rows[0].array()[:2],'source',expected=memory.generation)
        s.advance(LOW,expected_pin=s.pin)
        reader._signs['policy']=e.SignEnvelope((('forged',0.),),1)
        previous=tuple(s._cursor.indices)
        self.assertEqual(s.advance(HIGH,expected_pin=s.pin).status,'stale')
        self.assertEqual(tuple(s._cursor.indices),previous)

    def test_held_group_radius_and_issued_sign_denominators(self):
        radius=1.
        stub=SimpleNamespace(_sign_guard=False,observed_radius=lambda a:radius,
            sign_envelope=lambda a:e.SignEnvelope((('cal1',1.),('cal2',.5)),4))
        # Two dependent topic groups; one misses radius at two phrases, one
        # does not. Issuance deliberately differs from unconditional sign.
        predicted=np.zeros((4,2,1,1));truth=predicted.copy()
        predicted[:,0,0,0]=(2,2,2,2);truth[:,0,0,0]=(2.5,-1.,-.1,2.)
        outputs=[]
        for j in range(4):
            issued=j in (0,1)
            f=(Forecast('inferred' if issued else 'partial_calibration_refusal','g','sustain'),
               Forecast('inferred' if j!=3 else 'partial_calibration_refusal','g','withdraw'))
            outputs.append(SimpleNamespace(decision=e.Decision('stop',0.,0.,(0.,0.)),forecasts=f))
        topics=('a','b','b','a')
        v=benchmark._direction_audit(stub,outputs,predicted,truth,topics,[0,1])
        self.assertEqual(v['held_radius_misses'],2);self.assertEqual(v['held_group_radius_misses'],1)
        self.assertEqual(v['whole_panel_sign'],dict(total=4,correct=2,wrong=2,neutral=0))
        self.assertEqual(v['issued_pair_sign'],dict(total=2,correct=1,wrong=1,neutral=0))
        self.assertEqual(v['withdraw_only'],1);self.assertFalse(v['coverage_established'])
        self.assertEqual(v['conditional_positive_among_issued']['total'],2) # radius appears favorable, containment still fails

    def test_form_only_schedule_exposes_degenerate_null(self):
        loss=np.random.default_rng(14009).uniform(size=(16,3))
        a=np.array([0,2]*8)
        z=benchmark._allocation(loss,a,1.)
        self.assertTrue(z['form_only_assignment_degenerate'])
        self.assertEqual(z['posthoc_minimum_changes_to_form_only'],0)
        self.assertEqual(z['group_at_least_as_good'],40320)
        self.assertAlmostEqual(z['form_preserving_reduction'],0.)
        a[0]=1;z=benchmark._allocation(loss,a,1.)
        self.assertFalse(z['form_only_assignment_degenerate'])
        self.assertEqual(z['posthoc_minimum_changes_to_form_only'],1)


class CaptureBoundary(unittest.TestCase):
    def test_typed_capture_and_probe_receipts(self):
        seed=native.SEEDS[0]
        spec=[(p,k,sha256(t.encode()).hexdigest(),m)
              for p,k,t in native.corpus(seed,replication=()) for m in MODES]
        data=np.zeros((len(spec),TICKS,256),dtype=float)
        rows=[dict(partition=p,topic=k,prompt_sha=t,mode=m,mesh_sha=digest(data[i]),
                   cue_sha='b'*64,bpe=5,spikes=[0]*TICKS) for i,(p,k,t,m) in enumerate(spec)]
        meta=dict(seed=seed,owner='a'*64,start=[0,0],witnesses=rows,assets=ASSETS,
                  rollback_exact=True,learning=False,ticks=len(data)*TICKS,mesh_sha=digest(data))
        def check(m):verify(data,m,seeds=native.SEEDS,replication=(),prompts=native.corpus)
        check(meta)
        for changed in (dict(meta,owner='!'*64),dict(meta,start=[False,False])):
            with self.assertRaises(ValueError):check(changed)
        for k,v in (('bpe',True),('cue_sha','foreign')):
            bad=copy.deepcopy(meta);bad['witnesses'][0][k]=v
            with self.assertRaises(ValueError):check(bad)
        stored=json.loads((Path(__file__).parent/'mesh_evidence/error_development.json').read_text())
        for r in stored['records']:verify_probe(r['capture'])
        corrupt=copy.deepcopy(stored['records'][0]['capture'])
        corrupt['probe']['arms']['normal']['state']['atp_reserve']=True
        with self.assertRaises(ValueError):verify_probe(corrupt)

    def test_compact_development_audit(self):
        from experiments.knowledge_core_unification.hkb.mesh_error_development_audit import audit
        result=audit(Path(__file__).parent/'mesh_evidence/error_development.json')
        self.assertEqual(result['tested_owners'],5)
        self.assertEqual(result['same_depth_passes'],1)
        self.assertEqual(result['form_only_owners'],2)
        self.assertFalse(result['held_radius_misses_available'])
        self.assertEqual(sum(r['issued_pair_sign_reported_not_recomputed']['wrong'] for r in result['rows']),1)

    def test_full_detached_benchmark_serializes_both_guard_modes(self):
        from dataclasses import asdict
        from experiments.knowledge_core_unification.hkb.mesh_memory import Witness
        from experiments.knowledge_core_unification.hkb.test_mesh_attention import ADO, STOP
        rows=list(panel());rng=np.random.default_rng(14023)
        for i in range(16):
            prefix=rng.normal(size=(2,256))
            for mode,slope in [('sustain',.8),('withdraw',.45)]:
                z=[*prefix]
                for _ in range(5):z.append(.1+slope*z[-1])
                rows.append(Witness.measured('lab',mode,f'held-{i}',f'test-{i//2}','test',3,z))
        data=np.stack([np.vstack((w.array()[0],w.array())) for w in rows])
        meta=dict(owner='lab',probe={'arms':{k:{'state':asdict(v)} for k,v in
                    [('normal',HIGH),('atp',LOW),('ado',ADO),('empty',STOP)]}},
                  witnesses=[dict(partition=w.partition,topic=w.group,prompt_sha=w.source,
                                  mode=w.context,spikes=[1]*8) for w in rows])
        base=benchmark.evaluate(data,meta)
        guarded=benchmark.evaluate(data,meta,conditional_sign=True)
        for r in (base,guarded):
            json.dumps(r,allow_nan=False)
            self.assertEqual(r['gate']['direction_diagnostics']['held_groups'],8)
            self.assertFalse(r['gate']['direction_diagnostics']['coverage_established'])
        self.assertEqual(base['primary'],guarded['primary'])
        self.assertEqual(base['decisions'],guarded['decisions'])
        self.assertLessEqual(guarded['gate']['both'],base['gate']['both'])
