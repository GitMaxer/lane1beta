"""Current external HKB API fixtures; declared observations, not natural facts."""
from dataclasses import replace
import unittest
import numpy as np
from experiments.hmce.typed_atlas.typed_atlas import ParameterSpec
from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT,QUERY,LABELS,encode
from ..goa_orange.test_cross_space import packet,witness
from ..goa_orange.cross_space import RegionSpec,extract,align
from .witnessed_metric import EffectPair,WitnessedMetricSession

CONTEXTS=('task-a','task-b')
KW=dict(contexts=CONTEXTS,predicate='effect',axis='outcome2',unit='unit2',rank=1,seed=8,reserve=1)


def _effect_packet(context,left):
    return encode(dict(version=QUERY,scope='scope',context=context,time=1,provenance='fixture',cue64=[0.] * 64,micro={},uncertain=False,orientations=[dict(predicate='effect',from_role='input',identity=left,to_role='output',confidence=.9)]))


def _effect_witness(context,left,right,group,value,high=None,revision=0):
    return encode(dict(version=EVENT,origin='external',source=f'effect:{left}:{group}',revision=revision,group=group,event=f'effect:{left}',scope='scope',context=context,time=1,predicate='effect',left=left,right=right,present=True,before={},after={},intervals={'outcome2':{'unit':'unit2','low':float(value),'high':float(value if high is None else high)}}))


def effect_world(seed=42,counts=(12,6,6,0,0),*,nonpoint=False,repeat_group=False,unrelated=False,effect_law="orientation",interval_regime=None):
    rng=np.random.default_rng(seed); splits=('fit','cal','held','growfit','growcal','growheld'); width=4; map_count=10
    # Growth rows only task-a. All effect pairs have disjoint endpoints and groups.
    plan=[(s,c,i)for s,n in zip(splits,counts)for c in (CONTEXTS if s not in ('growfit','growcal','growheld') else CONTEXTS[:1])for i in range(n)]
    n=map_count+2*len(plan);entities=tuple(f'e{k:05}'for k in range(n));ids=(*entities,*(f'{side}:{i}'for side in ('left','right')for i in range(n)))
    body=KnowledgeBody(f'effect-world-{seed}',ids,{'loc':('observer','object'),'effect':('input','output')},[ParameterSpec('outcome2','float64','unit2',0.,100.)])
    x=rng.uniform(-.12,.12,(n,width));r,_=np.linalg.qr(rng.normal(size=(width,width)));y=x@r+rng.uniform(-.03,.03,width)
    u,_=np.linalg.qr(rng.normal(size=(width,width)));direction,novel=u[:,0],u[:,1]; labels=tuple(LABELS[:2]);spec=[]
    for side,coords in (('left',x),('right',y)):
        req=[]
        for i,k in enumerate(entities):
            who=f'{side}:{i}';req.append(packet(side,who))
            for g in range(2):body.write(witness(side,who,k,coords[i],f'geo:{side}:{i}:{g}',labels=labels))
        spec.append(RegionSpec(side,'scope',side,1,labels,tuple(req)))
    records={s:[]for s in splits};values={s:[]for s in splits};raw={}
    for j,(s,c,i)in enumerate(plan):
        ix=map_count+j*2; a,b=entities[ix:ix+2]; differ=y[ix]-y[ix+1]; p=float(differ@direction); z=float(differ@novel); length=float(differ@differ)
        target=.2*length+(4.5 if c=='task-a' else 2.8)*p*p
        if effect_law=='diagonal':target=float((differ*differ)@([4.,1.,.6,2.] if c=='task-a' else [1.,3.,2.,.4]))
        elif effect_law!='orientation':raise ValueError('unknown fixture law')
        if s in ('growfit','growcal','growheld'):target+=3.5*z*z
        lo=target;hi=target+.01 if nonpoint and j==0 else target
        if interval_regime=='asymmetric' and s=='fit':lo=max(0.,target-.002);hi=target+.08
        elif interval_regime=='mixed' and s=='fit':
            if i%2:lo=max(0.,target-.08);hi=target+.002
            else:lo=max(0.,target-.002);hi=target+.08
        elif interval_regime=='symmetric' and s=='fit':lo=max(0.,target-.02);hi=target+.02
        elif interval_regime in ('asymmetric','symmetric','mixed') and s=='cal':lo=max(0.,target-.001);hi=target+.001
        elif interval_regime=='broad' and s in ('fit','cal'):lo=0.;hi=1.
        for k in range(2):
            group=f'outcome:{j}:{k}' if not repeat_group or j!=1 else f'outcome:0:{k}'
            raw[s,c,i,k]=_effect_witness(c,a,b,group,lo,high=hi)
            body.write(raw[s,c,i,k])
        records[s].append((a,b,_effect_packet(c,a),c));values[s].append(target)
    atlas=extract(body,tuple(spec));lookup={p.identity:p.anchor for p in atlas.region('right').points}
    ma=align(atlas,'left','right',fit_anchors=tuple(lookup[k]for k in entities[:7]),validation_anchors=tuple(lookup[k]for k in entities[7:10]),tolerance=1e-8).candidate
    pairs={s:tuple(EffectPair(lookup[a],lookup[b],p)for a,b,p,c in rec)for s,rec in records.items()}
    contexts={s:tuple(c for a,b,p,c in rec)for s,rec in records.items()}
    return body,atlas,ma,pairs,values,contexts,raw


class WitnessedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world=effect_world(counts=(12,5,4,0,0))

    def test_readonly_exact_pair_lineage_and_current_reads(self):
        b,a,m,r,*_=self.world;before=b.dumps();s=WitnessedMetricSession.fit(b,a,m,r['fit'],r['cal'],**KW)
        row=r['held'][0];q=s.rank((row.left_anchor,),(row.right_anchor,),shares=[1.,0.]);self.assertEqual(q.results[0].status,'candidate_only');cand=q.results[0].candidates[0]
        effects={x.evidence_id for group in s.sets for x in group.receipts};pins={p for group in s.sets for x in group.receipts for p in x.pins+x.coordinate_pins}
        self.assertEqual(set(cand.metric_evidence),effects);self.assertTrue(pins<=set(cand.pins));self.assertFalse(cand.execution_permitted)
        self.assertEqual(q.hkb_calls,len(r['fit'])+len(r['cal'])+len(a.region('left').receipts)+len(a.region('right').receipts));self.assertEqual(before,b.dumps())

    def test_endpoint_and_split_leakage_refuse(self):
        b,a,m,r,*_=self.world;wrong=(replace(r['fit'][0],right_anchor=r['fit'][1].right_anchor),*r['fit'][1:])
        with self.assertRaisesRegex(ValueError,'target'):WitnessedMetricSession.fit(b,a,m,wrong,r['cal'],**KW)
        with self.assertRaisesRegex(ValueError,'leaked'):WitnessedMetricSession.fit(b,a,m,r['fit'],(r['fit'][0],*r['cal']),**KW)

    def test_nonpoint_and_reused_source_groups_refuse(self):
        for options,reason in [({'nonpoint':True},'exact'),({'repeat_group':True},'source groups')]:
            b,a,m,r,*_=effect_world(counts=(3,2,1,0,0),**options)
            with self.assertRaisesRegex(ValueError,reason):WitnessedMetricSession.fit(b,a,m,r['fit'],r['cal'],**KW)

    def test_growth_held_partition_and_old_context_exact(self):
        b,a,m,r,*_=effect_world(2017,counts=(24,10,12,24,10,0));s=WitnessedMetricSession.fit(b,a,m,r['fit'],r['cal'],**{**KW,'seed':2017})
        from ..goa_orange_geometry.reserved_orientation import ReservedOrientation
        self.assertIsInstance(s.model,ReservedOrientation)
        d,t=s.grow(0,r['growfit'],r['growcal'],seed=2017)
        self.assertTrue(d.accepted);self.assertLessEqual(t.model.active,t.model.capacity)
        old=[x for x,c in zip(r['held'],('task-a',)*12+('task-b',)*12)if c=='task-b']
        b0=s.rank(tuple(x.left_anchor for x in old),tuple(x.right_anchor for x in old),shares=[0.,1.]);b1=t.rank(tuple(x.left_anchor for x in old),tuple(x.right_anchor for x in old),shares=[0.,1.])
        for x,y in zip(b0.results,b1.results):self.assertEqual([(v.anchor,v.squared_distance)for v in x.candidates],[(v.anchor,v.squared_distance)for v in y.candidates])
        with self.assertRaises(ValueError):t.grow(0,r['growfit'],r['growcal'],seed=2017)

    def test_revoked_effect_blocks_but_unrelated_held_remains_current(self):
        b,a,m,r,*_=effect_world(counts=(12,5,4,0,0));s=WitnessedMetricSession.fit(b,a,m,r['fit'],r['cal'],**KW)
        row=r['held'][0];q=s.rank((row.left_anchor,),(row.right_anchor,),shares=[1.,0.]);held=b.read(row.packet);b.revoke(held.pins[0]);q2=s.rank((row.left_anchor,),(row.right_anchor,),shares=[1.,0.]);self.assertEqual(q,q2)
        b.revoke(s.sets[1].receipts[0].pins[0]);stale=s.rank((row.left_anchor,),(row.right_anchor,),shares=[1.,0.]);self.assertEqual(stale.results[0].status,'stale_effect_evidence');self.assertFalse(stale.results[0].candidates)

if __name__=='__main__':unittest.main()
