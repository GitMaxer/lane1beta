"""Load exact current Stream B pin into an isolated temporary module tree.
Actual HKB v1 alternatives consumer, Atlas write/revision and M counterfactual.
No merge into this workstream. Source IDs, levels and directions are authored.
"""
import contextlib,subprocess,tempfile,json,sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from .joint import HKB_PIN,JointMemory,Basis
from .concepts import Interpretation,Hypothesis,to_hkb_packet
from .corpus import paired_scenes
from ..vsa2_stage3.corpus import TRIADS
from ..vsa2_stage3.distributed import hashparts
import experiments.knowledge_core_unification as parent

@contextlib.contextmanager
def load_hkb():
    base='experiments/knowledge_core_unification/hkb/'
    files=('__init__.py','body.py','contract.py','geometry.py','conditional.py','lattice.py','spatial.py','example.py','spatial_example.py',
           'query.json','alternatives.py','relations.py','relation_learning.py','relation_flow.py')
    with tempfile.TemporaryDirectory(prefix='hmce2-s4-hkb-') as tmp:
        d=Path(tmp)/'hkb';d.mkdir()
        for f in files:(d/f).write_bytes(subprocess.check_output(['git','show',HKB_PIN+':'+base+f]))
        prefix=parent.__name__+'.hkb'
        if any(n==prefix or n.startswith(prefix+'.') for n in sys.modules):
            raise RuntimeError('preloaded HKB not allowed for pinned test')
        prior=parent.__path__;parent.__path__=[tmp]+list(prior)
        try:yield
        finally:
            parent.__path__=prior
            for n in tuple(sys.modules):
                if n==prefix or n.startswith(prefix+'.'):del sys.modules[n]
            if hasattr(parent,'hkb'):delattr(parent,'hkb')

def reference(branches,expected):
    out=[]
    for b,y in zip(branches,expected):
        cells=tuple((axis,TRIADS[state],s.level,s.participant,hashparts(s.text)) for s,(axis,state) in zip(b.spans,y))
        out.append(Hypothesis(b.name,b.mass,cells,(),'proposed'))
    return Interpretation(tuple(out),'controlled_reference','reference')
def inputs(context,shift,revision=0):
    from ...hkb.spatial_example import observation
    from ...hkb.contract import encode,decode
    from itertools import product
    rows=[]
    for k,(x,y) in enumerate(product(range(3),repeat=2)):
        if (x,y)==(2,1):continue
        for partition,groups in [('fit',('first','second')),('validate',('third','fourth'))]:
            for group in groups:
                o=decode(observation(x,y,group,7*k,revision=revision,shift=shift,partition=partition))
                o['source']=context+'-'+o['source'];o['event']=context+'-'+o['event'];o['context']=context
                rows.append(encode(o))
    return rows

def empty_query(context='morning'):
    from ...hkb.example import packet
    from ...hkb.contract import SPATIAL_QUERY
    return packet('held',context=context,version=SPATIAL_QUERY,levels={},micro={})

def expected_dist(expected,shift):
    # Independently declared fixture law, only evaluation.
    out=np.zeros(3)
    for branch in expected:
        x,y=(state for _,state in branch);out[(x-y+shift)%3]+=1/len(expected)
    return out

def correct(read,expected):
    return all('goal' in read[k] and np.max(abs(np.asarray(read[k]['goal'])-expected))<2e-5 for k in ('hmce_inferred','hkb_inferred'))

def run(seed,proposed):
    from ...hkb.example import new_body
    from ...hkb.contract import decode,encode
    j=JointMemory(new_body(),Basis.create(seed));assert j.transact(inputs('morning',0)+inputs('evening',0))
    theta=j.basis.pin;before=j.pin;raw={}
    pairs=list(paired_scenes())
    for name,b,exp in pairs:
        q=to_hkb_packet(reference(b,exp),empty_query())
        raw[name]=(q,exp)
    # exact source packet same query before and after independent acquisition.
    before_reads={n:j.read(q) for n,(q,e) in raw.items()}
    uncertain=decode(raw['novel'][0]);uncertain['uncertain']=True
    refused_uncertain=not j.read(encode(uncertain))['hmce_inferred']
    ungrounded=decode(raw['novel'][0]);ungrounded['orientations'][0]['identity']='not-registered'
    refused_ungrounded=not j.read(encode(ungrounded))['hmce_inferred']
    protected=to_hkb_packet(reference(pairs[2][1],pairs[2][2]),empty_query('evening'))
    keep=j.read(protected)
    native={};native_packets={}
    for name,b,e in pairs:
        i=proposed[name]
        if not i.complete:
            native[name]=dict(status='withheld_incomplete_producer',correct=False)
            continue
        try:q=to_hkb_packet(i,empty_query())
        except ValueError:
            native[name]=dict(status='withheld_wire',correct=False);continue
        native_packets[name]=(q,e)
        read=j.read(q)
        native[name]=dict(status='inferred' if read['hmce_inferred'] and read['hkb_inferred'] else 'withheld',
                          correct=correct(read,expected_dist(e,0)),hmce=read['hmce_inferred'],hkb=read['hkb_inferred'],
                          factual_unknown=all(f['status']=='unknown' for f in read['facts']),packet_sha=hashparts(q))
    # No self-confirmation. Invalid origin is atomically denied by real HKB.
    bad=decode(inputs('morning',1,1)[0]);bad['origin']='prediction'
    self_denied=not j.transact([encode(bad)]) and j.pin==before
    j.readonly=True;readonly_denied=not j.transact(inputs('morning',1,1)) and j.pin==before;j.readonly=False
    assert j.transact(inputs('morning',1,1));after_reads={n:j.read(q) for n,(q,e) in raw.items()}
    keep2=j.read(protected)
    for name,(q,e) in native_packets.items():
        read=j.read(q)
        native[name]['after_correct']=correct(read,expected_dist(e,1))
        native[name]['after_hmce']=read['hmce_inferred'];native[name]['after_hkb']=read['hkb_inferred']
        native[name]['after_factual_unknown']=all(f['status']=='unknown' for f in read['facts'])
        native[name]['same_packet_sha']=hashparts(q)==native[name]['packet_sha']
    # Identical marginals are not the same interpretation. Flatten both
    # branches into their soft means. Unknown dependence forbids the product.
    flat=decode(raw['same'][0]);alt=flat['alternatives'][0];alt['mass']=1.;alt['id']='collapsed';alt['micro']={n:[.5,.5,0.] for n in alt['micro']};flat['alternatives']=[alt]
    unresolved=j.read(encode(flat))
    marginal_refused=not unresolved['hmce_inferred'] and not unresolved['hkb_inferred']
    alt['dependence']='independent';indep=j.read(encode(flat))
    independent_correct=correct(indep,np.array([.25,.5,.25]))

    new_correct={n:correct(after_reads[n],expected_dist(e,1)) for n,(q,e) in raw.items()}
    old_correct={n:correct(before_reads[n],expected_dist(e,0)) for n,(q,e) in raw.items()}
    actual_change=all(np.max(abs(np.asarray(before_reads[n]['hmce_inferred'].get('goal',[0,0,0]))-np.asarray(after_reads[n]['hmce_inferred'].get('goal',[0,0,0]))))>.4 for n in raw)
    # Contradict one actual witnessed event; HMCE refuses chart, HKB retains
    # authority and may derive other rules from remaining nonconflicting events.
    conflict=decode(inputs('morning',0,1)[0]);conflict['source']='conflict-new';conflict['revision']=0;conflict['group']='third-conflict'
    assert j.transact([encode(conflict)])
    conflicted=j.read(raw['novel'][0]);blocked=conflicted['hmce_status']=='withheld'
    assert j.transact(revokes=(j.active['conflict-new'][1],))
    restored=correct(j.read(raw['novel'][0]),expected_dist(raw['novel'][1],1))
    # A -> B -> A by source revisions, protected evening unchanged.
    assert j.transact(inputs('morning',0,2));returned=correct(j.read(raw['novel'][0]),expected_dist(raw['novel'][1],0))
    # All morning evidence withdrawn; no inferred HMCE or HKB relation.
    receipts=tuple(v[1] for v in j.active.values() if decode(v[0])['context']=='morning')
    assert j.transact(revokes=receipts);gone=j.read(raw['novel'][0])
    return dict(seed=seed,hkb_pin=HKB_PIN,theta_unchanged=j.basis.pin==theta,memory_changed=j.pin!=before,
        reference_before=old_correct,reference_after=new_correct,native_producer=native,actual_content_change=actual_change,
        unknown_marginal_dependency_refused=marginal_refused,independent_soft_correct=independent_correct,
        ungrounded_refused=refused_ungrounded,uncertain_refused=refused_uncertain,
        protected_exact=keep['hmce_inferred']==keep2['hmce_inferred'] and keep['hkb_inferred']==keep2['hkb_inferred'],
        no_factual_promotion=all(f['status']=='unknown' for v in list(before_reads.values())+list(after_reads.values()) for f in v['facts']),
        self_denied=self_denied,readonly_denied=readonly_denied,conflict_refused=blocked,conflict_revoke_restored=restored,
        returned_A=returned,revoked_unknown=not gone['hmce_inferred'] and not gone['hkb_inferred'],bytes=j.bytes(),
        reference_values={n:dict(before=before_reads[n]['hmce_inferred'],after=after_reads[n]['hmce_inferred'],hkb=after_reads[n]['hkb_inferred']) for n in raw},
        note='Actual pinned HKB + independent unitary binding state; fixture modular law controlled, two axes, no free-language or neural claim.')

def multi_inputs(shift,revision=0):
    from ...hkb.example import witness,vertex
    from ...hkb.contract import SPATIAL_EVENT
    from itertools import product
    rows=[]
    for x,y,z in product(range(3),repeat=3):
        if (x,y,z) in ((2,1,2),(1,2,0),(0,0,1)):continue
        for p,groups in [('fit',('first','second')),('validate',('third','fourth'))]:
            for g in groups:
                event=f'three-{p}-{x}-{y}-{z}'
                rows.append(witness(event+'-'+g,g,event=event,context='triadic',revision=revision,
                    version=SPATIAL_EVENT,partition=p,before={'agent':vertex(x),'metaphor':vertex(y),'current':vertex(z)},
                    before_levels={'agent':30,'metaphor':12,'current':22},
                    after={'goal':vertex((x-y+shift)%3),'warning':vertex((y+z)%3)},after_levels={'goal':33,'warning':41}))
    return rows

def multi_expected(expected,shift):
    g=np.zeros(3);w=np.zeros(3)
    for b in expected:
        x,y,z=(s for _,s in b);g[(x-y+shift)%3]+=1/len(expected);w[(y+z)%3]+=1/len(expected)
    return dict(goal=g,warning=w)

def multi_correct(read,expect):
    return all(f in read[lane] and np.max(abs(np.asarray(read[lane][f])-v))<2e-5 for lane in ('hmce_inferred','hkb_inferred') for f,v in expect.items())

def run_multi(seed,proposed):
    from ...hkb.example import new_body
    from .corpus import multi_scenes
    j=JointMemory(new_body(),Basis.create(seed,512));assert j.transact(multi_inputs(0))
    before=j.pin;theta=j.basis.pin;reference_rows={};actual={}
    for name,b,e in multi_scenes():
        q=to_hkb_packet(reference(b,e),empty_query('triadic'));reference_rows[name]=(q,e,j.read(q))
        if proposed[name].complete:
            q=to_hkb_packet(proposed[name],empty_query('triadic'));actual[name]=(q,e,j.read(q))
    assert j.transact(multi_inputs(1,1))
    out={}
    for name,(q,e,old) in reference_rows.items():
        new=j.read(q)
        row=dict(reference_before=multi_correct(old,multi_expected(e,0)),reference_after=multi_correct(new,multi_expected(e,1)),
            protected_warning=all('warning' in old[k] and 'warning' in new[k] and np.max(abs(np.asarray(old[k]['warning'])-new[k]['warning']))<2e-5 for k in ('hmce_inferred','hkb_inferred')),
            reference_before_values=old['hmce_inferred'],reference_after_values=new['hmce_inferred'])
        if name in actual:
            q,e,old=actual[name];new=j.read(q)
            row.update(native_complete=True,native_before=multi_correct(old,multi_expected(e,0)),
                       native_after=multi_correct(new,multi_expected(e,1)),native_packet_pin=hashparts(q),
                       native_facts_unknown=all(f['status']=='unknown' for r in (old,new) for f in r['facts']))
        else:row.update(native_complete=False,native_before=False,native_after=False)
        out[name]=row
    return dict(seed=seed,width_real=512,theta_unchanged=j.basis.pin==theta,memory_changed=j.pin!=before,results=out,bytes=j.bytes())
