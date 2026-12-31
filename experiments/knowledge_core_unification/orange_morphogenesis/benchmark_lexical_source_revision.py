"""M354 actual lexical source acquisition/revision under unchanged native64.
Controlled membership subsets of actual OEWN records, no new inferred
word/sense labels. Existing lexical context and typed M remain fixed.
Atomic late-stage fault, exact current/full-inventory member comparator.
"""
import argparse,json,random,time
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import numpy as np
import torch
from .flat_lexical_path_fixture import source_data,prepare,input_weights
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL
from .benchmark_corpus_hdc_geometry import WIKI_SHA,WIKI_URL
def run(core,seed,data):
    vocab,fit,support,weights,ids,graph,sources,records,membership=data;full,key,keys,fixed=prepare(core,seed,data,transactional_index=True,advanced_paths=True);a=full.lexical;lp=a.pin();p=full.paths.pin();rng=np.random.default_rng(seed+354000);chosen=[];used=set()
    candidates=[r for r in records if len(r.members)>=2]
    for j in rng.permutation(len(candidates)):
        r=candidates[j]
        if used.intersection(r.members):continue
        support_rows=[]
        for i in r.members:
            c=key(vocab[i]);q=a.query(c,(),expected_pin=lp)
            if q is not None and q.membership_receipt is not None and q.lexical_receipt.row==i and any(v[0]==r.synset for v in q.hypotheses):support_rows.append((i,c))
        if len(support_rows)<2:continue
        chosen.append((r,support_rows[:2]));used.update(r.members)
        if len(chosen)>=6:break
    if len(chosen)<6:return dict(seed=seed,qualified=False,cases=len(chosen))
    control=next(i for i,s in sorted(membership.items()) if i not in used and len(s)==1 and (q:=a.query(key(vocab[i]),(),expected_pin=lp)) is not None and q.membership_receipt is not None)
    cc=key(vocab[control]);withheld={r.synset for r,_ in chosen};o=LexicalSenseAuthority(a.base,a.composer,a.atlas,[r for r in records if r.synset not in withheld],key);auth=LexicalPathAuthority(o,full.paths);f=LexicalHierarchyField(auth);g=LexicalHierarchyField(full);q=o.pin();clock=int(core.chemistry.tick);results=[]
    def members(x):return set() if x is None else {v[0] for v in x.hypotheses}
    for r,rows in chosen:
        (i,c),(j,d)=rows;old=[o.query(v,(),expected_pin=q) for v in (c,d)];control0=o.query(cc,(),expected_pin=q);fullq=[a.query(v,(),expected_pin=lp) for v in (c,d)];assert r.synset not in members(old[0]) and r.synset not in members(old[1])
        raw=sha256(repr(('controlled-membership-subset-v1',r.raw_pin,r.synset,(i,))).encode()).hexdigest();partial=SenseRecord.observe(r.synset,raw,[i],r.gloss_words)
        before_state=(q,dict(o._records),dict(o._compiled),dict(o._decoded))
        with patch.object(LexicalSenseAuthority,'_pin_for',side_effect=RuntimeError('injected final digest fault')):
            try:o.admit_source(partial,expected_pin=q)
            except RuntimeError:pass
            else:raise AssertionError('late fault must abort')
        assert o.pin()==before_state[0] and o._records==before_state[1] and o._compiled==before_state[2] and o._decoded==before_state[3]
        t=time.perf_counter();q1=o.admit_source(partial,expected_pin=q);admit_seconds=time.perf_counter()-t
        x1=[o.query(v,(),expected_pin=q1) for v in (c,d)];assert r.synset in members(x1[0]) and r.synset not in members(x1[1]);assert o.query(c,(),expected_pin=q) is None
        h0=f.read(d,(),expected_lexical=q1,expected_paths=p,width=256,mode='multi')
        t=time.perf_counter();q2=o.replace_source(r,expected_pin=q1,expected_source=partial.digest());replace_seconds=time.perf_counter()-t
        x2=[o.query(v,(),expected_pin=q2) for v in (c,d)];assert all(members(x)==members(y) and x.hypotheses==y.hypotheses and x.membership_receipt==y.membership_receipt for x,y in zip(x2,fullq))
        h1=f.read(d,(),expected_lexical=q2,expected_paths=p,width=256,mode='multi');href=g.read(d,(),expected_lexical=lp,expected_paths=p,width=256,mode='multi')
        field_exact=(h1 is None and href is None) or (h1 is not None and href is not None and h1.field_pin==href.field_pin and np.array_equal(h1.field,href.field));assert field_exact
        changed=(h0 is None)!=(h1 is None) or (h0 is not None and h1 is not None and not np.array_equal(h0.field,h1.field))
        control1=o.query(cc,(),expected_pin=q2);assert control0.hypotheses==control1.hypotheses and control0.membership_receipt==control1.membership_receipt
        try:o.replace_source(partial,expected_pin=q2,expected_source=r.digest())
        except ValueError:pass
        else:raise AssertionError('source replay accepted')
        assert o.query(d,(),expected_pin=q1) is None
        results.append(dict(admitted_observed=True,revision_exact_memberships=2,field_exact=field_exact,revision_field_changed=changed,unrelated_witness_exact=True,late_fault_unchanged=True,stale_rejections=3,admit_seconds=admit_seconds,replace_seconds=replace_seconds));q=q2;print(seed,len(results),results[-1],flush=True)
    assert input_weights(core)==fixed and int(core.chemistry.tick)==clock
    return dict(seed=seed,qualified=True,cases=results,lexical_records=len(records),clock_unchanged=True)
if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);data=source_data(a.assets);panels=[]
    for seed in (354101,354111,354121):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:x=run(core,seed,data);panels.append(x);print(seed,x,flush=True)
        finally:core.close()
        report=dict(scope='observed lexical record admission and membership snapshot revision on fixed native64 cues and current corpus, exact fresh full-inventory comparison, no autonomous inference or physiology ticks',sources=[OEWN_URL,WIKI_URL],oewn_sha=OEWN_SHA,wiki_sha=WIKI_SHA,panels=panels,complete=len(panels)==3);t=a.out.with_suffix('.tmp');t.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');t.replace(a.out)
