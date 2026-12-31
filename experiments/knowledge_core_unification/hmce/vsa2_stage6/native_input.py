"""Actual Wave16 CPU input experiment, no physical ticks in this runner."""
import argparse,json,random
import numpy as np
import torch
from pathlib import Path
from hashlib import sha256
from collections import Counter
from dataclasses import replace
from ...hkb.lattice import Field
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from .corpus import rows,fresh_rows,Row,ITEMS,FIELDS
from .polysemy import Memory,Witness,observe,MODES,raw,Alternative,read_alternatives
from .geometry import run as geometry
def assessments(rows,raws):
    rr=list(zip(rows,raws));out={}
    for split in ('held','held_unknown','fresh','fresh_unknown'):
        r=[(i,q) for i,q in rr if i.split==split]
        ok=sum(q.sense is not None and q.sense==i.sense for i,q in r)
        a=sum(q.sense is not None for i,q in r)
        out[split]=dict(n=len(r),accepted=a,correct=ok,wrong=a-ok,refused=len(r)-a)
    return out
def read_all(m,observations):
    return [m.read(s,expected_pin=m.pin,expected_source_pin=s.pin) for r,s in observations]
def summary(q):return dict(status=q.status,sense=q.sense,field=None if q.field is None else q.field.rows,distance=q.distance,margin=q.margin)
def run(seed,fp,confirmation=True):
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    core=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        assert set(core._id_to_token_raw)==set(range(50257))
        start=clocks(core);data=[];events=tokens=0
        for r in rows()+(fresh_rows() if confirmation else ()):
            s,e=observe(core,r);data.append((r,s));events+=e;tokens+=len(s.ids)
            fp.write(json.dumps(dict(seed=seed,track='source_observation',group=r.group,split=r.split,sense=r.sense,predicate=r.predicate,source_pin=s.pin,codec_events=e,annotation=None if r.annotation is None else r.annotation.rows,source=s.wire()),allow_nan=False)+'\n')
        bykey={k:{s.key for r,s in data if r.predicate==k} for k in ITEMS}
        assert all(len(v)==1 for v in bykey.values()) and len({next(iter(v)) for v in bykey.values()})==len(ITEMS)
        ws=[Witness(r.group,s,'fit' if r.split=='fit' else 'cal',r.sense,r.annotation) for r,s in data if r.split in ('fit','cal','cal_unknown')]
        held=[(r,s) for r,s in data if r.split.startswith(('held','fresh'))];hr=[r for r,s in held]
        arms={}
        for mode in MODES:
            for policy,adaptive in (("global",False),("global",True),("local-contrast",False),("local-contrast",True)) if confirmation else (("global",False),("global",True)):
                old=Memory(mode,adaptive,policy=policy);m=old.update(ws,expected_pin=old.pin);q=read_all(m,held);name=mode+(("-local-contrast" if adaptive else "-local-contrast-single") if policy=="local-contrast" else ("-adaptive" if adaptive else "-single"))
                a=assessments(hr,q)
                for (r,s),p in zip(held,q):
                    fp.write(json.dumps(dict(seed=seed,track='sense',arm=name,group=r.group,predicate=r.predicate,expected=r.sense,source_pin=s.pin,source_bpe=s.key,**summary(p)),allow_nan=False)+'\n')
                controls=dict(centers=sum(sum(len(z.centers) for z in c.regions) for c in m.charts.values()),
                    qualified=sum(len(c.qualified) for c in m.charts.values()),adapted_words=sum(c.topology==2 for c in m.charts.values()),
                    raw_correct=sum((m.charts[s.key].score(s,mode) if policy=="local-contrast" else raw(m.charts[s.key].regions,s,mode))[0]==r.sense for r,s in held if r.sense is not None),
                    axis_coverage=len({i for c in m.charts.values() for z in c.regions if z.sense in c.qualified for i,l,p in z.field.rows}))
                arms[name]=dict(results=a,**controls,charts={str(k):dict(pin=v.pin,radius=v.radius,margin=v.margin,qualified=v.qualified,topology=v.topology,cal_correct=v.cal_correct) for k,v in m.charts.items()})
                print(seed,name,a,controls,flush=True)
        mode='hybrid';m0=Memory(mode,True,policy='local-contrast' if confirmation else 'global');m=m0.update(ws,expected_pin=m0.pin)
        # Controlled new-sense acquisition; the two third senses are entirely
        # absent from initial fit/cal. Exact same input receipt before/after.
        acquire=[w for w in ws if w.group.startswith(('charge:financial:','draw:attract:'))]
        before=m0.update([w for w in ws if w.pin not in {z.pin for z in acquire}],expected_pin=m0.pin)
        new=before.update(acquire,expected_pin=before.pin)
        a,b=read_all(before,held),read_all(new,held)
        newidx=[i for i,(r,s) in enumerate(held) if (r.predicate,r.sense) in (('charge','financial'),('draw','attract'))]
        affected={w.source.key for w in acquire}
        protect=[i for i,(r,s) in enumerate(held) if s.key not in affected]
        assert before.theta==new.theta and all(before.charts[k] is new.charts[k] for k in before.charts if k not in affected)
        assert all(summary(a[i])==summary(b[i]) for i in protect)
        revoked=new.update(revoke=tuple(w.pin for w in acquire),expected_pin=new.pin)
        assert [summary(x) for x in read_all(revoked,held)]==[summary(x) for x in a]
        # True contradictory typed evidence, not merely a different context.
        row=Row('conflict-electic','fit','charge','electric','Engineers charge the battery at the bench.',Field(((10,63,(0.,0.,1.)),)))
        src,ev=observe(core,row);events+=ev;tokens+=len(src.ids)
        fp.write(json.dumps(dict(seed=seed,track='source_observation',group=row.group,split=row.split,sense=row.sense,predicate=row.predicate,source_pin=src.pin,codec_events=ev,annotation=row.annotation.rows,source=src.wire()),allow_nan=False)+'\n')
        bad=Witness(row.group,src,'fit',row.sense,row.annotation)
        conflict=new.update((bad,),expected_pin=new.pin)
        assert 'electric' not in {r.sense for r in conflict.charts[src.key].regions}
        assert all(conflict.charts[k] is new.charts[k] for k in new.charts if k!=src.key)
        fixed=conflict.update(revoke=(bad.pin,),expected_pin=conflict.pin)
        assert [summary(x) for x in read_all(fixed,held)]==[summary(x) for x in b]
        reopened=Memory.restore(fixed.snapshot(),expected_pin=fixed.pin)
        assert reopened.pin==fixed.pin and [summary(x) for x in read_all(reopened,held)]==[summary(x) for x in b]
        stale=False
        try:new.update((bad,),expected_pin=before.pin)
        except ValueError:stale=True
        assert stale
        assert new.read(held[0][1],expected_pin=before.pin,expected_source_pin=held[0][1].pin).sense is None
        for i,(r,s) in enumerate(held):
            fp.write(json.dumps(dict(seed=seed,track='lifecycle',group=r.group,expected=r.sense,source_pin=s.pin,before=summary(a[i]),after=summary(b[i]),revoked=summary(read_all(revoked,[held[i]])[0])),allow_nan=False)+'\n')
        lifecycle=dict(acquisition_witnesses=len(acquire),new_held=len(newidx),
            new_before_correct=sum(a[i].sense==hr[i].sense for i in newidx),new_after_correct=sum(b[i].sense==hr[i].sense for i in newidx),
            new_before_wrong=sum(a[i].sense is not None and a[i].sense!=hr[i].sense for i in newidx),
            new_after_wrong=sum(b[i].sense is not None and b[i].sense!=hr[i].sense for i in newidx),
            protected_exact=len(protect),theta_unchanged=True,local_conflict=True,exact_revoke=True,cold_reopen=True,stale_denied=True,
            full_journal_bytes=len(fixed.snapshot()),before_pin=before.pin,after_pin=new.pin)
        print(seed,'lifecycle',lifecycle,flush=True)
        alternatives=[]
        for word,first,second in (('charge','electric','legal'),('draw','art','pull'),('file','archive','abrasion')):
            q=[next(s for r,s in held if r.group==f'{word}:{sense}:held:0') for sense in (first,second)]
            pair=tuple(Alternative(f'branch-{i}',mass,src,src.pin) for i,(src,mass) in enumerate(zip(q,(.35,.65))))
            result=read_alternatives(new,pair,expected_pin=new.pin)
            alternatives.append(dict(predicate=word,status=result['status'],masses=[a[1] for a in result['rows']],
                senses=[a[2].sense for a in result['rows']],expected=[first,second],execution_permitted=result['execution_permitted']))
            # One invalid source must invalidate the entire alternative set.
            assert read_alternatives(new,(pair[0],replace(pair[1],expected_source_pin='a'*64)),expected_pin=new.pin)['status']=='alternative_refused'
        acq=bridge=scoped=None
        if confirmation:
            from .hkb_bridge import owner_for,content
            owner,acq=owner_for(ws)
            print(seed,'shared acquisition',acq['status'],flush=True)
            bridge=content(owner,held,new,fp,seed)
            print(seed,'HKB',bridge,flush=True)
            from .scoped_hkb import run as scoped_run
            scoped=scoped_run(core,data,seed,fp)
            tokens+=scoped['tokens'];events+=scoped['codec_events']
            print(seed,'scoped charts',{k:(v['acquisition']['status'],v['held_status']) for k,v in scoped['arms'].items()},flush=True)
        assert clocks(core)==start
        return dict(seed=seed,base='635879821aae99caf09a74582ff2cbde66fcccaf',runtime=runtime_package_sha256(ROOT),
                    device='CPU',torch=torch.__version__,geometry=geometry(seed),source_clauses=len(data)+1+(scoped["additional_clauses"] if scoped else 0),tokens=tokens,codec_events=events,
                    clock_before=start,clock_after=clocks(core),arms=arms,lifecycle=lifecycle,shared_acquisition=acq,hkb_bridge=bridge,alternatives=alternatives,scoped_shared=scoped,
                    _private=(ws,held,m))
    finally:core.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));p.add_argument('--initial',action='store_true');a=p.parse_args()
    out=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            r=run(seed,f,confirmation=not a.initial);r.pop('_private');out.append(r);f.flush();a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
