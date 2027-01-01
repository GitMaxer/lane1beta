"""Archived nominal geometry proposal coverage. Only actual stock route labels."""
import argparse,json,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import search,make_signature,key
from experiments.knowledge_core_unification.yellow.y597.archive import cal
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,label
from experiments.knowledge_core_unification.yellow.y598.score import SEEDS,LOCK
from experiments.knowledge_core_unification.yellow.y601.rank import rank,oracle,metric,update
POLICIES=('uniform','empirical','markov','gibbs','frozen','original','minimum_mass','oracle')

def geometry(directory,seed):
    d=json.loads((directory/f'{seed}.json').read_text());a=json.loads((directory/f'{seed}.audit.json').read_text());assert hashlib.sha256((directory/f'{seed}.json').read_bytes()).hexdigest()==a['raw_sha'] and d['status']=='complete'
    w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);name=sorted(w.states)[1];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert q.packet.h_sha==d['h_sha'] and q.packet.source_pin==d['source_pin']
    tt=[tree(t) for t in d['trees']];entries=tuple(valid(t) for t in tt);caps=tuple(map(len,entries));g=choose(q.packet.h()>0,caps,safety(d['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.);assert eq(d['geometry'],__import__('dataclasses').asdict(g)) and eq(d['plan'],__import__('dataclasses').asdict(p))
    h=q.packet.h();seen=np.zeros(h.shape,bool);req=(int(np.flatnonzero((h>0).any(1))[0]),);safe=(True,)*4;out=[];statuses=[]
    for z in range(4):
        if caps[z]<max(3,int((h[req[0]]>0).sum())):statuses.append('capacity_refusal');continue
        cur=tuple(req if i==z else () for i in range(4));sig=make_signature(h,h>0,cur,entries,p.scale)
        if sig is None:statuses.append('represented_refusal');continue
        r=search(h,seen,entries,safe,(z,),p.scale,unpair(p.budget),64,req,sig,explicit=True)
        region=[x for x in r['region'] if x['current_signature']==sig] if r['complete'] else [];statuses.append(r['status'])
        if not region or not region[0]['feasible_frontier']:continue
        best=min(region[0]['feasible_frontier'],key=key);out.append(dict(zone=z,current_mass_units=best['current_mass_units'],full_mass_units=best['mass_units'],lower_ticks=best['forced_lower_ticks'],candidate_sha=best['sha'],search_sha=r['sha']))
    assert q.validate(m).h_sha==d['h_sha'];return out,g.facet_zone[req[0]],statuses,a['observation_sha']

def evaluate(cal_dir,fresh,lock):
    c,w,base=cal(cal_dir);assert digest(c)==digest(lock) and c['seal']==LOCK;out=dict(cal_seal=LOCK,owners=[],pooled={k:metric() for k in POLICIES},additional_ticks=0,physical_authority=False,actual_source_acquisition=False)
    for seed in SEEDS:
        cand,orig,status,sha=geometry(fresh,seed);raw=(fresh/f'{seed}.natural.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==sha;h=History();model=Gibbs(.3,1.,w);fixed=Gibbs(.3,1.,w);emp=Counts('empirical',base[0]);mark=Counts('markov',base[1]);tot={k:metric() for k in POLICIES}
        for line in raw.splitlines():
            r=json.loads(line);pre=r['pre'];x=h.features(pre);p=model.predict(x);p0=fixed.predict(x);e=emp.predict(h);m=mark.predict(h);safe=safety(dict(tick=pre['tick'],phase=pre['phase'],atp=pre['atp'],ado=pre['ado'],global_ado=pre['global_ado']));eligible=[c for c in cand if safe[c['zone']]]
            # Rank BEFORE observing current active label; no source/label input.
            picks={k:rank(v,cand,safe) for k,v in [('uniform',np.ones(6)/6),('empirical',e),('markov',m),('gibbs',p),('frozen',p0)]}
            picks['original']=next((c for c in eligible if c['zone']==orig),None);picks['minimum_mass']=min(eligible,key=lambda c:(c['current_mass_units'],c['zone']),default=None)
            active=r['frame']['active'];y=label(active);picks['oracle']=oracle(eligible,active)
            for k,c0 in picks.items():update(tot[k],c0,active);update(out['pooled'][k],c0,active)
            model.advance(x,p,y);emp.advance(h,y);mark.advance(h,y);h.advance(y)
        out['owners'].append(dict(seed=seed,archive_sha=sha,candidates=cand,original_zone=orig,nominal_search_status=status,policies=tot))
    return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cal',type=Path);p.add_argument('fresh',type=Path);p.add_argument('lock',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=evaluate(a.cal,a.fresh,json.loads(a.lock.read_text()));a.out.write_text(json.dumps(d,indent=2));print(d['pooled'])
