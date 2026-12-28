#!/usr/bin/env python3
"""Sequential native DHT episode admission with bitemporal revision retention."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.native_revision import NativeRevisionJournal,owner_sha256,append_native_revision


def run_seed(seed,families=8):
    owner=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=seed)
    h=owner.episodic;g=torch.Generator().manual_seed(seed);fixtures=[];journal=NativeRevisionJournal();writes=[];reads=[]
    for i in range(families):
        ec=torch.randn(1,32,generator=g);q=(torch.rand(64,generator=g)>.5).float();dg=h.dg_code(ec,track_usage=False)
        h.reset_ca3_sequence();h.ca3_store(q);h.ca3_store(q)
        # Distinct episode owners; all three revisions intentionally share
        # native EC/DG/CA3/context addresses per family (A->B->A in half).
        fixtures.append((ec,q,dg,(f'entity-{i}','directed_relation','scope')))
    expected={}
    def create(f,v,*,conflict=False,key_override=None):
        nonlocal journal
        ec,q,dg,key=fixtures[f];token=100+f*4+(0 if f%2==0 and v==2 else v)
        source=hashlib.sha256(f'{seed}:{f}:{v}'.encode()).hexdigest()
        version_id=f'{f}:v{v}';valid=1 if f%2 and v==2 else v
        kwargs=dict(expected_journal_sha256=journal.sha256(),expected_owner_sha256=owner_sha256(owner),semantic_key=key,
            version_id=version_id,valid_from=valid,valid_to=None,recorded_at=v+1,supersedes=None if not v or conflict else f'{f}:v{v-1}',
            ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),language_payload={'query':q,'target_ids':[token],
                'query_ca3_prediction':q,'key':key_override or version_id},chronology=dict(source_sha256=source,trajectory_id='observation',step=0,tick=v*families+f,previous_tick=None))
        journal,r=append_native_revision(owner,journal,**kwargs);expected[f,v]=(r['native_episode_id'],token)
        writes.append(dict(seed=seed,family=f,revision=v,retrospective=bool(f%2 and v==2),conflict=conflict,**r))
    def examine(f,stage,name,world,known,v):
        ec,q,dg,key=fixtures[f];rec=SimpleNamespace(**owner.verify(ec,dg=dg,ca3=q[None]));before=owner_sha256(owner)
        normal,_,base=owner.language_evidence(rec,q,[],return_diagnostics=True)
        gated,status,diag=owner.language_evidence(rec,q,[],return_diagnostics=True,research_version_route=journal.route(key,valid_at=world,known_at=known))
        if owner_sha256(owner)!=before:raise RuntimeError('version route mutated owner')
        normal_ids=sorted({r['dht_episode_id'] for r in base['episode_comparisons'] if r['status']=='positive'})
        gated_ids=sorted({r['dht_episode_id'] for r in diag['episode_comparisons'] if r['status']=='positive'})
        eid,token=(None,None) if v is None else expected[f,v]
        if not set(gated_ids)<=set(normal_ids) or any(t not in normal or gated[t]!=normal[t] for t in gated):raise RuntimeError('route injected evidence')
        if (v is None and (gated or gated_ids)) or (v is not None and any(i!=eid for i in gated_ids)):raise RuntimeError('wrong version leaked')
        reads.append(dict(seed=seed,family=f,stage=stage,query=name,valid_at=world,known_at=known,expected_version=v,
            expected_native_id=eid,expected_token=token,recalled_ids=list(rec.recalled_episode_ids),baseline_positive_ids=normal_ids,
            gated_positive_ids=gated_ids,baseline_expected_available=eid in normal_ids if eid is not None else False,
            gated_expected=bool(eid is not None and gated_ids==[eid] and set(gated)=={token}),
            baseline_unique=bool(eid is not None and normal_ids==[eid] and set(normal)=={token}),
            gate_status=diag['research_version_route']['status'],gated_tokens=sorted(gated),unknown_or_conflict_empty=bool(v is None and not gated),
            baseline_other_positive=len([i for i in normal_ids if i!=eid]),gated_other_positive=len([i for i in gated_ids if i!=eid])))
    for v in range(3):
        for f in range(families):create(f,v)
        for f in range(families):
            examine(f,v,'current',3,v+1,v)
            examine(f,v,'historical_valid',0,v+1,0)
            examine(f,v,'known_before_latest',3,v,None if v==0 else v-1)
            examine(f,v,'retroactive_world1',1,v+1,2 if v==2 and f%2 else min(v,1))
            examine(f,v,'never_known',3,0,None)
    for f in range(families):
        assert len({h.vsa_dht.episode_slot_codes[expected[f,v][0]] for v in range(3)})==1
    create(0,3,conflict=True)
    examine(0,3,'contested',3,4,None)
    # Capacity checks refuse a new version while retaining exact old/current
    # resident owner state. Use an actual existing native payload to test.
    ec,q,dg,key=fixtures[1];old_cap=h.max_episodes;h.max_episodes=len(h.episodes);before=owner_sha256(owner)
    try:
        append_native_revision(owner,journal,expected_journal_sha256=journal.sha256(),expected_owner_sha256=before,
            semantic_key=key,version_id='capacity-test',valid_from=4,valid_to=None,recorded_at=5,supersedes='1:v2',
            ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),language_payload={'query':q,'target_ids':[500],'key':'capacity-test'},
            chronology=dict(source_sha256='f'*64,trajectory_id='capacity',step=0,tick=999,previous_tick=None))
    except ValueError as exc:
        if 'capacity' not in str(exc) or owner_sha256(owner)!=before:raise
    else:raise RuntimeError('capacity admission unexpectedly succeeded')
    h.max_episodes=old_cap;journal.validate_owner(owner)
    return dict(seed=seed,writes=writes,reads=reads,manifest=journal.state_dict(),manifest_sha256=journal.sha256(),
                final_residents=len(h.episodes),capacity_abstained=True,release_permitted=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[179,181,191,193,197]);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('unique seeds required')
    torch.set_num_threads(1);results=[]
    for seed in a.seeds:
        r=run_seed(seed);results.append(r);print(seed,'native writes',len(r['writes']),'reads',len(r['reads']),flush=True)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name in ('writes','reads'):
        rows=[row for r in results for row in r[name]]
        with (a.output_dir/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    summary=[]
    for r in results:
        rows=r['reads'];known=[x for x in rows if x['expected_version'] is not None];unknown=[x for x in rows if x['expected_version'] is None]
        summary.append({**{k:v for k,v in r.items() if k not in ('reads','writes')},'writes':len(r['writes']),'queries':len(rows),
            'known':len(known),'expected_available':sum(x['baseline_expected_available'] for x in known),
            'baseline_unique':sum(x['baseline_unique'] for x in known),'gated_expected':sum(x['gated_expected'] for x in known),
            'unknown_contested':len(unknown),'unknown_contested_empty':sum(x['unknown_or_conflict_empty'] for x in unknown),
            'baseline_other_positive':sum(x['baseline_other_positive'] for x in rows),'gated_other_positive':sum(x['gated_other_positive'] for x in rows)})
    (a.output_dir/'summary.json').write_text(json.dumps(dict(schema='ziwago.research.native_revision.v1',seeds=a.seeds,results=summary,release_permitted=False),indent=2,allow_nan=False)+'\n')
    return 0
if __name__=='__main__':raise SystemExit(main())
