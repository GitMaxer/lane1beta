#!/usr/bin/env python3
"""V.20 heldout next-feature learning; separate observed-native verification."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.dual_hippocampus import DualHippocampus
from ziwago.research.native_revision import NativeRevisionJournal,owner_sha256,append_native_revision
from ziwago.research.successor_map import fit_successor_map,predict_successor,verify_successor

ARMS=('nearest','ridge','signed_coordinate')


def fixture(seed,regime,train=20,test=8,*,fit_count=None):
    if regime not in ('permutation','xor','degree3','mixed','switch','noisy_fit','noisy_all','reserve_switch','majority'):
        raise ValueError('unknown successor fixture regime')
    if regime in ('noisy_fit','noisy_all','reserve_switch') and (type(fit_count) is not int or not 1<=fit_count<train):
        raise ValueError('explicit fit/reserve boundary required')
    owner=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=64,seed=seed);h=owner.episodic;g=torch.Generator().manual_seed(seed)
    perm=torch.randperm(64,generator=g);other=torch.roll(perm,1);flip=torch.rand(64,generator=g)>.5;tr=[];journal=NativeRevisionJournal()
    for i in range(train+test):
        q=torch.rand(64,generator=g)>.5
        unary=q[perm]^flip;pair=q[perm]^q[other]^flip
        triple=pair^q[torch.roll(perm,2)]
        if regime=='permutation':q2=unary
        elif regime=='xor':q2=pair
        elif regime=='degree3':q2=triple
        elif regime=='mixed':q2=torch.cat((unary[:32],pair[32:]))
        elif regime=='switch':q2=pair if i<train else triple
        elif regime=='reserve_switch':q2=pair if i<fit_count else triple
        elif regime=='majority':
            u,v,w=q[perm],q[other],q[torch.roll(perm,2)]
            q2=((u&v)|(v&w)|(u&w))^flip
        else:
            q2=pair.clone()
            if i<(fit_count if regime=='noisy_fit' else train):
                # Noise is inserted into the actually stored native next
                # observation, not into a detached feature or label log.
                q2[torch.randperm(64,generator=g)[:2]] ^= True
        qs=[q.float(),q2.float()];ecs=[torch.randn(1,32,generator=g),torch.randn(1,32,generator=g)]
        dgs=[h.dg_code(e,track_usage=False) for e in ecs];source=hashlib.sha256(f'{seed}:{regime}:{i}'.encode()).hexdigest()
        keys=[(f'{i}:{k}','observed_event','scope') for k in (0,1)]
        h.reset_ca3_sequence()
        for x in qs:h.ca3_store(x)
        tr.append(dict(i=i,qs=qs,ecs=ecs,dgs=dgs,source=source,keys=keys))
    for t in tr:
        t['ids']=[]
        for k in (0,1):
            i=t['i'];q=t['qs'][k];ec=t['ecs'][k];dg=t['dgs'][k]
            journal,r=append_native_revision(owner,journal,expected_journal_sha256=journal.sha256(),expected_owner_sha256=owner_sha256(owner),semantic_key=t['keys'][k],
                version_id=f'{i}:{k}',valid_from=0,valid_to=None,recorded_at=1,supersedes=None,ec=ec,dg=dg,ca3=q[None],context=torch.zeros(32),
                language_payload={'query':q,'target_ids':[100+2*i+k],'query_ca3_prediction':q,'key':f'{i}:{k}'},
                chronology=dict(source_sha256=t['source'],trajectory_id='observation',step=k,tick=i*2+k,previous_tick=i*2 if k else None))
            t['ids'].append(r['native_episode_id'])
    return owner,journal,tr,tuple((t['source'],'observation') for t in tr[:train])


@torch.no_grad()
def run(seed,regime,train_count=20,test_count=8):
    owner,journal,tr,train=fixture(seed,regime,train=train_count,test=test_count);before=owner_sha256(owner)
    model=fit_successor_map(owner,journal,train_lineages=train,valid_at=0,known_at=1);sha=model.sha256();rows=[];target_calls=0
    for t in tr[len(train):]:
        source=owner.verify(t['ecs'][0],dg=t['dgs'][0],ca3=t['qs'][0][None])['recalled_episode_ids']
        proposals={arm:predict_successor(owner,journal,model,expected_model_sha256=sha,source_key=t['keys'][0],source_recalled=source,arm=arm) for arm in ARMS}
        # Observe actual next stimulus only after all initial proposals frozen.
        target=owner.verify(t['ecs'][1],dg=t['dgs'][1],ca3=t['qs'][1][None])['recalled_episode_ids'];target_calls+=1
        truth=owner.episodic._binarize(t['qs'][1]).double().flatten()
        for arm,p in proposals.items():
            f=p['feature'];r=verify_successor(owner,journal,model,expected_model_sha256=sha,source_key=t['keys'][0],source_recalled=source,
                arm=arm,proposal=p,target_recalled=target,remaining_checks=1)
            if r['selected_episode_id'] is not None and r['selected_episode_id']!=t['ids'][1]:raise RuntimeError('verified wrong actual successor')
            rows.append(dict(seed=seed,regime=regime,trajectory=t['i'],arm=arm,source_recalled=t['ids'][0] in source,target_recalled=t['ids'][1] in target,
                source_native_id=t['ids'][0],target_native_id=t['ids'][1],source_native_candidates=list(source),target_native_candidates=list(target),
                proposal_status=p['status'],bit_accuracy=float((f==truth).double().mean()) if f is not None else None,
                exact_feature=bool(f is not None and torch.equal(f,truth)),cosine=float(torch.nn.functional.cosine_similarity(f[None],truth[None])) if f is not None else None,
                verification_status=r['status'],verified=r['selected_episode_id']==t['ids'][1],selected_id=r['selected_episode_id'],model_sha256=sha))
    if owner_sha256(owner)!=before:raise RuntimeError('native successor research changed owner')
    return dict(seed=seed,regime=regime,training_edges=len(model.edges),resident_episodes=len(owner.episodic.episodes),permutation_valid=model.permutation_valid,
                target_observation_calls=target_calls,model_sha256=sha,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[359,367,373]);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--train',type=int,default=20);p.add_argument('--test',type=int,default=8);a=p.parse_args()
    if not 2<=a.train<=80 or not 1<=a.test<=16:p.error('bounded train/test inventory required')
    if len(set(a.seeds))!=len(a.seeds):p.error('unique seeds required')
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True);runs=[];rows=[]
    for seed in a.seeds:
        for regime in ('permutation','xor'):
            r=run(seed,regime,a.train,a.test);rows.extend(r.pop('rows'));runs.append(r);print(seed,regime,r['permutation_valid'],flush=True)
    with (directory/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    summary={}
    for regime in ('permutation','xor'):
        for arm in ARMS:
            x=[r for r in rows if r['regime']==regime and r['arm']==arm];proposed=[r for r in x if r['bit_accuracy'] is not None]
            summary[f'{regime}:{arm}']=dict(queries=len(x),source_recalled=sum(r['source_recalled'] for r in x),target_recalled=sum(r['target_recalled'] for r in x),
                proposals=len(proposed),mean_bit_accuracy=sum(r['bit_accuracy'] for r in proposed)/len(proposed) if proposed else None,
                exact_feature=sum(r['exact_feature'] for r in x),verified=sum(r['verified'] for r in x),abstained=sum(not r['verified'] for r in x))
    (directory/'summary.json').write_text(json.dumps(dict(schema='ziwago.research.successor_map.v1',runs=runs,metrics=summary,release_permitted=False),indent=2,allow_nan=False)+'\n');print(summary);return 0
if __name__=='__main__':raise SystemExit(main())
