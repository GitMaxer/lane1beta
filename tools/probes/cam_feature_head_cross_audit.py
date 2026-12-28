"""Audit offline 2x2 crossed native features and W on actual legal free intersections."""
import argparse,gzip,json,math
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256

def unpack(x):
    W=torch.tensor(x['W'],dtype=torch.float32);assert data_sha256(W)==x['W_sha256'];tokens=x['tokens'];assert len(tokens)==W.shape[1] and len(tokens)==len(set(tokens))
    cases={}
    for c in x['rows']:
        assert c['case_id'] not in cases;canonical=c['canonical'];target=canonical['canonical_token_ids'];actual={}
        for r in c['actual']:
            assert r['position'] not in actual
            v=torch.tensor(r['feature'],dtype=torch.float32);z=torch.tensor(r['logits'],dtype=torch.float32)
            assert data_sha256(v)==r['feature_sha256'] and data_sha256(z)==r['logits_sha256'] and torch.equal(v@W,z)
            assert r['ticks'] and all(a+1==b for a,b in zip(r['ticks'],r['ticks'][1:]))
            actual[r['position']]=(r,v,z)
        rows={}
        for p in canonical['positions']:
            i=p['position'];t=p['target_id'];a=actual.get(i)
            status='not_reached' if a is None else 'prefix_diverged' if a[0]['prefix']!=target[:i] else 'eventless' if not a[0]['eventful'] else 'target_outside_registered_vocabulary' if t not in tokens else 'scored'
            assert status==p['status']
            if status=='scored':
                col=tokens.index(t);z=a[2];rank=1+int(((z>z[col])|((z==z[col])&(torch.arange(len(z))<col))).sum())
                assert rank==p['rank']
                rows[i]=(t,status,a[1],a[2])
            else:rows[i]=(t,status,None,None)
        assert len(rows)==len(target)+1
        cases[c['case_id']]=dict(rows=rows,correct=c['completed_correct'],family=c['family_id'])
    return W,tokens,cases

def audit(f):
    W0,tokens,old=unpack(f['before']);result={}
    for mode,a in f['arms'].items():
        W1,t,cases=unpack(a['after']);assert tokens==t and set(cases)==set(old)
        assert data_sha256(W1)==a['training_end_W_sha256']
        status0={};status1={};cross=[];buckets={}
        for k,b in old.items():
            n=cases[k];assert set(n['rows'])==set(b['rows'])
            for pos,(target,s0,x0,z0) in b['rows'].items():
                t,s1,x1,z1=n['rows'][pos];assert target==t
                status0[s0]=status0.get(s0,0)+1;status1[s1]=status1.get(s1,0)+1
                pair=s0+'→'+s1;buckets[pair]=buckets.get(pair,0)+1
                if s0!='scored' or s1!='scored':continue
                col=tokens.index(t);v=z0.clone();v[col]=-torch.inf;foil=int(v.argmax()) # pre-training highest competitor, frozen before post scores
                matrices=[[W0,W0],[W1,W1]];xs=[x0,x1]
                logits=[[x@W for x,W in zip(xs,r,strict=True)] for r in matrices]
                assert torch.equal(logits[0][0],z0) and torch.equal(logits[1][1],z1)
                # Double direct contrasts; separately record FP32 ranks, do not claim exact decomposition of rounded logits.
                w0=(W0[:,col].double()-W0[:,foil].double());w1=(W1[:,col].double()-W1[:,foil].double());u0=x0.double();u1=x1.double()
                margins=[[float(w@x) for x in (u0,u1)] for w in (w0,w1)]
                representation=float(w0@(u1-u0));readout=float((w1-w0)@u0);interaction=float((w1-w0)@(u1-u0))
                assert math.isclose(margins[1][1]-margins[0][0],representation+readout+interaction,rel_tol=0.,abs_tol=1e-10)
                ranks=[[1+int(((z>z[col])|((z==z[col])&(torch.arange(len(z))<col))).sum()) for z in row] for row in logits]
                cross.append(dict(case_id=k,position=pos,target=t,foil=tokens[foil],margin=margins,representation=representation,readout=readout,interaction=interaction,ranks=ranks))
        result[mode]=dict(declared=sum(status0.values()),before_status=status0,after_status=status1,status_pairs=buckets,paired=len(cross),
          both_heads_fail_new=sum(r['ranks'][0][1]!=1 and r['ranks'][1][1]!=1 for r in cross),
          old_head_wins_new_new_head_fails=sum(r['ranks'][0][1]==1 and r['ranks'][1][1]!=1 for r in cross),
          top1_matrix=[[sum(r['ranks'][i][j]==1 for r in cross) for j in (0,1)] for i in (0,1)],
          before_completed=sum(x['correct'] for x in old.values()),after_completed=sum(x['correct'] for x in cases.values()),
          contrasts=cross)
    common=set.intersection(*(set((r['case_id'],r['position']) for r in v['contrasts']) for v in result.values()))
    for v in result.values():
        rows=[r for r in v['contrasts'] if (r['case_id'],r['position']) in common]
        v['common_paired']=len(rows)
        v['common_top1_matrix']=[[sum(r['ranks'][i][j]==1 for r in rows) for j in (0,1)] for i in (0,1)]
        v['common_both_heads_fail_new']=sum(r['ranks'][0][1]!=1 and r['ranks'][1][1]!=1 for r in rows)
    return dict(seed=f['seed'],arms=result)
def verify_reference(d,ref):
    assert [f['seed'] for f in d['fixtures']]==[f['seed'] for f in ref['fixtures']]
    verified=0
    for new,old in zip(d['fixtures'],ref['fixtures'],strict=True):
        assert new['source_sha256']==old['source_sha256']
        for mode,arm in new['arms'].items():
            orig=old['arms'][mode]
            assert arm['training_end_W_sha256']==orig['training']['steps']['end_W_sha256']
            assert data_sha256(torch.tensor(orig['training']['steps']['start_W'],dtype=torch.float32))==new['before']['W_sha256']
            source=orig['evaluation']['results']['native']['old']['free_case_receipts']
            assert len(source)==len(arm['after']['rows'])
            for r,s in zip(source,arm['after']['rows'],strict=True):
                assert r['case_id']==s['case_id'] and r['observed_output']==s['native_output'] and r['completed_correct']==s['completed_correct']
                verified+=1
    return verified

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True,type=Path);p.add_argument('--reference',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    d=json.loads(a.input.read_text());assert len({f['source_sha256'] for f in d['fixtures']})==1
    with gzip.open(a.reference,'rt') if a.reference.suffix=='.gz' else a.reference.open() as f:ref=json.load(f)
    verified=verify_reference(d,ref)
    r=dict(status='AUDITED_LXXX_FREE_FEATURE_HEAD_CROSS',source_sha256=d['fixtures'][0]['source_sha256'],reproduced_original_free_cases=verified,samples=[audit(f) for f in d['fixtures']],G3_tested=False,release_permitted=False)
    with a.out.open('x') as out:json.dump(r,out,indent=2,allow_nan=False)
    print([(f['seed'],[(k,v['paired'],v['top1_matrix'],v['before_status'],v['after_status']) for k,v in f['arms'].items()]) for f in r['samples']])
if __name__=='__main__':main()
