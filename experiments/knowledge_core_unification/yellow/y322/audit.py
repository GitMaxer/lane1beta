"""Exact passive physical comparator localization and fixed prototype geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y313.audit import cos,ARMS,audit as audit_reference
LANES=('input','basal','apical','gaba','voltage','threshold','gap','spikes','mesh')
def evaluate(reference,actual):
    old=reference['capture'];c=actual['capture'];m=c['manifest']
    assert audit_reference(reference)['physical_ticks']==352 and c['physical_ticks']==352 and c['no_native_training'] and c['rollback_exact']
    assert {k:v for k,v in m.items() if k!='protocol'}=={k:v for k,v in old['manifest'].items() if k!='protocol'} and m['protocol']=='Y322-v1'
    counts={};ncoords=0
    for arm in ARMS:
        cnt=dict(missing=0,first_winner_counts={},first_spike_counts={},active_zone_counts={},raw_carry=0,observed_gap_positive=0,actual_spikes=0,positive_refractory_open=0,disagreement=0,first_mean_gap=[])
        for q,r in zip(c['arms'][arm],old['arms'][arm],strict=True):
            assert {k:v for k,v in q.items() if k not in ('lanes','active')}==r
            z=unpack(q['raw']);n=np.asarray(q['winners']);src=unpack(q['lanes']['final']);spikes=unpack(q['lanes']['spikes']);assert src.shape==(4,128) and np.all((src>=-2)&(src<=1))
            np.testing.assert_array_equal(np.sum(src>=0,axis=1),n);np.testing.assert_array_equal(src==-1,z==0);ncoords+=z.size
            for lane,x in q['lanes'].items():
                a=unpack(x);assert a.shape[0]==4 and np.isfinite(a).all()
            active=np.array([[i in row for i in range(2)] for row in q['active']]);mask=np.repeat(active,128,axis=1)
            voltage=unpack(q['lanes']['voltage']);threshold=unpack(q['lanes']['threshold']);refr=unpack(q['lanes']['refractory']);gap=voltage-threshold
            assert np.all(spikes[~mask]==0) and np.all(voltage[~mask]==0) and np.all(threshold[~mask]==0) and np.all((spikes==0)|(spikes==1))
            raw=(gap>0)&mask;open0=raw&(refr<=0)
            cnt['observed_gap_positive']+=int(raw.sum());cnt['actual_spikes']+=int(spikes.sum());cnt['positive_refractory_open']+=int(open0.sum());cnt['disagreement']+=int(np.sum(open0!=(spikes>0)))
            cnt['raw_carry']+=int(np.sum((n==0)&np.any(z!=0,axis=1)))
            first=r['first']
            if first is None:cnt['missing']+=1
            else:
                for qk,x in [('first_winner_counts',int(n[first])),('first_spike_counts',int(np.count_nonzero(spikes[first]))),('active_zone_counts',len(q['active'][first]))]:cnt[qk][x]=cnt[qk].get(x,0)+1
                cnt['first_mean_gap'].append(float(np.mean(gap[first][mask[first]])))
        counts[arm]=cnt
    def feat(r,lane,mode):
        if lane=='input':return unpack(r['input']).astype(float)
        if r['first'] is None:return None
        a=(unpack(r['lanes']['voltage']).astype(float)-unpack(r['lanes']['threshold']).astype(float)) if lane=='gap' else unpack(r['raw'] if lane=='mesh' else r['lanes'][lane]).astype(float)
        return a[r['first']].reshape(-1) if mode=='first' else a.reshape(-1)
    def score(arm,lane,mode,metric):
        rr=c['arms'][arm];protos={r['source']:feat(r,lane,mode) for r in c['arms']['address' if arm=='swap' else arm] if r['query_index']==0};matches=original=refused=collisions=0;same=[];different=[];norms=[]
        mu=np.mean(list(protos.values()),axis=0) if all(x is not None for x in protos.values()) else None
        for r in rr:
            if r['query_index']==0:continue
            x=feat(r,lane,mode);pred=None
            if x is not None and mu is not None:
                if metric=='cosine':
                    vals=[(cos(x,q),s) for s,q in protos.items()]
                    if all(a is not None for a,_ in vals):
                        vals.sort(reverse=True);pred=vals[0][1] if vals[0][0]-vals[1][0]>1e-10 else None
                else:
                    vals=sorted((float(np.sum(((x-mu)-(q-mu))**2)),s) for s,q in protos.items());pred=vals[0][1] if vals[1][0]-vals[0][0]>1e-12 else None
                norms.append(float(np.linalg.norm(x)));k=cos(x,protos[r['source']])
                if k is not None:same.append(k)
            matches+=int(pred==(r['address_source'] if arm=='swap' else r['source']));original+=int(pred==r['source']);refused+=int(pred is None)
        for j in range(3):
            values=[feat(r,lane,mode) for r in rr if r['query_index']==j]
            for i,a in enumerate(values):
                if a is None:continue
                for b in values[i+1:]:
                    if b is None:continue
                    collisions+=int(np.array_equal(a,b));k=cos(a,b)
                    if k is not None:different.append(k)
        return dict(matches=matches,original_matches=original,refused=refused,total=16,exact_collisions=collisions,mean_norm=float(np.mean(norms)) if norms else None,same_source_cosine=float(np.mean(same)) if same else None,cross_source_same_template_cosine=float(np.mean(different)) if different else None)
    scores={a:{l:{m:{metric:score(a,l,m,metric) for metric in ('cosine','euclidean')} for m in ('first','full')} for l in LANES} for a in ARMS}
    return dict(seed=m['seed'],physical_ticks=352,extra_training_ticks=0,original_raw_coords_bitwise=ncoords,exact_y313_parity=True,counts=counts,scores=scores)
def main():
    p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('actual',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=evaluate(json.loads(a.reference.read_text()),json.loads(a.actual.read_text()));print(res['seed'],[(l,[(arm,res['scores'][arm][l]['first']['cosine']['matches'],res['scores'][arm][l]['first']['euclidean']['matches']) for arm in ARMS]) for l in LANES]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
