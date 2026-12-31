"""Exact observed source discrimination with disjoint anchor shift."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y313.audit import audit as audit_native,cos,ARMS
MODES=('raw_cosine','raw_euclidean','centered_cosine','corrected','reverse')
def feat(row,lane):
    if lane=='input':return unpack(row['input']).astype(float)
    if row['first'] is None:return None
    return unpack(row['raw'])[row['first']].astype(float)
def nearest(x,protos,mode):
    if x is None or any(v is None for v in protos.values()):return None
    if mode=='cosine':
        v=[(cos(x,q),s) for s,q in protos.items()]
        if any(a is None for a,_ in v):return None
        v.sort(reverse=True);return v[0][1] if v[0][0]-v[1][0]>1e-10 else None
    v=sorted((float(np.sum((x-q)**2)),s) for s,q in protos.items())
    return v[0][1] if v[1][0]-v[0][0]>1e-12 else None
def measure(d):
    ref=audit_native(d);c=d['capture'];names=c['manifest']['names'];groups=(names[:4],names[4:])
    assert len(set(names))==8
    rr={arm:{(r['source'],r['query_index']):r for r in c['arms'][arm]} for arm in ARMS}
    def score(arm,lane):
        table={}
        for mode in MODES:
            choices=[]
            for g,h in ((groups[0],groups[1]),(groups[1],groups[0])):
                base='address' if arm=='swap' else arm
                proto={s:feat(rr[base][s,0],lane) for s in g}
                complete=all(v is not None for v in proto.values());mu=np.mean(list(proto.values()),axis=0) if complete else None
                for j in (1,2):
                    anchors=[(feat(rr[base][s,0],lane),feat(rr[base][s,j],lane)) for s in h]
                    shift=np.mean([b-a for a,b in anchors],axis=0) if all(a is not None and b is not None for a,b in anchors) else None
                    for s in names:
                        r=rr[arm][s,j];expected=r['address_source'] if arm=='swap' else s
                        if expected not in g:continue
                        x=feat(r,lane);p=proto
                        if x is not None and complete:
                            if mode=='centered_cosine':x=x-mu;p={k:v-mu for k,v in proto.items()}
                            elif mode in ('corrected','reverse'):
                                if shift is None:x=None
                                else:x=x-shift if mode=='corrected' else x+shift
                        else:x=None
                        pred=nearest(x,p,'cosine' if mode.endswith('cosine') else 'euclidean')
                        choices.append(dict(source=s,expected=expected,query_index=j,predicted=pred))
            assert len(choices)==16
            table[mode]=dict(matches=sum(v['expected']==v['predicted'] for v in choices),original_matches=sum(v['source']==v['predicted'] for v in choices),refused=sum(v['predicted'] is None for v in choices),decisions=choices)
        return table
    results={a:{l:score(a,l) for l in ('input','mesh')} for a in ARMS}
    m=results['address']['mesh'];s=results['swap']['mesh']['corrected'];v=m['corrected']['matches']
    gate=ref['physical_missing']==0 and v>=12 and all(v>m[k]['matches'] for k in ('raw_cosine','raw_euclidean','centered_cosine','reverse')) and v>results['sham']['mesh']['corrected']['matches'] and s['matches']>=9 and s['matches']>s['original_matches']
    return dict(seed=ref['seed'],physical_ticks_added=0,qualified=gate,results=results,scope='historical physical feature geometry, no training or authority')
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[measure(json.loads(x.read_text())) for x in a.paths];print([(v['seed'],v['qualified'],[(k,{m:a[m]['matches'] for m in MODES}) for k,x in v['results'].items() for a in [x['mesh']]]) for v in res]);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
