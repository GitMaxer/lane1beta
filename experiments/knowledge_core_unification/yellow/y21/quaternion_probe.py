"""Detached source-only inspection of actual train anchors; no held labels or native writes."""
import argparse,base64,hashlib,json,itertools
from pathlib import Path
import numpy as np
from quaternion_leaf import event_action,verify
def analyze(path):
    h=hashlib.sha256();anchors={};start=terminal=None;legacy_matches=0
    with path.open('rb') as f:
        for l in f:
            h.update(l);r=json.loads(l)
            if r['stage']=='start':start=r
            elif r['stage']=='terminal':terminal=r
            elif r['stage']=='relation_cleanup'and r['source_proposal']and r['event_leaf']['training']:
                e=r['event_leaf'];k=tuple(e['stable_key']);p=e['anchor'];raw=base64.b64decode(p['b64'],validate=True)
                if hashlib.sha256(raw).hexdigest()!=p['sha256']:raise ValueError('actual native anchor SHA')
                x=np.frombuffer(raw,np.float32).reshape(p['shape']).copy()
                if k in anchors and not np.array_equal(anchors[k],x):raise ValueError('unstable source anchor')
                anchors[k]=x
                if e['rotated']:
                    actual=base64.b64decode(e['geometry']['b64'],validate=True)
                    if hashlib.sha256(actual).hexdigest()!=e['geometry']['sha256'] or event_action(x,1).tobytes()!=actual:raise ValueError('exact actual Y21 rotated geometry differs from quaternion i')
                    legacy_matches+=1
    if terminal is None or terminal['status']!='COMPLETE'or len(anchors)!=8:raise ValueError('complete actual train-only owner')
    records=[]
    for k,x in anchors.items():
        G=verify(x);a=[event_action(x,i)for i in range(4)]
        support=np.flatnonzero(x!=0)
        # The task's exact role block order is verified from raw sensory support,
        # not assumed for an arbitrary new architecture.
        active=[j for j in (0,24)if len(support)and np.all((support>=j)&(support<j+24))]
        if len(active)!=1 or any(np.any(v[np.r_[0:active[0],active[0]+24:64]]!=0)for v in a):raise ValueError('native stable role block preserved')
        records.append(dict(stable_key=k,anchor_sha256=hashlib.sha256(x.tobytes()).hexdigest(),geometry_sha256=[hashlib.sha256(v.tobytes()).hexdigest()for v in a],same_anchor_pairs=6,max_abs_off_diagonal=float(np.abs(G-np.diag(np.diag(G))).max()),maximum_norm_square_error=float(np.max(np.abs(np.diag(G)-float(x.astype(np.float64)@x.astype(np.float64)))))))
    return dict(seed=start['seed'],arm=start['regime'],raw_sha256=h.hexdigest(),anchors=records,actual_y21_i_byte_matches=legacy_matches,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('raw',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    o=[analyze(f)for f in a.raw]
    with a.out.open('x')as f:json.dump(o,f,indent=2,sort_keys=True);f.write('\n')
    print(len(o),'owners',sum(len(r['anchors'])for r in o),'actual train anchors',sum(x['same_anchor_pairs']for r in o for x in r['anchors']),'detached same-anchor pairs')
if __name__=='__main__':main()
