import argparse,collections,gzip,json,hashlib
from pathlib import Path
import numpy as np
from factor import *
PIN='218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a'
ACT=(5679,11864,17555);PASS=(3940,8672,17455)

def parse(ids,family):
    # Only the independently specified archive grammar, no general language parser.
    require(ids[0]==383 and ids[-1]==13,'grammar')
    ids=ids[1:-1]
    if ACT[family] in ids:
        i=ids.index(ACT[family]);require(ids[i+1]==262,'active separator')
        a,p=ids[:i],ids[i+2:]
    else:
        i=ids.index(318);require(ids[i:i+4]==[318,PASS[family],416,262],'passive separator')
        p,a=ids[:i],ids[i+4:]
    require(bool(a) and bool(p),'span')
    return {'AGENT':a,'ACTION':[ACT[family]],'RECIPIENT':p,'OBJECT':[13]}

def run(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==PIN,'archive bytes')
    raw=json.load(gzip.open(path))['results']; pairs=[]
    for x in raw:
        if x['kind']!='replacement':continue
        row=x['raw_guard']['rows']
        a,b=[parse(z['ids'],x['family']) for z in row]
        require([r for r in ROLES if a[r]!=b[r]]==['RECIPIENT'],'not a one-role edit')
        pairs.append((x['seed'],a,b))
    # Global fixed candidate inventory, identical for all arms, includes all observed spans.
    spans=sorted({tuple(v) for _,a,b in pairs for item in (a,b) for v in item.values()})
    basis=[code(s) for s in spans]
    mem={s:code(s) for s in spans};index={s:i for i,s in enumerate(spans)}
    counts=collections.Counter(); by_seed=collections.Counter()
    for i,(seed,a,b) in enumerate(pairs):
        old={r:mem[tuple(a[r])] for r in ROLES};new={r:mem[tuple(b[r])] for r in ROLES}
        rec=Record(str(i),old); pre=rec.aggregate; r='RECIPIENT'
        tx=receipt(rec,r,new[r]); rec.edit(tx,new[r]); delta=rec.aggregate; full=bundle(new)
        require(np.array_equal(delta,full),'delta/full mismatch')
        counts['exact_delta_full']+=1
        counts['changed_coordinates']+=int(np.count_nonzero(delta!=pre))
        counts['whole_error_coordinates']+=int(np.count_nonzero(pre*slot(old[r],r)*slot(new[r],r)!=full))
        counts['untouched_slot_bytes']+=sum(np.array_equal(rec.read_slot(k),old[k]) for k in ROLES if k!=r)
        try: rec.edit(tx,new[r])
        except ValueError:counts['replay_rejected']+=1
        else: raise AssertionError('stale replay accepted')
        counts['old_after_refusal_untouched']+=int(np.array_equal(rec.aggregate,delta))
        rec.edit(receipt(rec,r,old[r]),old[r]);counts['roundtrip_exact']+=int(np.array_equal(rec.aggregate,pre))
        # Kanerva-style unsafe whole-record coordinate map, matches old role binding to new.
        whole=pre*slot(old[r],r)*slot(new[r],r)
        # Clipping loses analog residue; apply same delta to clipped old record.
        clipped=(np.sign(pre)-slot(old[r],r)+slot(new[r],r)).astype(np.int8)
        counts['whole_equals_full']+=int(np.array_equal(whole,full));counts['clipped_equals_full']+=int(np.array_equal(clipped,full))
        for mode,vec in [('delta',delta),('full',full),('whole',whole),('clipped',clipped),('noedit',pre)]:
            for k in ROLES:
                pred=cleanup(vec,k,basis)
                counts[mode+'_'+('edited' if k==r else 'retained')+'_correct']+=int(pred==index[tuple(b[k])])
                counts[mode+'_ties']+=int(pred is None)
        by_seed[seed]+=1
    return dict(pairs=len(pairs),seed_counts=dict(by_seed),basis_size=len(basis),aggregate_bytes=2048,source_slot_dense_bytes=4*2048,counts=dict(counts),scope='detached; source-derived code from archived native BPE, not native role vectors or learning, candidate direct retrieval diagnostic only')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.receipt),indent=2,sort_keys=True)+'\n')
