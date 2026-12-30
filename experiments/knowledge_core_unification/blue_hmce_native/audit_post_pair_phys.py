#!/usr/bin/env python3
"""Exact paired physical physiology propagation for 3431 reversal sources.

Same-mode, same restored native owner, opposite actual participant order.
Current applied chemistry, actual zone afferent, step inputs/pre-reset and
effective thresholds compared only across aligned physical ticks and common
actual active zones. No causal physiological parameter or energy inference.
"""
import argparse,collections,json
from pathlib import Path
from audit_native_v3 import iter_receipts,unpack,req

def compact(panel):
    z=[x for x in panel['events']if x['stage']=='physical'];ph=panel.get('actual_free_physiology',[]);req(len(z)==len(ph),'actual full physics alignment')
    out=[]
    for a,b in zip(z,ph):
        req(a['tick']==b['tick']and a['spikes']==b['spikes']and a['final']==b['final'],'actual independent frame join')
        v=dict(prep=a['prep'],pos=a['position'],active=a['active'],spikes=a['spikes']['sha256'],mesh=a['mesh']['sha256'],router=a['router']['sha256'],afferent=b['zone_afferents']['sha256']if b['zone_afferents']else None,chemistry=b['applied_mesh_chemistry'],zones={})
        for c in b['active_column_post_state']:
            st=c['actual_step'];req(st is not None,'actual pyr step receipt');x={}
            for k,q in st['inputs'].items():
                if q is not None:unpack(q);x['in_'+k]=q['sha256']
            for k,q in st['outputs'].items():unpack(q);x['out_'+k]=q['sha256']
            x['controls']=st['controls'];v['zones'][c['zone']]=x
        out.append(v)
    return out

def run(path):
    d=collections.defaultdict(dict);done=set();restored=set()
    for r in iter_receipts(path):
        if r['stage']=='arm_terminal'and r['status']=='COMPLETE':done.add((r['order'],r['mode']))
        elif r['stage']=='arm_restored':restored.add((r['order'],r['mode']))
        elif r['stage']=='panel'and 'arm'in r and r['tag']=='post-first'and 'actual_free_physiology'in r:
            d[(r['order'],r['arm'])][r['key']]=compact(r)
    result={}
    for k,rs in d.items():
        if k not in done&restored:continue
        reports=[]
        for name,x in rs.items():
            p=name.split('-')
            if len(p)!=6 or p[3]!='0':continue
            other='-'.join(p[:3]+['1']+p[4:]);y=rs.get(other)
            if y is None:continue
            out={}
            for phase in ('prep','first'):
                x0=[q for q in x if q['prep']]if phase=='prep'else[q for q in x if not q['prep']and q['pos']==0]
                y0=[q for q in y if q['prep']]if phase=='prep'else[q for q in y if not q['prep']and q['pos']==0]
                same_len=len(x0)==len(y0);ticks=min(len(x0),len(y0));align=list(zip(x0,y0));cnt=collections.Counter();zcount=collections.Counter()
                for a,b in align:
                    for field in ('active','spikes','mesh','router','afferent','chemistry'):
                        if a[field]is not None and b[field]is not None:cnt[field+'_different']+=a[field]!=b[field];cnt[field+'_paired']+=1
                    for zone in set(a['zones'])&set(b['zones']):
                        aa,bb=a['zones'][zone],b['zones'][zone];cnt['common_active_zone_frames']+=1
                        for field in set(aa)&set(bb):zcount[field+'_different']+=aa[field]!=bb[field];zcount[field+'_paired']+=1
                out[phase]=dict(ticks_a=len(x0),ticks_b=len(y0),same_len=same_len,aligned_ticks=ticks,frame_differences=dict(cnt),same_zone_step_differences=dict(zcount))
            reports.append(dict(keys=[name,other],phases=out))
        result['/'.join(k)]=reports
    return dict(scope='actual source reversal paired native physiology, exact aligned frames and common active zone only; not causal neurotransmitter attribution',pair_details=result)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,rs in d['pair_details'].items():print(k,[(x['keys'][0],x['phases']['first']['frame_differences'].get('afferent_different'),x['phases']['first']['frame_differences'].get('spikes_different'))for x in rs])
if __name__=='__main__':main()
