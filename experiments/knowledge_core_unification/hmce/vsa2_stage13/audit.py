"""Offline audit of private traces; output only grouped evidence (no raw rows)."""
import argparse,json,math,hashlib
from collections import Counter,defaultdict
from pathlib import Path

SEEDS=(8311,8317)

def flat(x):
    if isinstance(x,list):
        for a in x:yield from flat(a)
    elif isinstance(x,(int,float)):yield float(x)
    else:raise TypeError(type(x).__name__)

def squared_distance(a,b):
    return sum((x-y)**2 for x,y in zip(flat(a),flat(b),strict=True))

def paired(a,b):
    assert len(a)==len(b)
    out=Counter()
    for t,p in zip(a,b,strict=True):
        assert t['tick']==p['tick']
        for k in ('mesh','spikes','final','raw'):
            out[k]+=squared_distance(t[k],p[k])
        # Native router may change which zone is active or their recording order.
        # Compare branch tensors by stable zone address only; do not zero-fill
        # an absent counterpart or pretend a changed route is a branch delta.
        aa={u['zone']:u for u in t['dend']};bb={v['zone']:v for v in p['dend']}
        assert len(aa)==len(t['dend']) and len(bb)==len(p['dend'])
        out['matched_zone_events']+=len(aa.keys()&bb.keys())
        out['unmatched_zone_events']+=len(aa.keys()^bb.keys())
        out['reordered_zone_events']+=int(aa.keys()==bb.keys() and tuple(aa)!=tuple(bb))
        for z in aa.keys()&bb.keys():
            u,v=aa[z],bb[z]
            for k in ('x','branch','plateau','prediction'):
                out[k]+=squared_distance(u[k],v[k])
    return out

def numeric(x):
    if isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,list):
        for v in x:numeric(v)
    elif isinstance(x,dict):
        for k,v in x.items():
            assert k not in {'events','ids','predictions','margins','returned','text','response','group','proposals','admissions','predicted'},k
            numeric(v)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def audit(native,raw,axes,axis_raw,*,allow_partial=False):
    summaries=json.loads(native.read_text());ax=json.loads(axes.read_text()) if axes is not None else []
    seeds=[x['seed'] for x in summaries];assert len(seeds)==len(set(seeds))
    if not allow_partial:assert seeds==list(SEEDS) and [r['seed'] for r in ax]==seeds
    claims={r['seed']:r for r in summaries};counts=defaultdict(Counter);ticks=Counter();pairs=defaultdict(Counter);paircounts=Counter();base={};readouts=defaultdict(Counter);eventful=Counter();tonic=defaultdict(Counter)
    for line in raw.open():
        r=json.loads(line);s=r['seed']
        if s not in claims:continue
        tr=r['track'];arm=r['arm'];counts[s][(tr,arm)]+=1
        if tr=='readout':readouts[s,r['lane'],arm].update(r['counts']);continue
        assert tr in ('native','generation'),tr
        es=r['events'];n=r['summary']['ticks'] if tr=='native' else r['actual_ticks'];assert len(es)==n
        ticks[s]+=n;eventful[s]+=sum(bool(t['eligible']) for t in es)
        if tr=='generation':assert r['registered_vocab']==50257;continue
        # All raw physical events are contiguous within each restored episode.
        assert all(y['tick']==x['tick']+1 for x,y in zip(es,es[1:]))
        if arm=='comp:fit':
            base[s,'fit',r['group']]=es
            for e in es:
                for d in e['dend']:
                    for batch in d['branch']:
                        for b in batch:
                            assert len(b)==7
                            m=sum(b)/7;tonic[s]['common_square']+=m*m;tonic[s]['contrast_square']+=sum((x-m)**2 for x in b)/7;tonic[s]['rows']+=1
        elif arm.startswith(('comp:probe_','comp:angle_')):
            k=(s,arm);pairs[k].update(paired(es,base[s,'fit',r['group']]));paircounts[k]+=1
        elif arm.startswith(('comp_cal:','comp_held:','text_held:','switch:')):
            lane,name=arm.split(':');key=s,lane,r['group']
            if name=='stock':base[key]=es
            elif name!='fit':
                k=s,('switch_cal:' if lane=='switch' and r['group'].split(':')[0] in ('2','3') else 'switch_held:' if lane=='switch' else lane+':')+name
                pairs[k].update(paired(es,base[key]));paircounts[k]+=1
    audit_rows=[]
    for s,r in claims.items():
        c=r['composition'];sw=r['switch'];g=r['speech'];ct=counts[s]
        expected={('native','comp:fit'):8,('native','comp:threshold_cal'):8,('native','comp:retention'):1,('native','switch:fit'):6,('native','switch:stock'):12,('native','switch:aligned'):12,('native','switch:physical'):6,('native','switch:slot_sham'):6}
        expected.update({('native',f'comp:probe_D{i}'):3 for i in range(1,8)})
        expected.update({('native',f'comp:angle_probe_F{i}'):4 for i in range(4)})
        for lane,table in (('comp_cal',c['cal']),('comp_held',c['held']),('text_held',c['text_held'])):
            for arm,record in table.items():
                n=record['exposures'];expected['native',lane+':'+arm]=n;expected['readout',arm]=expected.get(('readout',arm),0)+n
                assert dict(readouts[s,lane,arm])==record['counts'],(s,lane,arm)
        for arm,record in g['arms'].items():expected['generation',arm]=record['exposures']
        assert ct==Counter(expected),(s,ct,expected)
        assert ticks[s]==r['physical_ticks']==r['composition_ticks']+r['switch_ticks']+g['physical_ticks']
        assert r['composition_ticks']==4*(8+21+16+8+32+48+3*c['text_held_exposures'])+3
        assert r['switch_ticks']==378 and r['owner_unchanged'] and r['rollback_exact']
        a=tonic[s];common=math.sqrt(a['common_square']/a['rows']);contrast=math.sqrt(a['contrast_square']/a['rows'])
        audit_rows.append(dict(seed=s,fit_branch_rows=a['rows'],fit_branch_common_rms=common,fit_branch_contrast_rms=contrast,contrast_common_ratio=contrast/max(common,1e-12),physical_ticks=ticks[s],eligible_event_ticks=eventful[s],raw_rows=sum(ct.values()),
          paired_trajectory_l2={arm:dict(pairs=paircounts[s,arm],**{k:int(v) if k.endswith('_zone_events') else math.sqrt(v) for k,v in z.items()}) for (seed,arm),z in pairs.items() if seed==s}))
    axis_counts=defaultdict(Counter)
    if axis_raw is not None:
        for l in axis_raw.open():
            r=json.loads(l);i,y=r['primary'],r['predicted'];s=r['seed'];arm=r['arm'];p=r['partition']
            cat='correct' if y==i and i>=0 else 'wrong' if y is not None and i>=0 else 'refused' if i>=0 else 'unknown_admit' if y is not None else 'unknown_refused'
            axis_counts[s,arm,p][cat]+=1
        for r in ax:
            s=r['seed'];assert r['typed_charts']==r['dual_recovery']==64 and r['source_observations']==608 and r['source_writes']==192 and r['owner_unchanged'] and r['clock_unchanged']
            for arm,v in r['arms'].items():
                assert {p:dict(axis_counts[s,arm,p]) for p in v['splits']}==v['splits']
                assert sum(sum(x.values()) for x in v['splits'].values())==280
        assert set(s for s,a,p in axis_counts)==set(r['seed'] for r in ax)
    out=dict(stage=13,common_commit='007e5ec91ee5a80213524bcca7e750bffed5706d',completed_seeds=seeds,native=summaries,axes=ax,audit=audit_rows,private_evidence_sha256={str(p.name):sha(p) for p in (native,raw,axes,axis_raw) if p is not None})
    numeric(out);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--axes',type=Path);p.add_argument('--axis-raw',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.native,a.raw,a.axes,a.axis_raw,allow_partial=a.allow_partial),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
