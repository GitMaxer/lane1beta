"""Read-only per-cell support transfer in source-disjoint calibrated physical trajectories."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y381.receipt import unpack
MODES=('cal_keyed','cal_sham','cal_wrong','cal_zero')

def support(ids):
    if type(ids) is not list or any(type(i) is not int or not 0<=i<128 for i in ids) or len(set(ids))!=len(ids):raise ValueError('typed support')
    m=np.zeros(128,dtype=bool);m[ids]=True;return m

def evaluate(raw,name,pin):
    if len(raw)!=pin['size'] or hashlib.sha256(raw).hexdigest()!=pin['sha256']:raise ValueError('raw pin')
    c=json.loads(raw)['capture'];a=c['arms']['factor'];s=a['probe_subjects'];table={(r['source'],r['mode']):r for r in a['read']};out={}
    for mode in MODES:
        owners=[]
        for k in s:
            request=table[k,'keyed']['drive'];r=table[k,mode];chosen=r['drive'];ticks=[]
            for i,z in enumerate(r['rows']):
                spikes=unpack(z['lanes']['spikes'])>0;src=unpack(z['sources']);counts=[]
                for zone in z['active']:
                    rec=z['local_receipts'][str(zone)];assert rec['admitted'] and rec['admitted_mask'];orig=unpack(rec['baseline_spikes']).astype(bool);got=spikes[zone];req=support(request[zone]);delivered=support(chosen[zone]) if chosen is not None else np.zeros(128,dtype=bool)
                    assert int(got.sum())==rec['target']==rec['actual_count'] and int(orig.sum())==rec['base_count']
                    on=int((got&req).sum());base=int((orig&req).sum());n=int(got.sum()-orig.sum());counts.append(dict(zone=zone,spikes=int(got.sum()),baseline_spikes=int(orig.sum()),requested_support=on,baseline_requested=base,delivered_support=int((got&delivered).sum()),baseline_delivered=int((orig&delivered).sum()),requested_excess_scaled_128=128*(on-base)-n*int(req.sum()),swapped_on=int((got&~orig&req).sum()),swapped_off=int((~got&orig&req).sum())))
                ticks.append(dict(tick=i+1,current_events=z['current_events'],current_zone0=int((src==0).sum()),current_zone1=int((src==1).sum()),recurrent=int((src==-2).sum()),zones=counts))
            owners.append(dict(source=k,ticks=ticks))
        sum_names=('spikes','baseline_spikes','requested_support','baseline_requested','delivered_support','baseline_delivered','requested_excess_scaled_128','swapped_on','swapped_off');summary={k:sum(z[k] for r in owners for t in r['ticks'] for z in t['zones']) for k in sum_names};summary['current_events']=sum(t['current_events'] for r in owners for t in r['ticks']);summary['recurrent']=sum(t['recurrent'] for r in owners for t in r['ticks']);summary['attempts']=len(owners)
        out[mode]=dict(summary=summary,by_tick=[{k:sum(z[k] for r in owners for z in r['ticks'][t]['zones']) for k in sum_names} for t in range(8)])
    # Full emitted spikes per owner are held constant across qualified arms;
    # compare requested support and actual delivered-direction separately.
    assert len({v['summary']['spikes'] for v in out.values()})==1
    return dict(name=name,seed=c['manifest']['seed'],new_physical_ticks=0,modes=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());r=[]
 for f in a.paths:
    name=f'{f.parent.name}/{f.name}';r.append(evaluate(f.read_bytes(),name,pins[name]))
 a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
