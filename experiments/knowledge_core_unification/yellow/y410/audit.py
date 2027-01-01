from __future__ import annotations
import argparse,json
from pathlib import Path
from .latch import fit,decide
from ..y399.phase import MODES
from ..y381.receipt import unpack

def evaluate(c):
 a=c['arms']['factor'];s=a['probe_subjects'];p={(r['source'],r['mode']):r for r in a['prototypes']};h={(r['source'],r['mode']):r for r in a['read']};plans={fam:fit({k:p[k,fam]['rows'] for k in s}) for fam in ('keyed','cal_keyed')};out={}
 for m in MODES:
    fam='cal_keyed' if m.startswith('cal_') else 'keyed';rows=[]
    for k in s:
        raw=h[k,m]['rows'];r=decide(raw,plans[fam]);t=r['tick'];b=8 if t is None or r['winner']!=k else t
        rows.append(dict(source=k,winner=r['winner'],tick=t,previous_active_tick=r['previous_active_tick'],blind_correct=r['winner']==k,route_agrees=r['winner']==k,full_spikes=sum(int(unpack(z['lanes']['spikes']).sum()) for z in raw),counterfactual_prefix_spikes=sum(int(unpack(z['lanes']['spikes']).sum()) for z in raw[:b]),counterfactual_prefix_ticks=b))
    out[m]=dict(attempts=len(s),blind_decided=sum(x['winner'] is not None for x in rows),blind_wrong=sum(x['winner'] is not None and not x['blind_correct'] for x in rows),route_agreement=sum(x['route_agrees'] for x in rows),counterfactual_ticks=sum(x['counterfactual_prefix_ticks'] for x in rows),counterfactual_spikes=sum(x['counterfactual_prefix_spikes'] for x in rows),full_spikes=sum(x['full_spikes'] for x in rows),rows=rows)
 return dict(seed=c['manifest']['seed'],scope='read-only archived prefix, hypothetical omitted ticks; no native stop or energy claim',modes=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps([evaluate(json.loads(x.read_text())['capture']) for x in a.paths],sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
