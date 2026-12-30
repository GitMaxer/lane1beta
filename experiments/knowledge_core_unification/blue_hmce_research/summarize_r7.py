#!/usr/bin/env python3
"""Aggregate R7 fixed predeclared variants without hold-selected tuning."""
import argparse,json
from pathlib import Path
from radial_transport import VARIANTS,TASKS,FAMILIES

def aggregate(paths):
    ds=[json.loads(p.read_text())for p in paths];out=dict(worlds=len(ds),sources=sum(d['source_rows']for d in ds),geometry_receipts=sum(d['geometry_receipts']for d in ds),elapsed_s=sum(d['elapsed_s']for d in ds),peak_rss_kib=max(d['peak_rss_kib']for d in ds),aggregate={},dose={},gates=[dict(seed=d['seed'],family=d['family'],gate=d['adaptive_gate'])for d in ds])
    for f in ('all',*FAMILIES):
        dd=[d for d in ds if f=='all'or d['family']==f];a={};out['aggregate'][f]=a
        if not dd:continue
        for v in VARIANTS:
            a[v]={};zz=[d['results'][v]['dose']for d in dd];out['dose'].setdefault(f,{})[v]={'abstain':sum(z['abstain']for z in zz),'n':sum(z['n']for z in zz),**{k:max(z[k]for z in zz)for k in ('max_angle_error','max_norm_error','max_orth_error','max_tangent_norm_error')},'tangent_channel_energies':{k:{'min':min(z['tangent_channel_energies'][k]['min']for z in zz),'mean':sum(z['n']*z['tangent_channel_energies'][k]['mean']for z in zz)/sum(z['n']for z in zz),'max':max(z['tangent_channel_energies'][k]['max']for z in zz)}for k in zz[0]['tangent_channel_energies']}}
            for panel in ('held_seen','held_pair','held_order','held_joint','held_unknown'):
                rr=[d['results'][v]['panels'][panel]for d in dd];p={'n':sum(r['n']for r in rr),'known':sum(r['known']for r in rr)}
                if panel!='held_unknown':p['tasks']={k:sum(r['tasks'][k]['correct']for r in rr)for k in TASKS}
                p['pairs']={}
                for key in ('role_pair','path_pair','paraphrase_pair'):
                    vv=[r['pairs'][key]for r in rr];p['pairs'][key]={k:sum(r[k]for r in vv)for k in vv[0]if isinstance(vv[0][k],int)}
                a[v][panel]=p
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(aggregate(a.paths),indent=2,sort_keys=True)+'\n')
