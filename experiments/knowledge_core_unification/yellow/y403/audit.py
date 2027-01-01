from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y399.phase import vector,MODES
from .geometry import plan,identify
LANES=('mesh_current','spikes','source_tags')
def evaluate(c):
    a=c['arms']['factor'];subjects=a['probe_subjects'];prs={(r['source'],r['mode']):r for r in a['prototypes']};hrs={(r['source'],r['mode']):r for r in a['read']};out={}
    for lane in LANES:
        plans={};protos={};modes={}
        def frames(r):return np.stack([vector(z,lane).reshape(-1) for z in r['rows']])
        for fam in ('keyed','cal_keyed'):
            p={s:frames(prs[s,fam]) for s in subjects};w,rec=plan(p);eligible=np.array(rec['eligible'],dtype=float);un=eligible/eligible.sum() if eligible.sum() else eligible;protos[fam]=p;plans[fam]=dict(record=rec,maximin=w.tolist(),uniform=un.tolist())
        for m in MODES:
            fam='cal_keyed' if m.startswith('cal_') else 'keyed';pp=protos[fam];p=plans[fam];rows={}
            for k in ('maximin','uniform'):
                res={s:identify(frames(hrs[s,m]),pp,p[k]) for s in subjects};rows[k]=dict(correct=sum(s==v for s,v in res.items()),attempts=len(subjects),abstained=sum(v is None for v in res.values()),by_source=res)
            modes[m]=rows
        out[lane]=dict(plans=plans,modes=modes)
    return dict(seed=c['manifest']['seed'],scope='archive-only phase geometry; no new native event',lanes=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps([evaluate(json.loads(x.read_text())['capture']) for x in a.paths],sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
