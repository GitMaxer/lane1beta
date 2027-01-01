"""Reachability-guided experimental calibration, not runtime phase steering.
Use one FIT-source read-only probe per predeclared candidate clock to select
K informative states by optimistic physical reachability ONLY. Compare
uniform/random K with equal tested cases; CAL/HELD new combinations, no held
outcome used for selection. Fit policies from the earlier isolated FIT run.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest
from reachable_scan import fork as bound_fork
from learned_scan import campaign,cal_gate,TRAIN,PHASE_FIT,PHASE_CAL,PHASE_HELD
USED=set(PHASE_FIT+PHASE_CAL+PHASE_HELD)
CAL_GRID=tuple(x for x in range(0,200,4) if x not in USED)
TEST_GRID=tuple(x for x in range(1,202,4) if x not in USED and x not in CAL_GRID)
K=8
FRESH=((0,3,6),(3,0,6),(1,4,7),(1,7,4),(2,5,0),(0,5,2),(4,6,1),(6,4,1))
FRESH_CAL=tuple(tuple(i+8 for i in k) for k in FRESH)
FRESH_HELD=tuple(tuple(i+16 for i in k) for k in FRESH)

def probe(q,src,seed,w,grid):
    start=_checkpoint(q);history=0;ticks=0;rows=[]
    with q.evaluation_context(strict_content=True):
      for ph in grid:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);a=bound_fork(q,src,FIT[0],'typed',seed,anchor,w,angle=.35);ticks+=1
        u=sum(int(x['up'].sum()) for x in a['reach'].values());d=sum(int(x['down'].sum()) for x in a['reach'].values())
        # Optimistic bound only: no emitted spike identity/count used for rank.
        rows.append(dict(phase=ph,up=u,down=d,reachable=u+d,opponent_possible=min(u,d)>0))
    if _checkpoint(q)!=start or _native_sha(q)!=w:raise RuntimeError('probe rollback')
    return dict(rows=rows,actual_ticks=ticks,history_ticks=history)

def select(probes,seed,k=K):
    rows=probes['rows'];n=len(rows);k=min(k,n)
    active=sorted(sorted(rows,key=lambda x:(-int(x['opponent_possible']),-x['reachable'],x['phase']))[:k],key=lambda x:x['phase'])
    uniform=[rows[i] for i in np.linspace(0,n-1,k,dtype=int)];rng=np.random.default_rng(seed);random=[rows[i] for i in sorted(rng.choice(n,size=k,replace=False))]
    return {m:[x['phase'] for x in r] for m,r in [('active',active),('uniform',uniform),('random',random)]}

def subset(c,phases):
    return dict(evidence=[p['event_credit'] for r in c['phases'] if r['prefix_ticks'] in phases for p in r['role_pairs']])

def run(seed,root,fit_file,quick=False):
    previous=json.loads(Path(fit_file).read_text());pol=tuple(previous['fitted']);q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q)
    try:
      if previous['seed']!=seed or previous['source_sha']!=src.table_sha or previous['weight_sha']!=w:raise RuntimeError('previous FIT owner/source mismatch')
      p=probe(q,src,seed,w,CAL_GRID[:6] if quick else CAL_GRID);sel=select(p,seed,k=2 if quick else K);ph=sorted(set(sum(sel.values(),[])));ca=dict(typed=TRAIN['typed'],fixed=TRAIN['fixed'],fixed_sham=TRAIN['fixed_sham'],fitted=(pol,'direct'),fitted_sham=(pol,'sham'));control={'fixed':('fixed','fixed_sham'),'fitted':('fitted','fitted_sham')}
      c=campaign(q,src,seed,ph,FRESH_CAL,ca,control,'ACTIVE_CAL_UNION',w);gates={};reports={}
      for m,phases in sel.items():gates[m],reports[m]=cal_gate(subset(c,phases),pol)
      print('active cal',seed,'pol',pol,'gates',gates,'selectors',sel,flush=True)
      t=probe(q,src,seed,w,TEST_GRID[:6] if quick else TEST_GRID);tsel=select(t,seed+10000,k=2 if quick else K);tph=sorted(set(sum(tsel.values(),[])))
      he=dict(ca,analytic=TRAIN['analytic'],analytic_sham=TRAIN['analytic_sham']);hc=dict(control,analytic=('analytic','analytic_sham'))
      # Dedupe equal policies for compute: if a calibration gate equals fixed
      # or fitted, reuse its already observed real held arm, rather than a
      # redundant biological tick. Record aliases explicitly.
      aliases={}
      for m,gate in gates.items():
        name='gated_'+m
        if gate==(0.,0.):aliases[name]='fixed';aliases[name+'_sham']='fixed_sham'
        elif gate==pol:aliases[name]='fitted';aliases[name+'_sham']='fitted_sham'
        elif gate==(1.,1.):aliases[name]='analytic';aliases[name+'_sham']='analytic_sham'
        else:he[name]=(gate,'direct');he[name+'_sham']=(gate,'sham');hc[name]=(name,name+'_sham')
      h=campaign(q,src,seed,tph,FRESH_HELD,he,hc,'ACTIVE_HELD_UNION',w)
      for a in (c,h):del a['evidence']
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('whole active calibration rollback')
      return dict(seed=seed,previous_fitted=pol,gates=gates,gate_reports=reports,cal_probes=p,held_probes=t,cal_selection=sel,held_selection=tsel,aliases=aliases,campaigns=[c,h],actual_ticks=p['actual_ticks']+t['actual_ticks']+c['actual_ticks']+h['actual_ticks'],source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--fit-file',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.fit_file,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
