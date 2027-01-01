"""Tiny same-owner diagnostic, independent of failed 13801 cache evaluation.

No omitted paths or repair of prior learned pin. Full snapshots held in RAM
for exact typed tree comparison. Synthetic public fixture only.
"""
import argparse,json,contextlib
from pathlib import Path
from functools import wraps
from collections import Counter
from .native_query_session import base,req,data_sha256,PROFILES,TokenizedDialogPair,integrated,flat,blob,INTEGRATED_BLOB,FLAT_BLOB
SEED=13811

def compare(a,b):
    out=[];counts=Counter()
    def walk(a,b,p):
        if type(a) is not type(b):
            out.append(dict(path=list(map(repr,p)),kind='type',a=type(a).__name__,b=type(b).__name__));return
        if isinstance(a,dict):
            counts['dicts']+=1
            ak={data_sha256(k):k for k in a};bk={data_sha256(k):k for k in b}
            if ak.keys()!=bk.keys():out.append(dict(path=list(map(repr,p)),kind='keys',a=[repr(ak[k]) for k in ak.keys()-bk.keys()],b=[repr(bk[k]) for k in bk.keys()-ak.keys()]))
            for k in sorted(ak.keys()&bk.keys()):walk(a[ak[k]],b[bk[k]],p+(ak[k],))
        elif isinstance(a,(list,tuple)):
            counts['sequences']+=1
            if len(a)!=len(b):out.append(dict(path=list(map(repr,p)),kind='length',a=len(a),b=len(b)))
            for i,(x,y) in enumerate(zip(a,b)):walk(x,y,p+(i,))
        else:
            counts['leaves']+=1;h1=data_sha256(a);h2=data_sha256(b)
            if h1!=h2:
                c=dict(path=list(map(repr,p)),kind=type(a).__name__,a=h1,b=h2)
                if isinstance(a,(str,int,float,bool,type(None))):c.update(a_literal=repr(a),b_literal=repr(b))
                out.append(c)
    walk(a,b,());return dict(counts=dict(counts),differences=out)

@contextlib.contextmanager
def actual_clock(core,ledger):
    cls=type(core);names=('_single_tick_cortical_step','_present_language_window')
    orig={name:getattr(cls,name) for name in names};depth=0
    def wrap(name):
        fn=orig[name]
        @wraps(fn)
        def tick(self,*a,**kw):
            nonlocal depth
            if self is not core:return fn(self,*a,**kw)
            t=int(self.chemistry.tick);outer=depth==0;depth+=1
            try:return fn(self,*a,**kw)
            finally:
                depth-=1;d=int(self.chemistry.tick)-t
                if outer and d:ledger.append(d)
        return tick
    for name in names:setattr(cls,name,wrap(name))
    try:yield
    finally:
        for name in names:setattr(cls,name,orig[name])

def run(assets,path):
    req(blob(integrated.__file__)==INTEGRATED_BLOB and blob(flat.__file__)==FLAT_BLOB,'exact HMT14')
    c=base.make_core(SEED,assets);states=[]
    prompt='Module Alice performs carry in garden. Report the badge.';response='gold'
    r=dict(seed=SEED,prompt=prompt,response=response,scope='one synthetic source lesson twice; same owner restored; full typed export, no exclusions; no cache or generation evaluation',runtime_blobs=dict(integrated=INTEGRATED_BLOB,flat=FLAT_BLOB),prospective_gate='exact initial pin before both arms; compare every full typed leaf; never ignore difference in full pin',arms=[])
    try:
        c.configure_online_learning(enabled=False)
        p=c.encode_text(prompt);q=c.encode_text(response)
        for i in p+q:c.get_vec64(i)
        init=c.export_runtime_state();pin=data_sha256(init);r['initial_pin']=pin
        for arm in (0,1):
            if arm:c.load_runtime_state(init,remove_missing_attributes=True,_transactional=False)
            before=data_sha256(c.export_runtime_state());req(before==pin,'exact initial owner restore')
            ledger=[];t=int(c.chemistry.tick);ct=int(c.moe_cortex.global_clock_tick)
            with actual_clock(c,ledger):
                c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('blue-pin-diagnostic',p,q)],wave_idx=1,training_modules=PROFILES['fullwindow_bank'][2])
            ticks=int(c.chemistry.tick)-t;r['attempt']=dict(ticks=ticks,step_deltas=ledger,cortical_ticks=int(c.moe_cortex.global_clock_tick)-ct);req(sum(ledger)==ticks==r['attempt']['cortical_ticks'],'exact physical clock ledger')
            states.append(c.export_runtime_state());after=data_sha256(states[-1])
            r['arms'].append(dict(initial_pin=before,learned_pin=after,actual_ticks=ticks,step_deltas=ledger))
        r['comparison']=compare(*states);r['full_equal']=r['arms'][0]['learned_pin']==r['arms'][1]['learned_pin']
        r['verified_training_ticks']=sum(a['actual_ticks'] for a in r['arms']);r['status']='complete'
    except Exception as e:
        r['status']='refused';r['error']=repr(e);r['verified_training_ticks']=sum(a['actual_ticks'] for a in r['arms']);raise
    finally:
        path.write_text(json.dumps(r,indent=2,allow_nan=False));c.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.assets,a.out)
