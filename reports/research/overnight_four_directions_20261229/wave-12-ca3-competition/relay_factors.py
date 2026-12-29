"""Actual integrated relay decomposition on same source input, old vs post-training."""
import argparse,copy,itertools,json
from pathlib import Path
import torch
import drift
from drift import local
from probe import clock,sha,vals,wt,PIN
from competition import bipolar,pre_score

base_capture=drift.capture
def factor_capture(o):
    c=o.core_organism;life=c.life
    frames,base_restore=base_capture(o)
    outer_tick=life.tick;trn=life.trn;fo=life.fo;ho=life.ho
    orig_trn=trn.step;orig_fo=fo.step;orig_ho=ho.step
    latest={}
    def trnstep(l6,ast=None,*args,**kwargs):
        prior=dict(act=vals(trn.act),l6_dc=vals(trn.l6_dc),elec_dc=vals(trn.elec_dc))
        out=orig_trn(l6,ast,*args,**kwargs)
        latest['trn']=dict(prior=prior,l6=vals(l6),ast=None if ast is None else vals(ast),
                            vigilance=float(kwargs.get('vigilance',.5)),gate=vals(out))
        return out
    def fostep(x,*args,**kwargs):
        # Actual FO owner state before this tick, copied only for detached parity.
        gate=fo.gate.clone();clone=copy.deepcopy(fo);clone._gate=torch.ones_like(fo._gate);clone._spindle_osc=None
        intrinsic=type(fo).step(clone,x,*args,**kwargs)
        out=orig_fo(x,*args,**kwargs)
        assert torch.equal(out,intrinsic*gate.unsqueeze(0))
        latest['fo']=dict(intrinsic=vals(intrinsic),output=vals(out),gate=vals(gate),mode=fo.mode,
                          boundary=bool(fo.telemetry['boundary_burst']),cause=fo.telemetry['burst_cause'],
                          ach=float(kwargs['ach']),ne=float(kwargs['ne']))
        return out
    def hostep(x,*args,**kwargs):
        out=orig_ho(x,*args,**kwargs)
        latest['ho']=dict(output=vals(out),input=vals(x),bg_release=float(kwargs['bg_release']))
        latest['criticality_gain']=float(life.criticality_gain) if life.cfg.criticality_control_enabled else 1.
        return out
    def tick(owner,x,*args,**kwargs):
        latest.clear();n=len(frames);out=outer_tick(owner,x,*args,**kwargs)
        assert len(frames)==n+1 and all(k in latest for k in ('trn','fo','ho','criticality_gain'))
        reconstructed=(torch.tensor(latest['fo']['output'])+life.cfg.higher_order_gain*torch.tensor(latest['ho']['output']))*latest['criticality_gain']
        assert sha(reconstructed)==frames[-1]['relay']['sha']
        latest['higher_order_gain']=life.cfg.higher_order_gain
        frames[-1]['relay_factors']=copy.deepcopy(latest)
        return out
    trn.step=trnstep;fo.step=fostep;ho.step=hostep;life.tick=tick
    def restore():
        trn.step=orig_trn;fo.step=orig_fo;ho.step=orig_ho;life.tick=outer_tick;base_restore()
    return frames,restore

def factor(old,new,h,anchors,owner):
    f0=old['relay_factors'];f1=new['relay_factors'];fs=[f0,f1]
    assert old['input_sha']==new['input_sha']
    # Use actual observed FO intrinsic, gate, HO and scalar gain. Recompute
    # exact native relay formula with all old or all new. Crossed variants are
    # detached causal mixture diagnostics, not physical organism ticks.
    results={}
    for intr,gate,ho,gain in itertools.product((0,1),repeat=4):
        intrinsic=torch.tensor(fs[intr]['fo']['intrinsic'])
        gatev=torch.tensor(fs[gate]['fo']['gate'])
        higher=torch.tensor(fs[ho]['ho']['output'])
        r=(intrinsic*gatev+f0['higher_order_gain']*higher)*fs[gain]['criticality_gain']
        if (intr,gate,ho,gain)==(0,0,0,0):assert sha(r)==old['relay']['sha']
        if (intr,gate,ho,gain)==(1,1,1,1):assert sha(r)==new['relay']['sha']
        z=old['ca3'];p=local(h,r,z['ach'],z['ado'],z['theta'])
        results[''.join(map(str,(intr,gate,ho,gain)))]=pre_score(p['cue'],anchors,owner)
    def cos(a,b):
        x=torch.tensor(a);y=torch.tensor(b)
        return float(torch.nn.functional.cosine_similarity(x,y,dim=0))
    return dict(cross=results,gate_cos=cos(f0['fo']['gate'],f1['fo']['gate']),
                intrinsic_cos=cos(f0['fo']['intrinsic'],f1['fo']['intrinsic']),fo_cos=cos(f0['fo']['output'],f1['fo']['output']),
                ho_cos=cos(f0['ho']['output'],f1['ho']['output']),relay_cos=cos(old['relay']['values'],new['relay']['values']),
                old_fo_norm=float(torch.tensor(f0['fo']['output']).norm()),new_fo_norm=float(torch.tensor(f1['fo']['output']).norm()),
                old_ho_norm=float(torch.tensor(f0['ho']['output']).norm())*f0['higher_order_gain'],
                new_ho_norm=float(torch.tensor(f1['ho']['output']).norm())*f0['higher_order_gain'],
                old_mode=f0['fo']['mode'],new_mode=f1['fo']['mode'],old_boundary=f0['fo']['boundary'],new_boundary=f1['fo']['boundary'],
                old_bg=f0['ho']['bg_release'],new_bg=f1['ho']['bg_release'],
                old_gate_mean=float(torch.tensor(f0['fo']['gate']).mean()),new_gate_mean=float(torch.tensor(f1['fo']['gate']).mean()),
                old_crit=f0['criticality_gain'],new_crit=f1['criticality_gain'])

def run(a,seed,group):
    drift.capture=factor_capture
    o,data,refs,unknown,geom=drift.train(a,seed,group);c=o.core_organism;h=c.life.hippo.episodic
    t0=clock(c);sll=int(c.spiking_language_loop.total_updates);weights=wt(h)
    anchors=[bipolar(torch.tensor([r['frames'][i]['ca3']['cue'] for r in data])) for i in (0,1)]
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    results=[]
    for i,prior in enumerate(data):
        with c.evaluation_context():r=drift.replay(o,prior['prompt'],prior)
        assert clock(c)==t0 and wt(h)==weights and int(c.spiking_language_loop.total_updates)==sll
        stages=[factor(prior['frames'][stage],r['frames'][stage],h,anchors[stage],i) for stage in (0,1)]
        results.append(dict(i=i,prompt=prior['prompt'],ticks=r['ticks'],stages=stages,old_frames=prior['frames'],new_frames=r['frames']))
        print('factor',seed,i,flush=True)
    return dict(seed=seed,group=group,training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in results),sll=sll,rows=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed,group in ((135,'base'),(137,'heldout')):
        r=run(a,seed,group);(a.dir/f'factor_{seed}.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
