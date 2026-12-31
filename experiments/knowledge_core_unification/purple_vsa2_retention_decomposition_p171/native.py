import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD,STATES,TRAIN_T,test_rows
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.app.data import TokenizedDialogPair
SEEDS=(10649,10739)
def run(core,seed,torch):
    loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
    core.online_learning_enabled=False;core.external_online_learning_allowed=False
    train=[(t.format(a,b),label) for a,b,label in STATES for t in TRAIN_T];ticks=0;eval_ticks=0
    def wave(rows,i,stage):
        nonlocal ticks
        pairs=[TokenizedDialogPair('p155-'+stage+'-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(rows)]
        t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');ticks+=int(core.chemistry.tick)-t
    def eval(rows):
        nonlocal eval_ticks
        q=test_rows(core,rows,torch);eval_ticks+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for r in q);return q
    for i in range(1,17):
        wave(OLD,i,'old')
        if i in (2,4,8):eval(OLD);eval(OLD_HELD)
    def probe():
        cls=type(core);teacher0=cls.teacher_forced_likelihood;dist0=cls._language_token_distribution;lc=type(loop);predict0=lc.predict;active=None;rows=[];raw=[]
        def teacher(self,prompt,reference,**kwargs):
            nonlocal active
            if self is not core:return teacher0(self,prompt,reference,**kwargs)
            active=dict(target=self.encode_text(reference)[0],source=sha256(prompt.encode()).hexdigest(),r=[])
            try:r=teacher0(self,prompt,reference,**kwargs);assert len(active['r'])==2;rows.append(active['r']);return r
            finally:active=None
        def predict(self,cortical_out,token_ids,mode=None):
            ans=predict0(self,cortical_out,token_ids,mode)
            if self is loop and active is not None:
                x=self.decoder_input(self.last_features).detach().float().cpu().contiguous().clone();raw.append((x,ans.detach().float().cpu().clone(),tuple(token_ids)))
            return ans
        def dist(self,q,prefix,pos,*args,**kwargs):
            before=len(raw);result=dist0(self,q,prefix,pos,*args,**kwargs)
            if self is core and active is not None:
                ids,logits,out,l5=result;assert len(raw)==before+1;x,z,tokens=raw.pop();assert len(ids)==len(logits)==len(tokens)==50257 and tuple(ids)==tokens
                ev=bool(self.last_token_evidence_trace[-1].get('mesh_event_available',False));active['r'].append(dict(x=x,z=z,actual=logits.detach().float().cpu().clone(),event=ev,target=active['target'],source=active['source'],position=int(pos),ticks=len(out.zone_event_frames)))
            return result
        cls.teacher_forced_likelihood=teacher;cls._language_token_distribution=dist;lc.predict=predict
        try:r=eval(OLD)+eval(OLD_HELD)
        finally:cls.teacher_forced_likelihood=teacher0;cls._language_token_distribution=dist0;lc.predict=predict0
        assert len(rows)==len(r)==6 and not raw;return r,rows
    old,pre=probe();W0=loop.w_projector.detach().clone();ids=tuple(loop.token_ids);print(seed,'old16',sum(r['free_correct'] for r in old[:4]),sum(r['free_correct'] for r in old[4:]),flush=True)
    for i in range(17,20):wave(train,i,'new')
    after,post=probe();W1=loop.w_projector.detach().clone();assert tuple(loop.token_ids)==ids;delta=W1-W0;print(seed,'new3 retention',sum(r['free_correct'] for r in after[:4]),sum(r['free_correct'] for r in after[4:]),flush=True)
    e=ids.index(int(core.eos_token_id));result=[]
    def rank(z,j):return int((z>z[j]).sum())+1
    for i,(before,then) in enumerate(zip(pre,post)):
        for a,b in zip(before,then):
            x0,x1=a['x'],b['x'];j=ids.index(a['target']);t,r=(j,e) if a['position']==0 else (e,j)
            z00=x0@W0;z11=x1@W1;assert torch.allclose(z00,a['z'],rtol=1e-5,atol=2e-5) and torch.allclose(z11,b['z'],rtol=1e-5,atol=2e-5)
            z01=x0@W1;z10=x1@W0;dw=x0@delta;dx=(x1-x0)@W0;couple=(x1-x0)@delta;err=float((z11-z00-dw-dx-couple).abs().max());assert err<1e-4
            def margin(z):return float(z[t]-z[r])
            result.append(dict(source=a['source'],held=i>=4,acquired=old[i]['free_correct'],retained=after[i]['free_correct'],position=a['position'],event_before=a['event'],event_after=b['event'],feature_cos=float(torch.dot(x0,x1)/(x0.norm()*x1.norm())) if float(x0.norm()*x1.norm())>0 else None,feature_delta=float((x1-x0).norm()),raw_ranks=[rank(z,t) for z in (z00,z01,z10,z11)],native_ranks=[rank(a['actual'],t),rank(b['actual'],t)],margin_before=margin(z00),margin_after=margin(z11),weight_contribution=margin(dw),feature_contribution=margin(dx),interaction=margin(couple),algebra_max_err=err,feature_sha_before=sha256(x0.numpy().astype('<f4').tobytes()).hexdigest(),feature_sha_after=sha256(x1.numpy().astype('<f4').tobytes()).hexdigest()))
    return dict(seed=seed,training_ticks=ticks,evaluation_ticks=eval_ticks,old=old,after=after,rows=result,weight_delta=float(delta.norm()),old_qualified=sum(r['free_correct'] for r in old[:4])==4)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P171_native_retention_decomposition',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
