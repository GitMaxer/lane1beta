"""Exploratory P02 early credit localization. Raw reads/W stay in memory."""
import argparse,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import run as r

def diagnostic(assets,prior):
 seed=4021;mode='context';torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 assert r.runtime_source_sha256()==r.RUNTIME
 with tempfile.TemporaryDirectory(prefix='purple-p02-diag-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n,h in r.PUBLIC.items():assert r.hf(assets/'data/gpt2'/n)==h;shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=r.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   reg=r.Registry();src=[r.source(c,e,reg)for e in r.events(seed)];ro=c.dendritic_plateau_readout;scope=r.PilotScope(ro,reg,capacity=8);bank=r.capture_bank(ro);rows=()
   try:
    for s in src:
     if s['event'].source_id not in ('0:0:train','1:0:train'):continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND' and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in r.FIELDS:setattr(ro,k,getattr(bank,k).clone())
    at=[s for s in src if s['event'].split=='train'and s['event'].source_id.split(':')[1]in ('0','1')]
    ah=[s for s in src if s['event'].split=='held'and s['event'].source_id.split(':')[1]in ('0','1')]
    ids=[r.truth(c,seed,s)[1]for s in ah]
    checkpoints=[];learns=[];native_matches=[]
    def measure():
     # Snapshot five observed comparison columns only in memory. Never install
     # them, never compute an alternate response. Full actual logits already
     # calculated by the native receiver and independently checked by Route.
     l=c.spiking_language_loop;w=l.w_projector[:,ids+[c.eos_token_id]].detach().clone();before=r.owner(c);records=[];reads=[];results=[]
     with r.ExternalEvaluationBackupCache()as ca:
      for i,s in enumerate(ah):
       ret0=c._language_token_components;saved=[]
       def comp(*a,**kw):
        ret=ret0(*a,**kw);d=ret[0];logits=d.get('mesh_decoder',d.get('spiking'));x=l.decoder_input(l.last_features).detach().clone()
        if int(a[2])==0:
         assert torch.equal(logits,x@l.w_projector)
         own=ids[i];target=float(logits[own]);eos=float(logits[c.eos_token_id]);m=logits.clone();m[own]=-torch.inf
         saved.append((x,dict(rank=int((logits>logits[own]).sum().item())+1,margin=target-float(m.max()),target_minus_eos=target-eos,first_is_eos=int(logits.argmax())==c.eos_token_id,eventful=bool(l.last_spike_nonzero))))
        return ret
       with r.hook(c,'_language_token_components',comp):
        z=r.eval_one(c,scope,rows,s,mode,seed,ca)
       assert len(saved)==1
       x,z0=saved[0];records.append(dict(case=i,**z0,exact=z['exact'],first=z['first'],eos=z['eos']));reads.append(x);results.append(z)
     assert r.owner(c)==before
     return dict(records=records,reads=reads,W=w,results=results)
    first=measure();checkpoints.append(first)
    initial_match=json.loads(json.dumps(first['results'],allow_nan=False))==prior['panels']['initial']
    print('initial receipts match',initial_match,flush=True)
    for i,s in enumerate(r.schedule(at,1)):
     z=r.train_one(c,scope,rows,s,mode,seed,1);learns.append(z);native_matches.append(json.loads(json.dumps(z,allow_nan=False))==prior['lessons'][i]);m=measure();checkpoints.append(m)
     print('after lesson',i+1,'exact',sum(x['exact']for x in m['records']),'first',sum(x['first']for x in m['records']),'EOS-first',sum(x['first_is_eos']for x in m['records']),'match',native_matches[-1],flush=True)
    out=[]
    for i,a in enumerate(checkpoints):
     cosine=[float(F.cosine_similarity(a['reads'][k],a['reads'][k+1],dim=0))for k in (0,2)]
     out.append(dict(step=i,exact=sum(z['exact']for z in a['records']),first=sum(z['first']for z in a['records']),eos_first=sum(z['first_is_eos']for z in a['records']),partner_read_cosines=cosine,cases=a['records']))
    changes=[]
    for j in range(1,len(checkpoints)):
     a,b=checkpoints[j-1:j+1];lesson=learns[j-1];key=lesson['key'].replace('train','held');t=next(i for i,s in enumerate(ah)if s['event'].source_id==key)
     cells=[]
     for i,(xa,xb)in enumerate(zip(a['reads'],b['reads'])):
      # Compare fixed target-vs-EOS and target-vs-taught column contrast.
      for other,kind in [(4,'EOS'),(t,'taught')]:
       if other==i:continue
       wa=a['W'][:,i]-a['W'][:,other];wb=b['W'][:,i]-b['W'][:,other]
       aa=float(xa@wa);ab=float(xa@wb);ba=float(xb@wa);bb=float(xb@wb)
       cells.append(dict(case=i,rival_kind=kind,same_read_delta=ab-aa,same_weight_delta=ba-aa,realized_delta=bb-aa,old_new_read_cosine=float(F.cosine_similarity(xa,xb,dim=0))))
     changes.append(dict(step=j,trained_case=t,updates=lesson['updates'],cells=cells))
    return dict(status='EARLY_FOUR_LESSON_DIAGNOSTIC',seed=seed,mode=mode,initial_match=initial_match,native_lesson_matches=native_matches,stages=out,changes=changes,ticks=sum(x['ticks']for x in learns)+sum(z['ticks']for a in checkpoints for z in a['results']),updates=sum(x['updates']for x in learns),free_calls=sum(len(a['results'])for a in checkpoints))
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=diagnostic(a.assets,json.loads(a.prior.read_text()));a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print('FINISHED',d['ticks'],d['updates'],d['free_calls'],flush=True)
