"""Independent explicit role factorization, applied solely to native W writer."""
import functools,sys,json
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256 as sha
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
arm='stock'
scope={'wave':None,'receipt':None}
def factor_error(scores,target,eos):
    assert scores.ndim==1 and torch.isfinite(scores).all()
    z=scores.clone();z[eos]=-torch.inf
    if target!=eos:
        f=-torch.softmax(z,0);f[target]+=1
        g=torch.sigmoid(scores[eos]-scores[target])
        f[target]+=g;f[eos]-=g
    else:
        f=torch.zeros_like(z);other=int(z.argmax())
        g=torch.sigmoid(scores[other]-scores[eos])
        f[eos]+=g;f[other]-=g
    return f
def metrics(x,t):
    v=x.detach().double();o=v.clone();o[t]=-torch.inf
    return {'sha':sha(x),'winner':int(v.argmax()),'target':int(t),'rank':1+int((v>v[t]).sum()),'margin':float(v[t]-o.max())}
def install(out):
    original=sl._update_projector;ol=sl.SpikingLanguageLoop.learn;ot=Flat.train_wave_with_neuromodulator_reward
    def emit(**kw):print(json.dumps({'arm':arm,'wave':scope['wave'],**kw},allow_nan=False),file=out,flush=True)
    @functools.wraps(ot)
    def train(self,pairs,wave_idx=1,*args,**kw):
        assert scope['wave'] is None
        scope['wave']=int(wave_idx);scope['eos']=self.eos_token_id
        try:return ot(self,pairs,wave_idx,*args,**kw)
        finally:scope['wave']=None
    @functools.wraps(ol)
    def learn(self,cortical_out,target_token,*args,**kw):
        if scope['wave'] is None or scope['wave']<=3:return ol(self,cortical_out,target_token,*args,**kw)
        fr=sys._getframe(1)
        while fr is not None and fr.f_code.co_name!='_train_wave_with_neuromodulator_reward':fr=fr.f_back
        assert fr is not None
        loc=fr.f_locals;prefix=list(loc['prefix']);target=int(target_token);eos=int(scope['eos'])
        assert (target!=eos and len(prefix)==0) or (target==eos and len(prefix)==1)
        receipt=sl._PREDICTIONS.get(self);bound=receipt is not None and receipt[0] is cortical_out
        assert bound
        assert self.token_ids==list(range(50257))
        eventful=bool(self.last_spike_nonzero)
        p=None;read=None;old=None
        if eventful:
            scores=receipt[2].detach();read=self.decoder_input(self.last_features).detach().clone()
            old=(read.to(self.w_projector)@self.w_projector).detach()
            assert torch.equal(old,scores), (float((old-scores).abs().max()),target)
            f=factor_error(scores,target,eos)
            e=-torch.softmax(scores,0);e[target]+=1
            assert float(e.norm())>0 and torch.isfinite(f).all()
            scope['receipt']={'W':self.w_projector,'read':read,'native_error':e,'factor':f,'change':None}
            p=metrics(scores,target)
        try:
            res=ol(self,cortical_out,target_token,*args,**kw)
            rr=scope['receipt']
            change=rr['change'] if rr is not None else None
            if res['updated']:assert eventful and change is not None
            post=metrics((read.to(self.w_projector)@self.w_projector).detach(),target) if res['updated'] else None
            if change is not None:assert change['applied']==res['readout_applied_delta_norm']
            emit(target=target,prefix=prefix,role='STOP' if target==eos else 'CONTINUE',pair_index=loc.get('pair_index'),eventful=eventful,bound=bound,updated=bool(res['updated']),pre=p,post_same_read=post,change=change,frames=[int(f.tick_id)for f in cortical_out.zone_event_frames])
            return res
        finally:scope['receipt']=None
    @functools.wraps(original)
    def update(weights,features,error,gain,**kw):
        rr=scope['receipt']
        if rr is None:return original(weights,features,error,gain,**kw)
        assert weights is rr['W'] and torch.equal(features,rr['read']) and torch.equal(error,rr['native_error'].to(error))
        assert rr['change'] is None and kw.get('optimizer','sgd')=='sgd' and kw.get('weight_decay',0.)==0.
        f=rr['factor'].to(error);scale=float(f.norm()/error.norm())
        e=error if arm=='stock' else error*scale if arm=='norm-sham' else f
        result=original(weights,features,e,gain,**kw)
        rr['change']={'stock_error_norm':float(error.norm()),'factor_error_norm':float(f.norm()),'actual_error_norm':float(e.norm()),'native_gain':float(gain),'scale':scale,'cosine_to_CE':float(torch.nn.functional.cosine_similarity(e,error,dim=0)), 'raw':float(result[0]),'applied':float(result[1])}
        return result
    sl._update_projector=update;sl.SpikingLanguageLoop.learn=learn;Flat.train_wave_with_neuromodulator_reward=train
    return lambda:(setattr(sl,'_update_projector',original),setattr(sl.SpikingLanguageLoop,'learn',ol),setattr(Flat,'train_wave_with_neuromodulator_reward',ot))
def cross(w0,w1,r0,r1,label,emit):
    for a,b in zip(r0,r1):
        assert a['case_id']==b['case_id']
        pa=a['distributions'][0];pb=b['distributions'][0]
        if not (pa['eventful'] and pb['eventful'] and pa['prefix']==pb['prefix']==[]):
            emit({'stage':'cross','arm':arm,'label':label,'case':a['case_id'],'status':'abstain_unavailable'});continue
        x=torch.tensor(pa['read']['values'],dtype=w0.dtype);y=torch.tensor(pb['read']['values'],dtype=w0.dtype)
        s00=x@w0;s11=y@w1
        q00=sha(s00)==pa['score_sha'];q11=sha(s11)==pb['score_sha']
        target=int(a['target'])
        # Case target is stored in the native full-rank receipt.
        if target is None:
            target=int(a['full_rank'][0]['target_id'])
        if q00 and q11:
            scores={'Wpre_Rpre':metrics(s00,target),'Wpre_Rpost':metrics(y@w0,target),'Wpost_Rpre':metrics(x@w1,target),'Wpost_Rpost':metrics(s11,target)}
        else:scores=None
        emit({'stage':'cross','arm':arm,'label':label,'case':a['case_id'],'status':'qualified' if scores else 'abstain_hash_mismatch','native_pre_exact':q00,'native_post_exact':q11,'read_cos':float(torch.nn.functional.cosine_similarity(x,y,dim=0)), 'scores':scores})
