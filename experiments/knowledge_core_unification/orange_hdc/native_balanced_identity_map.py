"""Frozen new-identity sign mask, same actual source proof on forward and transpose."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_identity_map import identity_mask,ANCHOR
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS

class NativeBalancedIdentityMAP:
    def __init__(self,core,bridge,new_identity,sign,identity_override=None):
        require(core is bridge.core and type(new_identity)is str and new_identity!=ANCHOR
                and type(sign)is torch.Tensor and sign.shape==(516,)and bool((sign.abs()==1).all()),
                'bounded frozen new observed identity factor')
        require(identity_override is None or identity_override=={ANCHOR:new_identity,new_identity:ANCHOR},
                'exact paired source identity swap')
        self.core=core;self.bridge=bridge;self.new_identity=new_identity
        self.sign=sign.detach().cpu().contiguous().clone();self.sign_sha=t_sha(self.sign)
        self.identity_override=identity_override;self.summary={};self.cache={}
        self.hops=[]

    def _check_parameters(self):
        require(t_sha(self.sign)==self.sign_sha,'frozen optimized identity code')

    def _mask(self,vector,role,context,operation,applied,dim):
        x=identity_mask(dim,role,context,operation,applied,'context_only').to(vector)
        return x*self.sign.to(vector)if applied==self.new_identity else x

    def _transform(self,vector,mask,proof,transpose=False):
        return vector if mask is None else vector*mask

    @contextmanager
    def scope(self):
        c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected
        old_decoder=SpikingLanguageLoop.decoder_input;old_predict=SpikingLanguageLoop.predict;old_learn=SpikingLanguageLoop.learn
        selected=None;active=None;stamp=None;hop=-1
        require(getattr(loop,'decoder_axis',None)is None,'identity MAP transpose requires identity original axis')
        def bind(source,owner,proposal,actual_selected):
            nonlocal selected
            result=old_bind(source,owner,proposal,actual_selected)
            if owner is c:
                call=self.bridge.active
                require(call is not None and source.declaration.source_id==call.source_id
                        and proposal.qualification=='source_only'and proposal.slot_permit is None,
                        'unbound native identity source')
                require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,
                        'current selected identity receipt')
                selected=(source,proposal,actual_selected,call)
            return result
        def current():
            self._check_parameters()
            call=self.bridge.active
            if selected is None or call is None:return None
            source,p,actual,old_call=selected
            if (call is not old_call or source.declaration.source_id!=call.source_id or call.proposal is not p
                    or call.selected is not actual or not source.validate_current(c,p)
                    or source.resolve_selected(c,actual)is not p):return None
            return selected
        def same(a,b):
            return a is None and b is None or (a is not None and b is not None and all(x is y for x,y in zip(a,b)))
        def mask_for(vector,proof):
            call=self.bridge.active;sid=None if call is None else call.source_id
            receipt=self.summary.setdefault(str(sid),dict(admitted=0,unbound=0,mask_sha=None))
            if proof is None:
                receipt['unbound']+=1;return None
            _,p,_,_=proof;identity=p.cue.identity;context=p.context.identity;role=p.cue.role;operation=p.operation
            applied=self.identity_override.get(identity,identity)if self.identity_override is not None else identity
            key=(role,context,operation,applied,loop.d_features,str(vector.device),str(vector.dtype));mask=self.cache.get(key)
            if mask is None:
                mask=self._mask(vector,role,context,operation,applied,loop.d_features)
                self.cache[key]=mask;require(torch.equal(vector*mask*mask,vector),'actual identity inverse')
            sha=t_sha(mask)
            if receipt['mask_sha']is None:
                receipt.update(mask_sha=sha,literal_context=context,literal_identity=identity,applied_identity=applied,
                               role=role,operation=operation,source_revision=p.cue.revision)
            require(receipt['mask_sha']==sha,'identity source transform changed')
            receipt['admitted']+=1
            return mask
        def predict(owner,out,*args,**kwargs):
            nonlocal active,stamp,hop
            if owner is not loop:return old_predict(owner,out,*args,**kwargs)
            require(active is None,'no nested actual source prediction')
            stamp=None;hop+=1;active=dict(kind='predict',out=out,count=0)
            try:
                result=old_predict(owner,out,*args,**kwargs)
                require(active['count']==1 and stamp is not None,'one actual decoder forward receipt')
                return result
            except BaseException:stamp=None;raise
            finally:active=None
        def learn(owner,out,*args,**kwargs):
            nonlocal active,stamp
            if owner is not loop:return old_learn(owner,out,*args,**kwargs)
            pending=_PREDICTIONS.get(loop)
            require(active is None and stamp is not None and stamp['out'] is out
                    and pending is not None and pending[0]is out and not stamp['used']
                    and self.bridge.active is stamp['call'] and same(current(),stamp['proof']),
                    'stale or foreign source before actual native learn')
            active=dict(kind='learn',out=out,count=0)
            try:
                result=old_learn(owner,out,*args,**kwargs)
                require(active['count']==(2 if result.get('updated')else active['count']),'actual scored forward/transpose count')
                stamp['used']=True
                self.hops.append(dict(hop=stamp['hop'],source=None if stamp['call']is None else stamp['call'].source_id,
                                      bound=stamp['proof']is not None,mask_sha=stamp['mask_sha'],learn_reads=active['count']))
                return result
            finally:active=None
        def decoder(owner,vector):
            nonlocal stamp
            raw=old_decoder(owner,vector)
            if owner is not loop:return raw
            require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,
                    'native physical geometry')
            proof=current();call=self.bridge.active;mask=mask_for(raw,proof);sha=None if mask is None else t_sha(mask);transpose=False
            if active is not None and active['kind']=='predict':
                require(active['count']==0,'one actual native forward');active['count']+=1
                stamp=dict(out=active['out'],call=call,proof=proof,mask_sha=sha,used=False,hop=hop,raw_sha=t_sha(raw))
            elif active is not None and active['kind']=='learn':
                require(stamp is not None and stamp['out']is active['out']and call is stamp['call']
                        and same(proof,stamp['proof'])and sha==stamp['mask_sha']and active['count']<2,
                        'actual source forward/transpose proof mismatch')
                if active['count']==0:require(t_sha(raw)==stamp['raw_sha'],'actual scored native feature unchanged')
                transpose=active['count']==1;active['count']+=1
            elif stamp is not None and call is stamp['call'] and vector is loop.last_features:
                require(same(proof,stamp['proof'])and sha==stamp['mask_sha'],'stale actual feature telemetry source')
            return self._transform(raw,mask,proof,transpose)
        with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder),patch.object(SpikingLanguageLoop,'predict',predict),patch.object(SpikingLanguageLoop,'learn',learn):
            yield self
