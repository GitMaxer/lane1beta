"""Actual source-evidence HDC namespace, same-hop current source receipt."""
from contextlib import contextmanager
from unittest.mock import patch
import torch
from proposal import SourceScope
from native_flat_scope import require,t_sha
from native_context_map import atom
from native_identity_map import identity_mask
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS
MODES=('identity_context','epistemic')
ACTION_MODE='epistemic_action'

class NativeEpistemicMAP:
    def __init__(self,core,bridge,mode):
        require(core is bridge.core and mode in MODES+(ACTION_MODE,),'epistemic mode and owner')
        self.core=core;self.bridge=bridge;self.mode=mode;self.summary={};self.cache={};self.hops=[]
    @contextmanager
    def scope(self):
        c=self.core;loop=c.spiking_language_loop;old_bind=SourceScope.bind_selected;old_decoder=SpikingLanguageLoop.decoder_input
        old_predict=SpikingLanguageLoop.predict;old_learn=SpikingLanguageLoop.learn
        selected=None;active=None;stamp=None;hop=-1
        require(getattr(loop,'decoder_axis',None)is None,'epistemic MAP transpose requires identity original axis')
        def bind(source,owner,proposal,actual_selected):
            nonlocal selected
            result=old_bind(source,owner,proposal,actual_selected)
            if owner is c:
                call=self.bridge.active
                require(call is not None and source.declaration.source_id==call.source_id and proposal.qualification=='source_only'
                        and proposal.slot_permit is None,'unbound native epistemic source')
                require(source.validate_current(c,proposal)and source.resolve_selected(c,actual_selected)is proposal,'current selected evidence source')
                selected=(source,proposal,actual_selected,call)
            return result
        def state():
            call=self.bridge.active;sid=None if call is None else call.source_id;valid=False
            if selected is not None and call is not None:
                source,p,actual,old_call=selected
                valid=call is old_call and source.declaration.source_id==sid and call.proposal is p and call.selected is actual and source.validate_current(c,p) and source.resolve_selected(c,actual)is p
            if not valid:
                if call is None or not call.preparation or call.preparation[0].get('bound'):
                    return (call,None,'UNAVAILABLE',None,None,None,None,None)
                q=self.bridge.declared[sid];actual_ids=tuple(call.preparation[0].get('actual_source_ids',()))
                require(actual_ids==tuple(c.encode_text(q.prompt))and bool(actual_ids),'actual unqualified BPE source continuity')
                from epistemic_action import from_source_status
                action=from_source_status(getattr(q,'source_status',None),'UNQUALIFIED_SOURCE')if self.mode==ACTION_MODE else None
                return (call,None,'UNQUALIFIED_SOURCE',None,None,None,None,action)
            identity=p.cue.identity;context=p.context.identity;role=p.cue.role;operation=p.operation
            status,permit=self.bridge.fact_registry.qualify(self.bridge.query_registry,p.cue,p.context,operation)
            if permit is not None:
                try:require(status=='QUALIFIED'and self.bridge.fact_registry.current(permit,self.bridge.query_registry,p.cue,p.context,operation),'stale fact-status diagnostic')
                finally:self.bridge.fact_registry.release(permit)
            else:require(status!='QUALIFIED','qualified source lacks current fact permit')
            from epistemic_action import from_source_status
            action=from_source_status(self.bridge.declared[sid].source_status,status)if self.mode==ACTION_MODE else None
            return (call,selected,status,identity,context,role,operation,action)
        def same(a,b):
            if a[0]is not b[0]or a[2:]!=b[2:]:return False
            if a[1]is None or b[1]is None:return a[1]is b[1]
            return all(x is y for x,y in zip(a[1],b[1]))
        def mask_for(vector,s,record=True):
            call,proof,status,identity,context,role,operation,action=s;sid=None if call is None else call.source_id
            receipt=self.summary.setdefault(str(sid),dict(qualified=0,unqualified=0,unavailable=0,mask_sha=None,status=None))
            if status=='UNAVAILABLE':
                if record:receipt['unavailable']+=1
                return None
            qualified=proof is not None and status=='QUALIFIED'
            if record:
                if qualified:receipt['qualified']+=1
                else:receipt['unqualified']+=1
                if receipt['status']is None:receipt['status']=status
                else:require(receipt['status']==status,'evidence status changed during source arm')
            if self.mode=='identity_context' and proof is None:return None
            unqualified=self.mode in ('epistemic',ACTION_MODE)and not qualified
            if self.mode==ACTION_MODE and unqualified:require(action is not None,'typed current source evidence action')
            key=('epistemic-unqualified',action,loop.d_features,str(vector.device),str(vector.dtype))if unqualified else(role,context,operation,identity,loop.d_features,str(vector.device),str(vector.dtype))
            mask=self.cache.get(key)
            if mask is None:
                mask=(atom(loop.d_features,'epistemic-source-action',action)if unqualified and self.mode==ACTION_MODE else atom(loop.d_features,'epistemic-source-availability','unqualified')if unqualified else identity_mask(loop.d_features,role,context,operation,identity,'identity_context')).to(vector)
                self.cache[key]=mask;require(torch.equal(vector*mask*mask,vector),'evidence physical inverse')
            sha=t_sha(mask)
            if record:
                if receipt['mask_sha']is None:
                    receipt.update(mask_sha=sha,literal_context=context,literal_identity=identity,epistemic_axis=unqualified)
                    if self.mode==ACTION_MODE:receipt['epistemic_action']=action
                require(receipt['mask_sha']==sha,'epistemic transform changed within source')
            return mask
        def predict(owner,out,*args,**kw):
            nonlocal active,stamp,hop
            if owner is not loop:return old_predict(owner,out,*args,**kw)
            require(active is None,'nested epistemic predict');stamp=None;hop+=1;active=dict(kind='predict',out=out,count=0)
            try:
                result=old_predict(owner,out,*args,**kw);require(active['count']==1 and stamp is not None,'one actual epistemic forward');return result
            except BaseException:stamp=None;raise
            finally:active=None
        def learn(owner,out,*args,**kw):
            nonlocal active,stamp
            if owner is not loop:return old_learn(owner,out,*args,**kw)
            pending=_PREDICTIONS.get(loop)
            require(active is None and stamp is not None and stamp['out']is out and not stamp['used']
                    and pending is not None and pending[0]is out and same(state(),stamp['state']),
                    'epistemic source status changed before native learn')
            active=dict(kind='learn',out=out,count=0)
            try:
                result=old_learn(owner,out,*args,**kw)
                require(active['count']==(2 if result.get('updated')else active['count']),'actual epistemic transpose count')
                stamp['used']=True;self.hops.append(dict(hop=hop,status=stamp['state'][2],mask_sha=stamp['mask'],reads=active['count']));return result
            finally:active=None
        def decoder(owner,vector):
            nonlocal stamp
            raw=old_decoder(owner,vector)
            if owner is not loop:return raw
            require(raw is vector and getattr(owner,'decoder_axis',None)is None and vector.shape[-1]==owner.d_features,'native physical geometry')
            s=state();mask=mask_for(raw,s);sha=None if mask is None else t_sha(mask)
            if active is not None and active['kind']=='predict':
                require(active['count']==0,'one actual epistemic forward');active['count']+=1
                stamp=dict(out=active['out'],state=s,mask=sha,raw=t_sha(raw),used=False)
            elif active is not None and active['kind']=='learn':
                require(stamp is not None and stamp['out']is active['out']and same(s,stamp['state'])and sha==stamp['mask']and active['count']<2,'actual epistemic same-hop stamp')
                if active['count']==0:require(t_sha(raw)==stamp['raw'],'actual scored feature unchanged')
                active['count']+=1
            elif stamp is not None and s[0]is stamp['state'][0] and vector is loop.last_features:
                require(same(s,stamp['state'])and sha==stamp['mask'],'stale epistemic telemetry')
            return raw if mask is None else raw*mask
        with patch.object(SourceScope,'bind_selected',bind),patch.object(SpikingLanguageLoop,'decoder_input',decoder),patch.object(SpikingLanguageLoop,'predict',predict),patch.object(SpikingLanguageLoop,'learn',learn):
            yield self
