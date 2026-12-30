"""Actual observed-source routing of detached exact native projector column bank."""
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
import hashlib,json
from proposal import SourceScope
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from native_flat_scope import require,t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from native_dht_source_witness import source_proof

def digest(bank):
    bank._base();rows=[]
    for key,(cols,w,pins) in bank.banks.items():
        require(t_sha(cols)==pins[0]and t_sha(w)==pins[1],'exact current private bank receipt')
        rows.append((key,pins,len(cols)))
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()

class NativeSourceSynapticBank:
    def __init__(self,core,bridge,new_identity,capacity=1024,packed_reads=False):
        require(core is bridge.core and type(new_identity)is str and new_identity and type(packed_reads)is bool,'original actual source bank owner')
        self.core=core;self.bridge=bridge;self.new_identity=new_identity;self.packed_reads=packed_reads;self.packed_trace=[]
        self.bank=ExactSynapticBank(core.spiking_language_loop,capacity,max_banks=1);self.trace=[]
    @contextmanager
    def scope(self):
        bridge=self.bridge;core=self.core;loop=core.spiking_language_loop
        old_bind=SourceScope.bind_selected;old_scope=bridge.scope;old_learn=SpikingLanguageLoop.learn;old_prepare=core._prepare_language_sequence;old_predict=loop.predict
        entry=None
        @contextmanager
        def scope(sid,**kwargs):
            nonlocal entry
            require(entry is None,'no nested source synaptic bank scope')
            writing=bool(kwargs.get('writing',False));self.bank._base();before=digest(self.bank)
            try:
                with old_scope(sid,**kwargs) as call:
                    with ExitStack()as stack:
                        entry=dict(call=call,sid=sid,writing=writing,stack=stack,opened=False,binding=None)
                        yield call
                        if writing:require(entry['opened'],'new native teacher did not obtain current source bank')
                self.bank._base();after=digest(self.bank)
                if not writing:require(after==before,'actual readonly source bank unchanged')
                self.trace.append(dict(source=sid,writing=writing,admitted=entry['opened'],before=before,after=after))
            finally:entry=None
        def bind(src,owner,p,selected):
            result=old_bind(src,owner,p,selected)
            if owner is not core:return result
            require(entry is not None and bridge.active is entry['call'],'source bank exact current call')
            call=entry['call'];binding=(src,p,selected,call)
            if entry['opened']:
                require(all(x is y for x,y in zip(binding,entry['binding'])),'source changed after private bank admission')
                return result
            if p.cue.identity!=self.new_identity:return result
            if entry['binding'] is not None:require(all(x is y for x,y in zip(binding,entry['binding'])),'source changed before private bank admission')
            entry['binding']=binding
            return result
        def prepare(q_vec,*args,**kw):
            require(entry is not None and bridge.active is entry['call'],'source bank exact physical preparation scope')
            binding=entry['binding']
            if binding is None:
                require(not entry['writing'],'current selected new source required before physical teacher prep')
                return old_prepare(q_vec,*args,**kw)
            proof=source_proof(core,bridge,binding)
            if proof is None:
                require(not entry['writing']and not entry['opened'],'current fact/source required before new native teacher')
                return old_prepare(q_vec,*args,**kw)
            require(t_sha(q_vec.detach().float().flatten())==proof['selected_sha'],'actual physical preparation must equal exact selected source')
            if not entry['opened']:
                permit=BankPermit(loop,self.new_identity,proof['source_id'],proof['revision'],proof['raw_sha'],proof['fact_evidence'],entry['call'])
                def supplier():
                    return permit if source_proof(core,bridge,binding)==proof else None
                packed=self.packed_reads and not entry['writing']
                if not packed:entry['stack'].enter_context(self.bank.scope(self.new_identity,permit,supplier,writing=entry['writing']))
                else:entry['stack'].enter_context(patch.object(loop,'predict',predict))
                entry.update(opened=True,permit=permit,supplier=supplier,packed=packed)
            return old_prepare(q_vec,*args,**kw)
        def learn(owner,*args,**kwargs):
            if owner is loop:
                require(entry is not None and entry['writing']and entry['opened']and self.bank.active,
                        'actual source teacher refused before shared native projector access')
            return old_learn(owner,*args,**kwargs)
        def predict(out,token_ids,mode=None):
            require(entry is not None and entry.get('packed',False)and not entry['writing']and tuple(token_ids)==self.bank.token_order and mode in (None,'normal'),'exact ordered no-credit packed native route')
            from guarded_packed_bank_read import read
            z=read(self.bank,self.new_identity,entry['permit'],entry['supplier'],out,native_predict=lambda o,ids:old_predict(o,ids,mode))
            self.packed_trace.append(dict(source=entry['sid'],scores_sha=t_sha(z),no_work_materialized=True))
            return z
        with ExitStack()as stack:
            stack.enter_context(patch.object(bridge,'scope',scope));stack.enter_context(patch.object(SourceScope,'bind_selected',bind));stack.enter_context(patch.object(core,'_prepare_language_sequence',prepare));stack.enter_context(patch.object(SpikingLanguageLoop,'learn',learn))
            yield self
    def close(self):self.bank.close()
