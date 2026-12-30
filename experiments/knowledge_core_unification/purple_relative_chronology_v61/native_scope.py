"""P61 prospective physical control inside exact native G13cV2 read-only scope."""
import contextlib
import torch
from chronology_motor_factorial import OrderMotorFactorialScope,plan,valid64
from chronology_native_bridge import hook,tensor
from source_protocol_common import require
from ziwago.organism.evaluation_ownership import require_evaluation_access
from relative_path import arm_plan
class RelativeScope:
    def __init__(self,core,source,chronology,arm,emit):
        order,i,extra=arm_plan(arm);self.base=OrderMotorFactorialScope(core,source,chronology,order+'_A',lambda _:None,read_only=True)
        self.core=core;self.source=source;self.ch=chronology;self.arm=arm;self.order=order;self.insertion=i;self.extra=extra;self.emit=emit;self.ran=False;self.qualified=False
    @contextlib.contextmanager
    def scope(self):
        c=self.core;old_prep=c._prepare_language_sequence
        def prep(q,clause_poles=None,*args,**kwargs):
            require(not self.ran and kwargs.get('fast') is True,'one actual fast source preparation')
            pp=[q]if clause_poles is None else list(clause_poles)
            auth=self.base.authority(q,pp);forwarded,original,motor,motors,diag=plan(pp,self.base.a)
            self.ran=True;old_step=c._single_tick_cortical_step
            roles={r:v for r,v in zip(self.order,forwarded)};keys=self.base.a['stable_event_key_shas'];keymap=dict(zip('AB',keys));actual=[];original_seen=[]
            expected=[*forwarded,original];start=int(c.chemistry.tick)
            def forward(v,kind,role,*args,**kwargs):
                require(getattr(c,'learning_enabled',None)is False and c._evaluation_depth>0,'actual read-only physical boundary')
                require_evaluation_access(c)
                require(self.ch.ledger.sha()==self.ch.g13c_ledger_sha and all(x is y for x,y in zip(self.base.authority(q,pp),auth)),'unchanged current genuine source before actual tick')
                require((kind=='zero_control'and bool(torch.count_nonzero(v)==0))or(kind!='zero_control'and valid64(v)),'exact source/zero/motor input')
                pre=tensor(v);before=int(c.chemistry.tick);out=old_step(v,*args,**kwargs)
                require(int(c.chemistry.tick)==before+1 and tensor(v)==pre,'actual single tick, input bytes preserved')
                actual.append(dict(tick=before+1,kind=kind,role=role,identity=keymap[role]if role is not None else None,input=pre,expert_names=list(out.active_expert_names)))
                return out
            def insert(*args,**kwargs):
                if self.extra=='0':return forward(torch.zeros_like(q),'zero_control',None,*args,**kwargs)
                return forward(roles[self.extra],'source',self.extra,*args,**kwargs)
            def step(v,*args,**kwargs):
                i=len(original_seen)
                require(i<3 and valid64(v) and torch.equal(v,expected[i]),'exact native original proposed input order')
                original_seen.append(tensor(v))
                if i==0 and self.insertion==0:insert(*args,**kwargs)
                if i<2:
                    out=forward(v,'source',self.order[i],*args,**kwargs)
                    if self.insertion==i+1:insert(*args,**kwargs)
                    return out
                return forward(motor,'motor','A',*args,**kwargs)
            with hook(c,'_single_tick_cortical_step',step):out=old_prep(q,clause_poles,*args,**kwargs)
            require(len(original_seen)==3 and len(actual)==4 and int(c.chemistry.tick)-start==4,'exact prepared budget')
            require(''.join(x['role'] if x['kind']=='source' else '0' for x in actual[:-1])==self.arm and actual[-1]['kind']=='motor' and actual[-1]['role']=='A','exact planned order and motor')
            require(self.ch.ledger.sha()==self.ch.g13c_ledger_sha,'source ledger unchanged')
            self.qualified=True
            self.emit(dict(stage='P61_relative_prep',arm=self.arm,source_sha=self.source['raw_sha'],assignment=self.base.a,boundary_tick=start,current_event_poles=[tensor(v)for v in pp],source_rows=[x['row']for x in auth],original_proposed=original_seen,actual=actual,motor_geometry=diag,qualified=True,decoder_sum_modified=False,writer=False))
            return out
        with hook(c,'_prepare_language_sequence',prep):yield self
