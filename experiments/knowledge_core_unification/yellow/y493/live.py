"""Y493 live-compatible prequential g wrapper, no native hooks or writes.
Actual route pre-tick prediction is read-only; state updates once after verified
current frame. Own zone/tick explicit, no hidden call counters or answer input.
"""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json,math
from experiments.knowledge_core_unification.yellow.y489.adaptive import Config,config,begin as begin_local,predict as predict_local,observe as observe_local,digest,req
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy as BasePolicy
from experiments.knowledge_core_unification.yellow.y485.online import begin as begin_route,propose,deliver,transition,event_pair,unpack

BASE_SHA='67d080c6008da2c4ef14d042542734472b32e85bd5022a663d616eed39b46a7d'
SEAL_SHA='a3031b72cf1ca85ee18bd8c430ef78b360bf6e5266bd8980a6ef3a48f527ebb8'
CHOICES_SHA='2ec7cf24b245511de6e1702a3a474564343616767f7db6d55038064b5ad616c3'

def state_sha(s):return digest(asdict(s))
def logit(s):return float(math.log(max(s,1e-12)/max(1-s,1e-12)))

class LivePolicy:
    """State is local to one owner rollout; immutable policy identity is
    independent of owner. Explicit pre.zone and pre.tick required.
    """
    def __init__(self,*,base,selected,score_mode,control,owner,start_tick,base_sha,seal_sha):
        req(score_mode in ('voltage','phys') and control in ('adaptive','frozen','shuffle') and type(start_tick) is int,'fixed selected model')
        self.base=base;self.config=selected;self.score_mode=score_mode;self.control=control;self.owner=owner;self.start_tick=start_tick
        self.identity=digest(dict(base_sha=base_sha,seal_sha=seal_sha,base_identity=base.identity,config=asdict(selected),score_mode=score_mode,control=control))
        self.states=tuple(begin_local(selected,owner,z,start_tick+1) for z in range(2))
    def state_pins(self):return tuple(state_sha(s) for s in self.states)
    def score_input(self,features):
        score,domain=self.base.score({'pre':features})
        raw=float(features['threshold']) if self.score_mode=='voltage' else logit(score)
        req(type(features['safe']) is bool and type(domain) is bool and math.isfinite(raw),'finite before-tick feature/no future')
        return raw,float(score),bool(features['safe'] and domain),bool(domain)
    def _inner(self,p):
        z=p['zone'];tick=p['tick'];req(type(z) is int and z in (0,1) and type(tick) is int,'explicit own-zone tick')
        raw,score,safe,domain=self.score_input(p);s=self.states[z];d=predict_local(self.config,s,tick=tick,voltage=raw,safe=safe);return z,s,d,score,domain
    def predict(self,row):
        p=row['pre'];before=self.state_pins();z,s,d,score,domain=self._inner(p);req(before==self.state_pins(),'prediction mutated state')
        status=d['status']
        if not domain:status='out_of_fit_domain'
        elif status=='opportunity':status='event_opportunity'
        return dict(status=status,score=score,accepted=d['accepted'],threshold=d['threshold'],raw_score=d['voltage'],g_state_before=state_sha(s),g_decision_sha=d['sha'],g_policy=self.identity,zone=z,tick=d['tick'],learning_phase='bootstrap' if s.count<self.config.warmup else 'local')
    def update_after(self,pre_pair,route_decision,frame):
        """One verified current frame after route tick, both actual labels.
        No lexical outcome, no branch support success label, no q/h input.
        """
        req(len(pre_pair)==2 and len(route_decision['pred'])==2 and route_decision['pre_sha']==digest(pre_pair),'same actual pre receipt')
        req(route_decision['sha']==digest({k:v for k,v in route_decision.items() if k!='sha'}),'route decision SHA')
        before=self.state_pins();tick=route_decision['tick'];events=event_pair(frame,tick);new=[];updates=[]
        for z in range(2):
            features=pre_pair[z];req(features['zone']==z and features['tick']==tick,'own-zone current tick')
            actual_prediction=self.predict({'pre':features});expected={k:v for k,v in route_decision['pred'][z].items() if k!='route_reason'}
            req(digest(actual_prediction)==digest(expected),'prior route prediction mismatch')
            zz,s,d,_,_=self._inner(features);n,rec=observe_local(self.config,s,d,bool(events[z]),owner=self.owner,zone=zz);new.append(n);updates.append(dict(zone=z,event=bool(events[z]),prior_state=before[z],next_state=state_sha(n),negative_before=s.negative_max,negative_after=n.negative_max,envelope_changed=n.learned_changes!=s.learned_changes,predict_sha=d['sha'],update=rec))
        self.states=tuple(new);payload=dict(policy=self.identity,route_decision_sha=route_decision['sha'],tick=tick,frame_sha=digest(frame),events=list(events),state_before=list(before),state_after=list(self.state_pins()),updates=updates);return dict(payload,sha=digest(payload))

def load_live(base_path,seal_path,*,score_mode,control,owner,start_tick):
    b=Path(base_path).read_bytes();s=Path(seal_path).read_bytes();req(sha256(b).hexdigest()==BASE_SHA and sha256(s).hexdigest() in (SEAL_SHA,CHOICES_SHA),'exact sealed base+adaptive config')
    base=json.loads(b);sel=json.loads(s);req(sel['policy_sha']==BASE_SHA and (sha256(s).hexdigest()==SEAL_SHA or sel.get('original_seal_sha')==SEAL_SHA),'sealed origin');m=sel['models'][score_mode];bp=BasePolicy(**base['models']['threshold' if score_mode=='voltage' else 'phys'])
    if control=='adaptive':c=Config(**m['selected'])
    elif control=='shuffle':c=Config(**m['shuffle'])
    elif control=='frozen':c=config(0,0.,m['base_cut'],m['base_cut'],'frozen')
    else:raise ValueError('unsupported control')
    return LivePolicy(base=bp,selected=c,score_mode=score_mode,control=control,owner=owner,start_tick=start_tick,base_sha=BASE_SHA,seal_sha=SEAL_SHA)

def features_for_tick(raw,tick,pre_adapter):
    """Actual capture before-map to explicit own-zone live adapter."""
    req(raw['clock']==[tick-1,tick-1],'actual pre-clock')
    return [dict(pre_adapter(raw,z),zone=z,tick=tick) for z in range(2)]

def audit_live(plan,live,start_tick,mode,records,*,pre_adapter,adjust=None):
    """Independent canonical replay starts fresh local state, not final state.
    All route ticks (including no injection) update only after current frame.
    """
    req(live.start_tick==start_tick and all(s.count==0 for s in live.states) and plan.policy_pin==live.identity,'fresh exact policy rollout')
    s=begin_route(plan,start_tick);rows=[];g=[]
    for row in records:
        pre_pair=features_for_tick(row['pre'],s.next_tick,pre_adapter);d=propose(plan,s,live,pre_pair,tick=s.next_tick,mode=mode)
        req(digest(d)==digest(row['receipt']['decision']),'before route replay mismatch')
        deliveries=[None if r is None else deliver(d['targets'][z],unpack(r['base']),adjust=adjust) for z,r in enumerate(row['receipt']['deliveries'])]
        req(digest(deliveries)==digest(row['receipt']['deliveries']),'own current base replay mismatch')
        s,r=transition(plan,s,d,deliveries,row['receipt']['frame'],row['receipt']['readback']);req(digest(r)==digest(row['receipt']),'native after receipt replay mismatch')
        gu=live.update_after(pre_pair,d,r['frame']);req(digest(gu)==digest(row['g_update']),'prequential g state replay mismatch');rows.append(r);g.append(gu)
    req(s.status!='running','terminal route receipt required')
    return dict(status=s.status,route_ticks=s.index,physical_ticks=s.index,next_tick=s.next_tick,spent=s.spent,cursor=s.cursor,chain=s.chain,rows=rows,g_receipt_sha=digest(g),g_final_state=live.state_pins(),g_envelope_changes=[v.learned_changes for v in live.states],g_updates=[v.count for v in live.states])
