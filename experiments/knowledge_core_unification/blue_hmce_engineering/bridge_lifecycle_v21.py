"""V21 bounded independent-window property-bridge lifecycle, detached only.
Frozen V7 estimator; no native writer, target, phase, role or identity intervention.
Each property family is independently routed local/shared; incumbent maps are
retained only while actual fresh CAL evidence qualifies them.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from collections import Counter
from itertools import product
import base64,copy,math
import numpy as np
from property_bridge_v7 import PropertyBridgeV7,PropertyConfig,Map,measurements,Measurement,DIRECTIONS,CONTEXTS
from crossed_v7 import Source,parse,pair_group
from typed_geometry import require,canon,sha

FIELDS=('kind','texture');KEYS=tuple(product(FIELDS,DIRECTIONS));ROUTES=('local','shared');SPLITS=('fit','cal','heldout')

@dataclass(frozen=True)
class LifecycleConfig:
    windows:int=6
    min_gain:float=.08
    max_error:float=.8
    ridge:float=.02
    max_sources:int=2048
    max_archive_bundles:int=24
    weakened_strength:float=.5
    def __post_init__(self):
        require(type(self.windows)is int and 2<=self.windows<=8 and type(self.max_sources)is int and 32<=self.max_sources<=4096,'bounded independent window/source count')
        require(type(self.max_archive_bundles)is int and 8<=self.max_archive_bundles<=32,'bounded accepted historical map archive')
        require(all(type(v)in(float,int) and math.isfinite(v)for v in (self.min_gain,self.max_error,self.ridge,self.weakened_strength))and .08<=self.min_gain<1 and 0<self.max_error<=.8 and 0<self.ridge<=1 and 0<self.weakened_strength<1,'fixed conservative calibration gate')
    @property
    def digest(self):return sha(canon(asdict(self)))

@dataclass(frozen=True)
class Registry:
    """Only source-family allocation, never heldout observations or values."""
    groups:tuple[tuple[int,str,tuple[str,str]],...]
    windows:int
    def __post_init__(self):
        require(type(self.groups)is tuple and type(self.windows)is int and 2<=self.windows<=8,'immutable family allocation')
        refs=set();counts=Counter()
        for entry in self.groups:
            require(type(entry)is tuple and len(entry)==3,'immutable typed registry entry');w,split,g=entry
            require(type(w)is int and 0<=w<self.windows and split in SPLITS and type(g)is tuple and len(g)==2 and tuple(sorted(g))==g and g[0]!=g[1],'exact independent source group')
            require(all(type(r)is str and len(r)==3 and r[0]=='R' and r[1:].isascii()and r[1:].isdigit()and r not in refs for r in g),'ref family cannot cross window/group/split');refs.update(g);counts[w,split]+=1
        require(set(counts)==set(product(range(self.windows),SPLITS))and all(n==2 for n in counts.values()),'two independent family pairs per FIT/CAL/held window')
    @property
    def digest(self):return sha(canon(asdict(self)))
    def allows(self,w,split,group):return (w,split,group)in self.groups
    def refs(self,split):return frozenset(r for _,s,g in self.groups if s==split for r in g)

@dataclass(frozen=True)
class FrozenMap:
    """Bytes-backed, typed, immutable coefficients and source provenance."""
    w:bytes;b:bytes;w_shape:tuple;b_shape:tuple;source_receipts:tuple
    @classmethod
    def from_map(cls,m):return cls(m.weight.astype('<f8').tobytes(),m.bias.astype('<f8').tobytes(),m.weight.shape,m.bias.shape,tuple(m.source_receipts))
    @property
    def weight(self):return np.frombuffer(self.w,dtype='<f8').reshape(self.w_shape)
    @property
    def bias(self):return np.frombuffer(self.b,dtype='<f8').reshape(self.b_shape)
    @property
    def coefficients(self):return len(self.w)//8+len(self.b)//8
    @property
    def bytes(self):return len(self.w)+len(self.b)
    @property
    def digest(self):return sha(canon(dict(w=sha(self.w),b=sha(self.b),shape=self.w_shape,b_shape=self.b_shape,sources=self.source_receipts)))
    def predict(self,x):return x@self.weight+self.bias
    def receipt(self):return dict(dtype='<f8',weight_shape=self.w_shape,bias_shape=self.b_shape,weight_b64=base64.b64encode(self.w).decode(),bias_b64=base64.b64encode(self.b).decode(),source_receipts=self.source_receipts,sha256=self.digest,coefficients=self.coefficients)

@dataclass(frozen=True)
class Bundle:
    family:str;direction:str;route:str;maps:tuple[tuple[str,FrozenMap],...];windows:tuple[int,int]
    def __post_init__(self):
        require((self.family,self.direction)in KEYS and self.route in ROUTES and tuple(k for k,_ in self.maps)==(CONTEXTS if self.route=='local' else ('shared',)) and len(self.windows)==2 and self.windows[1]==self.windows[0]+1,'bounded two-window candidate route')
    @property
    def digest(self):return sha(canon(dict(family=self.family,direction=self.direction,route=self.route,windows=self.windows,maps=[(k,v.digest)for k,v in self.maps])))
    @property
    def coefficients(self):return sum(m.coefficients for _,m in self.maps)
    def map_for(self,context):return dict(self.maps)[context if self.route=='local' else 'shared']
    def receipt(self):return dict(family=self.family,direction=self.direction,route=self.route,windows=self.windows,sha256=self.digest,maps={k:m.receipt()for k,m in self.maps})

@dataclass(frozen=True)
class Life:
    bundle:str|None=None
    strength:float=0.
    status:str='UNQUALIFIED'
    failures:int=0
    pending:str|None=None
    pending_window:int=-1

class BridgeLifecycleV21:
    """Atomic revision-zero independent windows; no live source/teacher hooks.

    Source enrollments may only use reserved FIT/CAL family groups. Heldout
    groups are read-only diagnostics on unseen identities, never authorized
    object-specific sidecars. One incumbent per family/direction and at most
    two physical coefficient arrays; old accepted maps in bounded archive.
    """
    def __init__(self,registry:Registry,config=LifecycleConfig()):
        require(type(registry)is Registry and type(config)is LifecycleConfig and registry.windows==config.windows,'exact frozen allocation/config')
        self.registry=registry;self.config=config;self._registry_pin=registry.digest;self._config_pin=config.digest;self._ledger={};self._history=set();self._windows={};self._vocab={};self._states={k:Life()for k in KEYS};self._archive={};self._fixed={};self._decisions=[];self._last_gates={}
    def _check_config(self):
        require(type(self.registry)is Registry and type(self.config)is LifecycleConfig and self.registry.digest==self._registry_pin and self.config.digest==self._config_pin,'same frozen prospective source allocation/config')
    def _engine(self,family):
        v=PropertyBridgeV7(PropertyConfig(enabled=False,ridge=self.config.ridge,min_cal_gain=self.config.min_gain,max_cal_error=self.config.max_error,max_sources=self.config.max_sources))
        v._vocab=self._vocab[family];return v
    @staticmethod
    def _field(rows,family):
        # Property-only source measurements; source label fields remain in raw
        # provenance, estimator sees exactly one typed family.
        out={}
        for m in sorted(rows,key=lambda x:(x.source_id,x.ref)):
            z=replace(m,labels=tuple(x for x in m.labels if x[0]==family));out.setdefault(z.key,z)
        return list(out.values())
    def _prepare(self,rows,w):
        require(type(w)is int and w==len(self._windows) and 0<=w<self.config.windows,'strict next prospective independent window');rows=tuple(rows);require(rows and len(rows)+len(self._ledger)<=self.config.max_sources,'actual bounded source admission');local=set();observed=[];new=[];names={}
        for s in rows:
            require(type(s)is Source and type(s.revision)is int and s.revision==0 and s.split in ('fit','cal')and type(s.window)is int and s.window==w and type(s.raw)is bytes and s.source_id=='v21-'+s.digest[:32],'exact new revision-zero FIT/CAL source')
            require(type(s.category)is str and type(s.task)is str,'exact typed source metadata')
            require(s.source_id not in self._ledger and s.digest not in self._history and s.digest not in local,'duplicate or replayed source evidence');g=pair_group(s.raw);require(g is not None and self.registry.allows(w,s.split,g),'source ref/split/window allocation; no held admission')
            f=parse(s.raw)
            for p in f.participants:
                ref=p.identity.text(s.raw);name=p.name.text(s.raw);require(ref not in names or names[ref]==name,'same observed literal name for reference family');names[ref]=name
            ms=measurements(s);require(len(ms)==2 and all(m.group==g and m.window==w and m.split==s.split and m.source_id==s.source_id and m.source_sha==s.digest for m in ms),'actual raw span/source receipt');local.add(s.digest);observed.extend(ms);new.append(s)
        # No orientation/query/repeated surface bonus. Non-overlap by registry.
        uniq={}
        for m in sorted(observed,key=lambda m:(m.source_id,m.ref)):uniq.setdefault(m.key,m)
        out=tuple(uniq.values())
        for split,context in product(('fit','cal'),CONTEXTS):
            groups={m.group for m in out if m.split==split and m.situation==context};require(len(groups)==2 and groups=={g for i,s,g in self.registry.groups if i==w and s==split},'both exact independent family pairs per split/context')
        return new,out,dict(source_count=len(new),participant_measurements=len(observed),dedup_measurements=len(out))
    def observe_window(self,rows,w):
        # Transactional copy: reject entire window including state, archive,
        # candidate counters, source history, receipts on any exception.
        self._check_config();candidate=copy.deepcopy(self);receipt=candidate._admit(rows,w);self.__dict__=candidate.__dict__;return copy.deepcopy(receipt)
    def _admit(self,rows,w):
        new,obs,counts=self._prepare(rows,w)
        voc={f:tuple(sorted({label for m in obs if m.split=='fit' for label in m.labels if label[0]==f}))for f in FIELDS}
        require(all(len(v)==2 for v in voc.values())and (not self._vocab or self._vocab==voc),'frozen two-label property vocabulary; no later FIT/CAL schema leakage')
        require(all(label in voc[label[0]]for m in obs for label in m.labels),'CAL/new label must not define feature schema');self._vocab=voc
        for s in new:self._ledger[s.source_id]=s;self._history.add(s.digest)
        self._windows[w]=obs;gates={};decisions={}
        for f in FIELDS:
            engine=self._engine(f);cur=self._field(obs,f);maps,g=engine._one(cur,str(w));gates[f]=g
            for d in DIRECTIONS:
                k=(f,d);prev=self._states[k];route=self._route(g,d);inc=None;strength=0.;state='PENDING'if route else 'UNQUALIFIED';failures=0;bundle=prev.bundle;actions=[]
                if bundle is not None:
                    old=self._archive[bundle];inc=self._evaluate(engine,old,cur,maps)
                    if inc['qualified']:
                        strength=1.;state='ACTIVE';actions.append('retain_cal_qualified')
                    else:
                        failures=prev.failures+1
                        if failures>=2:
                            actions.append('drop_after_two_cal_failures');bundle=None;state='DROPPED'
                        elif inc['weakenable']:
                            strength=self.config.weakened_strength;state='WEAKENED';actions.append('weaken_fresh_cal')
                        else:state='SUSPENDED';actions.append('suspend_fresh_cal')
                elif prev.status=='DROPPED':state='DROPPED';failures=prev.failures
                streak=bool(route and prev.pending==route and prev.pending_window==w-1)
                candidate_receipt=None
                if streak and (bundle is None or strength<1 or self._archive[bundle].route!=route):
                    older=self._field(self._windows[w-1],f);pooled=older+cur;pooled_maps,pg=engine._one(pooled,'pooled');oldmaps,oldg=engine._one(older,str(w-1));new_bundle=self._bundle(f,d,route,pooled_maps,(w-1,w));q0=self._evaluate(engine,new_bundle,older,oldmaps);q1=self._evaluate(engine,new_bundle,cur,maps)
                    qualified=self._route(pg,d)==route and self._route(oldg,d)==route and q0['qualified']and q1['qualified']
                    candidate_receipt=dict(route=route,windows=(w-1,w),map_sha=new_bundle.digest,pooled_qualified=self._route(pg,d)==route,independent_cal=[q0,q1],qualified=bool(qualified),source_receipts={x:m.source_receipts for x,m in new_bundle.maps})
                    if qualified:
                        require(new_bundle.digest in self._archive or len(self._archive)<self.config.max_archive_bundles,'bounded accepted archive; no silent eviction')
                        self._archive[new_bundle.digest]=new_bundle;bundle=new_bundle.digest;strength=1.;failures=0;state='ACTIVE';actions.append('activate_after_two_independent_cal_windows')
                        self._fixed.setdefault(k,bundle)
                if not actions:actions.append('candidate_pending'if route else 'no_qualified_route')
                next_state=Life(bundle,strength,state,failures,route,w if route else -1);self._states[k]=next_state
                decisions[':'.join(k)]=dict(before=asdict(prev),after=asdict(next_state),current_route=route,current_gate={x:v for x,v in g.items()if x.endswith(':'+d)},incumbent_cal=inc,candidate=candidate_receipt,actions=actions)
        self._last_gates=gates
        receipt=dict(window=w,source_admission=counts,source_receipts=[dict(id=s.source_id,raw_sha=s.digest,revision=s.revision,split=s.split,group=pair_group(s.raw))for s in sorted(new,key=lambda z:z.source_id)],measurement_receipts=[m.digest for m in obs],decisions=decisions,capacity=self.capacity(),execution_permitted=False,native_updates=0);self._decisions.append(receipt);return receipt
    @staticmethod
    def _route(g,d):
        if all(g[c+':'+d]['qualified']for c in CONTEXTS):return 'local'
        if g['shared:'+d]['qualified']:return 'shared'
        return None
    @staticmethod
    def _bundle(f,d,route,maps,w):return Bundle(f,d,route,tuple((c,FrozenMap.from_map(maps[(c,d)]))for c in (CONTEXTS if route=='local'else ('shared',))),w)
    def _evaluate(self,engine,bundle,rows,controls):
        # Actual new CAL evaluated on incumbent/pooled map; all normalization
        # and reference/control maps fitted from this window's FIT only.
        d=bundle.direction;fit=[m for m in rows if m.split=='fit'];cal=[m for m in rows if m.split=='cal'];out={};strict=True;weaken=True
        for c in (CONTEXTS if bundle.route=='local' else ('shared',)):
            lf=[m for m in fit if c=='shared'or m.situation==c];lc=[m for m in cal if c=='shared'or m.situation==c];mean,var=engine._variance(lf,d);model=bundle.map_for(c);a=engine._err(model,lf,d,var);b=engine._err(model,lc,d,var)
            if c=='shared':cmp={'constant':(engine._err(None,lf,d,var,mean),engine._err(None,lc,d,var,mean))}
            else:
                other=CONTEXTS[1-CONTEXTS.index(c)];cmp={n:(engine._err(controls[(r,d)],lf,d,var),engine._err(controls[(r,d)],lc,d,var))for n,r in [('shared','shared'),('matched_shared','matched_'+c),('wrong_route',other)]};bank=(controls[('blind_bank0',d)],controls[('blind_bank1',d)]);cmp['equal_total_blind_bank']=(engine._bank_err(bank,lf,d,var),engine._bank_err(bank,lc,d,var))
            gains={n:None if v[1]is None or v[1]<=1e-12 or b is None else 1-b/v[1] for n,v in cmp.items()};valid=b is not None and a is not None and b<=self.config.max_error and all(v[0]is not None and a<v[0] for v in cmp.values());ok=bool(valid and all(x is not None and x>=self.config.min_gain for x in gains.values()));weak=bool(valid and all(x is not None and x>0 for x in gains.values()));strict &=ok;weaken &=weak
            out[c]=dict(fit_error=a,cal_error=b,cal_gains=gains,controls={k:dict(fit=v[0],cal=v[1])for k,v in cmp.items()},qualified=ok,weakenable=weak,fit_groups=len({m.group for m in lf}),cal_groups=len({m.group for m in lc}),cal_receipts=tuple(sorted(m.digest for m in lc)))
        return dict(route=bundle.route,model_sha=bundle.digest,qualified=bool(strict),weakenable=bool(weaken and not strict),routes=out)
    def capacity(self):
        # All policies share maximum 2 maps/family-direction. Historical map
        # payloads are archival, separately bounded and not selectable at read.
        slot_coeff=0;active=0;slots=0;fixed=0
        for k,state in self._states.items():
            f,d=k
            if f in self._vocab:
                n=len(self._vocab[f]);one=2*n if d=='A_to_B'else n+1;slot_coeff+=2*one
            if state.bundle is not None:
                b=self._archive[state.bundle];require(len(b.maps)<=2,'bounded incumbent slot count');slots+=len(b.maps);active+=b.coefficients
            if k in self._fixed:fixed+=self._archive[self._fixed[k]].coefficients
        require(active<=slot_coeff and fixed<=slot_coeff and slots<=8,'identical bounded map capacity')
        return dict(max_active_maps=8,active_incumbent_maps=slots,max_policy_coefficients=slot_coeff,adaptive_allocated_coefficients=active,fixed_allocated_coefficients=fixed,blind_allocated_coefficients=slot_coeff,archive_bundles=len(self._archive),archive_coefficients=sum(b.coefficients for b in self._archive.values()),archive_bytes=8*sum(b.coefficients for b in self._archive.values()),max_archive_bundles=self.config.max_archive_bundles)
    def snapshot(self):
        self._check_config();p=dict(config=asdict(self.config),registry=asdict(self.registry),vocab=copy.deepcopy(self._vocab),states={':'.join(k):asdict(v)for k,v in self._states.items()},fixed={':'.join(k):v for k,v in self._fixed.items()},decisions=copy.deepcopy(self._decisions),archive={k:b.receipt()for k,b in sorted(self._archive.items())},sources=[dict(source_id=s.source_id,revision=s.revision,raw_b64=base64.b64encode(s.raw).decode(),source_sha=s.digest,split=s.split,window=s.window,category=s.category,task=s.task)for s in sorted(self._ledger.values(),key=lambda z:z.source_id)],capacity=self.capacity(),execution_permitted=False,native_updates=0);return dict(p,sha256=sha(canon(p)))
    def verify_snapshot(self,p):
        try:return type(p)is dict and canon(p)==canon(self.snapshot())
        except (ValueError,TypeError,KeyError):return False
    def diagnostic(self,rows,base_query):
        """Heldout detached law diagnostic; immutable native64 passthrough.
        Returns separate actual model coverage and FIT-only fallback errors.
        Unknown held identities never become authoritative learned entities.
        """
        self._check_config();q=np.asarray(base_query);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact unchanged native64');before=self.snapshot()['sha256'];require(self._windows,'observed source windows');w=max(self._windows);obs=[];seen=set()
        for s in tuple(rows):
            require(type(s)is Source and type(s.revision)is int and s.revision==0 and s.split=='heldout'and s.window==w and s.source_id=='v21-'+s.digest[:32] and s.digest not in self._history and s.digest not in seen and self.registry.allows(w,'heldout',pair_group(s.raw)),'strict independent held diagnostic only');seen.add(s.digest);obs.extend(measurements(s))
        uniq={m.key:m for m in obs};obs=list(uniq.values());out={}
        for f,d in KEYS:
            k=(f,d);engine=self._engine(f);held=self._field(obs,f);cur=self._field(self._windows[w],f);fit=[m for m in cur if m.split=='fit'];roll=fit if w==0 else self._field([m for m in self._windows[w-1]if m.split=='fit'],f)+fit
            bank=engine._bank_fit(roll,d);require(sum(m.coefficients for m in bank)==2*(bank[0].coefficients),'matched two-map blind capacity');x,y,weights=engine._xy(held,d);mean,var=engine._variance(fit,d);require(var>1e-10,'nonzero diagnostic FIT variance');state=self._states[k];active=self._archive[state.bundle]if state.bundle is not None and state.strength>0 else None;fixed=self._archive[self._fixed[k]]if k in self._fixed else None
            def predict(bundle,scale):
                if bundle is None:return np.broadcast_to(mean,y.shape),0
                return np.stack([mean+scale*(bundle.map_for(m.situation).predict(z)-mean)for m,z in zip(held,x)]),len(held)
            adaptive,n=predict(active,state.strength);frozen,nf=predict(fixed,1.);blind=np.stack([bank[bytes.fromhex(sha(m.ref.encode()))[0]%2].predict(z)for m,z in zip(held,x)]);base=np.broadcast_to(mean,y.shape)
            def error(p):return float(weights@np.sum((y-p)**2,axis=1)/var)
            out[':'.join(k)]=dict(status=state.status,active_bundle=state.bundle,strength=state.strength,held_n=len(held),adaptive_model_coverage=n,fixed_model_coverage=nf,blind_model_coverage=len(held),adaptive_error_with_fit_fallback=error(adaptive),fixed_error_with_fit_fallback=error(frozen),blind_error=error(blind),fit_constant_error=error(base),identity_authority=False)
        require(before==self.snapshot()['sha256'],'held diagnostic must not update state');return dict(window=w,native_vector_b64=base64.b64encode(q.tobytes()).decode(),native_vector_sha=sha(q.tobytes()),model_state_before=before,model_state_after=before,metrics=out,source_identity_authority=False,native_updates=0,execution_permitted=False)
