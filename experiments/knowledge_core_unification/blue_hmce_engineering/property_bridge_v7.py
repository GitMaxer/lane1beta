"""Property-only canonical A/B bridges, independent source qualification, sidecar only.
No relation/role/query/target features in the bridge estimator; literal situation selects chart.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import defaultdict,Counter
from itertools import product
import copy,math,base64,json
import numpy as np
from typed_geometry import require,canon,sha
from crossed_v7 import Source,parse,pair_group,observations,source,FIT_PAIRS,CAL_PAIRS,UNKNOWN_PAIRS

DIRECTIONS=('A_to_B','B_to_A')
CONTEXTS=('Dawn','Night')

@dataclass(frozen=True)
class PropertyConfig:
    enabled:bool=False
    ridge:float=.02
    min_cal_gain:float=.08
    max_cal_error:float=.8
    gain:float=.25
    min_groups:int=2
    max_sources:int=4096
    def __post_init__(self):
        require(type(self.enabled)is bool and 0<self.ridge<=1 and .08<=self.min_cal_gain<1 and 0<self.max_cal_error<=.8 and 0<=self.gain<=.25,'bounded preregistered property gate')
        require(type(self.min_groups)is int and self.min_groups>=2 and type(self.max_sources)is int and 8<=self.max_sources<=65536,'independent groups and ledger bound')
    @property
    def digest(self):return sha(canon(asdict(self)))

@dataclass(frozen=True)
class Measurement:
    ref:str
    group:tuple[str,str]
    situation:str
    mass:float
    labels:tuple[tuple[str,str],...]
    split:str
    window:int
    source_id:str
    source_sha:str
    obs_sha:str
    spans:tuple[tuple[int,int],...]
    @property
    def key(self):return(self.ref,self.situation,self.mass,self.labels)
    @property
    def digest(self):return sha(canon(asdict(self)))

@dataclass(frozen=True)
class Map:
    weight:np.ndarray
    bias:np.ndarray
    source_receipts:tuple[str,...]
    @property
    def coefficients(self):return int(self.weight.size+self.bias.size)
    @property
    def bytes(self):return int(self.weight.nbytes+self.bias.nbytes)
    @property
    def digest(self):
        return sha(canon({'w':sha(self.weight.astype('<f8').tobytes()),'b':sha(self.bias.astype('<f8').tobytes()),'shape':self.weight.shape,'sources':self.source_receipts}))
    def predict(self,x):return x@self.weight+self.bias

@dataclass(frozen=True)
class SidecarReceipt:
    vector_bytes:bytes
    raw_sha:str
    base_sha:str
    mode:str
    status:str
    model_sha:str|None
    config_sha:str
    participants_bytes:bytes
    digest:str
    @property
    def vector(self):return np.frombuffer(self.vector_bytes,dtype='<f4')
    @property
    def participants(self):return tuple(json.loads(self.participants_bytes))

def measurements(src):
    f=parse(src.raw)
    require(f is not None,'exact source grammar')
    obs=observations(src);group=pair_group(src.raw)
    return tuple(Measurement(p.identity.text(src.raw),group,f.situation.text(src.raw),float(p.measurement.text(src.raw)),
                             (('kind',p.kind.text(src.raw)),('texture',p.texture.text(src.raw))),src.split,src.window,
                             src.source_id,src.digest,o.receipt_sha(),tuple((s.start,s.end)for s in (p.identity,p.measurement,p.kind,p.texture,f.situation)))
                 for p,o in zip(f.participants,obs))

def law_state(law,context,index,variant=0):
    # Equal measured state count, same A and texture distribution in each law.
    a,sub,t=tuple(product((0,1),repeat=3))[index]
    masses,kinds,textures=LAW_VARIANTS[variant]
    value=masses[2*a+sub]
    k=(a^context)if law=='contextual'else a if law=='global'else(a^sub)
    return(value,kinds[k],textures[t])

LAW_VARIANTS=(((2,4,6,8),('metal','wood'),('smooth','rough')),((1,3,7,9),('stone','cloth'),('matte','glossy')),((3,5,11,13),('glass','paper'),('soft','hard')))
def law_inventory(law,variant=0):
    """Preregistered controlled grammar, independent FIT/CAL cohorts/window; 8 states/ref/context.
    Null law A/B conditional mean orthogonal (XOR), not full statistical independence.
    """
    require(law in ('contextual','global','linear_null')and variant in range(len(LAW_VARIANTS)),'known law variant')
    rows=[];held=[]
    for split,pairs in (('fit',FIT_PAIRS),('cal',CAL_PAIRS)):
        for j,pair in enumerate(pairs):
            for ctx,i,ori,query in product(range(2),range(8),range(2),range(2)):
                v=law_state(law,ctx,i,variant)
                rows.append(source(pair,ori,ctx,((0,0,0),(0,0,0)),query,'mass',variant,split,'law_train',j//2,{0:v,1:v}))
        refs=[r for p in pairs for r in p]
        for pair in ((refs[0],refs[2]),(refs[1],refs[3]),(refs[4],refs[6]),(refs[5],refs[7])):
            for ctx,i,ori in product(range(2),range(8),range(2)):
                v,w=law_state(law,ctx,i,variant),law_state(law,ctx,(i+1)%8,variant)
                held.append(source(pair,ori,ctx,((0,0,0),(0,0,0)),ori,'mass',(variant+1)%3,'heldout','law_held_new_pair_fact',-1,{0:v,1:w}))
            # Interpolation at previously unseen but in-range actual measured A.
            for ctx,high,t,ori in product(range(2),range(2),range(2),range(2)):
                def val(h,tx):
                    k=(h^ctx)if law=='contextual'else h if law=='global'else tx
                    masses,kinds,textures=LAW_VARIANTS[variant]
                    return ((masses[2*h]+masses[2*h+1])//2,kinds[k],textures[tx])
                held.append(source(pair,ori,ctx,((0,0,0),(0,0,0)),ori,'mass',(variant+1)%3,'heldout','law_held_interpolation',-1,{0:val(high,t),1:val(1-high,1-t)}))
    require(len({s.raw for s in (*rows,*held)})==len(rows)+len(held),'duplicate law sources')
    return tuple(rows),tuple(held)

class PropertyBridgeV7:
    def __init__(self,config=PropertyConfig()):
        require(type(config)is PropertyConfig,'exact property config')
        self.config=config;self._ledger={};self._history=set();self._ref_group={};self._ref_split={};self._windows={}
        self._vocab=();self._maps={};self._active=set();self._records=[];self._report=None;self._model_sha=None
        self._known_ref=set();self._known_context=set();self._seen_mass={}
    def observe_window(self,rows,window):
        require(type(window)is int and window in (0,1)and window not in self._windows and window==len(self._windows),'two prospective independent windows')
        rows=tuple(rows);require(rows and len(self._ledger)+len(rows)<=self.config.max_sources,'bounded sources')
        ledger=dict(self._ledger);history=set(self._history);refs=dict(self._ref_group);splits=dict(self._ref_split)
        all_obs=[]
        for src in rows:
            require(type(src)is Source and src.split in ('fit','cal')and src.window==window,'only exact FIT/CAL source in assigned window')
            require(src.source_id not in ledger and src.digest not in history,'duplicate source evidence')
            ms=measurements(src);ledger[src.source_id]=src;history.add(src.digest)
            for m in ms:
                require(m.ref not in refs or refs[m.ref]==(m.group,window),'ref family cannot cross independent windows/groups')
                require(m.ref not in splits or splits[m.ref]==m.split,'FIT/CAL ref leakage')
                refs[m.ref]=(m.group,window);splits[m.ref]=m.split;all_obs.append(m)
        # Query, orientation, template repetitions never add extra votes.
        unique={}
        for m in sorted(all_obs,key=lambda m:(m.source_id,m.ref)):
            unique.setdefault(m.key,m)
        rr=list(unique.values())
        for s in ('fit','cal'):
            for context in CONTEXTS:
                require(len({m.group for m in rr if m.split==s and m.situation==context})>=self.config.min_groups,
                        'independent identity families per context/window')
        self._ledger=ledger;self._history=history;self._ref_group=refs;self._ref_split=splits
        self._windows[window]=rr
        self._model_sha=None;self._report=None;self._maps={};self._active=set()
        return dict(window=window,source_count=len(rows),participant_observations=len(all_obs),unique_property_measurements=len(rr))
    def _vec(self,m):
        a=np.array([m.mass/10.-1.],dtype=np.float64)
        require(all(k in self._vocab for k in m.labels),'unknown categorical label')
        b=np.array([float(k in m.labels)for k in self._vocab],dtype=np.float64)
        return a,b
    def _xy(self,rows,direction):
        vs=[self._vec(m)for m in rows]
        x=np.stack([a if direction=='A_to_B'else b for a,b in vs]);y=np.stack([b if direction=='A_to_B'else a for a,b in vs])
        counts=Counter(m.group for m in rows)
        w=np.array([1/counts[m.group]for m in rows],dtype=float);w=w/w.sum()
        return x,y,w
    def _fit(self,rows,direction):
        x,y,w=self._xy(rows,direction);xm=w@x;ym=w@y;dx=x-xm;dy=y-ym
        W=np.linalg.solve(dx.T@(w[:,None]*dx)+self.config.ridge*np.eye(x.shape[1]),dx.T@(w[:,None]*dy))
        b=ym-xm@W
        W.setflags(write=False);b.setflags(write=False)
        return Map(W,b,tuple(sorted(m.digest for m in rows)))
    def _variance(self,fit,direction):
        _,y,w=self._xy(fit,direction);mean=w@y;var=float(w@np.sum((y-mean)**2,axis=1))
        return mean,var
    def _err(self,m,rows,direction,denom,mean=None):
        if denom<=1e-10:return None
        x,y,w=self._xy(rows,direction)
        p=np.broadcast_to(mean,y.shape)if m is None else m.predict(x)
        return float(w@np.sum((y-p)**2,axis=1)/denom)
    def _matched_fit(self,fit,context):
        # Same number of unique measurements as a local fit, sampled equally by observed route and ref family.
        # Fixed source-digest ordering independent of response/read; deterministic cardinality.
        local=[m for m in fit if m.situation==context];buckets=defaultdict(list)
        for m in fit:buckets[(m.group,m.situation)].append(m)
        total=len(local);base,extra=divmod(total,len(buckets));out=[]
        for i,k in enumerate(sorted(buckets)):
            rs=sorted(buckets[k],key=lambda m:m.digest)
            n=base+int(i<extra);require(len(rs)>=n,'matched shared support unavailable')
            out.extend(rs[:n])
        require(len(out)==total,'matched observation count')
        return out
    def _bank_fit(self,fit,direction):
        buckets=defaultdict(list)
        for m in fit:buckets[(m.group,m.situation)].append(m)
        parts=([],[])
        for k,items in sorted(buckets.items()):
            ordered=sorted(items,key=lambda m:m.digest)
            for i,m in enumerate(ordered):parts[i%2].append(m)
        return tuple(self._fit(p,direction)for p in parts)
    def _bank_err(self,bank,rows,direction,denom):
        if denom<=1e-10:return None
        x,y,w=self._xy(rows,direction)
        p=np.stack([bank[bytes.fromhex(sha(m.ref.encode()))[0]%2].predict(z)for m,z in zip(rows,x)])
        return float(w@np.sum((y-p)**2,axis=1)/denom)
    def _one(self,rows,label):
        fit=[m for m in rows if m.split=='fit'];cal=[m for m in rows if m.split=='cal'];maps={};receipts={}
        for d in DIRECTIONS:
            shared=self._fit(fit,d);maps[('shared',d)]=shared
            bank=self._bank_fit(fit,d);maps[('blind_bank0',d)],maps[('blind_bank1',d)]=bank
            mean,var=self._variance(fit,d);f0=self._err(None,fit,d,var,mean);c0=self._err(None,cal,d,var,mean)
            sf=self._err(shared,fit,d,var);sc=self._err(shared,cal,d,var)
            q=bool(sc is not None and c0 is not None and c0>1e-12 and sf<f0 and sc<=self.config.max_cal_error and 1-sc/c0>=self.config.min_cal_gain)
            receipts['shared:'+d]=dict(qualified=q,fit_error=sf,cal_error=sc,cal_constant=c0,cal_gain=None if c0 is None or c0<=1e-12 else 1-sc/c0,
                                                  coefficients=shared.coefficients,bytes=shared.bytes,fit_rows=len(fit),cal_rows=len(cal))
            for context in CONTEXTS:
                lf=[m for m in fit if m.situation==context]
                lc=[m for m in cal if m.situation==context]
                maps[(context,d)]=self._fit(lf,d)
                maps[('matched_'+context,d)]=self._fit(self._matched_fit(fit,context),d)
            for context in CONTEXTS:
                lf=[m for m in fit if m.situation==context];lc=[m for m in cal if m.situation==context]
                mean,var=self._variance(lf,d);local=maps[(context,d)];matched=maps[('matched_'+context,d)];wrong=maps[(CONTEXTS[1-CONTEXTS.index(context)],d)]
                vals={n:{'fit':self._err(m,lf,d,var),'cal':self._err(m,lc,d,var)}for n,m in [('local',local),('shared',shared),('matched_shared',matched),('wrong_route',wrong)]}
                vals['equal_total_blind_bank']={'fit':self._bank_err(bank,lf,d,var),'cal':self._bank_err(bank,lc,d,var)}
                lc_error=vals['local']['cal'];fit_error=vals['local']['fit']
                eligible=lc_error is not None and lc_error<=self.config.max_cal_error
                gains={}
                for n in ('shared','matched_shared','wrong_route','equal_total_blind_bank'):
                    base=vals[n]['cal'];fb=vals[n]['fit'];g=None if base is None or base<=1e-12 or lc_error is None else 1-lc_error/base
                    gains[n]=g;eligible=bool(eligible and g is not None and g>=self.config.min_cal_gain and fb is not None and fit_error<fb)
                groups={s:len({m.group for m in (lf if s=='fit'else lc)})for s in ('fit','cal')}
                eligible=bool(eligible and all(n>=self.config.min_groups for n in groups.values()))
                require(local.coefficients==shared.coefficients==matched.coefficients==wrong.coefficients==bank[0].coefficients==bank[1].coefficients,'matched actual coefficient budget')
                receipts[context+':'+d]=dict(qualified=eligible,normalized_errors=vals,cal_gains=gains,groups=groups,
                    coefficients=local.coefficients,bytes=local.bytes,equal_total_bank_coefficients=sum(x.coefficients for x in bank),local_total_context_coefficients=2*local.coefficients,local_fit_rows=len(lf),matched_fit_rows=len(matched.source_receipts),cal_rows=len(lc))
        return maps,receipts
    def fit(self):
        require(set(self._windows)=={0,1},'two independent windows required before qualification')
        self._vocab=tuple(sorted({label for m in self._windows[0]if m.split=='fit'for label in m.labels}))
        require(self._vocab and all(label in self._vocab for rows in self._windows.values()for m in rows for label in m.labels),'new label requires new prospective schema')
        pooled=[m for rows in self._windows.values()for m in rows]
        self._known_ref={m.ref for m in pooled};self._known_context={m.situation for m in pooled}
        self._seen_mass={c:(min(m.mass for m in pooled if m.split=='fit'and m.situation==c),max(m.mass for m in pooled if m.split=='fit'and m.situation==c))for c in CONTEXTS}
        rs=[]
        for i in (0,1):
            _,r=self._one(self._windows[i],str(i));rs.append(r)
        self._maps,r=self._one(pooled,'pooled')
        self._active={k for k in r if r[k]['qualified']and all(w[k]['qualified']for w in rs)}
        self._report=dict(window_gates=rs,pooled_gates=r,active=sorted(self._active),vocabulary=self._vocab,
                         source_count=len(self._ledger),unique_measurements=len(pooled),windows={i:len(v)for i,v in self._windows.items()},
                         map_allocated_bytes=sum(m.bytes for m in self._maps.values()),
                         active_map_bytes=sum(self._maps[tuple(k.split(':'))].bytes for k in self._active),
                         actual_native_updates=0,execution_permitted=False)
        self._model_sha=sha(canon({'config':self.config.digest,'report':self._report,'maps':[(k,m.digest)for k,m in sorted(self._maps.items())]}))
        return self.summary()
    def snapshot(self):
        require(self._model_sha is not None,'fitted property snapshot')
        def arr(x):
            b=x.astype('<f8').tobytes();return dict(shape=x.shape,sha256=sha(b),b64=base64.b64encode(b).decode(),dtype='<f8')
        p=dict(config=asdict(self.config),summary=self.summary(),source_receipts=[(s.source_id,s.digest,s.revision,s.split,s.window)for s in sorted(self._ledger.values(),key=lambda z:z.source_id)],
               maps={':'.join(k):dict(weight=arr(m.weight),bias=arr(m.bias),source_receipts=m.source_receipts,sha=m.digest)for k,m in sorted(self._maps.items())},execution_permitted=False)
        return dict(p,sha256=sha(canon(p)))
    def verify_snapshot(self,snapshot):
        return type(snapshot)is dict and self._model_sha is not None and snapshot==self.snapshot()
    def summary(self):
        return dict(config_sha=self.config.digest,model_sha=self._model_sha,enabled=self.config.enabled,report=copy.deepcopy(self._report),
                    sidecar_only=True,native_updates=0)
    def _applicable(self,m):
        return m.ref in self._known_ref and m.situation in self._known_context and all(k in self._vocab for k in m.labels)and self._seen_mass[m.situation][0]<=m.mass<=self._seen_mass[m.situation][1]
    def sidecar(self,raw,base_query,mode='active'):
        require(type(raw)is bytes and mode in ('active','shared','wrong_route','blind_bank','stock'),'source and mode')
        q=np.asarray(base_query);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact native float32[64]')
        base=q.tobytes();f=parse(raw);records=[];status='disabled'
        if f is None:status='unknown_or_ambiguous_source'
        else:
            ms=measurements(Source('runtime-'+sha(raw)[:32],0,raw,'heldout','runtime',-1,'identity'))
            source_refs_known=all(m.ref in self._known_ref for m in ms)
            for m in ms:
                info={'ref':m.ref,'mass_observed':m.mass,'categories_observed':m.labels,'spans':m.spans,'source_sha':m.source_sha,'directions':{}}
                for d in DIRECTIONS:
                    st='disabled_or_unfit';pred=None;residual=None;chosen=None
                    if self.config.enabled and self._report is not None and mode!='stock':
                        if not source_refs_known:st='unknown_ref_source_abstain'
                        elif not self._applicable(m):st='unknown_or_out_of_fit_support'
                        else:
                            local=m.situation+':'+d;common='shared:'+d
                            if mode=='active':
                                k=local if local in self._active else common if common in self._active else None
                            elif mode=='shared':k=common if common in self._active else None
                            elif mode=='blind_bank':
                                k='blind_bank'+str(bytes.fromhex(sha(m.ref.encode()))[0]%2)+':'+d if local in self._active else None
                            else:
                                other=CONTEXTS[1-CONTEXTS.index(m.situation)]+':'+d
                                k=other if local in self._active and other in self._active else None
                            if k is None:st='unqualified_map_abstain'
                            else:
                                a,b=self._vec(m);x,y=(a,b)if d=='A_to_B'else(b,a)
                                model=self._maps[tuple(k.split(':'))];p=model.predict(x);r=p-y
                                r=r*min(1.,self.config.gain*float(np.linalg.norm(y))/max(float(np.linalg.norm(r)),1e-12))
                                pred=p.tolist();residual=r.tolist();chosen=model.digest;st='detached_'+mode+'_control'if mode in ('wrong_route','blind_bank')else'qualified_property_residual_sidecar'
                    info['directions'][d]=dict(status=st,prediction=pred,bounded_residual=residual,map_sha=chosen)
                records.append(info)
            status='source_property_sidecar'if self.config.enabled and self._report is not None else'disabled_or_unfit'
        pb=canon(records)
        fields=dict(raw_sha=sha(raw),base_sha=sha(base),mode=mode,status=status,model_sha=self._model_sha,config_sha=self.config.digest)
        return SidecarReceipt(base,**fields,participants_bytes=pb,digest=sha(canon(dict(fields,participants_sha=sha(pb)))))
    def diagnostic(self,rows):
        """Read-only held predictions even unqualified maps; never confers authority."""
        require(self._report is not None,'fitted diagnostic')
        ms=[m for s in rows for m in measurements(s)]
        uniq={m.key:m for m in ms};ms=list(uniq.values());out={}
        pooled=[m for win in self._windows.values()for m in win if m.split=='fit']
        for c,d in product(CONTEXTS,DIRECTIONS):
            held=[m for m in ms if m.situation==c and self._applicable(m)]
            fit=[m for m in pooled if m.situation==c];_,var=self._variance(fit,d)
            wrong=CONTEXTS[1-CONTEXTS.index(c)]
            errors={n:self._err(self._maps[(k,d)],held,d,var)if held else None for n,k in [('local',c),('shared','shared'),('matched_shared','matched_'+c),('wrong_route',wrong)]}
            errors['equal_total_blind_bank']=self._bank_err((self._maps[('blind_bank0',d)],self._maps[('blind_bank1',d)]),held,d,var)if held else None
            out[c+':'+d]=dict(rows=len(held),excluded=len([m for m in ms if m.situation==c])-len(held),errors=errors)
        return out
