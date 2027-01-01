"""Research-only actual current-source native DHT rank fork; no token injection."""
from contextlib import contextmanager
from unittest.mock import patch
import torch,copy
from native_flat_scope import require,t_sha
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from proposal import SourceScope
from native_dht_source_witness import source_proof
from native_dht_current_history import candidate
from source_bound_sbc import transform,similarity
from theta_budget import minimal_neutral

class SourceDHTReturn:
    def __init__(self,core,bridge,witnesses,mode,warmup,events,predecision=False):
        require(core is bridge.core and mode in ('stock','raw','bound','strict')and type(warmup)is bool and type(events)is bool and type(predecision)is bool and (not predecision or (mode=='bound' and warmup and events)),'exact actual source diagnostic arm')
        self.core=core;self.bridge=bridge;self.witnesses=tuple(witnesses);self.mode=mode;self.warmup=warmup;self.events=events;self.predecision=predecision;self.rows=[];self.preconditions=[];self.binding=None;self.vote_rows=[];self.mesh_rows=[];self.last_recall={}
        d=core.life.hippo.episodic.vsa_dht;self.geom=(d.n_shards,d.n_blocks,d.block_len);self.roster={}
        for w in self.witnesses:
            c=candidate(core,bridge,w);require(c['status']=='current_candidate','all actual historical source rows requalified')
            eid=w['episode_id'];q=bridge.declared[w['source_id']]
            self.roster[eid]=dict(source=q.source_id,key=q.key+(q.context.literal,q.operation),codes=tuple(d.episode_slot_codes[eid]),salience=d.episodes_vsa[eid][1],original_sha=w['original_slots_sha'],bound_sha=w['bound_slots_sha'])
        require(set(self.roster)==set(d.episodes_vsa),'exact actual resident source roster')
    def current(self):
        if self.binding is None:return None
        return source_proof(self.core,self.bridge,self.binding)
    def verify_rows(self,d):
        require(type(d)is SBCVSAShardedHippocampus and (d.n_shards,d.n_blocks,d.block_len)==self.geom and set(d.episodes_vsa)==set(self.roster)and set(d.episode_slot_codes)==set(self.roster),'current actual DHT roster')
        for eid,r in self.roster.items():
            require(data_sha256(d.episode_slot_codes[eid])==r['original_sha']and data_sha256(d.episodes_vsa[eid])==r['bound_sha'],'current exact native resident source address')
    @contextmanager
    def scope(self):
        core=self.core;bridge=self.bridge;old_bind=SourceScope.bind_selected;old_prepare=core._prepare_language_sequence;old_retrieve=SBCVSAShardedHippocampus.retrieve_multiprobe;old_scope=bridge.scope;old_votes=core._episodic_language_votes;old_mesh=core._episodic_mesh_context
        @contextmanager
        def call_scope(sid,**kw):
            require(self.binding is None,'no nested diagnostic source binding')
            try:
                with old_scope(sid,**kw)as call:yield call
            finally:self.binding=None;self.last_recall.clear()
        def bind(src,owner,p,selected):
            r=old_bind(src,owner,p,selected)
            if owner is core:self.binding=(src,p,selected,bridge.active)
            return r
        def prepare(q_vec,*args,**kw):
            proof=self.current();sid=None if bridge.active is None else bridge.active.source_id
            dose=minimal_neutral(core.life.hippo.theta,16)if self.warmup and proof is not None else 0
            forecast=None
            if self.predecision and proof is not None:
                poles=args[0]if args else kw.get('clause_poles')
                if kw.get('fast') is True and (poles is None or len(poles)==1):
                    from predecision_theta_budget import plan
                    forecast=plan(core.life.hippo.theta,(True,True),16)
                    require(forecast is not None,'bounded predecision native schedule')
                    dose=forecast['warmup_events']
            require(dose is not None and 0<=dose<=16,'bounded actual source query precondition')
            if dose:
                require(proof['selected_sha']==t_sha(q_vec.detach().float().flatten()),'actual current selected source cue for repeated presentation')
                before=core.chemistry.tick;training_active=core.life.training_active
                try:
                    core.life.training_active=False
                    for _ in range(dose):
                        require(self.current()==proof,'stale source before actual repeated cue')
                        core.life.tick(core,q_vec,concepts=kw.get('concepts'),token_event=self.events,hippocampal_learning_override=False)
                finally:core.life.training_active=training_active
                require(core.chemistry.tick-before==dose and self.current()==proof,'actual repeated cue tick budget and source')
            rec=dict(source=sid,qualified=proof is not None,dose=dose,events=self.events)
            if self.predecision:rec.update(predecision_forecast=forecast,predecision_fallback=proof is not None and forecast is None)
            self.preconditions.append(rec)
            return old_prepare(q_vec,*args,**kw)
        def retrieve(d,query_slot_codes,ca1_mismatch=.25,top_k=5):
            if d is not core.life.hippo.episodic.vsa_dht or bridge.active is None:return old_retrieve(d,query_slot_codes,ca1_mismatch,top_k)
            proof=self.current();sid=bridge.active.source_id;q=bridge.declared[sid];key=q.key+(q.context.literal,q.operation)
            if self.mode!='stock'and proof is not None:self.verify_rows(d)
            result=old_retrieve(d,query_slot_codes,ca1_mismatch,top_k)
            if self.mode!='stock'and proof is not None:require(self.current()==proof,'actual source remained current across original native recall')
            exact_source_ids=[i for i,v in self.roster.items()if v['source']==sid];slot_ids=[i for i,v in self.roster.items()if v['key']==key]
            row=dict(source=sid,tick=core.chemistry.tick,mode=self.mode,qualified=proof is not None,native=list(result['top_episode_ids']),returned=list(result['top_episode_ids']),native_scores=list(result['top_scores']),returned_scores=list(result['top_scores']),raw_query=[list(query_slot_codes[s%len(query_slot_codes)])for s in range(self.geom[0])],research_override=False,exact_source_ids=exact_source_ids,slot_ids=slot_ids)
            if self.mode!='stock'and proof is not None:
                self.verify_rows(d);n,bl=self.geom[1:];query=tuple(tuple(query_slot_codes[s%len(query_slot_codes)])for s in range(self.geom[0]))
                if self.mode=='bound':query=transform(query,key,n,bl,13101)
                if self.mode=='strict':
                    from native_current_source_rows import exact_current_payloads
                    from strict_native_slot_rank import rank_slot
                    require(slot_ids,'observed current nonempty typed semantic slot')
                    exact_current_payloads(self,slot_ids,proof)
                    r=rank_slot(query,self.roster,key,n,bl,max(1,top_k))
                    exact_current_payloads(self,slot_ids,proof)
                    row.update(research_scored_rows=len(slot_ids),research_full_roster_rows=len(self.roster),research_original_stock_called=True)
                else:
                    r=[]
                    for eid,v in self.roster.items():
                        codes=transform(v['codes'],v['key'],n,bl,13101)if self.mode=='bound'else v['codes']
                        ss=[similarity(a,b,n,bl,j)for j,(a,b)in enumerate(zip(query,codes))]
                        score=sum(z*(1+.05*v['salience'])for z in ss if z>=.25);hits=sum(z>=.25 for z in ss)
                        if hits:r.append((eid,score,hits))
                    r=sorted(r,key=lambda z:(-z[1],z[0]))[:max(1,top_k)]
                self.verify_rows(d);require(self.current()==proof,'current source at actual research rank return')
                result={**result,'top_episode_ids':[a for a,_,_ in r],'top_scores':[round(b/self.geom[0],4)for _,b,_ in r],'top_shard_hits':[c for _,_,c in r],
                        'inspected_records':(len(slot_ids)if self.mode=='strict'else len(self.roster))*self.geom[0],'flat_scan_records':len(self.roster)*self.geom[0],'speedup_vs_flat_scan':1.,'research_full_scan':self.mode!='strict'}
                row.update(returned=list(result['top_episode_ids']),returned_scores=list(result['top_scores']),research_override=True,source_proof=proof,exact_source_ids=[i for i,v in self.roster.items()if v['source']==sid],slot_ids=[i for i,v in self.roster.items()if v['key']==key],query=[list(c)for c in query])
            hippo=core.life.hippo
            row.update(hippo_tick=hippo.tick_n,theta_token_index=hippo.theta._token_index,theta_mode=hippo.theta.mode)
            if result['top_episode_ids']:
                self.last_recall.setdefault(hippo.tick_n,[]).append(dict(token_index=hippo.theta._token_index,theta_mode=hippo.theta.mode,source=sid,returned=list(result['top_episode_ids'])))
            self.rows.append(row);return result
        def votes(q_vec,prefix):
            z=old_votes(q_vec,prefix)
            if bridge.active is not None:
                hippo=core.life.hippo;meta=getattr(core,'_last_pool_c_meta',{});retained=getattr(hippo,'_language_recall',None)
                rec=next((v for v in self.last_recall.get(retained[0],())if v['returned']==list(retained[1])),None)if isinstance(retained,(list,tuple))and len(retained)==3 else None
                self.vote_rows.append(dict(source=bridge.active.source_id,prefix=list(prefix),physical_tick=core.chemistry.tick,hippo_tick=hippo.tick_n,
                    token_index=hippo.theta._token_index,theta_mode=hippo.theta.mode,cycle_steps=hippo.theta.cycle_steps,
                    retained_tick=None if retained is None else retained[0],retained_observed=rec,
                    physical_age=None if retained is None else hippo.tick_n-retained[0],token_age=None if rec is None else hippo.theta._token_index-rec['token_index'],
                    vote_count=len(z[0]),status=z[1],vote_meta=copy.deepcopy(meta)))
            return z
        def mesh(q_vec,vote):
            out=old_mesh(q_vec,vote)
            if bridge.active is not None:self.mesh_rows.append(dict(source=bridge.active.source_id,physical_tick=core.chemistry.tick,cue_norm=float(out[0].detach().float().norm()),provenance=out[1]))
            return out
        with patch.object(bridge,'scope',call_scope),patch.object(SourceScope,'bind_selected',bind),patch.object(core,'_prepare_language_sequence',prepare),patch.object(SBCVSAShardedHippocampus,'retrieve_multiprobe',retrieve),patch.object(core,'_episodic_language_votes',votes),patch.object(core,'_episodic_mesh_context',mesh):
            yield self
