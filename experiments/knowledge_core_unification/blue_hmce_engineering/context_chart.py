"""Optional V2 source-qualified context-local chart lifecycle.

The route is the literal source context tuple, not a supplied target/answer.
Local sparse charts earn admission against a shared map on independent CAL
windows. Two distinct supporting source windows are required for admission;
two distinct failed windows retire an existing chart. Revision or revocation
of supporting source evidence immediately quarantines that chart. Untouched
active charts are not refitted. No runtime integration or native efficacy claim.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from collections import defaultdict
import numpy as np
from typed_geometry import TypedAtlas64, Observation, BLOCKS, Layout, require, canon, sha, GeometryReceipt


@dataclass(frozen=True)
class ContextReceipt:
    geometry: GeometryReceipt
    mode: str
    observed_route: str
    actual_chart: str
    route_status: str
    chart_sha: str
    total_active_parameters: int
    digest: str

    @property
    def vector(self):return self.geometry.vector
    @property
    def typed(self):return self.geometry.typed
    @property
    def angle(self):return self.geometry.angle
    @property
    def norm(self):return self.geometry.norm
    @property
    def blocks(self):return self.geometry.blocks
    def block(self,name):return self.geometry.block(name)


class ContextChartAtlas:
    def __init__(self, *, seed=0, layout=None, total_coefficients=2048, shared_fraction=.5,
                 max_routes=4, min_context_gain=.08, max_local_cal_error=.8, admission_windows=2,
                 retirement_windows=2, unknown_policy='abstain', max_route_history=4096, **geometry_options):
        require(type(total_coefficients)is int and 0<=total_coefficients<=4096,'bounded total coefficient budget')
        require(type(shared_fraction)in(float,int) and 0<=shared_fraction<=1,'shared allocation fraction')
        require(type(max_routes)is int and 1<=max_routes<=32,'bounded context routes')
        require(type(min_context_gain)in(float,int)and 0<=min_context_gain<1 and type(max_local_cal_error)in(float,int)
                and 0<max_local_cal_error<1,'context CAL admission / absolute signal threshold')
        require(type(admission_windows)is int and 2<=admission_windows<=8 and
                type(retirement_windows)is int and 2<=retirement_windows<=8,'independent lifecycle windows')
        require(unknown_policy in ('abstain','shared') and type(max_route_history)is int and 1<=max_route_history<=65536,'unknown context policy / history cap')
        require('max_coefficients' not in geometry_options,'use total_coefficients')
        self.seed=seed;self.layout=Layout()if layout is None else layout
        self.total_coefficients=total_coefficients;self.shared_fraction=float(shared_fraction)
        self.max_routes=max_routes;self.min_context_gain=float(min_context_gain);self.max_local_cal_error=float(max_local_cal_error)
        self.admission_windows=admission_windows;self.retirement_windows=retirement_windows;self.unknown_policy=unknown_policy;self.max_route_history=max_route_history
        self.geometry_options=dict(geometry_options)
        self.global_model=self._model(total_coefficients)
        # Fixed reservations (not dependent on other routes' activity) are
        # important for exact non-interference of unrelated active charts.
        self._shared_budget=int(self.total_coefficients*self.shared_fraction)
        self._local_budget=(self.total_coefficients-self._shared_budget)//self.max_routes
        self._shared=None;self._local={};self._candidates=[];self._route_sham={};self._fit_epoch=None
        self._model_sha=None
        self._window=0;self._closed_window=-1;self._row_windows={};self._touched=set()
        self._route_state={};self._events=[];self._support={} # active route -> exact source revision set

    def _model(self,budget):
        return TypedAtlas64(seed=self.seed,layout=self.layout,max_coefficients=int(budget),**self.geometry_options)

    @staticmethod
    def route(obs):
        require(type(obs)is Observation,'exact source observation')
        obs.validate()
        literals=tuple(sorted(set(sp.text(obs.raw)for sp in obs.context)))
        return sha(canon(['HMCE-UKC.literal-context.v1',literals]))

    def _switch_window(self,window):
        require(type(window)is int and 0<=window<2**31 and window>=self._window,
                'stale/invalid source window')
        if window>self._window:
            require(self._closed_window==self._window or not self._touched,'fit current window before advancing')
            self._window=window;self._touched=set()
        require(window>self._closed_window,'source evidence window closed')

    def _state(self,route):
        return self._route_state.setdefault(route,dict(good=0,bad=0,seen_groups=set(),last_window=None,last_status='unseen',
                                                       pending_topology=None,active_topology=None,quarantined=False))

    def _quarantine_source(self,source_id,revision):
        # A stale source used by an active chart invalidates its authority
        # immediately, even though soft evidence failure uses hysteresis.
        for key,support in list(self._support.items()):
            if (source_id,revision) in support:
                old=self._local.pop(key);del self._support[key]
                state=self._state(key);state.update(good=0,bad=0,last_status='source_revision_quarantined',pending_topology=None,active_topology=None,quarantined=True)
                self._events.append(dict(window=self._window,route=key,event='quarantined',
                                         chart_sha=old.summary()['model_sha'],source_id=source_id,revision=revision))

    def observe(self,obs,split='fit',window=None):
        require(type(obs)is Observation,'exact source observation')
        wid=self._window if window is None else window
        self._switch_window(wid)
        route=self.route(obs)
        require(len(set(self._route_state)|self._touched|{route})<=self.max_route_history,'route history cap')
        prev=self.global_model._sources.get(obs.source_id)
        if prev is not None and obs.revision==prev[0]:
            # Same source revision is one independent group; do not make a
            # second calibration window by appending identities much later.
            old_windows={self._row_windows.get((obs.source_id,prev[0],k[0],k[1]))for k in prev[3]}
            require(old_windows=={wid},'same source revision cannot cross independent windows')
        changed=self.global_model.observe(obs,split)
        if changed:
            if prev is not None and obs.revision>prev[0]:
                self._quarantine_source(obs.source_id,prev[0])
                for k,r in prev[3].items():
                    self._row_windows.pop((obs.source_id,prev[0],k[0],k[1]),None)
                    self._touched.add(self.route(r.obs))
            key=(obs.source_id,obs.revision,obs.identity.start,obs.identity.end)
            self._row_windows[key]=wid
            self._touched.add(route)
        return changed

    def revoke(self,source_id,expected_revision,window=None):
        self._switch_window(self._window if window is None else window)
        prev=self.global_model._sources.get(source_id)
        self.global_model.revoke(source_id,expected_revision)
        self._quarantine_source(source_id,expected_revision)
        for k,r in prev[3].items():
            self._row_windows.pop((source_id,expected_revision,k[0],k[1]),None)
            self._touched.add(self.route(r.obs))

    def _rows(self):
        return [r for sid,(rev,split,rawsha,rows)in sorted(self.global_model._sources.items())
                for key,r in sorted(rows.items())]

    def _row_window(self,row):
        o=row.obs
        return self._row_windows[(o.source_id,o.revision,o.identity.start,o.identity.end)]

    def _fit_rows(self,rows,budget,strip_context=False):
        m=self._model(budget)
        # Within a route, the literal route marker is constant; do not train
        # a trivial route reconstruction/bias to win chart admission. Actual
        # source bytes remain, only the context-coordinate input is omitted.
        for r in rows:m.observe(replace(r.obs,context=())if strip_context else r.obs,r.split)
        m.fit();return m

    @staticmethod
    def _prediction(model,row,dest):
        # Matched definition to V1 sparse bridge application, before residual
        # strength/normalization: predict observed destination from independent
        # source blocks. Missing source or destination never fabricates fact.
        pp=[]
        if not row.counts[dest]:return None
        for srcs,W,info in model._models['adaptive'].get(dest,[]):
            if not all(row.counts[s]for s in srcs):continue
            pp.append(np.concatenate([row.vectors[s]for s in srcs])@W)
        return np.mean(pp,axis=0)if pp else np.zeros_like(row.vectors[dest])

    @classmethod
    def _center_reference(cls,model,fit_rows):
        # A constant route marker (and any other constant observed factor)
        # cannot establish a predictive bridge. Center each variable target
        # and prediction by independent FIT means only.
        means={}
        for dest in ('a','b','role','path'):
            grouped=defaultdict(list)
            for row in fit_rows:
                pred=cls._prediction(model,row,dest)
                if pred is not None:grouped[row.obs.source_id].append((row.vectors[dest],pred))
            if not grouped:continue
            groups=list(grouped.values())
            y=np.mean([np.mean([x[0]for x in g],axis=0)for g in groups],axis=0)
            p=np.mean([np.mean([x[1]for x in g],axis=0)for g in groups],axis=0)
            var=float(np.mean([np.mean([np.sum((x[0]-y)**2)for x in g])for g in groups]))
            if var>1e-8:means[dest]=(y,p,var)
        return means

    @classmethod
    def cross_error(cls,model,rows,fit_rows):
        # Every source group gets equal total weight; every independently
        # variable observed destination contributes one residual, normalized
        # using FIT variance. Constant route/attribute never qualifies a map.
        means=cls._center_reference(model,fit_rows)
        per_dest=[];all_groups=set()
        for dest,(ym,pm,var)in means.items():
            grouped=defaultdict(list)
            for row in rows:
                pred=cls._prediction(model,row,dest)
                if pred is None:continue
                true=row.vectors[dest]
                diff=(true-ym)-(pred-pm)
                grouped[row.obs.source_id].append(float(diff@diff)/var)
            if grouped:
                all_groups.update(grouped)
                per_dest.append(float(np.mean([np.mean(v)for v in grouped.values()])))
        return (float(np.mean(per_dest)) if per_dest else None,len(all_groups))

    def fit(self,window=None):
        wid=self._window if window is None else window
        if self._closed_window==wid:
            require(self._fit_epoch==self.global_model._epoch,'closed stale window')
            return self.summary() # repeated fitting cannot manufacture support
        self._switch_window(wid)
        self.global_model.fit()
        rows=self._rows()
        self._shared=self._fit_rows(rows,self._shared_budget)
        routes=defaultdict(list)
        for r in rows:
            if self._row_window(r)==wid:
                routes[self.route(r.obs)].append(r)
        # Capacity is fixed per route; on new admissions do not evict an
        # unrelated active chart just to compete for changing allocations.
        mf=self.global_model.min_fit_groups;mc=self.global_model.min_cal_groups
        candidates=[]
        for key in sorted(self._touched):
            rs=routes.get(key,[])
            groups={r.obs.source_id for r in rs}
            counts={split:len({r.obs.source_id for r in rs if r.split==split})for split in ('fit','cal')}
            state=self._state(key)
            independent=bool(groups and not groups.intersection(state['seen_groups']))
            record=dict(window=wid,route=key,fit_groups=counts['fit'],cal_groups=counts['cal'],
                        independent_groups=independent,qualified=False,active=key in self._local,
                        requested_budget=self._local_budget,parameters=0,
                        cal_shared_error=None,cal_local_error=None,cal_gain=None,fit_gain=None)
            # Every witnessed group can contribute support only once per route;
            # revisions are direct replacement evidence, never independent votes.
            state['seen_groups'].update(groups)
            state['last_window']=wid
            if not independent or counts['fit']<mf or counts['cal']<mc or self._local_budget<=0 or not any(r.obs.context for r in rs):
                record['reason']='reused_or_insufficient_groups_or_budget'
                candidates.append((record,None,groups,rs))
                continue
            m=self._fit_rows(rs,self._local_budget,strip_context=True)
            fit=[r for r in rs if r.split=='fit'];cal=[r for r in rs if r.split=='cal']
            bf,nf=self.cross_error(self._shared,fit,fit);lf,_=self.cross_error(m,fit,fit)
            bc,nc=self.cross_error(self._shared,cal,fit);lc,_=self.cross_error(m,cal,fit)
            params=m.summary()['parameters']['adaptive']
            fg=None if bf is None or bf<=1e-12 or lf is None else 1-lf/bf
            cg=None if bc is None or bc<=1e-12 or lc is None else 1-lc/bc
            ok=bool(params>0 and nf>=mf and nc>=mc and fg is not None and fg>0 and cg is not None and cg>=self.min_context_gain and lc is not None and lc<=self.max_local_cal_error)
            topology=tuple(sorted((src,dst)for dst,items in m._models['adaptive'].items()for srcs,W,info in items for src in srcs))
            record.update(topology=[list(e)for e in topology],parameters=params,cal_shared_error=bc,cal_local_error=lc,fit_gain=fg,cal_gain=cg,
                          qualified=ok,reason='qualified'if ok else'no_contextual_CAL_or_absolute_signal',chart_sha=m.summary()['model_sha'])
            candidates.append((record,m,groups,rs))
        for r,m,groups,rs in sorted(candidates,key=lambda x:(-(x[0]['fit_gain']if x[0]['fit_gain']is not None else -1e20),x[0]['route'])):
            key=r['route'];st=self._state(key);before=self._local.get(key)
            # Insufficient or reused source windows have no independent
            # qualification evidence and neither advance nor retire.
            if m is None:
                st['last_status']=r['reason']
            elif r['qualified']:
                topology=tuple(tuple(e)for e in r['topology'])
                same_pending=topology==st['pending_topology']
                st['good']=st['good']+1 if same_pending else 1;st['bad']=0;st['pending_topology']=topology
                same_active=before is not None and topology==st['active_topology']
                replace=before is not None and st['good']>=self.admission_windows
                admit=before is None and st['good']>=self.admission_windows and len(self._local)<self.max_routes
                if same_active or replace or admit:
                    self._local[key]=m
                    self._support[key]={(z.obs.source_id,z.obs.revision)for z in rs}
                    event='refit'if same_active else'replaced_topology'if replace else'admitted'
                    st['active_topology']=topology;st['quarantined']=False
                    self._events.append(dict(window=wid,route=key,event=event,chart_sha=r['chart_sha'],
                                             topology=[list(e)for e in topology]))
                    st['last_status']=event
                elif before is not None:
                    st['last_status']='retained_pending_topology'
                else:st['last_status']='awaiting_independent_support'if st['good']<self.admission_windows else'route_capacity'
            else:
                st['good']=0;st['bad']+=1;st['pending_topology']=None
                if before is not None and st['bad']>=self.retirement_windows:
                    del self._local[key];self._support.pop(key);st['active_topology']=None
                    self._events.append(dict(window=wid,route=key,event='retired',chart_sha=before.summary()['model_sha']))
                    st['last_status']='retired'
                else:st['last_status']='retained_hysteresis'if before is not None else'unqualified'
            r['active']=key in self._local;r['good_windows']=st['good'];r['bad_windows']=st['bad']
            r['lifecycle_status']=st['last_status']
        self._candidates=[r for r,_,_,_ in sorted(candidates,key=lambda x:x[0]['route'])]
        # Derange only qualified routes with deterministic cycle. This sham
        # deliberately applies an actual other chart rather than target labels.
        keys=sorted(self._local)
        self._route_sham={key:keys[(i+1)%len(keys)]for i,key in enumerate(keys)}if len(keys)>1 else{}
        self._model_sha=sha(canon({'epoch':self.global_model._epoch,'window':wid,
                                  'global':self.global_model.summary()['model_sha'],
                                  'shared':self._shared.summary()['model_sha'],
                                  'active':[[k,m.summary()['model_sha']]for k,m in sorted(self._local.items())],
                                  'budget':self.total_coefficients,'threshold':self.min_context_gain,'max_local_cal_error':self.max_local_cal_error,
                                  'sham':self._route_sham,
                                  'support':[[k,sorted(v)]for k,v in sorted(self._support.items())]}))
        self._fit_epoch=self.global_model._epoch;self._closed_window=wid
        self._touched=set()
        require(self.summary()['contextual_parameters']<=self.total_coefficients,'contextual budget exceeded')
        return self.summary()

    @staticmethod
    def _storage(model):
        if model is None:return dict(adaptive_coefficients=0,adaptive_fp64_bytes=0,all_control_matrix_bytes=0,
                                    source_rows=0,source_vector_bytes=0,source_literal_bytes=0)
        matrices={}
        for mode,ds in model._models.items():
            arrays=[]
            for items in ds.values():
                for srcs,W,rec in items:
                    arrays.extend([W]if isinstance(W,np.ndarray)else W)
            matrices[mode]=sum(int(m.nbytes)for m in arrays)
        n=sum(len(rs)for _,_,_,rs in model._sources.values())
        vb=sum(int(v.nbytes)for _,_,_,rs in model._sources.values()for r in rs.values()for v in r.vectors.values())
        rb=sum(len(next(iter(rs.values())).obs.raw)for _,_,_,rs in model._sources.values()if rs)
        return dict(adaptive_coefficients=model.summary()['parameters']['adaptive'],
                    adaptive_fp64_bytes=matrices.get('adaptive',0),all_control_matrix_bytes=sum(matrices.values()),
                    source_rows=n,source_vector_bytes=vb,source_literal_bytes=rb)

    def summary(self):
        glob=self._storage(self.global_model); shared=self._storage(self._shared)
        local={k:self._storage(m)for k,m in sorted(self._local.items())}
        local_params=sum(v['adaptive_coefficients']for v in local.values())
        contextual_bytes=shared['adaptive_fp64_bytes']+sum(v['adaptive_fp64_bytes']for v in local.values())
        experimental_bytes=glob['all_control_matrix_bytes']+shared['all_control_matrix_bytes']+sum(v['all_control_matrix_bytes']for v in local.values())
        states={k:{'good':s['good'],'bad':s['bad'],'last_window':s['last_window'],'last_status':s['last_status'],
                   'seen_group_count':len(s['seen_groups']),'active':k in self._local,
                   'active_topology':None if s['active_topology'] is None else [list(e)for e in s['active_topology']],
                   'pending_topology':None if s['pending_topology'] is None else [list(e)for e in s['pending_topology']],
                   'quarantined':s['quarantined']}
                for k,s in sorted(self._route_state.items())}
        return dict(total_budget=self.total_coefficients,shared_reservation=self._shared_budget,local_reservation=self._local_budget,
                    global_parameters=glob['adaptive_coefficients'],shared_parameters=shared['adaptive_coefficients'],local_parameters=local_params,
                    contextual_parameters=shared['adaptive_coefficients']+local_params,active_routes=len(self._local),
                    eligible_candidates=list(self._candidates),model_sha=self._model_sha,
                    route_sham=dict(self._route_sham),fitted=self._fit_epoch==self.global_model._epoch,
                    context_source='literal_observed_context',heldout_fit=False,min_context_gain=self.min_context_gain,max_local_cal_error=self.max_local_cal_error,
                    cross_prediction_not_semantic_accuracy=True,centered_variable_CAL=True,local_context_coordinate_excluded_from_bridge_fit=True,window=self._window,closed_window=self._closed_window,
                    route_states=states,events=list(self._events),unknown_policy=self.unknown_policy,
                    storage=dict(global_control=glob,shared=shared,local=local,contextual_active_fp64_bytes=contextual_bytes,
                                 all_experimental_map_bytes=experimental_bytes,
                                 literal_bytes_logical_not_python_overhead=True))

    def chart_snapshot(self):
        require(self._fit_epoch==self.global_model._epoch,'stale chart atlas')
        r=dict(model_sha=self._model_sha,window=self._window,shared=self._shared.bridge_snapshot(),
               local={k:m.bridge_snapshot()for k,m in sorted(self._local.items())},
               support={k:sorted(v)for k,v in sorted(self._support.items())},lifecycle=self.summary(),
               execution_permitted=False)
        return dict(r,sha256=sha(canon(r)))

    def choose(self,obs,mode):
        require(self._fit_epoch==self.global_model._epoch,'context atlas not fit/current')
        key=self.route(obs)
        if mode=='global':
            return self.global_model,'global','global_budget_control','adaptive'
        require(mode in ('contextual','route_sham'),'invalid chart mode')
        if key not in self._local:
            if (key not in self._route_state or not obs.context) and self.unknown_policy=='abstain':
                return self._shared,'stock','unknown_context_abstain','stock'
            if key in self._route_state and self._route_state[key]['quarantined']:
                return self._shared,'stock','stale_context_abstain','stock'
            return self._shared,'shared','unqualified_or_unseen_context','adaptive'
        if mode=='route_sham':
            if key not in self._route_sham:return self._shared,'shared','no_qualified_route_derangement','adaptive'
            other=self._route_sham[key];return self._local[other],other,'matched_capacity_wrong_route','adaptive'
        return self._local[key],key,'qualified_context','adaptive'

    def encode(self,obs,base_query=None,mode='contextual'):
        model,selected,status,variant=self.choose(obs,mode);r=model.encode(obs,base_query=base_query,variant=variant)
        route=self.route(obs);s=self.summary();param=s['global_parameters']if mode=='global'else s['contextual_parameters']
        digest=sha(canon({'geometry':r.digest,'mode':mode,'route':route,'selected':selected,'status':status,
                          'model_sha':self._model_sha,'parameters':param}))
        return ContextReceipt(r,mode,route,selected,status,model.summary()['model_sha'],param,digest)
