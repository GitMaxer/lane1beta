"""Opt-in Wave15A ExperienceCore adapter: compressed M and direct candidates.

Uses one existing atomic experience owner; does not introduce another factual
ledger or mutate its active reader. Each committed owner generation invalidates
the derived memory cache. This is a research private-contract adapter, not
native runtime activation and not an autonomous language producer.
"""
from hashlib import sha256
from ..global_merge.experience_core import ExperienceCore,CandidateFrame,_current_chart
from ..global_merge.unified_read import UnifiedFrame
from ..hkb.contract import decode,encode,require,SPATIAL_QUERY
from ..hkb.navigation_frame import _navigate_pinned
from ..hkb.trajectory import Program
from ..hkb.lattice import Field
from ..hmce.vsa2_projector.bridge import adaptive_navigation
from .manifold import ManifoldMemory,Chart
from .content import search
from .trajectory import travel
from .adaptive import AdaptiveMemory
from .lazy_policy import LazyPolicyMemory

class CompressedExperience:
    def __init__(self,core,charts,*,predicates=("sense",),width=256,seed=9413,mode="manifold",residual_limit=0):
        require(type(core)is ExperienceCore and type(charts)is tuple and all(type(c)is Chart for c in charts),"explicit core/charts")
        require(mode in ("manifold","adaptive","lazy") and type(residual_limit)is int and 0<=residual_limit<=2,
                "explicit research memory mode")
        self.core=core;self.charts=charts;self.predicates=predicates;self.width=width;self.seed=seed
        self.mode=mode;self.residual_limit=residual_limit;self._cache=None;self._decision=None
    def _memory(self,digest,body):
        if not all(c.current() for c in self.charts):return None
        if self._cache is None or self._cache[0]!=digest:
            if self.mode=="manifold":
                m=ManifoldMemory.acquire(body,self.predicates,self.charts,width=self.width,seed=self.seed,residual_limit=self.residual_limit)
                self._decision=None
            else:
                policy=(AdaptiveMemory if self.mode=="adaptive" else LazyPolicyMemory).acquire(
                    body,self.predicates,self.charts,width=self.width,seed=self.seed,residual_limit=self.residual_limit)
                m=policy.backend;self._decision=policy.decision
            self._cache=(digest,m)
        require(self._cache[1].owner is body,"owner generation mismatch")
        return self._cache[1]
    def allocation(self):
        digest=self.core.digest();_,body,_,_,_=self.core._active()
        m=self._memory(digest,body)
        require(m is not None and digest==self.core.digest(),"stale chart/generation")
        a=m.allocation()
        if self._decision is not None:a=dict(a,decision=self._decision.__dict__)
        return a
    def read(self,packet,view64,program,path,*,proposal=None):
        require(type(program)is Program,"frozen relation program")
        generation=self.core.digest();catalog,body,bindings,scope,atlas_pin=self.core._active()
        m=self._memory(generation,body)
        nav=_navigate_pinned(body,packet,catalog,view64,atlas_pin,proposal=proposal)
        route=decode(nav.route)["semantic_spaces"];status=route["status"];trajectory=None
        if decode(packet)["scope"]!=scope:status="wrong_scope_navigation"
        elif m is None:status="stale_chart"
        elif not m.current() or not program.current():status="stale"
        elif not m.content_current():status="interference"
        elif status=="routed":
            if not _current_chart(catalog,body,bindings,route["active"][0]):status="stale_navigation"
            elif decode(packet).get("version")!=SPATIAL_QUERY:status="joint_trajectory_unsupported"
            else:
                r=travel(m,program,packet,path)
                require(r.facts==nav.joint.facts,"inconsistent factual lanes")
                status=r.status;trajectory=r.wire()
        require(generation==self.core.digest(),"experience generation changed during read")
        return UnifiedFrame(sha256(packet).hexdigest(),atlas_pin,m.generation if m is not None else "",
                            program.digest,status,nav.wire(),trajectory)
    def search(self,location,predicate,from_role,to_role,cue,view64,*,proposal=None,**bounds):
        require(type(cue)is Field,"externally observed typed cue")
        generation=self.core.digest();catalog,body,bindings,scope,atlas_pin=self.core._active()
        m=self._memory(generation,body)
        route=adaptive_navigation(catalog,view64,location[1],proposal=proposal)
        a=route["semantic_spaces"];status=a["status"];result=None
        if location[0]!=scope:status="wrong_scope_navigation"
        elif m is None:status="stale_chart"
        elif status=="routed":
            if not _current_chart(catalog,body,bindings,a["active"][0]):status="stale_navigation"
            else:
                result=search(m,location,predicate,from_role,to_role,cue,**bounds);status=result.status
        require(generation==self.core.digest(),"experience generation changed during search")
        return CandidateFrame(generation,atlas_pin,encode(route),status,result)
