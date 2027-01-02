"""Independent precharged verification of finite compatibility receipts.

The input graph has already passed immutable CompatibilityGraph construction
and current HKB provenance/closure checks. This audit cannot authenticate those
upstream checks, establish omitted maximal cliques, or promote facts.
All work is a declared logical scalar/graph-width-word schedule, not hardware
instruction counts, wall time, HKB read cost, or chemistry.
"""
from __future__ import annotations

from dataclasses import dataclass

try:
    from .operators import CompatibilityGraph, SearchResult, EnumerationResult, MAX_OUTPUT, MAX_VERTICES
    from .hybrid_clique import HybridResult
    from .relaxed_core import RelaxedCoreResult
    from .root_certificate import RootCertificateResult, RootProof
    from .component_clique import ComponentEnumeration
except ImportError:
    from operators import CompatibilityGraph, SearchResult, EnumerationResult, MAX_OUTPUT, MAX_VERTICES
    from hybrid_clique import HybridResult
    from relaxed_core import RelaxedCoreResult
    from root_certificate import RootCertificateResult, RootProof
    from component_clique import ComponentEnumeration


@dataclass(frozen=True)
class AuditReceipt:
    status: str
    reason: str
    work: int
    budget: int
    checked_witnesses: int
    independently_certified: bool=False

    @property
    def ok(self):
        return self.status=="verified"


class _Budget(Exception):pass
class _Refuse(Exception):pass


class _Audit:
    def __init__(self,graph,budget):
        if not isinstance(graph,CompatibilityGraph):
            raise ValueError("qualified immutable graph required")
        if type(budget) is not int or budget<0:
            raise ValueError("nonnegative audit budget required")
        self.g=graph;self.budget=budget;self.work=0
        self.words=max(1,(graph.size+63)//64)
        self.lookup=None;self.checked=0

    def pay(self,s=0,b=0):
        cost=s+self.words*b
        if self.work+cost>self.budget:raise _Budget
        self.work+=cost

    def need(self,condition,reason):
        if not condition:raise _Refuse(reason)

    def index(self):
        if self.lookup is None:
            self.pay(1)
            lookup={}
            for i,key in enumerate(self.g.ids):
                self.pay(2)
                lookup[key]=i
            self.lookup=lookup
        return self.lookup

    def mask(self,witness):
        # Shape + canonical id membership; no unbounded list traversal.
        self.pay(2)
        self.need(type(witness) is tuple and len(witness)<=self.g.size,"witness_shape")
        lookup=self.index();mask=0;idx=[];last=-1
        for key in witness:
            self.pay(4,2)
            self.need(type(key) is str and key in lookup,"unknown_witness_id")
            i=lookup[key]
            self.need(i>last,"duplicate_or_noncanonical_witness")
            last=i;mask|=1<<i;idx.append(i)
        return mask,idx

    def pair_witness(self,mask,idx,missing,criterion,parameter):
        self.pay(4)
        n=len(idx)
        self.need(type(missing) is tuple and len(missing)<=n*(n-1)//2,"missing_pair_shape")
        if criterion=="clique":
            self.need(not missing,"clique_missing_pair")
            for v in idx:
                self.pay(2,5)
                other=mask^(1<<v)
                self.need(not (self.g.forbidden[v]&other) and
                          self.g.rows[v]&other==other,"nonclique_or_hard_conflict")
            return
        if criterion=="kplex":
            threshold=max(0,n-parameter[0])
        else:
            num,den=parameter
            threshold=max(0,(num*(n-1)+den-1)//den)
        pos=0
        for v in idx:
            self.pay(3,8)
            self.need(not (self.g.forbidden[v]&mask),"hard_conflict")
            self.need((self.g.rows[v]&mask).bit_count()>=threshold,"degree_threshold")
            gaps=mask&~((1<<(v+1))-1)&~self.g.rows[v]
            while gaps:
                self.pay(5,3)
                bit=gaps&-gaps;j=bit.bit_length()-1;gaps^=bit
                self.need(pos<len(missing),"missing_pair_omitted")
                actual=missing[pos]
                self.need(type(actual) is tuple and len(actual)==2 and
                          type(actual[0]) is str and type(actual[1]) is str and
                          actual==(self.g.ids[v],self.g.ids[j]),"wrong_missing_pair")
                pos+=1
        self.pay(1)
        self.need(pos==len(missing),"extra_missing_pair")

    def search(self,result,operator,solver_budget,criterion,parameter,*,tight=False):
        self.pay(16)
        self.need(type(result) is SearchResult and result.operator==operator,"operator_or_receipt")
        self.need(type(solver_budget) is int and solver_budget>=0 and
                  type(result.budget) is int and result.budget==solver_budget and
                  type(result.work) is int and 0<=result.work<=solver_budget,"solver_work_or_budget")
        self.need(type(result.upper_bound) is int and type(result.status) is str and
                  result.status in ("complete","budget_exhausted"),"status_or_bound")
        self.need(result.epistemic_kind==("compatibility_witness" if criterion=="clique" else "hypothesis"),
                  "epistemic_kind")
        mask,idx=self.mask(result.witness);n=len(idx)
        self.pay(3)
        self.need(n<=result.upper_bound<=self.g.size,"upper_bound_range")
        if result.complete:
            self.need(result.upper_bound==n,"complete_bound_mismatch")
        elif not tight:
            self.need(result.upper_bound==self.g.size,"cutoff_bound_mismatch")
        self.pair_witness(mask,idx,result.missing_pairs,criterion,parameter)
        self.pay(1);self.checked+=1
        return mask,idx

    def enumeration(self,result,operator,solver_budget,output_limit):
        self.pay(16)
        self.need(type(result) is EnumerationResult and result.operator==operator,"enum_operator")
        self.need(type(solver_budget) is int and solver_budget>=0 and
                  type(result.budget) is int and result.budget==solver_budget and
                  type(result.work) is int and 0<=result.work<=solver_budget,"enum_solver_work")
        self.need(type(output_limit) is int and 1<=output_limit<=MAX_OUTPUT and
                  type(result.witnesses) is tuple and len(result.witnesses)<=output_limit,"enum_shape")
        self.need(result.status in ("complete","budget_exhausted","output_limit") and
                  (result.status!="output_limit" or len(result.witnesses)==output_limit),"enum_status")
        seen=set()
        for w in result.witnesses:
            mask,idx=self.mask(w)
            self.pay(2,1)
            self.need(mask not in seen,"duplicate_clique");seen.add(mask)
            self.pair_witness(mask,idx,(),"clique",())
            # Maximal iff no common positive neighbor outside clique.
            self.pay(1,2);extend=self.g.all_vertices&~mask
            for v in idx:
                self.pay(1,2);extend&=self.g.rows[v]
                if not extend:break
            self.pay(2)
            self.need(not extend,"nonmaximal_clique")
            self.checked+=1

    def partition(self,parts):
        self.pay(3)
        self.need(type(parts) is tuple and len(parts)<=self.g.size,"component_shape")
        used=0
        for part in parts:
            self.pay(1)
            self.need(type(part) is tuple and bool(part),"empty_component")
            mask,idx=self.mask(part)
            self.pay(2,2)
            self.need(not (mask&used),"component_overlap");used|=mask
            for v in idx:
                self.pay(1,2)
                self.need(not (self.g.rows[v]&~mask),"component_cross_edge")
        self.pay(1,1)
        self.need(used==self.g.all_vertices,"component_omission")

    def proof(self,result,groups,lazy_groups,mask,idx):
        r=result.search;p=result.proof;n=len(idx)
        self.pay(20)
        self.need(type(p) is RootProof,"root_proof_type")
        values=(p.floor,result.independent_upper,result.capture_work,
                result.group_inspection_work,result.group_validation_work)
        self.need(all(type(x) is int and x>=0 for x in values),"root_counter_type")
        self.need(p.floor<=n<=r.upper_bound<=result.independent_upper<=self.g.size,"root_bound_range")
        self.need(result.capture_work+result.group_inspection_work+result.group_validation_work<=r.work,
                  "root_cost")
        self.need(type(lazy_groups) is bool and type(result.group_attempted) is bool and
                  type(result.group_used) is bool and result.group_used==bool(p.active_groups) and
                  (not result.group_used or result.group_attempted) and
                  (not result.group_attempted or lazy_groups),"root_group_flags")
        self.need(type(p.elimination_rounds) is tuple and len(p.elimination_rounds)<=self.g.size,
                  "root_round_shape")
        remaining=self.g.all_vertices
        for eliminated in p.elimination_rounds:
            self.pay(3,3)
            self.need(type(eliminated) is int and 0<eliminated<=self.g.all_vertices and
                      not (eliminated&~remaining),"root_round_mask")
            todo=eliminated
            while todo:
                self.pay(2,5)
                bit=todo&-todo;v=bit.bit_length()-1;todo^=bit
                self.need((self.g.rows[v]&remaining).bit_count()<p.floor,"root_false_degree_cut")
            self.pay(1,2);remaining&=~eliminated
        self.pay(4,1)
        cap=remaining.bit_count()
        self.need(type(p.color_order) is tuple and type(p.color_bounds) is tuple and
                  len(p.color_order)==len(p.color_bounds)<=cap,"root_color_shape")
        if p.color_order:
            self.need(len(p.color_order)==cap,"root_color_omission")
            seen=0;class_mask=0;prev=0
            for v,c in zip(p.color_order,p.color_bounds):
                self.pay(5,6)
                self.need(type(v) is int and 0<=v<self.g.size and type(c) is int and
                          1<=c<=prev+1 and c>=prev,"root_color_label")
                bit=1<<v
                self.need(bool(remaining&bit) and not(seen&bit),"root_color_membership")
                if c!=prev:class_mask=0
                self.need(not (self.g.rows[v]&class_mask),"root_color_conflict")
                class_mask|=bit;seen|=bit;prev=c
            self.pay(1,1)
            self.need(seen==remaining,"root_color_omission")
            cap=min(cap,prev)
        self.pay(2)
        self.need(type(p.active_groups) is tuple and len(p.active_groups)<=self.g.size,"root_group_shape")
        if p.active_groups:
            self.pay(2)
            self.need(type(groups) is tuple and len(groups)<=self.g.size,"proposal_shape")
            lookup=self.index();seen=0;expected=[]
            for group in groups:
                self.pay(2)
                self.need(type(group) is tuple and 2<=len(group)<=self.g.size,"proposal_group")
                buckets=[]
                for bucket in group:
                    self.pay(2)
                    self.need(type(bucket) is tuple and 1<=len(bucket)<=self.g.size,"proposal_bucket")
                    active=0
                    for key in bucket:
                        self.pay(4,4)
                        self.need(type(key) is str and key in lookup,"proposal_id")
                        bit=1<<lookup[key]
                        self.need(not(seen&bit),"proposal_overlap");seen|=bit
                        if remaining&bit:active|=bit
                    self.pay(1)
                    if active:buckets.append(active)
                self.pay(2)
                if len(buckets)>1:expected.append(tuple(buckets))
            self.pay(2+len(expected))
            self.need(len(expected)==len(p.active_groups),"root_wrong_group_count")
            used=0;group_cap=0
            for actual,exp in zip(p.active_groups,expected):
                self.pay(3)
                self.need(type(actual) is tuple and len(actual)==len(exp),"root_group_membership")
                gmask=0;max_bucket=0
                for bucket,expected_bucket in zip(actual,exp):
                    self.pay(3,4)
                    self.need(type(bucket) is int and bucket==expected_bucket and
                              not (used&bucket),"root_group_membership")
                    used|=bucket;gmask|=bucket;max_bucket=max(max_bucket,bucket.bit_count())
                for bucket in actual:
                    self.pay(1,1);other=gmask^bucket;todo=bucket
                    while todo:
                        self.pay(2,5)
                        bit=todo&-todo;v=bit.bit_length()-1;todo^=bit
                        self.need(self.g.forbidden[v]&other==other,"root_group_unknown_or_conflict")
                self.pay(1);group_cap+=max_bucket
            self.pay(3,2)
            new_cap=group_cap+(remaining&~used).bit_count()
            self.need(max(p.floor,new_cap)<max(p.floor,cap),"root_group_nonmaterial")
            cap=min(cap,new_cap)
        self.pay(5)
        independent=max(p.floor,cap)
        self.need(independent==result.independent_upper,"root_upper_mismatch")
        if r.complete:self.need(r.upper_bound==n,"root_complete_bound")
        else:self.need(r.upper_bound==independent and n<independent,"root_cutoff_bound")
        return n==independent


def _criterion(operator,k,numerator,denominator):
    if operator in ("max_clique_color","max_clique_uncolored","max_clique_hybrid","max_clique_root_certificate"):
        return "clique",()
    if operator in ("max_kplex","max_kplex_core"):
        if type(k) is not int or not 1<=k<=MAX_VERTICES:raise ValueError("k")
        return "kplex",(k,)
    if operator in ("max_quasiclique","max_quasiclique_core"):
        if type(numerator) is not int or type(denominator) is not int or not 1<=numerator<=denominator<=1_000_000:
            raise ValueError("QC parameters")
        return "qc",(numerator,denominator)
    raise ValueError("operator")


def _run(graph,budget,fn):
    audit=_Audit(graph,budget)
    try:
        independent=bool(fn(audit))
    except _Budget:
        return AuditReceipt("budget_exhausted","audit_budget",audit.work,audit.budget,audit.checked)
    except _Refuse as e:
        return AuditReceipt("refused",str(e),audit.work,audit.budget,audit.checked)
    return AuditReceipt("verified","local_witness",audit.work,audit.budget,audit.checked,independent)


def audit_search_result(graph,result,*,operator,solver_budget,audit_budget,
                        k=2,numerator=2,denominator=3):
    """Legacy direct maximum or relaxed witness; no global-optimum proof."""
    if operator not in ("max_clique_color","max_clique_uncolored","max_kplex","max_quasiclique"):
        raise ValueError("direct operator required")
    criterion,param=_criterion(operator,k,numerator,denominator)
    def f(a):
        a.search(result,operator,solver_budget,criterion,param)
        return False
    return _run(graph,audit_budget,f)


def audit_hybrid_result(graph,result,*,solver_budget,audit_budget,policy="always_color"):
    def f(a):
        a.pay(18)
        a.need(type(result) is HybridResult and result.policy==policy and
               type(result.search) is SearchResult,"hybrid_receipt")
        values=(result.nodes,result.core_pruned_vertices,result.core_empty_nodes,
                result.color_calls,result.size_calls,result.route_work,result.color_work,result.core_work)
        a.need(all(type(x) is int and x>=0 for x in values) and
               type(result.search.work) is int and
               result.color_calls+result.size_calls<=result.nodes and result.core_empty_nodes<=result.nodes and
               result.route_work+result.color_work+result.core_work<=result.search.work,"hybrid_counters")
        a.need(not(policy=="always_color" and result.size_calls) and
               not(policy=="never_color" and result.color_calls),"hybrid_policy")
        a.search(result.search,"max_clique_hybrid",solver_budget,"clique",())
        return False
    if policy not in ("always_color","never_color","A","B","C","D","E","F"):raise ValueError("policy")
    return _run(graph,audit_budget,f)


def audit_relaxed_core(graph,result,*,solver_budget,audit_budget,k=None,
                       numerator=None,denominator=None,mode="pruned"):
    operator="max_kplex_core" if k is not None else "max_quasiclique_core"
    criterion,param=_criterion(operator,k,numerator,denominator)
    if mode not in ("seeded","pruned"):raise ValueError("mode")
    def f(a):
        a.pay(18)
        a.need(type(result) is RelaxedCoreResult and result.mode==mode and
               result.parameter==param and type(result.search) is SearchResult,"relaxed_receipt")
        counters=(result.seed_work,result.seed_size,result.reduction_work,
                  result.degree_removed,result.allowance_removed,result.rejected_branches,result.nodes)
        a.need(all(type(x) is int and x>=0 for x in counters) and type(result.search.work) is int
               and type(result.search.witness) is tuple and
               result.seed_work+result.reduction_work<=result.search.work and
               result.seed_size<=len(result.search.witness) and result.rejected_branches<=result.nodes,
               "relaxed_counters")
        a.need(mode!="seeded" or not any((result.reduction_work,result.degree_removed,
                result.allowance_removed,result.rejected_branches)),"seeded_reduction_counter")
        a.search(result.search,operator,solver_budget,criterion,param)
        return False
    return _run(graph,audit_budget,f)


def audit_enumeration_result(graph,result,*,solver_budget,audit_budget,output_limit=MAX_OUTPUT,
                             degeneracy=True,pivoting=True):
    if type(degeneracy) is not bool or type(pivoting) is not bool:raise ValueError("enum flags")
    operator=f"bk{'_degeneracy' if degeneracy else ''}{'_pivot' if pivoting else ''}"
    def f(a):
        a.enumeration(result,operator,solver_budget,output_limit)
        return False
    return _run(graph,audit_budget,f)


def audit_component_enumeration(graph,result,*,solver_budget,audit_budget,output_limit=MAX_OUTPUT):
    def f(a):
        a.pay(10)
        a.need(type(result) is ComponentEnumeration and type(result.result) is EnumerationResult and
               type(result.partition_complete) is bool and type(result.preprocessing_work) is int and
               type(result.result.work) is int and 0<=result.preprocessing_work<=result.result.work,
               "component_receipt")
        if result.partition_complete:a.partition(result.components)
        else:
            a.need(type(result.components) is tuple and not result.components and
                   type(result.result.witnesses) is tuple and not result.result.witnesses and
                   not result.result.complete,"partial_component_authority")
        a.enumeration(result.result,"bk_components_pivot",solver_budget,output_limit)
        return False
    return _run(graph,audit_budget,f)


def audit_root_certificate(graph,result,*,solver_budget,audit_budget,groups=(),lazy_groups=False):
    def f(a):
        a.pay(5)
        a.need(type(result) is RootCertificateResult and type(result.search) is SearchResult,"root_receipt")
        mask,idx=a.search(result.search,"max_clique_root_certificate",solver_budget,"clique",(),tight=True)
        return a.proof(result,groups,lazy_groups,mask,idx)
    return _run(graph,audit_budget,f)


def worst_case_audit_reserve(n,kind,*,output_limit=MAX_OUTPUT,k=3,numerator=2,denominator=3,
                             lazy_groups=False)->int:
    """Safe shape upper for valid, bounded receipts under this audit schedule.

    Invalid receipts need not fit this reserve; any excess fails closed.
    Input graph construction/provenance remain independently accounted.
    """
    if type(n) is not int or not 0<=n<=MAX_VERTICES:raise ValueError("n")
    w=max(1,(n+63)//64)
    lookup=1+2*n
    mask=2+n*(4+2*w)
    clique=4+n*(2+5*w)
    search=16+lookup+mask+3+clique+1
    if kind=="clique":return search
    if kind=="hybrid":return 18+search
    if kind in ("kplex","qc","relaxed_core_kplex","relaxed_core_qc"):
        criterion="kplex" if kind.endswith("kplex") else "qc"
        # Maximum legal missing-pair count across all witness sizes <= n.
        if criterion=="kplex":
            if type(k) is not int or not 1<=k<=MAX_VERTICES:raise ValueError("k")
            allowed=min(max(0,n-1),k-1)
        else:
            if type(numerator) is not int or type(denominator) is not int or not 1<=numerator<=denominator<=1_000_000:raise ValueError("QC")
            allowed=max(0,n-1-(numerator*(n-1)+denominator-1)//denominator)
        gaps=n*allowed//2
        relaxed=4+n*(3+8*w)+gaps*(5+3*w)+1
        return 16+lookup+mask+3+relaxed+1+(18 if kind.startswith("relaxed_core") else 0)
    if kind in ("enumeration","component_enumeration"):
        if type(output_limit) is not int or not 1<=output_limit<=MAX_OUTPUT:raise ValueError("output_limit")
        per=mask+(2+w)+clique+(1+2*w)+n*(1+2*w)+2
        enum=16+lookup+output_limit*per
        # Partition: at most n components and n total member vertices.
        partition=3+n*(1+2+2+2*w)+n*(4+2*w+1+2*w)+(1+w)
        return enum+(10+partition if kind=="component_enumeration" else 0)
    if kind=="root_certificate":
        # At most n elimination rounds and n total eliminated vertices,
        # at most n color entries. Each active-group/proposal ID can occur
        # once, at most n buckets/groups.
        proof=20+n*(3+3*w+1+2*w)+n*(2+5*w)+(4+w)+n*(5+6*w)+(1+w)+2+5
        group_extra=0
        if lazy_groups:
            group_extra=2+n*(2+2+1+2)+n*(4+4*w)+(2+n)+n*3+n*(3+4*w)+n*(1+w)+n*(2+5*w)+n+3+2*w
        return 5+search+proof+group_extra
    raise ValueError("audit kind")
