"""Budgeted, independently auditable anytime clique interval via partial coloring.

No claim about truth or semantic compatibility beyond the input graph.
Uncovered vertices count as singleton colors. Interrupted classes are valid
as long as every admitted member was checked against earlier members.
"""
from dataclasses import dataclass
try:
    from .hybrid_clique import _Work,_Cutoff,_vertices
except ImportError:
    from hybrid_clique import _Work,_Cutoff,_vertices

@dataclass(frozen=True)
class CoverInterval:
    clique: int
    classes: tuple
    lower: int
    upper: int
    work: int
    budget: int

@dataclass(frozen=True)
class CoverAudit:
    ok: bool
    work: int
    lower: int|None=None
    upper: int|None=None

@dataclass(frozen=True)
class AuditedInterval:
    result: CoverInterval|None
    audit: CoverAudit
    work: int
    budget: int

    @property
    def ok(self): return self.result is not None and self.audit.ok

def audit_reserve(n):
    w=max(1,(n+63)//64)
    # Header + witness size/coverage + n clique rows + n classes (each >=2)
    # + <=n total color vertices + footer.
    return 32+(n*(3+5*w))+(n//2)*(3+4*w)+n*(3+5*w)

def partial_cover(graph,budget):
    m=_Work(budget,graph.size);n=graph.size
    best=0;classes=[]
    uncovered=graph.all_vertices
    current=0
    try:
        # Initialize trivial singleton only when it can be paid.
        candidate=uncovered
        while candidate:
            m.pay(2,5)
            bit=candidate&-candidate
            v=bit.bit_length()-1
            best|=bit;candidate&=graph.rows[v]
        while uncovered:
            m.pay(2,2)
            current=0;available=uncovered
            while available:
                m.pay(3,8)
                bit=available&-available;v=bit.bit_length()-1
                current|=bit;uncovered^=bit;available&=~bit & ~graph.rows[v]
            if current.bit_count()>=2:classes.append(current)
            current=0
    except _Cutoff:
        if current.bit_count()>=2:classes.append(current)
    # Count work for certificate bookkeeping incrementally within loop charge.
    # This post-loop operation is linear in committed classes with prepayment
    # (one scalar from each admitted node).
    upper=n-sum(c.bit_count()-1 for c in classes)
    return CoverInterval(best,tuple(classes),best.bit_count(),upper,m.used,m.budget)

def audit_cover(graph,result,budget,*,solver_budget):
    m=_Work(budget,graph.size);n=graph.size;mask=graph.all_vertices
    try:
        m.pay(24,4)
        if type(result) is not CoverInterval:return CoverAudit(False,m.used)
        vals=(result.clique,result.lower,result.upper,result.work,result.budget)
        if any(type(x) is not int or x<0 for x in vals):return CoverAudit(False,m.used)
        if (result.budget!=solver_budget or result.work>solver_budget or
            result.clique>mask or type(result.classes) is not tuple or
            len(result.classes)>n//2):return CoverAudit(False,m.used)
        lower=result.clique.bit_count()
        for v in _vertices(result.clique):
            m.pay(3,5)
            if (result.clique^(1<<v)) & ~graph.rows[v]:return CoverAudit(False,m.used)
        used=0;reduction=0
        for c in result.classes:
            m.pay(3,4)
            if type(c) is not int or not 0<c<=mask or c&used or c.bit_count()<2:
                return CoverAudit(False,m.used)
            used|=c;reduction+=c.bit_count()-1
            for v in _vertices(c):
                m.pay(3,5)
                if c&graph.rows[v]:return CoverAudit(False,m.used)
        m.pay(4,1)
        upper=n-reduction
        if not 0<=lower<=upper<=n or lower!=result.lower or upper!=result.upper:
            return CoverAudit(False,m.used)
        return CoverAudit(True,m.used,lower,upper)
    except _Cutoff:
        return CoverAudit(False,m.used)

def audited_cover(graph,total_budget):
    # Budget-independent reserve; independently verifying an output is mandatory.
    m=_Work(total_budget,graph.size)
    reserve=audit_reserve(graph.size)+5*m.words
    if reserve>m.budget:return AuditedInterval(None,CoverAudit(False,0),0,m.budget)
    r=partial_cover(graph,m.budget-reserve)
    a=audit_cover(graph,r,m.budget-r.work,solver_budget=r.budget)
    return AuditedInterval(r,a,r.work+a.work,m.budget)

def audited_cover_escrow(graph,total_budget):
    """Online exact audit-cost escrow. Each mutation prepaid under joint cap."""
    m=_Work(total_budget,graph.size);n=graph.size;w=m.words
    escrow=28+5*w
    if escrow>m.budget:return AuditedInterval(None,CoverAudit(False,0),0,m.budget)
    best=0;classes=[];uncovered=graph.all_vertices;current=0
    row_audit=3+5*w;class_audit=3+4*w
    def pay(s,b,extra=0):
        nonlocal escrow
        # The old work meter budget is still whole cap, but combined precharge
        # forbids spending escrowed audit units before any state mutation.
        if m.used+s+b*w+escrow+extra>m.budget:raise _Cutoff
        m.pay(s,b);escrow+=extra
    try:
        candidate=uncovered
        while candidate:
            pay(2,5,row_audit)
            bit=candidate&-candidate;v=bit.bit_length()-1
            best|=bit;candidate&=graph.rows[v]
        while uncovered:
            pay(2,2)
            current=0;available=uncovered
            while available:
                # The first member does not appear in the certificate.
                # On admitting the second reserve both + class header.
                pay(1,3)
                count=0 if current==0 else (1 if current&(current-1)==0 else 2)
                delta=0 if count==0 else (class_audit+2*row_audit if count==1 else row_audit)
                pay(3,8,delta)
                bit=available&-available;v=bit.bit_length()-1
                current|=bit;uncovered^=bit;available&=~bit & ~graph.rows[v]
            if current.bit_count()>=2:classes.append(current)
            current=0
    except _Cutoff:
        if current.bit_count()>=2:classes.append(current)
    # Solver budget describes only solvent non-audit work. Exact escrow
    # established before each mutation and audited independently.
    r=CoverInterval(best,tuple(classes),best.bit_count(),n-sum(c.bit_count()-1 for c in classes),
                    m.used,m.budget-escrow)
    a=audit_cover(graph,r,m.budget-r.work,solver_budget=r.budget)
    assert a.ok and a.work==escrow
    return AuditedInterval(r,a,r.work+a.work,m.budget)
