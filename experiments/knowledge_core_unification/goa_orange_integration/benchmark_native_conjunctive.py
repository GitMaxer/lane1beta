"""G16 explicit whole-page joint role retrieval, synthetic acquired-code fixture.
Shared context role deliberately equal across pages; mixed prompts have no
single stored page. This is a whole-record protocol, not semantic refusal.
"""
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ..goa_orange_reading.reading import LocalReadingSession
from ..goa_orange_reading.conjunction import ConjunctiveSession,ReadClause
from .native_selection import select_native_roles
from .native_conjunctive import select_same_page,select_same_page_conjunction


class Owner:
    def __init__(self,z):self.moe_cortex=SimpleNamespace(n_columns=z,columns=[],_last_col_spikes={})


def run():
    rows=[]
    for seed,n in ((6209,128),(7283,512),(8353,512)):
        rng=np.random.default_rng(seed);lay=Layout();bank=NativeKnowledgeCore(8,lay,capacity=n);common=rng.normal(size=16);codes=[]
        for i in range(n):
            c=HarmonicCode.from_fields(lay,[rng.normal(size=24),rng.normal(size=24),common]);codes.append(c);a=bank.plan(c,[float(k==i%8)for k in range(8)],[0.]*8,[.5]*4,1,adaptive=False);assert bank.acquire(f'p{i:05}',c,a,Event(c.fingerprint,i+1,i%8,1,1,.95,True))
        owner=Owner(8);adapter=NKB2GeometryPort(owner,bank,CoordinateView(owner,bank));before=bank.fingerprint();permutation=rng.permutation(n);cal_ids=permutation[:24];held_ids=permutation[24:88]
        def queries(ids):
            arr=[]
            for i,j in zip(ids,ids[::-1]):
                known=HarmonicCode.from_fields(lay,[codes[i].fields[0]+rng.normal(0,.025,24),codes[i].fields[1]+rng.normal(0,.025,24),codes[i].fields[2]])
                mixed=HarmonicCode.from_fields(lay,[codes[i].fields[0],codes[j].fields[1],codes[i].fields[2]])
                arr.append((known,f'p{i:05}'));arr.append((mixed,None))
            return arr
        cal=queries(cal_ids);held=queries(held_ids);s=LocalReadingSession(bank);q=ConjunctiveSession(bank)
        def activation(code):return bank.plan(code,[1.]*8,[0.]*8,[.5]*4,8,adaptive=False)
        def full(code,a,t):
            r=s.read(code,a,threshold=t,limit=2);h=r.hits
            k=h[0].page.key if h and h[0].rank>0 and (len(h)==1 or h[0].rank-h[1].rank>=.05)else None
            return k,r
        def restricted(code,a,t):
            clauses=tuple(ReadClause(code,a,active=(i,),threshold=t,limit=None)for i in range(3));r=q.read_conjunction(clauses);obj=select_same_page_conjunction(adapter,q,r,clauses=clauses);key=obj.prepared.role_pins[0].key if obj.prepared else None
            return key,r,obj
        options=[]
        for t in (.5,.7,.9):
            f_ok=sum(full(c,activation(c),t)[0]==truth for c,truth in cal);j_ok=sum(restricted(c,activation(c),t)[0]==truth for c,truth in cal);options.append((t,f_ok,j_ok))
        ft=max(options,key=lambda r:(r[1],r[0]))[0];jt=max(options,key=lambda r:(r[2],r[0]))[0];score_f=[];score_j=[];score_i=[];bytes_f=[];bytes_j=[];bytes_i=[];tf=[];tj=[];ti=[];qual=[];exact=0
        for code,truth in held:
            act=activation(code);start=perf_counter();f,fr=full(code,act,ft);tf.append((perf_counter()-start)*1000);bytes_f.append(fr.counts.payload_bytes_read+fr.counts.source_fingerprint_bytes)
            start=perf_counter();j,jr,jo=restricted(code,act,jt);tj.append((perf_counter()-start)*1000);bytes_j.append(jr.counts.payload_bytes_read+jr.counts.source_fingerprint_bytes)
            start=perf_counter();rr=tuple(s.read(code,act,threshold=jt,limit=None,active=(i,))for i in range(3));io=select_same_page(adapter,s,rr,activation=act);i=io.prepared.role_pins[0].key if io.prepared else None;ti.append((perf_counter()-start)*1000);bytes_i.append(sum(r.counts.payload_bytes_read+r.counts.source_fingerprint_bytes for r in rr))
            assert i==j and io.common_sources==jo.common_sources and (io.prepared.selection_pin if io.prepared else None)==(jo.prepared.selection_pin if jo.prepared else None);exact+=1
            old=select_native_roles(adapter,s,rr,activation=act);qual.append(old.status)
            score_f.append((truth,f));score_j.append((truth,j));score_i.append((truth,i))
        def counts(x):return dict(known_correct=sum(a==b and a is not None for a,b in x),known_refused=sum(a is not None and b is None for a,b in x),known_wrong=sum(a is not None and b is not None and a!=b for a,b in x),mixed_refused=sum(a is None and b is None for a,b in x),mixed_false=sum(a is None and b is not None for a,b in x))
        assert bank.fingerprint()==before
        rows.append(dict(seed=seed,pages=n,cal_count=len(cal),held_count=len(held),thresholds=dict(full=ft,joint=jt),cal_options=options,full=counts(score_f),joint=counts(score_j),strict_status={k:qual.count(k)for k in set(qual)},exact_joint_lease=exact,logical_bytes_full=sum(bytes_f),logical_bytes_joint_restricted=sum(bytes_j),logical_bytes_joint_separate=sum(bytes_i),median_full_score_ms=median(tf),median_joint_restricted_with_prepare_ms=median(tj),median_joint_separate_with_prepare_ms=median(ti)))
    return dict(caveat='Synthetic component Event fixtures, shared context deliberately identical, explicit whole-record task only. Same existing native page/activation, independent CAL and HELD source identities; full-page C includes interactions; score-only full timing excludes source lease preparation so not matched end-to-end. Joint restricted vs separate identical complete evidence and selection pin. No actual spike or semantic claim; mixed refusal is protocol-specific, not rejection of compositional reasoning.',rows=rows,summary=dict(held=sum(r['held_count']for r in rows),exact_joint_lease=sum(r['exact_joint_lease']for r in rows),full={k:sum(r['full'][k]for r in rows)for k in rows[0]['full']},joint={k:sum(r['joint'][k]for r in rows)for k in rows[0]['joint']},logical_bytes_full=sum(r['logical_bytes_full']for r in rows),logical_bytes_joint_restricted=sum(r['logical_bytes_joint_restricted']for r in rows),logical_bytes_joint_separate=sum(r['logical_bytes_joint_separate']for r in rows),median_restricted_speed=median(r['median_joint_separate_with_prepare_ms']/r['median_joint_restricted_with_prepare_ms']for r in rows)))

if __name__=='__main__':print(json.dumps(run(),indent=2))
