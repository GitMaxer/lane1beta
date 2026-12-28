"""Wave53 native research adapter, no changes to core or Wave52 baseline.
Exact component sharing is orthogonal to learning. Consensus may shorten
only a locally supported nomination window; every accepted link still
requires independent later native paired replay and normal energy budget.
"""
from time import perf_counter_ns
from contextual_engrams import FALLBACK
from recurrent_neurogenesis import DemandLedger,GrowthPolicy
from self_organizing_context import LifePolicy
from native_contextual_topological_engrams import TopologicalSession,BankGrowth
from adaptive_connectome_consolidation import FactorizedConnectomeStore,MotifConsensus,MotifWitness


class ConsolidationSession(TopologicalSession):
    MODES53=("wave52","factorized","rapid","consolidated")
    def __init__(self,owner,mode="consolidated",life=LifePolicy(slots=3),growth=GrowthPolicy(),block=8,fast=4,fast_max=3):
        if mode not in self.MODES53 or not 4<=fast<block<=16 or type(fast_max) is not int or not 1<=fast_max<=8:
            raise ValueError("consolidation policy")
        super().__init__(owner,"topology_sparse",life,growth,fast if mode=="rapid" else block)
        self.mode53=mode;self.standard=block;self.fast=fast;self.fast_max=fast_max
        if mode!="wave52":self.store=FactorizedConnectomeStore(self.store.base,owner.n_population,life)
        self.consensus=MotifConsensus();self.windows={};self.fast_attempts={}
        self.fast_nominations=0;self.fast_validations=0;self.fast_edits=0;self.fast_expired=0
        self.consensus_ns=0

    def _transfers(self,d):
        transfers=super()._transfers(d)
        for t in transfers:
            if t.kind in ("archive_evict","archive_expire"):
                self.consensus.forget(t.uid);self.windows.pop(t.uid,None);self.fast_attempts.pop(t.uid,None)
        return transfers

    def train(self,trial):
        q=super().train(trial)
        start=perf_counter_ns()
        struct=q["structure"]
        if struct and struct["kind"]=="validate" and struct.get("verdict") and struct["verdict"].accepted:
            n=struct["nomination"]
            v=MotifWitness(q["uid"],n.source,n.target,n.slot,n.generation+1,n.cutoff,q["episode_id"],struct["verdict"].mean_gain)
            self.consensus.observe(v)
            assert v in self.consensus.live(self.store),"accepted contact not present"
            q["witness"]=v
        else:q["witness"]=None
        q["motifs"]=self.consensus.motifs(self.store)
        q["consensus_bytes"]=self.consensus.payload_bytes
        if isinstance(self.store,FactorizedConnectomeStore):
            q["portable_store_bytes"]=self.store.retained_bytes
            q["shared_structure_refs"]=self.store.shared_structure_refs
            q["shared_component_bytes"]=self.store.shared_component_bytes
        else:
            # Fair normalization: uint32 row index and uint32 compact pool ID,
            # instead of Wave52's 32-byte SHA index. Same numeric payload.
            q["portable_store_bytes"]=self.store.numeric_bytes+8*sum(len(b) for b in self.store.banks.values())
            q["shared_structure_refs"]=0;q["shared_component_bytes"]=0
        self.consensus_ns+=perf_counter_ns()-start
        return q

    def _observe(self,uid,sample,pre,post,credit):
        if self.mode53!="consolidated":return super()._observe(uid,sample,pre,post,credit)
        start=perf_counter_ns()
        b=self.banks.setdefault(uid,BankGrowth(DemandLedger(self.owner.n_population,self.growth)))
        b.count+=1
        window=self.windows.get(uid)
        if window is None:
            b.ledger.observe(sample.episode.episode_id,pre,post,credit)
            early=(b.count==self.fast and self.fast_attempts.get(uid,0)<self.fast_max)
            if not early and b.count!=self.standard:
                self.controller_ns+=perf_counter_ns()-start;return None
            rank=b.ledger.rank(*self.graph())
            witnesses=()
            if early:
                candidates=self.consensus.candidates(uid,rank,self.store)
                if not candidates:
                    self.controller_ns+=perf_counter_ns()-start;return None
                b.pending,witnesses=candidates[0]
                b.donors=tuple(w.uid for w in witnesses)
                self.fast_attempts[uid]=self.fast_attempts.get(uid,0)+1
                self.fast_nominations+=1;span=self.fast
            else:
                candidates=self.donors.candidates(uid,rank)
                b.pending,b.donors=candidates[0] if candidates else (None,())
                span=self.standard
            self.windows[uid]=(span,witnesses);b.ledger.clear()
            self.controller_ns+=perf_counter_ns()-start
            return dict(kind="nominate",uid=uid,ranking=rank,nomination=b.pending,
                        donors=b.donors,graph=self.graph_receipt(),span=span,
                        accelerated=bool(witnesses),consensus=witnesses)
        span,witnesses=window
        b.later.append(sample)
        if b.count<2*span:
            self.controller_ns+=perf_counter_ns()-start;return None
        assert b.count==2*span
        current=()
        if witnesses:
            self.fast_validations+=1
            q=self.consensus.candidates(uid,[b.pending],self.store)
            current=q[0][1] if q else ()
        self.controller_ns+=perf_counter_ns()-start
        if witnesses and not current:
            self.fast_expired+=1
            rec=dict(kind="validate",uid=uid,nomination=b.pending,donors=b.donors,
                     ids=tuple(x.episode.episode_id for x in b.later),graph=self.graph_receipt(),
                     edit=None,verdict=None,reason="consensus_expired",certificates=(),off=(),on=(),
                     nominal_ticks=0,actual_ticks=0,rollback=False)
        else:
            rec=self._validate(uid,b)
            if witnesses and rec["verdict"] and rec["verdict"].accepted:self.fast_edits+=1
        rec.update(span=span,accelerated=bool(witnesses),consensus=witnesses,current_consensus=current)
        b.count=0;b.pending=None;b.donors=();b.later.clear();del self.windows[uid]
        return rec
