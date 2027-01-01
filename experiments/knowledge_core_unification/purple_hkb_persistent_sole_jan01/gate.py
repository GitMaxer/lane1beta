"""One actual persistent source authority + one sole compact numeric M.

Explicit detached combination of independently qualified source CAS and
compact geometry. Uses original compatible source-directory encoding (the
packed directory implementation is not cast or monkey-patched). No raw M.
"""
from types import MappingProxyType
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Observation,require,encode
from ..hkb.joint import factual
from ..hkb.superposition import Slot,_probe
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke,Pending,eid
from ..purple_hkb_delta_issuance_jan01.directory import apply,lookup,descriptor,seal,records
from ..purple_delta_source_20270101.persistent import nodes
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas,bootstrap
from ..purple_hkb_persistent_atlas_jan01.guard import PersistentGuard
from ..purple_hkb_persistent_atlas_jan01.delta_audit import DeltaAudit as AtlasAudit
from ..purple_hkb_key_audit_jan01.incidence import Incidence
from ..purple_compact_sole_jan01.gate import CompactGate,CompactIssued,verify
from ..purple_compact_sole_jan01.carrier import CompactM,CodecPolicy,materialize
from .transition import issue as issue_transition


def combined_cost(memory,incidence,root):
    o=memory.owner;a=memory.allocation();journal=len(o.dumps());directory=len(encode(sorted(records(root).items())))+32*nodes(root)
    # Actual retained independent event->Pin metadata, serialized as exact
    # source ID/revision references to the already complete canonical journal.
    # Persistent Atlas map nodes are reconstructible and measured separately
    # as physical heap, not hidden inside a claim of equal total RAM.
    refs=sum(map(len,incidence.sources.values()));inc=len(encode([(e,[(p.source_id,p.revision)for p in ps])for e,ps in sorted(incidence.sources.items())]))+8*refs
    pp=8*len(memory.pages)+128
    return dict(source_journal=journal,source_directory=directory,incidence=inc,total=journal+directory+inc,m_wire=a['total'],m_payload=a['payload'],m_directory=a['directory'],m_generation_epoch=a['generation_and_epoch'],authority_page_pins=pp,combined=journal+directory+inc+a['total']+pp,pages=a['pages'],slots=a['slots'])


def initial_descriptors(owner,policy):
    expected={};reads=0
    for prefix in sorted(owner._postings):
        pred,role=prefix[3:5]
        if pred not in policy.predicates:continue
        left,right=owner.roles[pred];require(role in (left,right),'source orientation');key=prefix+(right if role==left else left,)
        fact=factual(owner,_probe(key));reads+=1
        if fact.paired.rows:
            require(fact.evidence.status=='observed','unqualified source field');expected[key]=descriptor(Slot.from_facts(key,fact))
    return expected,reads

class PersistentCompactGate(CompactGate):
    """One validated owner, precise source CAS, sole issued numeric carrier."""
    def __init__(self,owner,policy,combined_budget):
        require(type(owner)is KnowledgeBody and type(owner._atlas)is PersistentAtlas and type(policy)is CodecPolicy and all(p in owner.roles for p in policy.predicates),'typed immutable source owner/codec')
        require(type(combined_budget)is int and 0<combined_budget<=2**31,'combined hard budget');epoch=owner._atlas.epoch
        require(bootstrap(owner).seal==owner._atlas._state.seal,'incomplete immutable Atlas bootstrap')
        incidence=Incidence(owner);expected,reads=initial_descriptors(owner,policy);root,n=apply(None,expected)
        memory=materialize(owner,policy,root);pins,metrics=verify(memory,root,len(expected));cost=combined_cost(memory,incidence,root)
        require(epoch==owner._atlas.epoch and cost['combined']<=combined_budget,'bootstrap budget or concurrent source')
        self.owner=owner;self.predicates=policy.predicates;self.policy=policy;self.combined_budget=combined_budget;self.incidence=incidence;self.guard=PersistentGuard(owner)
        self._source_root=root;self._serial=0;self.plan=None;self.pending=None;self._page_pins=pins;self._pending_operations=();self.transition=None
        self.issued=CompactIssued(self,memory,epoch,root,len(expected),memory.generation,memory.pages,seal(root),MappingProxyType(dict(metrics,bootstrap_nodes=n,source_fact_reads=reads,**incidence.metrics)))
        require(self.issued.current(),'bootstrap source changed')
    def allocation(self):
        if self.pending is None:return combined_cost(self.issued.memory,self.incidence,self.issued.root)
        a=combined_cost(self.issued.memory,self.incidence,self.pending.root)
        def walk(root):
            if root is None:return
            yield root;yield from walk(root.left);yield from walk(root.right)
        now={id(n)for n in walk(self.pending.root)};old=[n for n in walk(self.issued.root)if id(n)not in now];extra=sum(32+(len(encode(n.value.records))if n.value is not None else 0)for n in old)
        return a|dict(pending_prior_root_extra=extra,combined=a['combined']+extra)
    def commit(self,plan):
        require(plan is self.plan and plan.prior is self.issued and self.issued.current(),"stale/forged/reordered plan")
        self.plan=None
        shadow=self.incidence.stage(self.guard);snapshot=self.guard.begin();prior_state=snapshot[0];prior_journal_len=self.guard.journal_len
        direct=set();source_ids=set();event_ids=set();charts=set();writes=0;undo=None
        try:
            atlas_audit=AtlasAudit(self.owner)
            for op in plan.operations:
                if type(op)is Write:
                    row=Observation.parse(op.packet,self.owner.parameters)
                    sid=row.source
                    old=self.owner._active.get(sid);oldrow=old[1] if old else None
                    shadow.capture(row,oldrow);old_entry=atlas_audit.before(sid)
                    before=self.owner._atlas.epoch
                    change=self.owner.write(op.packet,expected_prior=op.expected_prior)
                    now=self.owner._active.get(sid)
                    require(now is not None and now[1]==row and change.source==sid and change.revision==row.revision and change.receipt==_receipt(now[0]),
                            "source write receipt mismatch")
                    require(self.owner._atlas.current(self.owner._owner,now[0]),"unregistered source")
                    if self.owner._atlas.epoch==before:
                        require(change.operation=="replay" or oldrow==row,"unregistered mutation")
                        shadow.end(False);atlas_audit.replay()
                        continue
                    require(change.operation=="write" and self.owner._atlas.epoch==before+1,"unexpected owner epoch")
                    affected_rows=(row,) if oldrow is None else (oldrow,row)
                    if oldrow is not None:shadow.touch(oldrow,-1)
                    shadow.touch(row,1)
                    require(self.owner._journal[-1]==("write",self.owner._atlas._sources[sid].record.raw),"source journal receipt mismatch")
                    atlas_audit.write(sid,old_entry,row)
                else:
                    sid=op.receipt[0]
                    _,row=self.owner._active[sid]
                    shadow.capture(row);old_entry=atlas_audit.before(sid)
                    before=self.owner._atlas.epoch
                    change=self.owner.revoke(op.receipt)
                    require(sid not in self.owner._active and self.owner._atlas.epoch==before+1 and
                            change.operation=="revoke" and change.receipt==op.receipt,"source revoke mismatch")
                    affected_rows=(row,)
                    shadow.touch(row,-1)
                    require(self.owner._journal[-1]==("revoke",op.receipt),"source journal receipt mismatch")
                    atlas_audit.revoke(sid,old_entry)
                shadow.end(True)
                writes+=1;source_ids.add(sid)
                for r in affected_rows:
                    direct.update(self.owner._keys(r));event_ids.add(eid(r));charts.add(r.chart_key)
            touched=self.guard.tracker.touched
            require(touched["active"]==source_ids and touched["postings"]<=direct and touched["counts"]<=event_ids
                    and touched["members"]<=charts,"unregistered owner mutation")
            require(self.owner._atlas.epoch==self.guard.epoch+writes and len(self.owner._journal)==self.guard.journal_len+writes,
                    "partial/reordered source transaction")
            shadow.validate();audit_metrics=atlas_audit.validate()
            # Source witness delta from actual affected event closure, not caller diff.
            changes={};fact_calls=0
            for prefix in sorted(shadow.affected):
                pred,role=prefix[3:5]
                if pred not in self.predicates:continue
                left,right=self.owner.roles[pred]
                key=prefix+(right if role==left else left,)
                val=None
                if shadow.posting(prefix):
                    fact=factual(self.owner,_probe(key));fact_calls+=1
                    if fact.paired.rows:
                        require(fact.evidence.status=="observed","unqualified source field")
                        val=descriptor(Slot.from_facts(key,fact))
                changes[key]=val
            count=self.issued.count
            for k,v in changes.items():count+=(v is not None)-(lookup(self._source_root,k) is not None)
            root,nodes=apply(self._source_root,changes)
            # Construct the pending record before publication. All validation
            # succeeds before the local index and source frontier advance.
            p=Pending(plan.serial,plan.prior,self.owner._atlas.epoch,root,count,tuple(sorted(changes)),
                      seal(root),dict(writes=writes,source_fact_reads=fact_calls,changed_addresses=len(changes),
                                      witness_nodes=nodes,source_receipts_touched=len(source_ids),
                                      event_memberships_checked=len(shadow.sources),
                                      max_precise_preimages=shadow.max_precise_preimages,precise_mutations=self.guard.tracker.total_mutations,**audit_metrics))
            # Complete actual source event closure, including unchanged
            # co-posted witnesses whose qualification can change.
            events=set(event_ids)
            for prefix in shadow.affected:events.update(self.owner._postings.get(prefix,{}))
            transition=issue_transition(self,prior_state,prior_journal_len,events,writes)
            undo=shadow.publish();self.guard.finish()
            self.pending=p;self.transition=transition
            return p
        except Exception:
            if undo is not None:shadow.rollback_publish(undo)
            self.guard.rollback(snapshot)
            raise
    def issue(self,candidate,delta,*,budget=None):
        require(type(delta)is Pending and delta is self.pending and delta.prior is self.issued and self.guard.current()and delta.epoch==self.guard.epoch,'forged or stale source delta')
        require(type(candidate)is CompactM and candidate.owner is self.owner and candidate.policy==self.policy and candidate.epoch==delta.epoch,'foreign compact codec/owner')
        require(self.issued.root is self._source_root and self.issued.source_seal==seal(self.issued.root),'altered old authoritative root')
        cap=self.combined_budget if budget is None else budget
        require(type(cap)is int and 0<cap<=2**31,'combined hard budget')
        pins,metrics=verify(candidate,delta.root,delta.count,self.issued,self._page_pins)
        cost=combined_cost(candidate,self.incidence,delta.root)
        require(cost['combined']<=cap,'combined hard budget exceeded')
        require(self.guard.current()and self.guard.epoch==delta.epoch and candidate.current()and candidate.content_current(),'changed source during compact issue')
        result=CompactIssued(self,candidate,delta.epoch,delta.root,delta.count,candidate.generation,candidate.pages,seal(delta.root),MappingProxyType(dict(delta.metrics,**metrics)))
        self.issued=result;self._source_root=delta.root;self._page_pins=pins;self.pending=None;self.combined_budget=cap
        return result
