"""N12: caller-serialized, one-shot observe-only input provenance diagnostic.

No factual witness or permission. Explicit current Yellow packet; no lookup.
Trust is limited to this in-process coordinator and its ordinary stock lesson.
No claim against hostile Python, no synchronization of external owners, no
persistent/transferable authority. Detached isolated empty native bank only.
"""
from dataclasses import dataclass,field
from threading import RLock
from hashlib import sha256
import json
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.audit import ExternalReceipt,NativeReceipt
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,ROLES,digest
from ziwago.memory.native_knowledge_port import lanes
from ziwago.memory.native_knowledge_coordinates import CoordinateView


def require(condition,message):
    if not condition:raise ValueError(message)


def external(memory,q,layout):
    require(type(q)is QualifiedPacket,'explicit current qualified packet required')
    q.validate(memory);h,p=carrier(memory,q.address,layout)
    require((p['proof'],p['raw_sha'],tuple(p['address']),p['h'])==(q.packet.source_pin,q.packet.h_sha,q.address,h.fingerprint),'stock carrier receipt mismatch')
    return h,ExternalReceipt(q.owner,q.generation,q.epoch,q.width,q.binding_seed,q.address,q.pins,q.field_mask,p['proof'],p['raw_sha'],p['h'])


def _seal(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class InputTransportReceipt:
    external:ExternalReceipt
    native_roles:tuple[NativeReceipt,...]
    native_bank_sha:str
    native_bank_revision:int
    native_context_epoch:int
    native_lineage:str
    layout_roles:tuple[int,...]
    layout_width:int
    geometry_map_sha:str
    event_key:str
    event_tick:int
    event_zone:int
    event_spikes:int
    mesh_tags:int
    event_energy:float
    event_read_record:str
    frame_spikes_sha:str
    frame_mesh_sha:str
    frame_final_source_sha:str
    delivery_kind:str
    delivery_tile:int
    delivery_geometry_sha:str
    delivery_base_sha:str
    delivery_afferent_sha:str
    delivery_dose:float
    physical_ticks:int
    zero_dose_rows:int
    frame_join_sha:str
    scope:str=field(default='call_local_observe_input_transport',init=False)
    semantic_witness:bool=field(default=False,init=False)
    joined_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


class TransportCoordinator:
    """One receipt, bound by identity to this live coordinator and local owners.

    ``stock_lesson`` is the trusted ordinary native training request, supplied
    by caller; it cannot establish factual semantics. Caller must serialize
    mutations on *both* owners until return. No native write if pre-acquisition
    validation fails. A post-acquisition exception yields no receipt, and the
    diagnostic bank must be quarantined/discarded, not reused. This helper
    cannot roll back stock learner or HKB state and does not promise atomicity
    against arbitrary caller mutation. Use only a disposable isolated bank.
    """
    def __init__(self,memory,owner,bank,view):
        require(type(bank)is NativeKnowledgeCore and isinstance(view,CoordinateView),'native isolated bank/view required')
        view._guard(owner,bank);require(not bank.pages,'diagnostic bank must start empty')
        self._memory,self._owner,self._bank,self._view=memory,owner,bank,view
        self._lock=RLock();self._attempted=False;self._receipt=None;self._q=None;self._lease=None

    def acquire(self,q,page_key,stock_lesson,*,budget=2):
        with self._lock:
            require(not self._attempted,'one-shot coordinator already consumed')
            self._attempted=True
            require(type(page_key)is str and bool(page_key),'explicit unused diagnostic key required')
            self._view._guard(self._owner,self._bank)
            require(not self._bank.pages,'no preexisting native page lookup')
            h,ext=external(self._memory,q,self._bank.layout)
            before=self._bank.fingerprint();revision=self._bank.revision
            payload,_=self._bank.compose(h)
            expected={(l.kind,l.index):digest(l.values) for l in lanes(h.layout,payload,'source',1.)}
            start=int(self._owner.chemistry.tick)
            # Caller never supplies h or a historical native event. This exact
            # validated h goes through the stock owner API in observe mode.
            with self._owner.native_knowledge_session(self._bank,h,mode='observe',budget=budget)as session:
                require(session.source is h and session.owner is self._owner and session.core is self._bank and session.mode=='observe','actual session ownership/source mismatch')
                row=stock_lesson()
            finish=int(self._owner.chemistry.tick)
            require(type(row)is dict and type(row.get('ticks'))is int and row['ticks']>0 and row['ticks']==finish-start and row.get('updates',0)>0,'committed native lesson/clock evidence required')
            require(not session.ambiguous and self._bank.fingerprint()==before and self._bank.revision==revision and not self._bank.pages,'native bank changed before acquisition')
            # Validate every actual stock observation lane against independent
            # reconstruction of same exact source carrier. No injected dose.
            deliveries=[];joins={}
            for w in session.windows:
                require(not w['resonances'],'empty bank source fallback only')
                frames={f['tick']:f for f in w['frames']}
                require(len(frames)==len(w['frames']),'ambiguous actual frame')
                for d in w['deliveries']:
                    require(d['record']=='source' and d['geometry']==expected.get((d['kind'],d['tile'])) and d['dose']==0 and d['base']==d['afferent'],'exact source lane/observe mismatch')
                    require(start<d['tick']<=finish,'delivery outside request clock')
                    deliveries.append(d)
                    f=frames.get(d['tick']);key=(d['tick'],d['zone'])
                    if f is not None and d['zone']in f['active']:
                        require(key not in joins,'ambiguous actual frame join');joins[key]=(d,f)
            require(deliveries and joins,'no actual source observation frames')
            require(all(a.source==h.fingerprint and e.source==h.fingerprint and (e.tick,e.zone)in joins and e.read_record=='observed_source' for a,e in session.events),'actual native Event/activation differs from supplied source or frame')
            # Revalidate *before* stock acquisition; if externally revised
            # during the lesson, refuse without native page acquisition.
            h2,ext2=external(self._memory,q,self._bank.layout)
            require(ext2==ext and h2.fingerprint==h.fingerprint,'external changed before acquisition')
            require(session.learn_observed(page_key)=='acquired','stock acquisition refused')
            require(len(self._bank.pages)==1 and self._bank.revision>revision,'actual native page not acquired')
            page=self._bank.pages[0]
            require(page.key==page_key and page.revision==0 and page.code.fingerprint==h.fingerprint,'acquired page differs from exact input')
            matches=[(a,e) for a,e in session.events if e.key==page.event]
            require(len(matches)==1,'native page lacks unique current event')
            a,e=matches[0];d,f=joins[(e.tick,e.zone)]
            require(e.zone==page.zone and e.spikes>0 and e.mesh_tags>0 and e.local_delivery and e.energy>=self._bank.min_energy and e.zone in a.zones,'no qualified actual local event')
            lease=self._view.compose(*(self._view.address(page.key,r) for r in ROLES))
            require(self._view.validate(lease,owner=self._owner,bank=self._bank).fingerprint==h.fingerprint,'native role address/source mismatch')
            refs=tuple(NativeReceipt(a.role,a.key,a.revision,a.page_sha,a.event,a.field_sha)for a in lease.addresses)
            require(all(r.key==page.key and r.revision==page.revision and r.page_sha==page.fingerprint and r.event==e.key for r in refs),'native role event identity mismatch')
            h3,ext3=external(self._memory,q,self._bank.layout)
            require(ext3==ext and h3.fingerprint==h.fingerprint,'post acquisition external receipt no longer current')
            bank_sha=self._bank.fingerprint()
            result=InputTransportReceipt(ext,refs,bank_sha,lease.bank_revision,lease.context_epoch,lease.lineage,tuple(h.layout.roles),h.layout.width,self._view._geometry_pin,e.key,e.tick,e.zone,e.spikes,e.mesh_tags,e.energy,e.read_record,f['spikes'],f['mesh'],f['final_source'],d['kind'],d['tile'],d['geometry'],d['base'],d['afferent'],d['dose'],row['ticks'],len(deliveries),_seal([d,f]))
            self._q,self._lease,self._receipt=q,lease,result
            try:self.validate(result,self._memory,q,self._owner,self._bank,self._view)
            except BaseException:
                self._q=self._lease=self._receipt=None
                raise
            return result

    def validate(self,receipt,memory,q,owner,bank,view):
        """Revalidation of exact live input observation, not an execution route."""
        with self._lock:
            require(receipt is not None and receipt is self._receipt and q is self._q,'foreign/restored/altered observation receipt')
            require(memory is self._memory and owner is self._owner and bank is self._bank and view is self._view,'foreign/restored authority scope')
            h,ext=external(memory,q,bank.layout)
            require(ext==receipt.external and bank.fingerprint()==receipt.native_bank_sha,'stale external/native observation')
            require(view.validate(self._lease,owner=owner,bank=bank).fingerprint==h.fingerprint,'stale native coordinate observation')
            return receipt
