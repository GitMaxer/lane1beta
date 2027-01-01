"""Process-local current-source owner for readout-independent nested C.

Lease/receipt signatures only authenticate local owner records, not external
truth. New source observations must be supplied by an authorized caller.
No native execution permission or candidate-selection API exists here.
"""
from dataclasses import dataclass
from hashlib import sha256
import hmac,json
from secrets import token_hex,token_bytes
from threading import RLock
from .nested_typed_geometry import TypedWitness,NestedTypedGeometry,create,verify,revise,extend

def _canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()
def _sha(b):return sha256(b).hexdigest()

@dataclass(frozen=True)
class TypedLease:
    session:str
    scope:str
    identity:str
    epoch:int
    chart_pin:str
    source_pin:str
    geometry_pin:str
    authority:bool=False

@dataclass(frozen=True)
class LocalRoleReceipt:
    session:str
    scope:str
    identity:str
    role:int
    epoch:int
    version:int
    width:int
    support_pin:str
    spans:tuple
    local_pin:str
    signature:str
    authority:bool=False
    def body(self):
        return {k:getattr(self,k)for k in ('session','scope','identity','role','epoch','version','width','support_pin','spans','local_pin','authority')}

@dataclass(frozen=True)
class _Owned:
    witness:TypedWitness
    chart:NestedTypedGeometry
    versions:tuple

class NestedTypedOwner:
    def __init__(self):
        self._session=token_hex(32);self._secret=token_bytes(32);self._lock=RLock();self._rows={};self._retired=set()
    @staticmethod
    def _key(scope,identity):return (scope,identity)
    def _lease(self,row):
        c=row.chart
        return TypedLease(self._session,c.scope,c.identity,c.epoch,c.chart_pin,c.source_pin,c.geometry_pin)
    def _require(self,l):
        if type(l)is not TypedLease or type(l.epoch)is not int or l.authority is not False or any(type(getattr(l,k))is not str for k in ('session','scope','identity','chart_pin','source_pin','geometry_pin')):raise ValueError('exact owner lease')
        row=self._rows.get(self._key(l.scope,l.identity))
        if row is None or self._lease(row)!=l:raise ValueError('stale or foreign chart lease')
        return row
    def register(self,witness,seed):
        if type(witness)is not TypedWitness:raise ValueError('exact observation')
        k=self._key(witness.scope,witness.identity)
        with self._lock:
            if k in self._rows or k in self._retired:raise ValueError('identity previously registered')
            c=create(witness,seed);row=_Owned(witness,c,tuple((r,0)for r,s in c.layout));self._rows[k]=row
            return self._lease(row)
    def read(self,l):
        with self._lock:
            row=self._require(l);verify(row.chart,row.witness);return row.chart
    def verify_packet(self,l,packet):
        """Wire parse/checksum is not source authority; current owner bytes required."""
        with self._lock:
            row=self._require(l);chart=NestedTypedGeometry.parse(packet);verify(chart,row.witness)
            if chart.wire()!=row.chart.wire():raise ValueError('wrong current layout or chart')
            return chart
    def _replace(self,l,row,witness,chart):
        verify(chart,witness)
        O=row.witness.by_role();N=witness.by_role();V=dict(row.versions)
        for r,s in chart.layout:
            if r not in V:V[r]=0
            elif O.get(r)!=N.get(r)or row.witness.archive_pin!=witness.archive_pin:V[r]+=1
        new=_Owned(witness,chart,tuple(sorted(V.items())))
        self._rows[self._key(l.scope,l.identity)]=new;return self._lease(new)
    def revise(self,l,witness,role):
        with self._lock:
            row=self._require(l);c=revise(row.chart,row.witness,witness,role)
            return self._replace(l,row,witness,c)
    def extend(self,l,witness=None):
        with self._lock:
            row=self._require(l);witness=row.witness if witness is None else witness
            c=extend(row.chart,row.witness,witness)
            return self._replace(l,row,witness,c)
    def retire(self,l):
        with self._lock:
            self._require(l);k=self._key(l.scope,l.identity);del self._rows[k];self._retired.add(k)
    def _sign(self,body):return hmac.new(self._secret,_canonical(body),sha256).hexdigest()
    def _role(self,row,role,width):
        if type(role)is not int or type(width)is not int or width not in (64,256,512)or width>row.chart.width:raise ValueError('exact role and prefix')
        obs=row.witness.by_role();spans=dict(row.chart.layout).get(role,())
        if role not in obs or not spans:raise ValueError('no current observed relation')
        spans=tuple((a,b)for a,b in spans if b<=width//2)
        if not spans:raise ValueError('role not in requested prefix')
        support=_sha(_canonical(dict(archive_pin=row.witness.archive_pin,scope=row.witness.scope,identity=row.witness.identity,role=role,observations=obs[role])))
        # Include ordered spans/width, so identical payload at foreign
        # coordinates cannot qualify. Geometry integrity, not authenticity.
        data=_canonical((width,spans))+b''.join(row.chart.payload[8*a:8*b]for a,b in spans)
        return support,spans,_sha(data)
    def _issue(self,row,role,width):
        support,spans,pin=self._role(row,role,width);c=row.chart
        body=dict(session=self._session,scope=c.scope,identity=c.identity,role=role,epoch=c.epoch,version=dict(row.versions)[role],width=width,support_pin=support,spans=spans,local_pin=pin,authority=False)
        return LocalRoleReceipt(**body,signature=self._sign(body))
    def issue_role(self,l,role,*,width=None):
        with self._lock:
            row=self._require(l);return self._issue(row,role,row.chart.width if width is None else width)
    def refresh_role(self,l,receipt,*,width=None):
        """Requalify *unchanged* observed support at latest owner generation.
        A role revoked/replaced then restored cannot refresh an old receipt.
        Extended prefix may qualify more geometry only after current checks.
        """
        with self._lock:
            row=self._require(l)
            if type(receipt)is not LocalRoleReceipt or receipt.authority is not False or any(type(getattr(receipt,k))is not int for k in ('role','epoch','version','width'))or type(receipt.signature)is not str:raise ValueError('exact local receipt')
            if not hmac.compare_digest(self._sign(receipt.body()),receipt.signature)or (receipt.session,receipt.scope,receipt.identity)!=(self._session,l.scope,l.identity):raise ValueError('foreign or forged role receipt')
            if dict(row.versions).get(receipt.role)!=receipt.version:raise ValueError('role support has changed since receipt')
            old=self._role(row,receipt.role,receipt.width)
            if old!=(receipt.support_pin,receipt.spans,receipt.local_pin):raise ValueError('prior local geometry no longer qualified')
            target=receipt.width if width is None else width
            if type(target)is not int or target<receipt.width:raise ValueError('explicit nonshrinking qualification')
            return self._issue(row,receipt.role,target)
