"""Experimental prepared owner; no default changes.

Owner-generated immutable chart/witness pairs establish an inductive
invariant. Current exact packet bytes can be checked without rebuilding all
relation phases. Local revisions recalculate only changed relation spans.
This is not a new source authorization mechanism. Strict comparator kept.
"""
from .nested_typed_owner import NestedTypedOwner,_Owned
from .nested_typed_geometry import TypedWitness,NestedTypedGeometry,_transition,_strict_int,MAX_ID,_band,_pack

class PreparedTypedOwner(NestedTypedOwner):
    def __init__(self):
        super().__init__();self._prepared={}
    def _lease(self,row):
        key=self._key(row.chart.scope,row.chart.identity);cached=self._prepared.get(key)
        if cached is not None and cached[0] is row:return cached[1]
        l=super()._lease(row);self._prepared[key]=(row,l,row.chart.wire());return l
    def read(self,l):
        # _require verifies latest exact cached lease under same lock.
        with self._lock:return self._require(l).chart
    def verify_packet(self,l,packet):
        with self._lock:
            row=self._require(l);cached=self._prepared[self._key(l.scope,l.identity)]
            if type(packet)is not bytes or packet!=cached[2]:raise ValueError('packet is not the exact current prepared wire')
            return row.chart
    def _replace(self,l,row,witness,chart):
        # All public transitions generate chart internally; extension
        # uses strict verified implementation, revision inductively below.
        if type(witness)is not TypedWitness or type(chart)is not NestedTypedGeometry or (chart.scope,chart.identity,chart.epoch,chart.source_pin)!=(witness.scope,witness.identity,witness.epoch,witness.pin):
            raise ValueError('derived chart/witness mismatch')
        O=row.witness.by_role();N=witness.by_role();V=dict(row.versions)
        for r,s in chart.layout:
            if r not in V:V[r]=0
            elif O.get(r)!=N.get(r)or row.witness.archive_pin!=witness.archive_pin:V[r]+=1
        new=_Owned(witness,chart,tuple(sorted(V.items())))
        self._rows[self._key(l.scope,l.identity)]=new;return self._lease(new)
    def revise(self,l,witness,role):
        with self._lock:
            row=self._require(l);old=row.witness;c=row.chart;_transition(old,witness);_strict_int(role,0,MAX_ID)
            O=old.by_role();N=witness.by_role();layout=dict(c.layout)
            if role not in layout or any(O.get(r)!=N.get(r)for r in (set(O)|set(N))-{role})or O.get(role)==N.get(role):raise ValueError('exact single-role observation change')
            if not set(N)<=set(layout):raise ValueError('new category requires explicit extension')
            v=c.values.copy()
            for a,b in layout[role]:v[a:b]=_band(c.seed,N.get(role,()),a,b)
            # Structural proof of preservation; all other source roles
            # equal by check above, their coordinates copied bitwise.
            out=_pack(witness,c.seed,c.width,c.layout,v)
            for r,spans in c.layout:
                if r!=role and c.role_geometry(r)!=out.role_geometry(r):raise ValueError('unexpected unrelated geometry change')
            return self._replace(l,row,witness,out)
    def retire(self,l):
        with self._lock:
            super().retire(l);self._prepared.pop(self._key(l.scope,l.identity),None)
