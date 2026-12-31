"""Operation receipt boundary over immutable source snapshots."""
from dataclasses import dataclass
from ..purple_vsa2_transactional_p152.snapshot import Snapshot

LANES=('lexical','domain','scope','connector','sense','alias')
@dataclass(frozen=True)
class Op:
    lane:str
    kind:str
    expected_lane:str
    value:object
    prior:int|None=None
    def __post_init__(self):
        if self.lane not in LANES or self.kind not in ('write','revoke') or type(self.expected_lane) is not str or len(self.expected_lane)!=64:raise ValueError('typed operation')
        if self.prior is not None and (type(self.prior) is not int or self.prior<0):raise ValueError('typed prior revision')
        if self.kind=='revoke' and (type(self.value) is not str or self.prior is None):raise ValueError('typed revoke')

def transact(snapshot,operations,*,expected_current):
    if type(snapshot) is not Snapshot or expected_current!=snapshot.pin:raise ValueError('stale operation snapshot')
    if type(operations) is not tuple or not 1<=len(operations)<=128 or any(type(x) is not Op for x in operations):raise ValueError('bounded operations')
    p=snapshot.plan;state=dict(zip(LANES,(p.lexical,p.domain,p.scope,p.connector,p.aware.memory,p.aware.aliases)))
    for op in operations:
        m=state[op.lane]
        if m.digest!=op.expected_lane:raise ValueError('stale operation lane')
        state[op.lane]=m.write(op.value,expected_digest=op.expected_lane,expected_prior=op.prior) if op.kind=='write' else m.revoke(op.value,op.prior,expected_digest=op.expected_lane)
    lanes=(p.grammar,*(state[k] for k in LANES[:4]));return snapshot.advance(lanes,state['sense'],state['alias'],expected_current=expected_current)
