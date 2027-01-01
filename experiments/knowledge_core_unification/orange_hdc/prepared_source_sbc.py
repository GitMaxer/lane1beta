"""Immutable historical source-bound code view, no actual current authority."""
from dataclasses import dataclass
import hashlib,json
from source_bound_sbc import transform,key_bytes
from native_flat_scope import require
from tools.probes.deep_research.historical_exact_dht import HistoricalExactDHT,HistoricalRow
from bitmap_sbc import BitmapSBC
@dataclass(frozen=True,slots=True)
class PreparedSourceSBC:
    source_sha:str
    seed:int
    geometry:tuple
    history:HistoricalExactDHT
    bitmap:BitmapSBC
    @classmethod
    def build(cls,rows,source_sha,n,bl,seed=13101):
        require(type(rows)is tuple and 0<len(rows)<=9600 and type(source_sha)is str and len(source_sha)==64,'bounded historical source roster receipt')
        records=[]
        for r in rows:
            key_bytes(r['key']);records.append(HistoricalRow(r['episode_id'],transform(r['codes'],r['key'],n,bl,seed),r['salience']))
        records=tuple(sorted(records,key=lambda r:r.episode_id))
        derived=hashlib.sha256(b'lane.hdc.source-bound-sbc.v1\0'+bytes.fromhex(source_sha)+str(seed).encode()).hexdigest()
        h=HistoricalExactDHT(records,source_receipt_sha256=derived,shards=4,blocks=n,block_len=bl)
        return cls(source_sha,seed,(4,n,bl),h,BitmapSBC(h))
    def query(self,codes,key,source_sha,snapshot_sha,mode='bitmap'):
        require(source_sha==self.source_sha and snapshot_sha==self.history.snapshot_sha256 and mode in ('packed','bitmap','bitmap_strict'),'exact expected historical source/snapshot receipt')
        q=transform(codes,key,self.geometry[1],self.geometry[2],self.seed)
        if mode=='packed':return self.history._score(q,5),None,False
        return self.bitmap.query(q,5,adaptive=mode=='bitmap')
def source_pin(rows):
    # Caller independently binds actual historical row source receipts; this is
    # only canonical detached inventory identity, not current native truth.
    data=[(r['episode_id'],r['key'],r['codes'],r['salience'])for r in rows]
    return hashlib.sha256(json.dumps(data,separators=(',',':'),allow_nan=False).encode()).hexdigest()
