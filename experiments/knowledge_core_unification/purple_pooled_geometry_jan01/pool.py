"""One fixed geometry resident pool; no source authority/combined cap resize.
Common IntegerCache visible budget/PairCache fixed; only internal full factor
partition is adjusted against selected-row occupancy. Actual reachable auxiliary
heap audited and trimmed, conservative transient work separately bounded.
"""
from collections import Counter,OrderedDict
from ..hkb.contract import require
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_integer_residual_jan01.decoder import IntegerCache
from ..purple_adaptive_lu_jan01.lu import RowCache,H,row_bytes
TOTAL=448<<10;WORK=32<<20;META=4096;DEMAND=8192;MIN_FACTOR=128<<10
class CheapDemand:
    def __init__(self):self.rows=OrderedDict();self.stats=Counter()
    def touch(self,l,coords,batch):
        k=H([l.signature,coords]);old=self.rows.pop(k,None);self.stats['new']+=int(old is None);n=old[0]+1 if old is not None and batch-old[1]<=2 else 1;self.rows[k]=(n,batch)
        while len(self.rows)>24:self.rows.popitem(last=False);self.stats['evict']+=1
        self.stats['max_streak']=max(self.stats['max_streak'],n);return n
    def size(self):return heap(self.rows)
    def trim(self):
        while self.rows and self.size()>DEMAND:self.rows.popitem(last=False);self.stats['heap_evict']+=1
        require(self.size()<=DEMAND,'bounded demand metadata')
    def clear(self):self.rows.clear()
class Pool:
    def __init__(self,common,rows=None,demand=None,policy=(),total=TOTAL,work=WORK):
        require(type(common)is IntegerCache and common.budget==total and type(total)is int and total==TOTAL and common.work<=work==WORK and (rows is None or type(rows)is RowCache)and (demand is None or type(demand)is CheapDemand),'fixed actual geometry cache policy');self.common=common;self.rows=rows;self.demand=demand;self.policy=policy;self.extra_meta=None;self.total=total;self.work=work;self.stats=Counter();self.active_work=0;self.dreserve=DEMAND if demand is not None else 0;self.row_max=total-common.pairs.budget-META-self.dreserve-MIN_FACTOR if rows is not None else 0;require(self.row_max>=0,'bounded pooled row partition')
        if rows is not None:rows.budget=self.row_max
        self.balance();self.audit('init')
    def row_bytes(self):return self.rows.bytes if self.rows is not None else 0
    def modeled(self):return self.common.bytes+self.common.pairs.bytes+self.row_bytes()+META+self.dreserve
    def actual(self):
        # Unique auxiliary object heap, excluding authoritative owner/M. All
        # geometry factors/rows/pair spectra and bounded selector metadata.
        return heap((self.common.entries,self.common.pairs.entries,self.common.stats,self.common.pairs.stats,self.rows.rows if self.rows else None,self.rows.stats if self.rows else None,self.demand.rows if self.demand else None,self.demand.stats if self.demand else None,self.policy,self.stats,self.extra_meta))+1024
    def _evict_full(self):
        if not self.common.entries:return False
        self.common.bytes-=self.common.entries.popitem(last=False)[1].bytes();self.stats['full_cross_evict']+=1;return True
    def _evict_row(self):
        if self.rows is None or not self.rows.rows:return False
        self.rows.bytes-=self.rows.rows.popitem(last=False)[1].size();self.stats['row_cross_evict']+=1;return True
    def _evict_pair(self):
        if not self.common.pairs.entries:return False
        self.common.pairs.bytes-=self.common.pairs.entries.popitem(last=False)[1][-1];self.stats['pair_cross_evict']+=1;return True
    def balance(self,reserve_rows=None):
        target=self.row_bytes()if reserve_rows is None else reserve_rows;require(self.row_bytes()<=target<=self.row_max if self.rows is not None else target==0,'row reserve')
        # Pair capacity reserved (not merely current occupancy) so any exact
        # full-factor/pair build cannot silently exceed modeled resident pool.
        cap=self.total-self.common.pairs.budget-META-self.dreserve-target;require(cap>=0,'fixed full factor partition')
        self.common.factor_budget=cap
        while self.common.bytes>cap:require(self._evict_full(),'factor accounting')
        require(self.modeled()<=self.total,'modeled resident pool overflow')
    def audit(self,priority='full'):
        if self.demand:self.demand.trim()
        require(self.common.budget==self.total and self.common.pairs.budget<=self.total and self.common.work<=self.work,'visible geometry policy changed')
        a=self.actual();self.stats['pretrim_aux_peak']=max(self.stats['pretrim_aux_peak'],a);self.stats['modeled_peak']=max(self.stats['modeled_peak'],self.modeled());extra=max(0,a-self.total);self.stats['transient_aux_excess_peak']=max(self.stats['transient_aux_excess_peak'],extra);self.stats['modeled_resident_plus_work_peak']=max(self.stats['modeled_resident_plus_work_peak'],self.total+self.active_work+extra);require(self.active_work+extra<=self.work,'transient auxiliary plus known workspace cap')
        # Temporary build objects are charged to transient work; no excess
        # auxiliary data retained at a call boundary. Trim actual Python
        # container/object heap as well as deterministic modeled byte counts.
        while a>self.total:
            if priority=='row':ok=self._evict_full()or self._evict_pair()or self._evict_row()
            else:ok=self._evict_row()or self._evict_full()or self._evict_pair()
            require(ok,'auxiliary metadata budget');self.stats['actual_trim']+=1;a=self.actual()
        self.balance();a=self.actual();require(a<=self.total and self.modeled()<=self.total,'retained auxiliary cap');self.stats['actual_peak']=max(self.stats['actual_peak'],a);a=self.actual();require(a<=self.total,'final retained auxiliary metadata cap');return a
    def fingerprint(self):
        c=self.common;p=c.pairs;r=self.rows;d=self.demand
        return (c.bytes,len(c.entries),c.stats.get('builds',0),c.stats.get('evictions',0),c.stats.get('invalid',0),p.bytes,len(p.entries),p.stats.get('full_fht',0),p.stats.get('evictions',0),0 if r is None else r.bytes,0 if r is None else len(r.rows),0 if r is None else r.stats.get('row_build',0),0 if r is None else r.stats.get('evict',0),0 if r is None else r.stats.get('invalid',0),0 if d is None else len(d.rows),0 if d is None else d.stats.get('new',0),0 if d is None else d.stats.get('evict',0))
    def audit_if_changed(self,before,priority):
        # Exact audits at call boundary and every actual geometry/metadata
        # allocation change; pure hot hits have no new retained graph.
        if before!=self.fingerprint():return self.audit(priority)
        require(self.modeled()<=self.total,'modeled hot pool cap');self.stats['hot_nonallocating_page']+=1
    def reserve_row(self,r,k,missing):
        require(self.rows is not None and 0<=missing<=k<=r,'bounded selected row reservation');need=row_bytes(r)*k;require(need<=self.row_max,'row selected set does not fit pool');target=min(self.row_max,self.row_bytes()+row_bytes(r)*missing);self.balance(target);self.stats['row_reserve_calls']+=1
    def reserve_full(self,estimate,sig):
        require(type(estimate)is int and estimate>=0,'bounded full factor estimate');maximum=self.total-self.common.pairs.budget-META-self.dreserve
        if sig not in self.common.entries and estimate<=maximum:
            while estimate>maximum-self.row_bytes():
                if not self._evict_row():break
        self.balance();self.stats['full_reserve_calls']+=1
    def charge_work(self,geometry,nongeometry):
        require(type(geometry)is int and type(nongeometry)is int and geometry>=0 and nongeometry>=0,'bounded known workspace');w=geometry+nongeometry;self.active_work=w;self.stats['geometry_work_peak']=max(self.stats['geometry_work_peak'],geometry);self.stats['nongeometry_work_peak']=max(self.stats['nongeometry_work_peak'],nongeometry);self.stats['modeled_work_peak']=max(self.stats['modeled_work_peak'],w);self.stats['modeled_resident_plus_work_peak']=max(self.stats['modeled_resident_plus_work_peak'],self.total+w);require(w<=self.work,'combined known workspace cap')
    def finish_call(self):self.active_work=0
    def cold(self):
        self.active_work=0;self.common.entries.clear();self.common.bytes=0;self.common.pairs.entries.clear();self.common.pairs.bytes=0
        if self.rows:self.rows.clear()
        if self.demand:self.demand.clear()
        self.balance();self.audit('full')
    def accounting(self):return dict(self.stats,total=self.total,work=self.work,modeled=self.modeled(),actual_aux_heap=self.actual(),row_max=self.row_max,meta_reserve=META,demand_reserve=self.dreserve,common=self.common.accounting(),rows=self.rows.accounting()if self.rows else{},demand=dict(self.demand.stats,bytes=self.demand.size(),entries=len(self.demand.rows))if self.demand else{})
