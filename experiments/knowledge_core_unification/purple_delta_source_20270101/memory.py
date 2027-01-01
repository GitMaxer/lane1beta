"""Incremental deep/fast memory driven by source Merkle delta; detached."""
from dataclasses import dataclass
from collections import defaultdict
from .persistent import get,put_many,seal,leaves,nodes
from ..purple_tiered_memory_20270101.tiered import Tile,digest,signature_matches

@dataclass(frozen=True)
class Memory:
    namespace:str
    source_head:str
    epoch:int
    depth:int
    shape:tuple
    record_cap:int
    overlay_cap:int
    strategy:str
    root:object
    seal:str
    @classmethod
    def _snapshot(cls,namespace,source_head,epoch,depth,shape,record_cap,overlay_cap,strategy,root):
        fingerprint=digest((namespace,source_head,epoch,depth,shape,record_cap,overlay_cap,strategy,seal(root)))
        return cls(namespace,source_head,epoch,depth,shape,record_cap,overlay_cap,strategy,root,fingerprint)
    def valid_header(self):
        return self.seal==digest((self.namespace,self.source_head,self.epoch,self.depth,self.shape,
                                  self.record_cap,self.overlay_cap,self.strategy,seal(self.root)))
    @classmethod
    def build(cls,source,shape,record_cap=64,overlay_cap=4,strategy="tt"):
        if not source.valid_header() or record_cap<1 or overlay_cap<0:raise ValueError("configuration")
        bootstrap=cls._snapshot(source.namespace,source.head,source.epoch,source.depth,shape,record_cap,overlay_cap,strategy,None)
        return bootstrap._apply(source,tuple(i for i,_ in leaves(source.root,source.depth)))[0]
    def tile(self,i):return get(self.root,i,self.depth)
    def _apply(self,source,touched):
        root=self.root;updates={}
        metrics=dict(memory_tiles_visited=0,memory_records_materialized=0,memory_tree_nodes_created=0,compacted=0,source_receipt_hashes_for_m=0)
        for i in touched:
            old=self.tile(i);shard=source.tile(i)
            if shard and not shard.valid():raise ValueError("corrupt source")
            if old and not old.valid():raise ValueError("corrupt M")
            vals=shard.current_records() if shard else {}
            metrics["source_receipt_hashes_for_m"]+=len(shard.rows) if shard else 0
            metrics["memory_tiles_visited"]+=1
            metrics["memory_records_materialized"]+=len(vals)
            # Bound index coordinates by configured HKB tile axes.
            if any(len(k)!=len(self.shape)-1 or any(v>=n for v,n in zip(k,self.shape[:-1],strict=True)) for k in vals):
                raise ValueError("shape")
            prior=set(old.live()) if old else set()
            keep=sorted(prior&vals.keys())+sorted(vals.keys()-prior)
            target={k:vals[k] for k in keep[:self.record_cap]}
            if not target:
                new=None
            elif old:
                new,comp=old.apply(target,self.overlay_cap,self.record_cap*32,self.strategy,120)
                metrics["compacted"]+=int(comp)
            else:
                new=Tile.make(self.shape,target,self.record_cap*32,strategy=self.strategy)
            if new is not old:updates[i]=(new,new.seal if new else "")
        root,metrics["memory_tree_nodes_created"]=put_many(root,self.depth,updates)
        return self._snapshot(self.namespace,source.head,source.epoch,self.depth,self.shape,self.record_cap,
                              self.overlay_cap,self.strategy,root),metrics
    def refresh(self,prior,new):
        if not self.valid_header() or prior.head!=self.source_head or prior.epoch!=self.epoch:
            raise ValueError("old M/source mismatch")
        touched,visits=new.transition(prior)
        result,metrics=self._apply(new,touched)
        metrics["delta_proof_nodes_visited"]=visits
        return result,metrics
    def read_many(self,keys,source):
        keys=tuple(keys)
        if self.namespace!=source.namespace or source.head!=self.source_head or source.epoch!=self.epoch:
            return tuple(("stale",None) for _ in keys)
        if not self.valid_header() or not source.valid_header():
            return tuple(("interference",None) for _ in keys)
        group=defaultdict(list)
        for i,k in enumerate(keys):group[k[0]].append((i,k))
        out=[None]*len(keys)
        for i,requests in group.items():
            try:
                shard=source.tile(i);tile=self.tile(i)
            except (ValueError,TypeError,AttributeError):
                for n,k in requests:out[n]=("interference",None)
                continue
            if (shard and not shard.view_valid()) or (tile and not tile.valid()):
                for n,k in requests:out[n]=("interference",None)
                continue
            index={k:(p,j) for j,(k,p) in enumerate(tile.pins)} if tile else {}
            overlay={k:(p,v) for k,p,v in tile.overlay} if tile else {}
            for n,k in requests:
                status,p,f=shard.pin_view.get(k,("unknown",None,None)) if shard else ("unknown",None,None)
                if status!="observed":out[n]=(status,None);continue
                if not tile:out[n]=("capacity",None);continue
                st,v=tile.read(k[1:],p,index,overlay)
                if st=="not_present":out[n]=("capacity",None)
                elif st=="observed" and not signature_matches(p,v,f):
                    out[n]=("source_content_mismatch",None)
                else:out[n]=(st,v)
        return tuple(out)
    def stats(self):
        tiles=list(leaves(self.root,self.depth))
        sizes={}
        for _,t in tiles:
            for k,v in t.sizes().items():sizes[k]=sizes.get(k,0)+v
        return dict(sizes,memory_nodes=nodes(self.root),tiles=len(tiles))

@dataclass(frozen=True)
class Pair:
    source:object
    memory:Memory
    def transact(self,changes,expected_head):
        """Return new pair only after both source and M validated. On failure caller keeps self."""
        new,smetrics=self.source.observe(changes,expected_head)
        mem,mmetrics=self.memory.refresh(self.source,new)
        return Pair(new,mem),dict(smetrics,mmetrics=mmetrics)
    def revoke_group(self,group,expected_head):
        new,smetrics=self.source.revoke_group(group,expected_head)
        mem,mmetrics=self.memory.refresh(self.source,new)
        return Pair(new,mem),dict(smetrics,mmetrics=mmetrics)
