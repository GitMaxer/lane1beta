"""Local physical splits preserve logical group identity; numeric certificate only."""
from dataclasses import dataclass
from ..purple_vsa2_page_density_p181.wide import Page,Packed
from ..purple_vsa2_page_density_p181.decision import Decision
from ..purple_vsa2_page_density_p181.peel import global_peel
@dataclass(frozen=True)
class Adaptive:
    page:Page
    roots:tuple
    leaves:tuple
    root_size:int
    split_count:int
    certificate:bool
    @classmethod
    def compile(cls,m,seed,root_size,previous=None):
        if root_size not in (20,24) or previous is not None and (previous.page.seed!=seed or previous.root_size!=root_size):raise ValueError('root scope')
        roots=list(previous.roots) if previous is not None else [];leaves=list(previous.leaves) if previous is not None else [];old={k for _,cells in roots for k in cells};new=sorted({(r.lexical,r.domain) for r in m.rows}-old)
        for d in sorted({b for a,b in new}):
            keys=[k for k in new if k[1]==d]
            for i in range(0,len(keys),root_size):
                cells=tuple(keys[i:i+root_size]);root=len(roots);roots.append((d,cells));leaves.append((root,'',d,cells))
        split=0;ok=False
        while True:
            layout=tuple((d,cells) for root,path,d,cells in leaves);P=Page(m,seed,256,24,layout);code=Decision(Packed(P));keys=sorted(P._index);vals,_=global_peel(code,keys,expected_page=P.pin,expected_code=code.pin)
            fail={P._index[k] for k,r in zip(keys,vals) if m.support(*k)[0]=='qualified' and r[0]!='candidate_only'}
            if not fail:ok=True;break
            if any(len(leaves[i][3])==1 for i in fail):break
            nxt=[]
            for i,(root,path,d,cells) in enumerate(leaves):
                if i not in fail:nxt.append((root,path,d,cells));continue
                x=len(cells)//2;nxt.extend(((root,path+'0',d,cells[:x]),(root,path+'1',d,cells[x:])));split+=1
            leaves=nxt
        return cls(P,tuple(roots),tuple(leaves),root_size,split,ok)
    def root_index(self):return {k:i for i,(_,cells) in enumerate(self.roots) for k in cells}
