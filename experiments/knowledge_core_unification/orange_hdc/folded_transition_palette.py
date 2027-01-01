"""Exact sparse integer folded code + actual FP32 value palette, detached."""
from dataclasses import dataclass
import numpy as np
import torch
from native_flat_scope import require,t_sha
@dataclass(frozen=True)
class Palette:
    off:np.ndarray;pos:np.ndarray;counts:np.ndarray;ids:np.ndarray;palette:np.ndarray;shape:tuple;transition_sha:str
    @property
    def nbytes(self):return sum(a.nbytes for a in(self.off,self.pos,self.counts,self.ids,self.palette))
    @classmethod
    def build(cls,integer_counts,transition):
        c=np.asarray(integer_counts);require(c.ndim==2 and c.shape[1]==256 and c.dtype==np.uint8 and c.max()<=8 and len(c)<=65536 and np.all(c.sum(axis=1)>0),'canonical folded integer code')
        require(transition.shape==(256,len(c))and transition.dtype==torch.float32 and transition.device.type=='cpu','actual native transition geometry')
        bits=transition.T.contiguous().numpy().view(np.uint32);table=np.zeros((len(c),9),np.uint32)
        require(np.all(bits[c==0]==0),'exact positive zero where integer count absent')
        for k in range(1,9):
            m=c==k;present=m.any(axis=1);idx=m.argmax(axis=1);table[present,k]=bits[np.arange(len(c))[present],idx[present]]
            require(np.all(bits[m]==np.broadcast_to(table[:,k,None],c.shape)[m]),'actual same count value palette exact')
        palette,ids=np.unique(table,axis=0,return_inverse=True);require(len(palette)<=65536,'bounded exact value palette')
        rows,cols=np.nonzero(c);off=np.concatenate(([0],np.cumsum(np.count_nonzero(c,axis=1),dtype=np.int64))).astype(np.int32)
        pos=cols.astype(np.uint8);counts=c[rows,cols].astype(np.uint8);ids=ids.astype(np.uint16)
        for a in(off,pos,counts,ids,palette):a.setflags(write=False)
        out=cls(off,pos,counts,ids,palette,transition.shape,t_sha(transition));require(t_sha(out.decode(0,len(c)))==out.transition_sha,'exact reconstructed native normalized transition')
        return out
    def decode(self,begin,end):
        require(type(begin)is int and type(end)is int and 0<=begin<end<=self.shape[1],'bounded exact token tile')
        start=int(self.off[begin]);stop=int(self.off[end]);count=np.zeros((end-begin,256),dtype=np.uint8)
        row=np.repeat(np.arange(end-begin),np.diff(self.off[begin:end+1]).astype(np.int64));count[row,self.pos[start:stop]]=self.counts[start:stop]
        bits=self.palette[self.ids[begin:end,None],count]
        return torch.from_numpy(bits.T.copy().view(np.float32))
    def scores(self,feature,width=1024):
        require(feature.shape==(516,)and feature.dtype==torch.float32 and feature.device.type=='cpu'and width in(256,1024,4096),'fixed tile')
        out=torch.empty(self.shape[1],dtype=torch.float32)
        for begin in range(0,self.shape[1],width):
            end=min(self.shape[1],begin+width);out[begin:end]=feature[128:384]@self.decode(begin,end)
        return out
