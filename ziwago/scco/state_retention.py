"""Bounded external-clock recency state; diagnostic TDR, no host writes or labels."""
import numpy as np

class RecencyBank:
    def __init__(self,width,*,bands=(12,36,72),start_tick=0):
        if type(width) is not int or width<1 or type(start_tick) is not int or not 0<=start_tick<np.iinfo(np.int64).max:
            raise ValueError('invalid width/clock')
        bands=tuple(bands)
        if not bands or any(type(x) is not int or not 1<=x<=2**31 for x in bands) or tuple(sorted(set(bands)))!=bands:
            raise ValueError('strictly increasing positive age boundaries required')
        self.width=width;self.bands=bands;self.start_tick=start_tick;self.next_tick=start_tick
        self.last=np.full(width,-1,dtype=np.int64)
    def step(self,tick,events):
        x=np.asarray(events)
        if type(tick) is not int or tick!=self.next_tick or tick>=np.iinfo(np.int64).max or x.shape!=(self.width,) or not np.all((x==0)|(x==1)):
            raise ValueError('consecutive host tick and binary events required')
        self.last[x!=0]=tick;self.next_tick+=1
        valid=self.last>=self.start_tick;age=tick-np.maximum(self.last,0)
        out=np.stack([valid&(age>=lo)&(age<hi) for lo,hi in zip((0,)+self.bands[:-1],self.bands)]).astype(np.uint8)
        self.last[valid&(age>=self.bands[-1])]=-1
        out.setflags(write=False);return out
    def snapshot(self):
        return dict(width=self.width,bands=self.bands,start_tick=self.start_tick,next_tick=self.next_tick,last=self.last.copy())
    def restore(self,s):
        if (s['width'],s['bands'],s['start_tick'])!=(self.width,self.bands,self.start_tick):raise ValueError('incompatible recency bank')
        n=s['next_tick'];v=s['last']
        if type(n) is not int or not self.start_tick<=n<=np.iinfo(np.int64).max or not isinstance(v,np.ndarray) or v.shape!=(self.width,) or v.dtype!=np.int64 or np.any((v!=-1)&((v<self.start_tick)|(v>=n)|(v<n-self.bands[-1]))):raise ValueError('invalid state')
        self.next_tick=n;self.last=v.copy()
