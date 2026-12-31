"""Wave19C3: native typed frame vs posterior-only Wave19A on same source owner.

Source compiler is learned from observed TRAIN lexical bindings. Caches are
keyed by qualified visible typed coordinates, never exact prompts or targets.
Frame rank and radius are source FIT only. Unknown/stale/out-of-radius source
fails closed to stock. The native 64D tangent carrier keeps the same gain;
exact anchor invariance is claimed only in the source frame, not after CA3.
"""
import argparse,json
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from . import native_context
from .learned_lexicon import LearnedCodes
from .authority import issued
from . import factor_frame as linear
from . import spherical_frame as spherical
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class Entry:
    visible:tuple
    vector:tuple
    parts:tuple

class IndexedCodes(LearnedCodes):
    def __init__(self,*args,frame,mode,entries,**kwargs):
        super().__init__(*args,**kwargs);require(issued(frame),'issued typed frame');self.frame=frame;self.mode=mode;self.entries=tuple(entries)
        self.index_digest=sha256(json.dumps([vars(v)for v in self.entries],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def entry(self,v):
        # The finite source chart inventory is not a prompt lookup. Recompute
        # exact key from observed literal typed role spans at every read.
        return next((e for e in self.entries if e.visible==v),None)
    def visible(self,p):
        v=super().visible(p)
        if v is None or not issued(self.frame):return None
        (x,y,c),_=v;return v if self.entry((x,y,(c+self.rotation)%3))is not None else None
    def __getitem__(self,p):
        v=self.visible(p);require(v is not None,'current qualified source tuple')
        (x,y,c),spans=v;used=(x,y,(c+self.rotation)%3);e=self.entry(used);require(e is not None,'source radius refused');z=np.asarray(e.vector,float)
        self.receipts.append(dict(visible=(x,y,c),used=used,spans=spans,frame=self.frame.digest(),index_digest=self.index_digest,mode=self.mode,part_norms=dict(e.parts)))
        return z,z

def construct(seed,assets,mode):
    rows,codes,wrong,prov,source=native_context_original(seed,assets);visible=tuple(tuple(r['visible'])for r in rows if r['split']=='train')
    frame=spherical.fit(source,visible,seed)if mode=='spherical'else linear.fit(source,visible,seed)
    entries=[];refused=[]
    for c in range(3):
        for x in range(3):
            for y in range(3):
                v=(x,y,c)
                if mode=='spherical':
                    status,z,p,_=spherical.encode(source,frame,v)
                else:
                    z,p=linear.encode(source,frame,v)
                if z is None:refused.append(v);continue
                require(abs(np.linalg.norm(z)-1)<1e-8,'matched tangent unit direction')
                entries.append(Entry(v,tuple(map(float,z)),tuple(sorted((k,float(np.linalg.norm(a)))for k,a in p.items()))))
    require(all(any(e.visible==t for e in entries)for t in visible),'all train source coordinates qualified')
    def make(rotation):return IndexedCodes(source,codes.compiler,codes.enc,codes.dec,codes.basis,rotation=rotation,frame=frame,mode=mode,entries=entries)
    a=make(0);w=make(1)
    f=frame.frame if mode=='spherical'else frame
    prov=dict(prov,typed_frame=frame.digest(),typed_mode=mode,typed_rank={b.name:b.rank for b in f.blocks},radial_axes=len(frame.radii)if mode=='spherical'else 0,
              typed_source_index=a.index_digest,typed_qualified=len(entries),typed_refused=refused,source_frame_only_anchor=True)
    return rows,a,w,prov,source

native_context_original=native_context.construct
def run(seed,assets,out,mode):
    require(mode in ('linear','spherical'),'predeclared typed source frame')
    old=native_context.construct;native_context.construct=lambda seed_arg,assets_arg:construct(seed_arg,assets_arg,mode)
    try:native_context.run(seed,assets,out)
    finally:native_context.construct=old

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('linear','spherical'),required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.mode)
