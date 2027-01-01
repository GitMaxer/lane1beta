"""Independent source-only geometry after stock CA3.
No answer, target or source-value lookup. The current HKB source registry
qualifies identity; lexical span from actual prompt supplies routing evidence.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y452.lexical_spans import LexicalTokenizer
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
from ziwago.cognition.language.query_preparation import _ordered_bind
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin

@dataclass(frozen=True)
class SourceChart:
    names:tuple
    codes:bytes
    generation:str
    tokenizer_sha:str
    pins:tuple
    map_sha:str
    def vectors(self):return np.frombuffer(self.codes,dtype='<f8').reshape(64,len(self.names))
    def verify(self,lex,memory):
        if memory.generation!=self.generation or lex.tokenizer_sha!=self.tokenizer_sha or tuple(sorted(set(self.names)))!=self.names or len(self.pins)!=len(self.names):raise ValueError('stale source geometry')
        q=self.vectors();expected=sha256(self.codes+self.tokenizer_sha.encode()+str(self.names).encode()+self.generation.encode()).hexdigest()
        if expected!=self.map_sha or not np.isfinite(q).all() or np.max(abs(q.T@q-np.eye(len(self.names))))>1e-10:raise ValueError('altered source chart')
        for name,p in zip(self.names,self.pins):
            if p.qualified.address[5]!=name or p.owner_ref is not memory.owner or p.owner_instance!=id(memory.owner):raise ValueError('chart owner/identity mismatch')


def fit(core,memory,names,asset_sha):
    names=tuple(sorted(names))
    if len(set(names))!=len(names) or not 1<=len(names)<64:raise ValueError('unique bounded current source chart')
    lex=LexicalTokenizer(core._id_to_token_raw,_GPT2_BYTE_DECODER,core.CONTENT_STOP,asset_sha=asset_sha)
    rows=[];pins=[]
    for name in names:
        q=QualifiedPacket.issue(memory,(*HOME,'sense','agent',name,'patient'));pin=PacketPin.capture(q,memory);pins.append(pin)
        ii=core.encode_text(name);p=lex.plan(ii,expected_bytes=(' '+name.strip()).encode())
        if len(p.lexemes)!=1 or p.lexemes[0].text!=name or not p.lexemes[0].retained:raise ValueError('exact source lexical span')
        x=torch.stack([core.get_vec64(i).detach().cpu() for i in ii]).double().numpy();rows.append(_ordered_bind(x))
    x=np.stack(rows,axis=1);u,s,v=np.linalg.svd(x,full_matrices=False)
    if s[-1]<=s[0]*1e-8:raise ValueError('source code rank deficient')
    q=u@v;assert np.max(abs(q.T@q-np.eye(len(names))))<1e-10
    blob=np.asarray(q,dtype='<f8').tobytes();digest=sha256(blob+lex.tokenizer_sha.encode()+str(names).encode()+memory.generation.encode()).hexdigest()
    return lex,SourceChart(names,blob,memory.generation,lex.tokenizer_sha,tuple(pins),digest)

def transmit(core,lex,chart,memory,prompt,pole,*,neutral=False,alpha=2**-.5):
    chart.verify(lex,memory)
    ii=core.encode_text(prompt);p=lex.plan(ii,expected_bytes=(' '+prompt.strip()).encode(),expected_tokenizer_sha=chart.tokenizer_sha)
    matches=[l for l in p.lexemes if l.text in chart.names]
    if len(matches)!=1:return pole,dict(status='refused_source_multiplicity',matches=len(matches))
    l=matches[0];idx=chart.names.index(l.text);q=QualifiedPacket.issue(memory,(*HOME,'sense','agent',l.text,'patient'));chart.pins[idx].verify(q,memory)
    Q=chart.vectors();u=Q[:,0 if neutral else idx];x=pole.detach().cpu().double().numpy();base=x-Q@(Q.T@x);norm=float(np.linalg.norm(base))
    if norm<=1e-8 or not np.isfinite(norm) or not 0<alpha<1:raise ValueError('no independent context component')
    y=np.sqrt(1-alpha*alpha)*(base/norm)+alpha*u
    z=torch.from_numpy(y.copy()).to(pole);coords=Q.T@z.detach().cpu().double().numpy()
    if abs(coords[0 if neutral else idx]-alpha)>1e-6 or np.max(abs(coords-np.eye(len(chart.names))[0 if neutral else idx]*alpha))>1e-6:raise ValueError('represented source chart drift')
    return z,dict(status='source_chart',source=l.text,source_index=idx,code_index=0 if neutral else idx,source_pin=q.packet.source_pin,source_span_ids=[p.pieces[k].token_id for k in l.token_indices],map_sha=chart.map_sha,context_norm=norm,alpha=alpha,source_coords=coords.tolist(),neutral=neutral)
