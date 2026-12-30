"""Exact public GPT2 tokenization fixtures; synthetic per-token vectors, never native telemetry."""
from __future__ import annotations
import importlib.util,re
from pathlib import Path
import numpy as np
from typed_geometry import sha,canon
from salience_v9 import TokenInput,analog
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
class Fixture:
    def __init__(self,repo,assets,seed=3991,law='informative'):
        self.seed=seed;self.law=law;self._cache={}
        assert law in ('informative','aliased_short','weak_ref','weak_mass')
        for f,h in ASSETS.items():assert sha((Path(assets)/f).read_bytes())==h
        spec=importlib.util.spec_from_file_location('v9_fixture_tokenizer',Path(repo)/'ziwago/app/tokenizer.py')
        self.tok=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.tok)
        self.tok._init_bpe_worker(str(Path(assets)/'vocab.json'),str(Path(assets)/'merges.txt'))
        self.vocab,self.merges,self.cache=self.tok._worker_bpe_state()
        self.rev={i:t for t,i in self.vocab.items()}
        self.provider_sha=sha(canon({'synthetic_not_native':True,'seed':seed,'law':law,'assets':ASSETS}))
        self.owner_sha=sha(canon(['fixture_owner',seed,law]))
    def tokenize(self,raw):
        ids=[int(i)for piece in self.tok._GPT2_PAT.findall(' '+raw.decode())for i in self.tok._bpe_encode_piece(piece,self.vocab,self.merges,self.cache)]
        pieces=tuple(bytes(self.tok._GPT2_BYTE_DECODER[c]for c in self.rev[i])for i in ids)
        assert b''.join(pieces)==b' '+raw
        return tuple(ids),pieces
    def vector(self,i,piece):
        if i not in self._cache:
            text=piece.strip().decode('utf-8','replace')
            key=i
            if self.law=='aliased_short'and (text.isdigit()or re.fullmatch(r'R\d+',text)):key=99001
            # Weak variants suppress actual numeric token contrast by making selected short IDs collinear.
            # Synthetic only; token IDs identical across sources always map to identical vectors.
            weak=(self.law=='weak_ref'and len(text)>=2 and text.isdigit())or(self.law=='weak_mass'and text.isdigit()and len(text)==1)
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,key]))
            x=rng.normal(size=64);x=x/np.linalg.norm(x)
            if weak:
                common=np.random.default_rng(np.random.SeedSequence([self.seed,99002])).normal(size=64);common/=np.linalg.norm(common)
                x=.98*common+.02*x;x=x/np.linalg.norm(x)
            self._cache[i]=x.astype(np.float32)
        return self._cache[i]
    def receipt(self,src,retained=None):
        ids,pieces=self.tokenize(src.raw)
        ret=tuple(range(len(ids)))if retained is None else tuple(retained)
        # Reproduce fixed ACh weighting only inside detached fixture, NOT candidate API.
        stop={'the','a','an','to','of','in','on','is','are','was','were','and','or','for','with','that','this','it','do','can','you','what','how','why','where','when','who','tell','me','about'}
        vals=[];weights=[]
        for pos,i in enumerate(ret):
            p=pieces[i];t=p.decode('utf-8','replace').strip(" .,!?;:'()[]{}"+chr(34)).lower()
            weights.append(3.5*(1+.15*pos/max(1,len(ret)))if len(t)>=4 and t not in stop else .25)
            vals.append(self.vector(ids[i],p))
        v=np.stack(vals).astype(np.float32);w=np.asarray(weights,dtype=np.float64);q,_=analog(v,w)
        return TokenInput.from_arrays(src.source_id,src.revision,src.raw,src.split,'synthetic_fixture',self.provider_sha,self.owner_sha,ids,pieces,ret,v,w,q)
