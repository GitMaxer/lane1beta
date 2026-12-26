"""I-17: exclusive, opt-in transactional wrapper for I-16 FF accounting.
Not a host hook. Caller must report topology replacement (including ABA) and
supply the committed physical clock. No claim of causal credit or host rollback.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import torch
from .episodic_responsibility import EpisodeLedger, Receipt, fast_snapshot


def _integer(x, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError('invalid integer')
    return x


def _epochs(values, n):
    v = tuple(values)
    if len(v) != n:
        raise ValueError('wrong epoch count')
    return tuple(_integer(x) for x in v)


def _native_stamp(synapses):
    return tuple((_integer(s.total_pruned), _integer(s.total_sprouted)) for s in synapses)


def _binding(synapses, epochs):
    """Digest FF weights, masks, tags, bounds and externally supplied epochs.
    Not a digest of the complete organism or an authenticated signature.
    """
    h = hashlib.sha256()
    for s, ep, stamp in zip(synapses, epochs, _native_stamp(synapses)):
        h.update(json.dumps([ep, stamp, s.n_pre, list(s._slow_weight_bounds()),
                             list(s._fast_weight_bounds())], separators=(',', ':')).encode())
        for name in ('w_fast', 'w_slow', 'mask', 'tag'):
            t = getattr(s, name).detach().cpu().contiguous()
            h.update(json.dumps([name, str(t.dtype), list(t.shape)], separators=(',', ':')).encode())
            h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class TransactionalCredit:
    def __init__(self, synapses, epochs, **limits):
        self.synapses = tuple(synapses)
        if not self.synapses or len(set(map(id, self.synapses))) != len(self.synapses):
            raise ValueError('exclusive distinct synapse collection required')
        self.epochs = _epochs(epochs, len(self.synapses))
        self.native_stamp = _native_stamp(self.synapses)
        self.ledger = EpisodeLedger(**limits)
        self.last_started = -1
        self.last_capture = -1
        self.pending = None
        self.owner = threading.get_ident()
        self.aborted = 0
        self.generation_changes = 0

    def _guard(self, tick, epochs, idle=True, check_native=True):
        if threading.get_ident() != self.owner:
            raise RuntimeError('wrong owner thread')
        _integer(tick)
        if tick < self.ledger.tick:
            raise ValueError('clock rewind')
        if _epochs(epochs, len(self.synapses)) != self.epochs:
            raise ValueError('generation mismatch; notify first')
        if check_native and _native_stamp(self.synapses) != self.native_stamp:
            raise ValueError('native topology changed; notify first')
        if idle and self.pending is not None:
            raise RuntimeError('pending observation')

    def begin(self, episode, tick, epochs):
        self._guard(tick, epochs)
        if _integer(episode) <= self.last_started:
            raise ValueError('duplicate or old episode')
        before = fast_snapshot(self.synapses)
        token = object()
        self.ledger.advance(tick)
        self.last_started = episode
        self.pending = (token, episode, tick, before)
        return token

    def commit(self, token, tick, loss, epochs):
        self._guard(tick, epochs, idle=False)
        if self.pending is None or token is not self.pending[0]:
            raise ValueError('wrong transaction token')
        _, episode, start, before = self.pending
        if tick <= start:
            raise ValueError('no elapsed physical tick')
        candidate = copy.deepcopy(self.ledger)
        result = candidate.record(episode, tick, loss, before, self.synapses)
        self.ledger = candidate
        self.pending = None
        return result

    def _aborted_ledger(self, token, tick, epochs):
        """Prepare loss of attribution without committing a caller-owned scope."""
        self._guard(tick, epochs, idle=False, check_native=False)
        if self.pending is None or token is not self.pending[0]:
            raise ValueError('wrong transaction token')
        # Host learning may already have mutated weights. Do not claim to undo it.
        # Discard attribution rather than allow unknown changes to inherit claims.
        candidate = copy.deepcopy(self.ledger)
        for key in list(candidate.claims):
            candidate._drop_contact(key)
        candidate.receipts.clear()
        candidate.last_episode = self.last_started
        candidate.advance(tick)
        return candidate

    def abort(self, token, tick, epochs):
        self.ledger = self._aborted_ledger(token, tick, epochs)
        self.pending = None
        self.aborted += 1

    def notify_generations(self, tick, epochs):
        self._guard(tick, self.epochs, check_native=False)
        new = _epochs(epochs, len(self.synapses))
        if any(a>b for a,b in zip(self.epochs,new)):
            raise ValueError('generation rewind')
        changed = {z for z,(a,b) in enumerate(zip(self.epochs,new)) if a!=b}
        stamp = _native_stamp(self.synapses)
        for z,(old,current) in enumerate(zip(self.native_stamp,stamp)):
            if any(a>b for a,b in zip(old,current)):
                raise ValueError('native counters rewound; restore matching checkpoint instead')
            if old!=current and z not in changed:
                raise ValueError('native topology changed without epoch increment')
        candidate = copy.deepcopy(self.ledger)
        candidate.advance(tick)
        for key in list(candidate.claims):
            if key[0] in changed:
                candidate._drop_contact(key)
        self.ledger = candidate
        self.epochs = new
        self.native_stamp = stamp
        self.generation_changes += len(changed)
        return len(changed)

    @torch.no_grad()
    def capture(self, operation, episode, tick, epochs, cues, factor=.1):
        self._guard(tick, epochs)
        if _integer(operation) <= self.last_capture:
            raise ValueError('duplicate or old capture')
        candidate = copy.deepcopy(self.ledger)
        candidate.advance(tick)
        # Sparse undo log for exactly the addresses I-16 can mutate.
        undo = []
        for (z,r,p), shares in candidate.claims.items():
            if episode in shares:
                s = self.synapses[z]
                undo.append((s,r,p,s.w_fast[r,p].clone(),s.w_slow[r,p].clone()))
        try:
            result = candidate.capture(episode, self.synapses, cues, factor)
        except BaseException:
            for s,r,p,f,w in undo:
                s.w_fast[r,p] = f
                s.w_slow[r,p] = w
            raise
        self.ledger = candidate
        self.last_capture = operation
        return {**result, 'undo_contacts': len(undo)}

    def _payload(self):
        l = self.ledger
        return dict(schema=1, epochs=list(self.epochs), binding=_binding(self.synapses,self.epochs),
                    limits={k:getattr(l,k) for k in ('capacity','max_claims','per_episode','ttl')},
                    tick=l.tick,last_episode=l.last_episode,last_started=self.last_started,
                    last_capture=self.last_capture,aborted=self.aborted,generation_changes=self.generation_changes,
                    dropped=l.dropped,invalidated=l.invalidated,
                    receipts=[[e,r.tick,r.loss] for e,r in l.receipts.items()],
                    contacts=[[list(k),l.expected[k],[[e,v] for e,v in shares.items()]]
                              for k,shares in l.claims.items()])

    def save(self, path, tick, epochs):
        self._guard(tick, epochs)
        # Expiry at save is an explicit committed ledger operation only on success.
        candidate = copy.deepcopy(self.ledger); candidate.advance(tick)
        old = self.ledger; self.ledger = candidate
        tmp = None
        try:
            payload = self._payload()
            self._validate_payload(payload, self.synapses, self.epochs)
            path = Path(path)
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as out:
                tmp = out.name
                json.dump(payload,out,allow_nan=False,separators=(',',':'))
                out.flush(); os.fsync(out.fileno())
            os.replace(tmp,path); tmp = None
        except BaseException:
            self.ledger = old
            raise
        finally:
            if tmp is not None:
                os.unlink(tmp)

    @classmethod
    def _validate_payload(cls,p,synapses,epochs):
        if p['schema']!=1 or _epochs(p['epochs'],len(synapses))!=epochs or p['binding']!=_binding(synapses,epochs):
            raise ValueError('incompatible physical binding')
        l=EpisodeLedger(**p['limits'])
        l.tick=_integer(p['tick'],-1); l.last_episode=_integer(p['last_episode'],-1)
        started=_integer(p['last_started'],-1)
        if started!=l.last_episode:
            raise ValueError('unfinished receipt')
        for k in ('last_capture','aborted','generation_changes','dropped','invalidated'):
            _integer(p[k],-1 if k=='last_capture' else 0)
        l.dropped=p['dropped'];l.invalidated=p['invalidated']
        last=-1; prev_tick=-1
        for e,t,loss in p['receipts']:
            if _integer(e)<=last or e>started or not prev_tick<=_integer(t)<=l.tick or l.tick-t>l.ttl or not math.isfinite(loss) or loss<0:
                raise ValueError('invalid receipt record')
            l.receipts[e]=Receipt(e,t,float(loss));last=e;prev_tick=t
        counts={e:0 for e in l.receipts}
        for coords,f,shares in p['contacts']:
            z,r,c=map(_integer,coords);key=(z,r,c)
            if key in l.claims or z>=len(synapses):raise ValueError('invalid contact')
            s=synapses[z]
            if r>=s.w_fast.shape[0] or c>=s.w_fast.shape[1] or not bool(s.mask[r,c]) or not math.isfinite(f) or f!=float(s.w_fast[r,c]) or f==0:
                raise ValueError('stale contact')
            values={}
            for e,v in shares:
                if type(e) is not int or e not in counts or e in values or not math.isfinite(v) or v*f<=0:
                    raise ValueError('invalid share')
                counts[e]+=1;values[e]=float(v)
            if not values or sum(map(abs,values.values()))>abs(f)+1e-12:
                raise ValueError('overallocated contact')
            l.claims[key]=values;l.expected[key]=float(f)
        if len(l.receipts)>l.capacity or l.count>l.max_claims or any(n>l.per_episode for n in counts.values()):
            raise ValueError('ledger over budget')
        return l

    @classmethod
    def load(cls,path,synapses,tick,epochs):
        path=Path(path); synapses=tuple(synapses); epochs=_epochs(epochs,len(synapses))
        if path.stat().st_size>16*1024*1024:
            raise ValueError('checkpoint too large')
        def unique(pairs):
            out={}
            for k,v in pairs:
                if k in out:raise ValueError('duplicate JSON key')
                out[k]=v
            return out
        try:
            p=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)
            if _integer(tick)!=p['tick']:raise ValueError('checkpoint clock mismatch')
            ledger=cls._validate_payload(p,synapses,epochs)
            obj=cls(synapses,epochs,**p['limits']);obj.ledger=ledger
            for k in ('last_started','last_capture','aborted','generation_changes'):setattr(obj,k,p[k])
            return obj
        except (KeyError,TypeError,IndexError,OverflowError) as e:
            raise ValueError('invalid checkpoint') from e
