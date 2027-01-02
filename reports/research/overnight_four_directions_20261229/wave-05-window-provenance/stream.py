"""Incremental, bounded past-byte context. No future content or persistent token history."""
import codecs,hashlib
from byte_window import raw
class PastWindow:
    def __init__(self):
        self._hash=hashlib.sha256();self.length=0;self.pending=b''
    def advance(self,raw_vocab,ids):
        block=raw(raw_vocab,ids);start=self.length
        dec=codecs.getincrementaldecoder('utf-8')('strict')
        dec.setstate((self.pending,0))
        visible=dec.decode(block,final=False)
        pending=dec.getstate()[0];combined=self.pending+block
        left=start-len(self.pending);end=start+len(block)-len(pending)
        assert visible.encode('utf8')==combined[:len(combined)-len(pending)]
        # Commit only after strict decoding succeeds.
        self._hash.update(block);self.length+=len(block);self.pending=pending
        return visible,dict(prefix_sha=self._hash.hexdigest(),prefix_len=self.length,previous_slice_start=start,previous_slice_end=self.length,visible_start=left,visible_end=end,pending_hex=pending.hex(),safe_hex=visible.encode('utf8').hex(),left_expanded=max(0,start-left),prior_slice_hex=block.hex())
