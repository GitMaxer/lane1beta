"""Equivalent binary-v2 native COW transaction, exact framing implementation only."""
from binary_cow_retention import BinaryCowRetention
from batched_binary_dht_pin import batched_pin
class BatchedBinaryCow(BinaryCowRetention):
    def _fingerprint(self,h):return batched_pin(h)
