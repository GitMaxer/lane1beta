"""Detached versioned binary full pin with guarded native COW stage."""
from cow_retention import CopyOnWriteRetention
from binary_dht_pin import binary_pin
class BinaryCowRetention(CopyOnWriteRetention):
 def _fingerprint(self,h):return binary_pin(h)
