import unittest
from dataclasses import replace
from hashlib import sha256
from ..hkb.bound_world import world,report
from ..hkb.contract import encode,decode
from .receipt_transport import Table,pack,unpack,TAG

class ReceiptTransportTests(unittest.TestCase):
    def test_exact_wire_and_stale_denials(self):
        w=world(18103,25);g="a"*64;t=Table.from_body(w.body,g)
        pin=t.entries[0]
        frame=encode({"fact":{"pins":[pin,pin]},"inferred":False,
                      "trajectory":{"sources":[t.entries[-1]]}})
        raw=pack(frame,t,current_generation=g)
        self.assertEqual(unpack(raw,t,current_generation=g),frame)
        self.assertEqual(Table.restore(t.wire(),g),t)
        self.assertLess(len(raw),len(frame))
        with self.assertRaises(ValueError):unpack(raw,t,current_generation="b"*64)
        with self.assertRaises(ValueError):unpack(raw,replace(t,entries=t.entries[:-1]),current_generation=g)
        doc=decode(raw);doc["payload"]["fact"]["pins"][0][TAG]=len(t.entries)
        with self.assertRaises(ValueError):unpack(encode(doc),t,current_generation=g)
        doc=decode(raw);doc["payload"]["fact"]["pins"][0][TAG]=1
        with self.assertRaises(ValueError):unpack(encode(doc),t,current_generation=g)
        with self.assertRaises(ValueError):pack(encode({TAG:0}),t,current_generation=g)
        stale=list(pin);stale[1]+=1
        with self.assertRaises(ValueError):pack(encode({"pins":[stale]}),t,current_generation=g)

    def test_literal_receipts_cannot_bypass_table_reference(self):
        w=world(18103,25);g="a"*64;t=Table.from_body(w.body,g)
        for pin in (t.entries[0],("foreign",0,"group","1"*64,"2"*64)):
            frame=encode({"facts":{"pins":[pin]}})
            wire=encode(dict(version="orange.receipt-frame.v1",generation=g,
                             table=t.digest,frame_sha=sha256(frame).hexdigest(),
                             payload=decode(frame)))
            with self.assertRaisesRegex(ValueError,"literal source receipt"):
                unpack(wire,t,current_generation=g)

if __name__=="__main__":
    unittest.main()
