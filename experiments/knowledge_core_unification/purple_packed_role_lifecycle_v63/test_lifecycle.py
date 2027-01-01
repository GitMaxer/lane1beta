"""Additional mechanical tests. Synthetic codebook only; actual source run in run.py."""
from dataclasses import replace
import hashlib
import json
import unittest
import numpy as np
import torch

from lifecycle import (Kernel, RoleFrame, ROLES, D, SHAPE, native, native_encode,
                       jam, sha_token_ids, MAGIC, pack_binary, unpack_binary,
                       packed_bundle, native_bundle)
from run import actual_reference, read_bytes, tensor_bytes, rehash


class ToyEncoder:
    vocab_size = 512
    def __init__(self):
        # Deterministic sparse synthetic binary vectors, enough activity to
        # satisfy native k-WTA. IDs 510/511 intentionally share one code.
        rng=np.random.default_rng(20261230)
        codes=[]
        for i in range(self.vocab_size-1):
            v=np.zeros(SHAPE,dtype=np.float32)
            for b in range(SHAPE[0]):
                v[b,rng.choice(SHAPE[1],size=5+(i%11),replace=False)]=1
            codes.append(torch.from_numpy(v.reshape(D)))
        self.codes=tuple(codes+[codes[-1]])
    def encode_token_id(self,i):return self.codes[i].clone()


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.enc=ToyEncoder();cls.kernel=Kernel()

    def setUp(self):
        self.frame=dict(zip(ROLES,([1],[2],[3],[4])))
        self.new=dict(self.frame,RECIPIENT=[5])

    def ref(self, obj, frame):
        b,rows=actual_reference(self.enc,frame)
        self.assertEqual(tensor_bytes(obj.bundle()),b)
        for role in ROLES:self.assertEqual(read_bytes(obj.read(obj.owner,obj.epoch,role)),rows[role])

    def test_packed_binary_roundtrip_and_domain(self):
        rng=np.random.default_rng(1)
        for _ in range(32):
            a=rng.integers(0,2,size=D,dtype=np.uint8)
            self.assertEqual(len(pack_binary(a)),D//8)
            np.testing.assert_array_equal(unpack_binary(pack_binary(a)),a)
        with self.assertRaises(ValueError):pack_binary(np.full(D,2,dtype=np.uint8))
        with self.assertRaises(ValueError):unpack_binary(b'x')

    def test_native_signed_zero_and_integer_lattice(self):
        rng=np.random.default_rng(2)
        for _ in range(32):
            # This deliberately supplies arbitrary lattice values, not a
            # realizable semantic bundle, to test the mechanical map.
            q=rng.choice(np.array([-4,-2,0,2,4],dtype=np.int8),size=D)
            for j,r in enumerate(ROLES):
                f=torch.from_numpy(q.astype(np.float32).reshape(SHAPE))
                expected=native.unbind_role(f,r)
                self.assertEqual(tensor_bytes(self.kernel.unbind(q.tobytes(),j)),tensor_bytes(expected))
        with self.assertRaises(ValueError):packed_bundle(torch.ones(SHAPE))

    def test_exact_native_raw_delta_for_arbitrary_sparse_slots(self):
        rng=np.random.default_rng(3)
        for _ in range(32):
            codes=[rng.integers(0,2,D,dtype=np.uint8) for _ in ROLES]
            for j,r in enumerate(ROLES):
                old=codes[j];new=rng.integers(0,2,D,dtype=np.uint8)
                b=packed_bundle(native_bundle(codes));n=tuple(new if i==j else c for i,c in enumerate(codes))
                changed,nc=self.kernel.bind_delta(b,j,pack_binary(old),pack_binary(new))
                self.assertEqual(changed,packed_bundle(native_bundle(n)))
                self.assertEqual(nc,int(np.count_nonzero(old!=new)))

    def test_native_tie_first_index_with_equal_spans(self):
        frame=dict(zip(ROLES,([1],[1],[1],[1])))
        for mode in ('full','delta','packed'):
            r=RoleFrame(self.enc,self.kernel,mode,'owner',[1],frame)
            self.ref(r,frame)
            for role in ROLES:
                got=r.read('owner',0,role)
                self.assertEqual(len(set(got.scores)),1)
                self.assertEqual(got.winner,0)

    def test_repeated_edits_restore_inverse_and_span_unchanged(self):
        rng=np.random.default_rng(4)
        r=RoleFrame(self.enc,self.kernel,'packed','owner',[1],self.frame)
        f=dict(self.frame)
        for epoch in range(1,257):
            role=ROLES[(epoch-1)%4]
            old=set(i for span in f.values() for i in span)
            chosen=int(rng.choice([i for i in range(6,510) if i not in old]))
            nf=dict(f,**{role:[chosen]})
            previous=r.data()[0]
            source=[epoch+1,chosen]
            r.edit(r.edit_ticket_fixture(role,source,nf),source,nf)
            for i,k in enumerate(ROLES):
                if k!=role:self.assertEqual(previous[i],r.data()[0][i])
            self.ref(r,nf)
            if epoch%8==0:
                snap=r.snapshot();r=RoleFrame.restore(self.enc,self.kernel,'packed',snap,r.restore_ticket_fixture())
                self.assertEqual(snap,r.snapshot());self.ref(r,nf)
            f=nf
        self.assertEqual(r.epoch,256)

    def test_stale_overlap_foreign_and_alias_no_mutation(self):
        r=RoleFrame(self.enc,self.kernel,'packed','owner',[1],dict(self.frame,RECIPIENT=[510]))
        f=dict(self.frame,RECIPIENT=[511]);before=r.snapshot()
        for invalid in [replace(r.edit_ticket_fixture('RECIPIENT',[2],f),owner='foreign'),
                        replace(r.edit_ticket_fixture('RECIPIENT',[2],f),epoch=True),
                        r.edit_ticket_fixture('RECIPIENT',[2],f)]:
            with self.assertRaises(ValueError):r.edit(invalid,[2],f)
            self.assertEqual(before,r.snapshot())
        overlap=dict(f,AGENT=[6])
        with self.assertRaises(ValueError):r.edit(r.edit_ticket_fixture('RECIPIENT',[3],overlap),[3],overlap)
        self.assertEqual(before,r.snapshot())
        with self.assertRaises(ValueError):RoleFrame(self.enc,self.kernel,'packed','new',[2],dict(f,AGENT=[510]))
        good=dict(f,RECIPIENT=[6]);t=r.edit_ticket_fixture('RECIPIENT',[3],good)
        r.edit(t,[3],good);after=r.snapshot()
        with self.assertRaises(ValueError):r.edit(t,[3],good)
        self.assertEqual(after,r.snapshot())

    def test_snapshot_rehashed_code_and_aggregate_corruption_refused(self):
        r=RoleFrame(self.enc,self.kernel,'packed','owner',[1],self.frame)
        data=r.snapshot();ticket=r.restore_ticket_fixture()
        body=data[:-32];off=len(MAGIC)+4;n=int.from_bytes(body[len(MAGIC):off],'big')
        for pos in [off+n,off+n+D//8, len(body)-1]:
            mutation=bytearray(body);mutation[pos]^=1;new=rehash(bytes(mutation))
            with self.assertRaises(ValueError):RoleFrame.restore(self.enc,self.kernel,'packed',new,replace(ticket,pin=new[-32:].hex()))
        self.assertEqual(data,r.snapshot())

    def test_snapshot_noncanonical_header_and_wrong_schema_refused(self):
        r=RoleFrame(self.enc,self.kernel,'packed','owner',[1],self.frame)
        data=r.snapshot();ticket=r.restore_ticket_fixture();body=data[:-32];off=len(MAGIC)+4
        n=int.from_bytes(body[len(MAGIC):off],'big');h=json.loads(body[off:off+n])
        bad=[json.dumps(h,indent=2).encode(),jam(dict(h,version=True)),jam(dict(h,epoch=True)),jam(dict(h,unexpected='x'))]
        for hdr in bad:
            frame=rehash(MAGIC+len(hdr).to_bytes(4,'big')+hdr+body[off+n:])
            with self.assertRaises(ValueError):RoleFrame.restore(self.enc,self.kernel,'packed',frame,replace(ticket,pin=frame[-32:].hex()))
        self.assertEqual(data,r.snapshot())

    def test_exact_current_restore_ticket_and_format(self):
        r=RoleFrame(self.enc,self.kernel,'packed','owner',[1],self.frame)
        snap0=r.snapshot();t0=r.restore_ticket_fixture()
        r.edit(r.edit_ticket_fixture('RECIPIENT',[2],self.new),[2],self.new)
        snap1=r.snapshot();t1=r.restore_ticket_fixture()
        for mode,data,t in [('packed',snap0,t1),('packed',snap1,t0),('full',snap1,t1),
                            ('packed',snap1,replace(t1,pin='0'*64)),('packed',snap1,replace(t1,source_sha='0'*64)),
                            ('packed',snap1,replace(t1,epoch=0))]:
            with self.assertRaises(ValueError):RoleFrame.restore(self.enc,self.kernel,mode,data,t)
        self.assertEqual(snap1,r.snapshot())
        self.assertEqual(snap1,RoleFrame.restore(self.enc,self.kernel,'packed',snap1,t1).snapshot())

    def test_output_is_not_an_internal_mutable_cache(self):
        r=RoleFrame(self.enc,self.kernel,'packed','owner',[1],self.frame);snap=r.snapshot()
        r.bundle().zero_();got=r.read('owner',0,'AGENT');got.unbound.zero_();got.trace.zero_();got.column.zero_()
        self.assertEqual(snap,r.snapshot());self.ref(r,self.frame)


if __name__=='__main__':unittest.main()
