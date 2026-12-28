"""Portable bounded frame exactness, corruption rejection and native parity."""
import hashlib
import struct
import zlib

import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_episode_frames import (seal_frame,open_frame,read_archive,write_archive,
                                               _MAX_ROW,_MAGIC)
from ziwago.research.cam_packed_episode import PackedEpisodeBank
from tools.probes.cam_native_phase30 import run


def test_frame_exact_tree_and_tensor_bits():
    row=({"unicode":"память","bytes":b"\x00\xff",3:True},[-0.0,None,-42],(
        torch.tensor([0.,-0.,float("nan"),1.]),torch.empty((0,3),dtype=torch.bfloat16),
        torch.tensor([1,0],dtype=torch.bool),torch.tensor(14,dtype=torch.int64)))
    rebuilt=open_frame(seal_frame(row))
    assert data_sha256(rebuilt)==data_sha256(row)
    assert type(rebuilt) is tuple and type(rebuilt[1]) is list
    assert list(rebuilt[0])==list(row[0])
    assert torch.equal(rebuilt[2][0].view(torch.uint8),row[2][0].view(torch.uint8))


@pytest.mark.parametrize("frame",[
    b"q\x01\x00\x00\x00n",
    b"r"+struct.pack("<I",2)+b"n",
    b"r"+struct.pack("<I",2)+b"nn",
    b"z"+struct.pack("<I",1)+zlib.compress(b"n"*200),
    b"z"+struct.pack("<I",1)+zlib.compress(b"n")+b"trailing",
    b"r"+struct.pack("<I",_MAX_ROW+1)+b"n",
    b"r"+struct.pack("<I",5)+b"l"+struct.pack("<I",2**31),
    b"r"+struct.pack("<I",3)+b"x\xff\x00",
    b"r"+struct.pack("<I",7)+b"x\x00\x01"+struct.pack("<I",2**31),
    b"r"+struct.pack("<I",27)+b"d"+struct.pack("<I",2)+b"i"+struct.pack("<q",1)+b"n"+b"i"+struct.pack("<q",1)+b"nxx",
])
def test_bad_frame_rejected(frame):
    with pytest.raises(ValueError):open_frame(frame)


def test_archive_independent_identity_checksum_and_exact_parser(tmp_path):
    rows=[(torch.ones(16),{"episode":"a"}),(torch.zeros(16),{"episode":"b"})]
    digest=data_sha256(rows);frames=tuple(seal_frame(r) for r in rows)
    path=tmp_path/"a.zepf"
    bank=PackedEpisodeBank(frames)
    size=write_archive(path,bank,expected_sha256=digest)
    assert size==path.stat().st_size
    assert read_archive(path,expected_sha256=digest)==frames
    assert data_sha256(list(bank))==digest
    with pytest.raises(ValueError,match="identity"):read_archive(path,expected_sha256="0"*64)
    with pytest.raises(FileExistsError):write_archive(path,bank,expected_sha256=digest)
    b=path.read_bytes()
    path.write_bytes(b[:-1]+bytes([b[-1]^1]))
    with pytest.raises(ValueError,match="checksum"):read_archive(path,expected_sha256=digest)
    # A recomputed file checksum does not excuse a foreign logical bank.
    other=seal_frame((torch.ones(16),{"episode":"forged"}))
    body=_MAGIC+bytes.fromhex(digest)+struct.pack("<H",2)+struct.pack("<I",len(other))+other+struct.pack("<I",len(frames[1]))+frames[1]
    path.write_bytes(body+hashlib.sha256(body).digest())
    with pytest.raises(ValueError,match="logical digest"):read_archive(path,expected_sha256=digest)


def test_actual_native_frame_archive_matches_dense_and_descriptor():
    r=run(17)
    assert r["corruption_rejected"]
    descriptor,frame,archive=r["arms"]
    assert descriptor["native"]==frame["native"]==archive["native"]==r["native_dense"]
    assert frame["storage"]["packed_tree_accounted_bytes"]<descriptor["storage"]["packed_tree_accounted_bytes"]
    assert frame["storage"]["dense_tensor_objects_still_live"]==archive["storage"]["dense_tensor_objects_still_live"]==0
    assert archive["storage"]["archive_loaded"]
