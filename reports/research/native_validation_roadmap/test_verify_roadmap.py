"""Fail-closed verifier controls; no native training, fixtures, or network."""
import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import verify_roadmap as v

class VerifierTests(unittest.TestCase):
    def archive(self, entries):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream,mode="w") as archive:
            for name,payload,link in entries:
                member=tarfile.TarInfo(name)
                if link:
                    member.type=tarfile.SYMTYPE
                    member.linkname="/not/a/fixture"
                    archive.addfile(member)
                else:
                    member.size=len(payload)
                    archive.addfile(member,io.BytesIO(payload))
        return gzip.compress(stream.getvalue())

    def test_digest_size_missing_truncated(self):
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)/"receipt"
            p.write_bytes(b"abc")
            self.assertEqual(v.checked(p,v.sha(b"abc"),3),b"abc")
            with self.assertRaises(ValueError):v.checked(p,v.sha(b"abd"),3)
            with self.assertRaises(ValueError):v.checked(p,v.sha(b"abc"),2)
            with self.assertRaises(ValueError):v.bounded_read(p,2)
            with self.assertRaises(ValueError):v.checked(p.with_name("missing"),v.sha(b"abc"))

    def test_gzip_bounds_and_truncation(self):
        raw=gzip.compress(b"abcdefgh")
        self.assertEqual(v.gunzip(raw,8),b"abcdefgh")
        with self.assertRaises(ValueError):v.gunzip(raw,7)
        with self.assertRaises(EOFError):v.gunzip(raw[:-4],8)

    def test_unsafe_path_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            self.assertEqual(v.safe_path(root,"dir/x"),root/"dir/x")
            for name in ("../escape",str(root/"absolute")):
                with self.assertRaises(ValueError):v.safe_path(root,name)

    def test_exact_archive_member_no_filesystem_extraction(self):
        r=self.archive([("../escape",b"ignored",False),("raw",b"abc",False)])
        self.assertEqual(v.read_exact_member(r,"raw",3,v.sha(b"abc")),b"abc")

    def test_duplicate_link_and_wrong_member_rejected(self):
        for entries in [[("raw",b"abc",False),("raw",b"abc",False)],
                        [("raw",b"",True)],[("raw",b"ab",False)], [("other",b"abc",False)]]:
            with self.assertRaises(ValueError):
                v.read_exact_member(self.archive(entries),"raw",3,v.sha(b"abc"))

    def test_jsonl_nonfinite_or_malformed_rejected(self):
        self.assertEqual(v.json_rows(b'{"x":1}\n{"x":2}\n',True),[{"x":1},{"x":2}])
        for raw in (b"",b'{"x":NaN}',b'{"x":Infinity}',b"{broken",b"{}\n\n{}"):
            with self.assertRaises(ValueError):v.json_rows(raw,True)

    def test_source_pin_rejects_nonreport_changes(self):
        def fake_git(*args):
            if args[1]=="rev-parse":return "fake"
            if args[1]=="status":return ""
            return "M\tziwago/cortex/moe_cortex.py"
        with patch.object(v,"git",side_effect=fake_git),patch.object(v.subprocess,"run") as process:
            process.return_value.returncode=0
            with self.assertRaises(ValueError):
                v.revision(Path.cwd())

    def test_missing_structured_result_blocks_not_passes(self):
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)
            outcome=v.execute(p,p,["-c","print('silent missing test')"],require_counts=1)
            self.assertEqual(outcome["status"],"blocked")

    def test_subprocess_skip_and_count_different_fail(self):
        with tempfile.TemporaryDirectory() as work:
            p=Path(work)
            cmd=lambda n,skip:["-c",f"print({(v.MARKER+json.dumps(dict(total=n,passed=n-skip,skipped=skip,failed=0,errors=0)))!r})"]
            self.assertEqual(v.execute(p,p,cmd(1,1),require_counts=1)["status"],"skipped")
            self.assertEqual(v.execute(p,p,cmd(2,0),require_counts=1)["status"],"failed")
            self.assertEqual(v.execute(p,p,cmd(1,0),require_counts=1)["status"],"passed")

if __name__=="__main__":
    unittest.main()

