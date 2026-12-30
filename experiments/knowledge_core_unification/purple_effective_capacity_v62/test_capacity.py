import os,json,tempfile,unittest,copy
from pathlib import Path
import numpy as np
from capacity import geometry,full_scores,split_rows,calibrate,evaluate,rank_participation,EOS

def row(i,label,v,group="owner:arm:seam"):
    return {"source":str(i),"label":label,"vector":v,"group":group}
def case(owner,label,i, *, gap=1., exact=True, eventful=True, winner=5, score=True):
    return {"owner":owner,"conjunction":label,"source":label+str(i),"eventful":eventful,"winner":winner if eventful else None,
            "exact":exact,"target":5,"score":{"winner":winner,"top2_margin":gap} if score and eventful else None}

class GeometryTests(unittest.TestCase):
    def test_isotropic(self):
        r=geometry([row(i,str(i),v)for i,v in enumerate(np.eye(4))],4)
        self.assertAlmostEqual(r["unit_gram_pr"],4.);self.assertAlmostEqual(r["centered_raw_pr"],3.)
        self.assertEqual(r["different_label_pairs"]["n"],6)
    def test_identical_cross_label(self):
        r=geometry([row(0,"A",[1.,0.]),row(1,"B",[1.,0.]),row(2,"A",[1.,0.])],2)
        self.assertEqual(r["centered_raw_pr"],0)
        self.assertAlmostEqual(r["unit_gram_pr"],1.)
        self.assertEqual(r["raw_equal_pairs"]["different_label"],2)
        self.assertEqual(r["different_label_pairs"]["near_ge_099"],2)
    def test_zeros_missing(self):
        r=geometry([row(0,"a",[0.,0.]),row(1,"b",None),row(2,"c",[0.,0.])],2)
        self.assertEqual((r["zero_norm_rows"],r["unavailable_rows"],r["angular_rows"]),(2,1,0))
        self.assertIsNone(r["different_label_pairs"]["cosine"]);self.assertEqual(r["raw_equal_pairs"]["different_label"],1)
        self.assertIsNone(r["observed_angular_load_n_over_pr"])
    def test_all_unavailable(self):
        r=geometry([row(0,"a",None)],2)
        self.assertEqual(r["unit_gram_pr"],0.);self.assertEqual(r["measured_rows"],0)
    def test_norm_vs_angle(self):
        r=geometry([row(0,"a",[1.,0.]),row(1,"b",[100.,0.])],2)
        self.assertEqual(r["raw_equal_pairs"]["different_label"],0)
        self.assertEqual(r["different_label_pairs"]["near_ge_099"],1)
        self.assertEqual(r["norms"]["max"],100.)
    def test_duplicate_group_shape_nonfinite_reject(self):
        for rows in ([row(0,"a",[1,0]),row(0,"b",[0,1])],[row(0,"a",[1,0]),row(1,"b",[0,1],"other")],
                     [row(0,"a",[1])],[row(0,"a",[float('nan'),0])]):
            with self.assertRaises(ValueError):geometry(rows,2)

class ScoreTests(unittest.TestCase):
    def test_global_non_eos_rival(self):
        a=np.zeros(50257);a[5]=2;a[23456]=3;a[EOS]=1
        s=full_scores(a,5,23456)
        self.assertEqual((s['target_vs_content'],s['target_vs_eos'],s['top2_margin']),(-1.,1.,1.))
    def test_score_tie(self):
        a=np.zeros(50257);a[5]=a[10]=3
        self.assertTrue(full_scores(a,5,5)["winner_tied"])
    def test_bad_full_score(self):
        with self.assertRaises(ValueError): full_scores([1.,2.],1,1)
        z=np.zeros(50257);z[1]=float("nan")
        with self.assertRaises(ValueError):full_scores(z,1,1)
        with self.assertRaises(ValueError):full_scores(np.zeros(50257),1,1)
    def test_eventless_eos_score_missing_distinct(self):
        rows=[case('1','a',0,eventful=False,exact=False),case('1','a',1,winner=EOS,exact=False),
              case('1','a',2,score=False,exact=False,winner=7),case('1','a',3,winner=7,exact=False),
              case('1','a',4,exact=False),case('1','a',5)]
        r=evaluate(rows,0.)
        self.assertEqual(r["accepted"],3);self.assertEqual(r["accepted_wrong_or_incomplete"],2)
        self.assertEqual(r["status_counts"],{"first_eventless":1,"premature_eos":1,"score_unavailable":1,"wrong_content":1,"correct_first_incomplete":1,"exact_native_eos":1})
        self.assertEqual(r["behavior_counts"]["wrong_content"],2)
    def test_fail_closed_inconsistent(self):
        cases=[dict(case('1','a',0,eventful=False,exact=False),score={"winner":5,"top2_margin":1.}),
               case('1','a',0,winner=7,exact=True),case('1','a',0,gap=float('inf'))]
        for c in cases:
            with self.assertRaises(ValueError):evaluate([c],0.)

class CalibrationTests(unittest.TestCase):
    def rows(self):
        return [case(o,c,0,gap=2.,exact=True) for o in ("1","2","3") for c in ("a","b","c","d")]
    def test_fit_only(self):
        rows=self.rows();r=calibrate(rows,("1","2"),("a","b"),("3",),("c","d"))
        for q in rows:
            if q["owner"]=="3":q["exact"]=False;q["winner"]=7;q["score"]["winner"]=7
        bad=calibrate(rows,("1","2"),("a","b"),("3",),("c","d"))
        self.assertEqual(r["fit_threshold"],bad["fit_threshold"])
        self.assertEqual(r["fit"],bad["fit"]);self.assertEqual(bad["held"]["accepted_wrong_or_incomplete"],2)
        self.assertFalse(r["strict_risk_claim"]);self.assertEqual(r["mixed_cross_cells_excluded"],6)
        self.assertEqual(r["held"]["optimistic_zero_owner_failure_upper95"],.95)
    def test_unavailable_threshold(self):
        rows=self.rows()
        for q in rows:
            if q["owner"]!="3" and q["conjunction"]=="b":q["exact"]=False;q["winner"]=7;q["score"]["winner"]=7
        r=calibrate(rows,("1","2"),("a","b"),("3",),("c","d"))
        self.assertIsNone(r["fit_threshold"]);self.assertEqual(r["held"]["accepted"],0)
    def test_group_leakage(self):
        rows=self.rows()
        with self.assertRaisesRegex(ValueError,"overlapping"):split_rows(rows,("1","2"),("a","b"),("2","3"),("c","d"))
        with self.assertRaisesRegex(ValueError,"overlapping"):split_rows(rows,("1","2"),("a","b"),("3",),("b","c"))
        rows[-1]["source"]="a0"
        with self.assertRaises(ValueError):split_rows(rows,("1","2"),("a","b"),("3",),("c","d"))
    def test_ties_never_admitted(self):
        rows=self.rows()
        for q in rows:q["score"]["top2_margin"]=0.
        self.assertIsNone(calibrate(rows,("1","2"),("a","b"),("3",),("c","d"))["fit_threshold"])

@unittest.skipUnless(os.environ.get("G11_RAW_DIR"),"set verified raw G11 directory")
class G11ArchiveTests(unittest.TestCase):
    def test_exact_native_receipts(self):
        from audit_g11 import run
        d=run(Path(os.environ["G11_RAW_DIR"]))
        self.assertEqual(json.loads(json.dumps(d)),json.loads(Path("RESULTS.json").read_text()))
        self.assertEqual(sum(len(x) for x in d["observed_first_records"].values()),96)
    def test_corrupted_raw(self):
        from audit_g11 import parse_seed
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad";p.write_bytes(b'{}\n')
            with self.assertRaisesRegex(ValueError,"pinned raw"):parse_seed(p,Path(os.environ["G11_RAW_DIR"])/"4013.manifest.json",4013)

@unittest.skipUnless(os.environ.get("P52_RAW_DIR"),"set pinned compact P52 receipts")
class P52ArchiveTests(unittest.TestCase):
    def test_exact_native_inputs(self):
        from audit_p52 import audit
        for arm,n in (("repeat",6),("context",16),("sham",6)):
            r=audit(Path(os.environ["P52_RAW_DIR"])/(arm+".json.gz"),arm)
            self.assertEqual(r["availability"]["eventful"],n)
            self.assertEqual(r["availability"]["source_authority"],0)
            m=r["geometry"]["native_mesh"]["all_role_target"]
            self.assertEqual(m["raw_equal_pairs"]["different_label"],8)
            self.assertFalse(r["full_score_bytes_available"])

if __name__=="__main__":unittest.main()
