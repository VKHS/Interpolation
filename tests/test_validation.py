import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"diagnostics_reference_bundle"))
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from verify_run import distinct_seeds,digest,verify
from check_diagnostics import read
import check_tables
from check_tables import additional,compare,integrity,load,tolerance
import build_bundle_zip

BUNDLE=ROOT/"diagnostics_reference_bundle"
SOLVER={"rho":.08,"eta":.2,"lam":1.25,"p":2,"theta":.05}

def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text)
    return path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run_tree(root,synthetic=False,seed=1,corruption=(0.0,0.3),training_seed=None,images=3):
    data=root/"data"
    ids=[("SYNTHETIC:" if synthetic else "image")+str(i) for i in range(images)]
    records=[]
    for i,name in enumerate(ids):
        candidate=write(data/f"candidates_{i}.bin",f"candidates {i}\n")
        records.append({"image_id":name,"path":candidate.name,"role":"audit","sha256":sha(candidate)})
    document={"dataset":"crowdhuman","records":records}
    if synthetic:
        document["is_synthetic"]=True
    manifest=write(data/"manifest.json",json.dumps(document))
    base=root/"runs"/"crowdhuman_r50_fpn_focal"/f"seed{seed}"
    checkpoint=write(base/"run"/"training"/"calibrated.pt",f"stub checkpoint {seed}\n")
    write(base/"run"/"training"/"training_summary.json",json.dumps({"checkpoint":str(checkpoint),
          "training_config":{"seed":seed if training_seed is None else training_seed,"beta":.1,"gamma":.05},"model_config":{"use_rescue":True}}))
    inference=base/"run"/"inference"
    predictions=write(inference/"predictions.jsonl","".join(json.dumps({"image_id":name,"method":"dialdet","K":100,"status":"rounded_optimum","selected_indices":[0,1]})+"\n" for name in ids))
    write(inference/"INFERENCE.json",json.dumps({"is_synthetic":synthetic,"manifest_sha256":sha(manifest),"role":"audit","solver":SOLVER,
          "checkpoint_sha256":sha(checkpoint),"precision":"fp32"}))
    run=write(base/"registered"/"RUN.json",json.dumps({"schema":"dialdet-run-v1","manifest":str(manifest),"predictions":str(inference),
          "manifest_sha256":sha(manifest),"predictions_sha256":sha(predictions)}))
    diagnostics=write(base/"diagnostics"/"diagnostics.jsonl","")
    write(base/"diagnostics"/"DIAGNOSTICS.json",json.dumps({"schema":"dialdet-diagnostics-v1","images":images,"K":100,"budgets":[10,25,50,100,200],
          "exact":True,"oracles":True,"corruption":list(corruption),"solver":SOLVER,"run":str(run),"diagnostics":str(diagnostics)}))
    rows=[{"image_id":name,"status":"rounded_optimum","identity":{"selected":2}} for name in ids]
    return diagnostics,rows

class ValidationTests(unittest.TestCase):
    def test_duplicate_seed(self):
        info={"seed":1,"diagnostics_sha256":"a","predictions_sha256":"b","checkpoint_sha256":"c","manifest_sha256":"d"}
        self.assertTrue(distinct_seeds([info]*5))
    def test_distinct_seeds(self):
        self.assertEqual(distinct_seeds([{"seed":i,"diagnostics_sha256":str(i),"predictions_sha256":str(i),"checkpoint_sha256":str(i),"manifest_sha256":"same"} for i in range(1,6)]),[])
    def test_reference_not_run(self):
        r=load(ROOT/"tables_reference.json")
        self.assertTrue(integrity(r,r))
    def test_tolerance(self):
        p=("diagnostics","certificates","true_gap_median")
        self.assertEqual(compare(0,.1,p)[0]["status"],"different")
    def test_wrong_setting_and_reordering(self):
        r=[{"key":"a","v":1},{"key":"b","v":2}]
        self.assertTrue(all(x["status"]=="within_tolerance" for x in compare(r,list(reversed(r)),("settings",))))
        self.assertTrue(any(x["status"]=="unavailable" for x in compare(r,r[:1],("settings",))))
    def test_budget_modes(self):
        source=BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl"
        row=json.loads(source.read_text())
        row["budgets"]={}
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"row.jsonl"
            f.write_text(json.dumps(row)+"\n")
            _,e=read(f,"full")
            self.assertEqual(sum("missing budget" in x for x in e),5)
            for mode in ("timing","no_rescue","no_transitivity","no_mass_loss"):
                _,e=read(f,mode)
                self.assertFalse(any("missing budget" in x for x in e))

class TableTests(unittest.TestCase):
    def setUp(self):
        self.reference=load(ROOT/"tables_reference.json")
        check_tables.DERIVED.clear()
        check_tables.DERIVED.update(check_tables.derived_paths(self.reference))
    def tearDown(self):
        check_tables.DERIVED.clear()
    def test_reference_notes_are_not_compared(self):
        rows=compare({"estimate":1.9,"estimate_source":"note","selection_source":"note"},{"estimate":1.9},("table2","external","nms"))
        self.assertEqual([r["path"] for r in rows],["table2.external.nms.estimate"])
        every=[]
        for section in check_tables.SECTIONS:
            compare(self.reference.get(section),None,(section,),every)
        self.assertFalse([r["path"] for r in every if r["path"].endswith(("estimate_source","selection_source"))])
    def test_printed_precision(self):
        self.assertEqual(tolerance(("table2","external","nms","estimate")),.015)
        self.assertEqual(tolerance(("table2","external","asa_nms_star","estimate")),.005)
        self.assertEqual(tolerance(("diagnostics","budgets","100","binding")),.05)
        self.assertEqual(tolerance(("diagnostics","budgets","200","full")),.05)
        self.assertEqual(tolerance(("diagnostics","budgets","10","binding")),.5)
        self.assertEqual(tolerance(("dense_groups","8","nms","matched_share")),.5)
        self.assertEqual(tolerance(("regression","r_N","3")),.05)
    def test_additional_comparisons(self):
        focal=self.reference["regression"]["leave_out"]["setting"]
        row=next(r for r in self.reference["settings"] if r["key"]==focal)
        s,l=row["budgets"]["100"]["S_seeds"],row["budgets"]["100"]["L_seeds"]
        k10=self.reference["reported_additional"]["focal_seed_deltas"]["K10"]
        actual={"settings":[{"key":focal,"metric":"AP50","budgets":{"100":{"S_seeds":s,"L_seeds":l},"10":{"S_seeds":[x+y for x,y in zip(l,k10)],"L_seeds":l}}}],
                "mechanisms":{"contrasts":[{"test":True,"survives_holm":True}]*4+[{"test":True,"survives_holm":False}]*5+[{"test":False,"survives_holm":True}]}}
        status={r["path"]:r["status"] for r in additional(self.reference,actual,[])}
        self.assertEqual(status["mechanisms.holm_survivors"],"within_tolerance")
        seeded=[v for k,v in status.items() if "seed_delta" in k or "seed_sd" in k]
        self.assertEqual(len(seeded),14)
        self.assertEqual(set(seeded),{"within_tolerance"})
        self.assertEqual(status["dense_groups.8.nms.matched_share"],"unavailable")
        self.assertEqual(status["diagnostics.certificates.offline_exact_solved_share"],"unavailable")
        actual["mechanisms"]["contrasts"][0]={"test":True,"survives_holm":False}
        self.assertEqual({r["path"]:r["status"] for r in additional(self.reference,actual,[])}["mechanisms.holm_survivors"],"different")
    def test_rehearsal_needs_synthetic_marks(self):
        document={"schema":"dialdet-table-values-v1","runs":"runs","settings":[],"table1":{"rows":[]}}
        message="rehearsal needs a pipeline-format tables document marked synthetic"
        self.assertIn(message,integrity(document,self.reference,True))
        document["synthetic_only"]=True
        self.assertNotIn(message,integrity(document,self.reference,True))
        self.assertIn("rehearsal needs known, distinct setting keys",integrity(document,self.reference,True))
        self.assertIn("not a genuine pipeline-format tables document",integrity(document,self.reference))

class RunFileTests(unittest.TestCase):
    def check(self,mode="full",rehearsal=False,**options):
        with tempfile.TemporaryDirectory() as d:
            path,rows=run_tree(Path(d).resolve(),**options)
            return verify(path,rows,mode,expected_images=3,rehearsal=rehearsal)
    def test_consistent_tree(self):
        info,errors=self.check()
        self.assertEqual(errors,[])
        self.assertEqual(info["seed"],1)
    def test_changed_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            path,rows=run_tree(root)
            base=path.parent.parent
            with (base/"run"/"inference"/"predictions.jsonl").open("a") as stream:
                stream.write("\n")
            self.assertIn("prediction hash mismatch",verify(path,rows,"full",expected_images=3)[1])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            path,rows=run_tree(root)
            (root/"data"/"candidates_0.bin").write_text("changed\n")
            self.assertIn("candidate digest mismatch: image0",verify(path,rows,"full",expected_images=3)[1])
    def test_wrong_settings(self):
        self.assertIn("training seed does not match registered seed",self.check(training_seed=2)[1])
        self.assertIn("30% corruption is missing",self.check(corruption=(0.0,0.2))[1])
        self.assertIn("not a timing run",self.check(mode="timing")[1])
        self.assertIn("wrong ablation run",self.check(mode="no_rescue")[1])
        self.assertIn("population count mismatch",self.check(images=2)[1])
    def test_synthetic_marks(self):
        strict=self.check(synthetic=True)[1]
        self.assertIn("synthetic manifest",strict)
        self.assertIn("inference does not explicitly identify a nonsynthetic run",strict)
        self.assertEqual(self.check(synthetic=True,rehearsal=True)[1],[])
        self.assertIn("rehearsal needs a manifest marked synthetic",self.check(rehearsal=True)[1])
    def test_rehearsal_rows(self):
        row=json.loads((BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl").read_text())
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"row.jsonl"
            f.write_text(json.dumps(row)+"\n")
            self.assertFalse(any("rehearsal accepts only" in x for x in read(f,"full",True)[1]))
            self.assertTrue(any("not measured evidence" in x for x in read(f,"full")[1]))
            row["image_id"]="image0"
            f.write_text(json.dumps(row)+"\n")
            self.assertTrue(any("rehearsal accepts only" in x for x in read(f,"full",True)[1]))

class PackagingTests(unittest.TestCase):
    def test_zip_matches_folder(self):
        self.assertEqual(build_bundle_zip.stale(),[])
    def test_example_report_is_current(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/"report.json"
            done=subprocess.run([sys.executable,"-B","check_diagnostics.py","diagnostics_SCHEMA_EXAMPLE.jsonl","--mode","full","--schema-only","--output",str(output)],
                                cwd=BUNDLE,capture_output=True,text=True)
            self.assertEqual(done.returncode,2,done.stderr)
            self.assertEqual(json.loads(output.read_text()),json.loads((BUNDLE/"example_comparison_NOT_MEASURED.json").read_text()))
    def test_scale_test(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"shards"
            subprocess.run([sys.executable,"-B",str(ROOT/"scale_test"/"generate_SYNTHETIC.py"),"--out",str(folder),"--target-mb","0.2","--rows-per-shard","40"],
                           check=True,capture_output=True)
            verified=subprocess.run([sys.executable,"-B",str(ROOT/"scale_test"/"verify_SYNTHETIC.py"),str(folder)],capture_output=True,text=True)
            self.assertEqual(verified.returncode,0,verified.stderr)
            shard=sorted(folder.glob("SYNTHETIC_shard_*.jsonl"))[0]
            rows,issues=read(shard,"full")
            self.assertEqual(len(rows),40)
            self.assertEqual(len(issues),40)
            self.assertTrue(all("not measured evidence" in x for x in issues))
            lines=shard.read_text().splitlines()
            row=next(json.loads(line) for line in lines if 0<json.loads(line)["workload"]["N"]<100)
            budget=row["workload"]["N"]
            epsilon=budget+row["workload"]["N"]+budget*(budget-1)//2
            self.assertEqual(row["certificate"]["gate_ratio"],2*epsilon/max(2*row["certificate"]["upper"]+epsilon,2*(1<<30)))
            shard.write_text("\n".join(lines[:-1])+"\n")
            broken=subprocess.run([sys.executable,"-B",str(ROOT/"scale_test"/"verify_SYNTHETIC.py"),str(folder)],capture_output=True,text=True)
            self.assertNotEqual(broken.returncode,0)

@unittest.skipUnless(os.environ.get("DIALDET_CHECKOUT"),"set DIALDET_CHECKOUT to a Dial-Det checkout at the pinned commit")
class RehearsalTests(unittest.TestCase):
    def test_fixture_passes_every_mode(self):
        checker=[sys.executable,"-B",str(BUNDLE/"check_diagnostics.py")]
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"SYNTHETIC_EXECUTED"
            subprocess.run([sys.executable,"-B",str(ROOT/"run_SYNTHETIC_fixture.py"),"--dialdet",os.environ["DIALDET_CHECKOUT"],"--output",str(out),"--images","6"],
                           check=True,capture_output=True)
            runs=out/"runs"
            focal=runs/"crowdhuman_r50_fpn_focal"
            seeds=[str(focal/f"seed{i}"/"diagnostics"/"diagnostics.jsonl") for i in range(1,6)]
            cases=[("full",seeds[:1]),("budgets",seeds),("timing",[str(runs/"timing"/"crowdhuman_r50_fpn_focal"/"diagnostics"/"diagnostics.jsonl")])]
            cases+=[(v,[str(runs/"mechanisms"/v/"seed1"/"diagnostics"/"diagnostics.jsonl")]) for v in ("no_rescue","no_transitivity","no_mass_loss")]
            for mode,files in cases:
                report=str(Path(d)/f"{mode}.json")
                done=subprocess.run(checker+files+["--mode",mode,"--rehearsal","--output",report],capture_output=True,text=True)
                self.assertEqual(done.returncode,0,(mode,json.loads(Path(report).read_text())["provenance_issues"]))
                strict=subprocess.run(checker+files+["--mode",mode,"--output",report],capture_output=True,text=True)
                self.assertEqual(strict.returncode,2,mode)
            repeated=subprocess.run(checker+seeds[:1]*5+["--mode","budgets","--rehearsal","--output",str(Path(d)/"repeated.json")],capture_output=True,text=True)
            self.assertEqual(repeated.returncode,2)
            tables=[sys.executable,"-B",str(ROOT/"check_tables.py"),str(out/"tables"/"tables.json"),"--output",str(Path(d)/"tables.json")]
            self.assertEqual(subprocess.run(tables+["--rehearsal"],capture_output=True).returncode,0)
            self.assertEqual(subprocess.run(tables,capture_output=True).returncode,2)

if __name__=="__main__":
    unittest.main()
