import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"diagnostics_reference_bundle"))
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from verify_run import distinct_seeds,digest,verify
from check_diagnostics import exact_issues,read
import check_tables
from check_tables import additional,compare,integrity,load,tolerance
import build_bundle_zip
import check_job
import export_artifacts
try:
    import run_SYNTHETIC_fixture
    import run_SYNTHETIC_replica
except ImportError:
    run_SYNTHETIC_fixture=run_SYNTHETIC_replica=None

CHECKOUT=os.environ.get("DIALDET_CHECKOUT") if run_SYNTHETIC_fixture else None

BUNDLE=ROOT/"diagnostics_reference_bundle"
SOLVER={"rho":.08,"eta":.2,"lam":1.25,"p":2,"theta":.05}

def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text)
    return path

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def price_tree(root,rho=0,checkpoint_text=None,synthetic=False,images=3):
    focal=root/"runs"/"crowdhuman_r50_fpn_focal"/"seed1"
    base=root/"runs"/"mechanisms"/"no_price"/"seed1"
    manifest=root/"data"/"manifest.json"
    ids=[str(entry["image_id"]) for entry in json.loads(manifest.read_text())["records"]]
    checkpoint=focal/"run"/"training"/"calibrated.pt"
    solver={**SOLVER,"rho":rho}
    write(base/"solver.json",json.dumps({"solver":solver}))
    inference=base/"inference"
    predictions=write(inference/"predictions.jsonl","".join(json.dumps({"image_id":name,"method":"dialdet","K":100,"status":"rounded_optimum","selected_indices":[0,1,2]})+"\n" for name in ids))
    write(inference/"INFERENCE.json",json.dumps({"is_synthetic":synthetic,"manifest_sha256":sha(manifest),"role":"audit","solver":solver,
          "checkpoint_sha256":sha(checkpoint) if checkpoint_text is None else hashlib.sha256(checkpoint_text.encode()).hexdigest(),"precision":"fp32"}))
    run=write(base/"registered"/"RUN.json",json.dumps({"schema":"dialdet-run-v1","manifest":str(manifest),"predictions":str(inference),
          "manifest_sha256":sha(manifest),"predictions_sha256":sha(predictions)}))
    diagnostics=write(base/"diagnostics"/"diagnostics.jsonl","")
    write(base/"diagnostics"/"DIAGNOSTICS.json",json.dumps({"schema":"dialdet-diagnostics-v1","images":images,"K":100,"budgets":[100],
          "exact":False,"oracles":False,"corruption":[],"solver":solver,"run":str(run),"diagnostics":str(diagnostics)}))
    return diagnostics,[{"image_id":name,"status":"rounded_optimum","identity":{"selected":3}} for name in ids]

def run_tree(root,synthetic=False,seed=1,corruption=(0.0,0.3),training_seed=None,images=3,absolute=False):
    data=root/"data"
    ids=[("SYNTHETIC:" if synthetic else "image")+str(i) for i in range(images)]
    records=[]
    for i,name in enumerate(ids):
        candidate=write(data/f"candidates_{i}.bin",f"candidates {i}\n")
        records.append({"image_id":name,"path":str(candidate) if absolute else candidate.name,"role":"audit","sha256":sha(candidate)})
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
    def test_native_allocation_misses(self):
        focal=self.reference["regression"]["leave_out"]["setting"]
        row={"key":focal,"metric":"AP50","r_N":5.7,"budgets":{"100":{"r_S_seeds":[3.36]*5,"misses_S_seeds":[1680]*5}}}
        path=f"settings.{focal}.native_allocation_misses_thousands"
        entry=lambda:{r["path"]:r for r in additional(self.reference,{"settings":[row]},[])}[path]
        self.assertEqual(entry()["status"],"within_tolerance")
        self.assertAlmostEqual(entry()["actual"],2.85)
        row["r_N"]=5.8
        self.assertEqual(entry()["status"],"different")
        row.update(r_N=5.7,budgets={"100":{"r_S_seeds":[0]*5,"misses_S_seeds":[0]*5,"r_L_seeds":[4.2]*5,"misses_L_seeds":[2100]*5}})
        self.assertEqual(entry()["status"],"within_tolerance")
        row["budgets"]={"100":{}}
        self.assertEqual(entry()["status"],"unavailable")
    def test_oracle_and_corruption_counts(self):
        document={"diagnostics":{"oracle_misses":{"learned":1684,"quality":1462,"identity_support":1113,"identity":1012,"both":302,"both_exact":262},
                                 "corruption_misses":{"deployed":{"fragmentation@0":1684,"fragmentation@0.3":2344,"bridging@0":1684,"bridging@0.3":2164},
                                                      "gamma_zero":{"bridging@0":1900,"bridging@0.3":2730}}}}
        status=lambda:{r["path"]:r["status"] for r in additional(self.reference,document,[])}
        chosen=[v for k,v in status().items() if "oracle_misses_thousands" in k or "corruption_extra_misses_thousands" in k]
        self.assertEqual(len(chosen),9)
        self.assertEqual(set(chosen),{"within_tolerance"})
        document["diagnostics"]["oracle_misses"]["learned"]=1690
        self.assertEqual(status()["diagnostics.oracle_misses_thousands.learned_shortfall"],"different")
        del document["diagnostics"]["corruption_misses"]["deployed"]["bridging@0.3"]
        self.assertEqual(status()["diagnostics.corruption_extra_misses_thousands.false_links_added"],"unavailable")
        self.assertEqual(status()["diagnostics.corruption_extra_misses_thousands.true_links_removed"],"within_tolerance")
    def test_risk_family_size(self):
        status=lambda document:{r["path"]:r["status"] for r in additional(self.reference,document,[])}["risk.family_size"]
        self.assertEqual(status({"risk":{"family":[{}]*24}}),"within_tolerance")
        self.assertEqual(status({"risk":{"family":[{}]*23}}),"different")
        self.assertEqual(status({}),"unavailable")
    def test_every_additional_entry_has_a_rule(self):
        additional(self.reference,{},[])
        changed=json.loads(json.dumps(self.reference))
        changed["reported_additional"]["new_printed_value"]=1
        with self.assertRaises(LookupError):
            additional(changed,{},[])
    def test_overlay_outputs_are_compared(self):
        focal=self.reference["regression"]["leave_out"]["setting"]
        counts={"allocation_shortfall":2850,"total_diagnostic_misses":6000}
        document={"settings":[{"key":focal,"native_miss_decomposition":counts}],
                  "diagnostics":{"price_unmatched":{"difference_per_image":.31},"certificates":{"offline_exact_solved_share":99.6}}}
        paths={"allocation":f"settings.{focal}.native_allocation_misses_thousands","total":f"settings.{focal}.native_total_misses_thousands",
               "price":"diagnostics.price_unmatched.difference_per_image","offline":"diagnostics.certificates.offline_exact_solved_share"}
        status=lambda:{r["path"]:r["status"] for r in additional(self.reference,document,[])}
        self.assertEqual({status()[path] for path in paths.values()},{"within_tolerance"})
        counts.update(allocation_shortfall=2860,total_diagnostic_misses=6040)
        self.assertEqual(status()[paths["allocation"]],"different")
        self.assertEqual(status()[paths["total"]],"within_tolerance")
        counts["total_diagnostic_misses"]=6060
        self.assertEqual(status()[paths["total"]],"different")
        document["diagnostics"]["price_unmatched"]["difference_per_image"]=.32
        self.assertEqual(status()[paths["price"]],"different")
        document["diagnostics"]["certificates"]["offline_exact_solved_share"]=None
        del document["diagnostics"]["price_unmatched"]
        del document["settings"][0]["native_miss_decomposition"]
        self.assertEqual({status()[path] for path in paths.values()},{"unavailable"})
    def test_counted_native_misses_take_precedence(self):
        focal=self.reference["regression"]["leave_out"]["setting"]
        row={"key":focal,"metric":"AP50","r_N":9.9,"budgets":{"100":{"r_S_seeds":[3.36]*5,"misses_S_seeds":[1680]*5}},
             "native_miss_decomposition":{"allocation_shortfall":2850,"total_diagnostic_misses":6000}}
        entry={r["path"]:r for r in additional(self.reference,{"settings":[row]},[])}[f"settings.{focal}.native_allocation_misses_thousands"]
        self.assertEqual((entry["actual"],entry["status"]),(2.85,"within_tolerance"))
    def test_reference_holds_the_prose_values(self):
        regression=self.reference["regression"]
        self.assertEqual(regression["replicates"],20000)
        self.assertEqual(regression["without"],{"setting":"coco_faster_rcnn_hp","slope":.14,"pearson_r":.92})
        self.assertEqual(regression["leave_out"]["slope"],.15)
        audit=self.reference["risk"]["audit"]
        self.assertEqual((audit["images"],audit["hp_images"]),(2370,474))
        interaction=next(c for c in self.reference["mechanisms"]["contrasts"] if c["name"]=="interaction")
        self.assertIs(interaction["survives_holm"],False)
        self.assertEqual(tolerance(("risk","audit","hp_images")),0)
        self.assertEqual(tolerance(("risk","audit","images")),0)
    def test_rehearsal_needs_synthetic_marks(self):
        document={"schema":"dialdet-table-values-v1","runs":"runs","settings":[],"table1":{"rows":[]}}
        message="rehearsal needs a pipeline-format tables document marked synthetic"
        self.assertIn(message,integrity(document,self.reference,True))
        document["synthetic_only"]=True
        self.assertNotIn(message,integrity(document,self.reference,True))
        self.assertIn("rehearsal needs known, distinct setting keys",integrity(document,self.reference,True))
        self.assertIn("not a genuine pipeline-format tables document",integrity(document,self.reference))
    def test_synthetic_mark_beside_the_tables(self):
        document={"schema":"dialdet-table-values-v1","runs":"runs","settings":[],"table1":{"rows":[]}}
        message="rehearsal needs a pipeline-format tables document marked synthetic"
        with tempfile.TemporaryDirectory() as d:
            tables=write(Path(d)/"tables"/"tables.json",json.dumps(document))
            self.assertIs(check_tables.marked_beside(tables),False)
            self.assertIn(message,integrity(document,self.reference,True,beside=check_tables.marked_beside(tables)))
            marker=write(tables.with_name("SYNTHETIC_ONLY.json"),json.dumps({"synthetic_only":True}))
            self.assertIs(check_tables.marked_beside(tables),True)
            self.assertNotIn(message,integrity(document,self.reference,True,beside=True))
            self.assertNotIn(message,integrity({**document,"is_synthetic":True},self.reference,True))
            self.assertIn(message,integrity({**document,"is_synthetic":False},self.reference,True))
            self.assertIn("not a genuine pipeline-format tables document",integrity({**document,"is_synthetic":True},self.reference))
            self.assertIn("not a genuine pipeline-format tables document",integrity(document,self.reference,beside=True))
            report=Path(d)/"report.json"
            run=lambda *options:subprocess.run([sys.executable,"-B",str(ROOT/"check_tables.py"),str(tables),"--output",str(report),*options],capture_output=True,text=True)
            self.assertEqual(run().returncode,2)
            self.assertIn("not a genuine pipeline-format tables document",json.loads(report.read_text())["integrity_errors"])
            self.assertNotIn(message,json.dumps(json.loads((run("--rehearsal"),report.read_text())[1])["integrity_errors"]))
            for text in ("[]",json.dumps({"synthetic_only":"yes"}),"{broken"):
                marker.write_text(text)
                self.assertIs(check_tables.marked_beside(tables),False)
    def test_complete_rehearsal_needs_every_setting_and_section(self):
        focal=self.reference["regression"]["leave_out"]["setting"]
        budgets={k:{"S_seeds":[1.]*5,"L_seeds":[1.]*5,"S":1.,"L":1.,"delta":0.,"half_width":0.,"standard_error":0.,"p_value":1.,"holm_p":1.,
                    "r_S_seeds":[0]*5,"r_L_seeds":[0]*5,"misses_S_seeds":[0]*5,"misses_L_seeds":[0]*5} for k in check_tables.BUDGETS}
        rows=[{"key":focal,"metric":"AP50","seeds":[1,2,3,4,5],"budgets":budgets}]
        document={"schema":"dialdet-table-values-v1","runs":"runs","synthetic_only":True,"settings":rows,"table1":{"rows":rows}}
        self.assertEqual(integrity(document,self.reference,True),[])
        errors=integrity(document,self.reference,True,True)
        self.assertIn("expected 16 distinct setting keys",errors)
        self.assertEqual(sum(e.startswith("missing section") for e in errors),len(check_tables.SECTIONS)-2)
        budgets["100"].update(p_value=None,holm_p=None)
        self.assertEqual(integrity(document,self.reference,True),[])
        document["synthetic_only"]=False
        self.assertEqual(sum("invalid" in e for e in integrity(document,self.reference)),2)
        document["synthetic_only"]=True
        budgets["100"]["standard_error"]=.5
        self.assertEqual(integrity(document,self.reference,True),[f"{focal}/100: invalid p_value",f"{focal}/100: invalid holm_p"])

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

    def test_moved_tree_needs_the_path_map(self):
        for absolute in (False,True):
            with tempfile.TemporaryDirectory() as d:
                first,second=Path(d).resolve()/"first",Path(d).resolve()/"second"
                path,rows=run_tree(first,absolute=absolute)
                self.assertEqual(verify(path,rows,"full",expected_images=3)[1],[])
                shutil.move(str(first),str(second))
                moved=second/path.relative_to(first)
                self.assertEqual(verify(moved,rows,"full",maps=[(str(first),str(second))],expected_images=3)[1],[],absolute)
                self.assertTrue(verify(moved,rows,"full",expected_images=3)[1])
    def test_price_run_is_tied_to_the_full_model(self):
        def errors(**options):
            with tempfile.TemporaryDirectory() as d:
                root=Path(d).resolve()
                run_tree(root)
                path,rows=price_tree(root,**options)
                return verify(path,rows,"no_price",expected_images=3)[1]
        self.assertEqual(errors(),[])
        self.assertEqual(errors(rho=.08),["unexpected solver parameter rho"])
        self.assertEqual(errors(checkpoint_text="another model"),["checkpoint hash mismatch"])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            path,rows=run_tree(root)
            self.assertIn("wrong ablation run",verify(path,rows,"no_price",expected_images=3)[1])
            path,rows=price_tree(root)
            shutil.rmtree(root/"runs"/"crowdhuman_r50_fpn_focal"/"seed1"/"run"/"training")
            self.assertIn("cannot uniquely locate training summary",verify(path,rows,"no_price",expected_images=3)[1])
    def test_missing_or_malformed_run_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            info,errors=verify(root/"missing.jsonl",[],"full",expected_images=3)
            self.assertTrue(errors)
            self.assertIsNone(info["diagnostics_sha256"])
            path,rows=run_tree(root)
            (path.parent/"DIAGNOSTICS.json").write_text("[]")
            self.assertTrue(any("provenance unavailable or invalid" in e for e in verify(path,rows,"full",expected_images=3)[1]))

class InputTests(unittest.TestCase):
    def tables(self,path):
        with tempfile.TemporaryDirectory() as d:
            report=Path(d)/"report.json"
            done=subprocess.run([sys.executable,"-B",str(ROOT/"check_tables.py"),str(path),"--output",str(report)],capture_output=True,text=True)
            return done.returncode,json.loads(report.read_text())
    def test_unreadable_tables_end_with_exit_code_2(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for path in (folder/"missing.json",write(folder/"broken.json","{broken"),write(folder/"list.json","[1, 2, 3]\n")):
                code,report=self.tables(path)
                self.assertEqual(code,2,path.name)
                self.assertEqual(len(report["integrity_errors"]),1,path.name)
            code,report=self.tables(write(folder/"odd.json",json.dumps({"schema":"dialdet-table-values-v1","runs":"r","settings":"x","table1":[]})))
            self.assertEqual(code,2)
            self.assertTrue(any("malformed tables document" in e for e in report["integrity_errors"]))
            self.assertIs(report["complete"],True)
    def test_unreadable_diagnostics_end_with_exit_code_2(self):
        checker=[sys.executable,"-B",str(BUNDLE/"check_diagnostics.py")]
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for number,options in enumerate((["--mode","full"],["--mode","full","--schema-only"],["--mode","timing","--rehearsal"],["--mode","budgets"])):
                report=folder/f"report{number}.json"
                done=subprocess.run(checker+[str(folder/"missing.jsonl"),"--output",str(report),*options],capture_output=True,text=True)
                self.assertEqual(done.returncode,2,done.stderr)
                issues=[text for entry in json.loads(report.read_text())["input_checks"].values() for text in entry["issues_first_100"]]
                self.assertTrue(any("cannot be read" in text for text in issues))
    def test_incomplete_exact_fields(self):
        row=json.loads((BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl").read_text())
        row["status"]=row["certificate"]["status"]="certified"
        row["certificate"]["upper"]=row["certificate"]["lower"]+1
        del row["certificate"]["true_gap_ratio"]
        with tempfile.TemporaryDirectory() as d:
            f=write(Path(d)/"row.jsonl",json.dumps(row)+"\n")
            self.assertTrue(any("incomplete exact-solution fields" in x for x in read(f,"full")[1]))
            report=Path(d)/"report.json"
            done=subprocess.run([sys.executable,"-B",str(BUNDLE/"check_diagnostics.py"),str(f),"--mode","full","--schema-only","--output",str(report)],capture_output=True,text=True)
            self.assertEqual(done.returncode,2,done.stderr)
            self.assertTrue(json.loads(report.read_text())["aggregate_issues"])
            row["certificate"].update(true_gap_ratio=0.5,returned_optimal=True)
            f.write_text(json.dumps(row)+"\n")
            self.assertTrue(any("exact-solution fields disagree" in x for x in read(f,"full")[1]))

class ExactFieldTests(unittest.TestCase):
    def certificate(self,**changes):
        base={"status":"certified","lower":100,"upper":120,"gate_ratio":.001,"exact_requested":True,"optimum_solved":True,
              "offline_milp_attempted":True,"offline_milp_solved":True,"offline_incumbent":110,"optimum":110,"returned_optimal":False,
              "true_gap_ratio":.0001,"optimum_source":"milp"}
        base.update(changes)
        return {key:value for key,value in base.items() if value is not None}
    def test_forms_the_overlay_writes(self):
        unsolved=dict(optimum_solved=False,offline_milp_solved=False,optimum=None,returned_optimal=None,true_gap_ratio=None,optimum_source=None)
        self.assertEqual(exact_issues(self.certificate()),[])
        self.assertEqual(exact_issues(self.certificate(offline_incumbent=95,optimum=100,returned_optimal=True,true_gap_ratio=0.)),[])
        self.assertEqual(exact_issues(self.certificate(**unsolved)),[])
        self.assertEqual(exact_issues(self.certificate(**unsolved,offline_incumbent=None)),[])
        self.assertEqual(exact_issues(self.certificate(**unsolved,exact_requested=False,offline_milp_attempted=False,offline_incumbent=None)),[])
        equal=dict(status="rounded_optimum",upper=100,offline_milp_attempted=False,offline_milp_solved=False,offline_incumbent=None,optimum=100,
                   returned_optimal=True,true_gap_ratio=0.,optimum_source="equal_certificate_bounds")
        self.assertEqual(exact_issues(self.certificate(**equal)),[])
        self.assertEqual(exact_issues(self.certificate(**equal,optimum_proof="integer_bounds",optimum_tolerance_grid_units=0)),[])
        self.assertEqual(exact_issues(self.certificate(optimum_proof="milp_tolerance",optimum_tolerance_grid_units=1074)),[])
        self.assertEqual(exact_issues(self.certificate(optimum=120,offline_incumbent=120,optimum_proof="integer_bounds",optimum_tolerance_grid_units=0)),[])
        fallback={"status":"fallback","exact_requested":True,"optimum_solved":False,"offline_milp_attempted":False,"offline_milp_solved":False}
        self.assertEqual(exact_issues(fallback),[])
    def test_contradictions_are_named(self):
        unsolved=dict(optimum_solved=False,offline_milp_solved=False,optimum=None,returned_optimal=None,true_gap_ratio=None,optimum_source=None)
        cases=[(dict(optimum=None),"exact-solution fields do not follow optimum_solved"),
               (dict(optimum_solved=False),"exact-solution fields do not follow optimum_solved"),
               (dict(optimum_source=None),"optimum_source does not follow optimum_solved"),
               (dict(optimum_source="equal_certificate_bounds"),"optimum_source does not fit the bounds"),
               (dict(offline_incumbent=111),"optimum below the offline incumbent"),
               (dict(offline_milp_solved=False),"optimum without a solved offline problem"),
               (dict(offline_milp_attempted=False),"offline solve without an attempt"),
               (dict(exact_requested=False),"exact result without an exact request"),
               (dict(offline_milp_solved=None),"exact-status flags incomplete"),
               (dict(returned_optimal=True),"exact-solution fields disagree"),
               (dict(**unsolved,offline_milp_attempted=False),"offline attempt does not follow the request and the bounds"),
               (dict(optimum=121,offline_incumbent=121),"optimum above the certified upper bound"),
               (dict(**unsolved,offline_incumbent=121),"offline incumbent above the certified upper bound"),
               (dict(**unsolved,optimum_proof="milp_tolerance"),"optimum_proof without an established optimum"),
               (dict(optimum_proof="exact",optimum_tolerance_grid_units=0),"unknown optimum_proof"),
               (dict(optimum_proof="milp_tolerance",optimum_tolerance_grid_units=0),"optimum tolerance does not fit optimum_proof"),
               (dict(optimum_proof="integer_bounds",optimum_tolerance_grid_units=0),"optimum_proof does not fit the certified upper bound"),
               (dict(optimum=120,offline_incumbent=120,optimum_proof="milp_tolerance",optimum_tolerance_grid_units=1074),"optimum_proof does not fit the certified upper bound"),
               (dict(**unsolved,status="rounded_optimum",upper=100,offline_milp_attempted=False,offline_incumbent=None),"equal bounds not recorded as the optimum"),
               (dict(status="rounded_optimum",upper=100,optimum=100,returned_optimal=True,true_gap_ratio=0.),"offline attempt does not follow the request and the bounds")]
        for changes,message in cases:
            self.assertIn(message,exact_issues(self.certificate(**changes)),changes)
    def test_rows_of_both_formats(self):
        row=json.loads((BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl").read_text())
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"row.jsonl"
            def issues(**changes):
                changed=json.loads(json.dumps(row))
                changed["certificate"].update(changes.pop("certificate",{}))
                changed.update(changes)
                f.write_text(json.dumps(changed)+"\n")
                return [text.split(": ",1)[1] for text in read(f,"full",True)[1]]
            flags=dict(exact_requested=True,offline_milp_attempted=False,offline_milp_solved=False,optimum_source="equal_certificate_bounds")
            self.assertEqual(issues(),[])
            self.assertEqual(issues(certificate=flags,oracle_exact_solved=True),[])
            self.assertEqual(issues(certificate=flags,oracle_exact_solved=False),["oracle exact flag does not follow the oracle outcomes"])
            self.assertEqual(issues(certificate={**flags,"optimum_source":"milp"}),["optimum_source does not fit the bounds"])

class TargetTests(unittest.TestCase):
    def rows(self):
        base=json.loads((BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl").read_text())
        base["corruption"].update({"fragmentation@0.3":{"Q":2,"C":1},"bridging@0.3":{"Q":2,"C":1}})
        base["identity"].update(distinct_support=1)
        for budget in base["budgets"].values():
            budget.update(freed=1,refilled=1)
        rows=[]
        for number,(status,gate) in enumerate((("rounded_optimum",4e-09),("certified",.002),("uncertified",.02))):
            row=json.loads(json.dumps(base))
            row["image_id"]=f"SCHEMA_EXAMPLE_{number}"
            row["status"]=row["certificate"]["status"]=status
            row["certificate"]["gate_ratio"]=gate
            if status!="rounded_optimum":
                row["certificate"]["upper"]=row["certificate"]["lower"]+1
            if status=="uncertified":
                row["certificate"].update(returned_optimal=False,true_gap_ratio=.001)
            rows.append(row)
        return rows
    def test_every_target_can_be_computed(self):
        targets=json.loads((BUNDLE/"published_diagnostics_targets.json").read_text())
        expected={"full":len(targets["identity"]["full"])+len(targets["certificates"])+1+len(targets["oracle_misses"])+2,
                  "no_transitivity":len(targets["identity"]["no_transitivity"])+1,"no_rescue":len(targets["identity"]["no_rescue"]),
                  "no_mass_loss":len(targets["identity"]["no_mass_loss"]),"timing":len(targets["workload"]),
                  "budgets":sum(len(entry) for entry in targets["budgets"].values()),"no_price":len(targets["price"])}
        with tempfile.TemporaryDirectory() as d:
            f=write(Path(d)/"rows.jsonl","".join(json.dumps(row)+"\n" for row in self.rows()))
            self.assertEqual({text.split(": ",1)[1] for text in read(f,"full")[1]},{"illustrative or synthetic row; not measured evidence"})
            for mode,count in expected.items():
                report=Path(d)/f"{mode}.json"
                files=[str(f)]*(5 if mode=="budgets" else 1)+(["--paired",str(f)] if mode=="no_price" else [])
                done=subprocess.run([sys.executable,"-B",str(BUNDLE/"check_diagnostics.py"),*files,"--mode",mode,"--schema-only","--output",str(report)],capture_output=True,text=True)
                self.assertEqual(done.returncode,2,done.stderr)
                document=json.loads(report.read_text())
                self.assertEqual(document["aggregate_issues"],[],mode)
                statuses={f"{section}.{name}":entry["status"] for section,entries in document["comparison"].items() for name,entry in entries.items()}
                self.assertEqual(len(statuses),count,mode)
                self.assertEqual([name for name,status in statuses.items() if status=="unavailable"],[],mode)
    def price(self,folder,extra,changes=None):
        full=self.rows()*34
        for number,row in enumerate(full):
            row=full[number]=json.loads(json.dumps(row))
            row["image_id"]=f"SCHEMA_EXAMPLE_{number}"
        priced=json.loads(json.dumps(full))
        for row in priced[:extra]:
            row["identity"]["selected"]+=1
            row["budgets"]["100"]["selected"]+=1
            row["workload"]["N"]+=1
            row["workload"]["component_sizes"].append(1)
            row["workload"]["components"]+=1
        for row in priced:
            row["budgets"]={"100":row["budgets"]["100"]}
            for key in ("oracle","corruption"):
                row.pop(key,None)
        if changes:
            changes(priced)
        a=write(folder/"full.jsonl","".join(json.dumps(row)+"\n" for row in full))
        b=write(folder/"no_price.jsonl","".join(json.dumps(row)+"\n" for row in priced))
        report=folder/"report.json"
        done=subprocess.run([sys.executable,"-B",str(BUNDLE/"check_diagnostics.py"),str(b),"--mode","no_price","--paired",str(a),"--schema-only","--output",str(report)],capture_output=True,text=True)
        return done,json.loads(report.read_text())
    def test_price_difference(self):
        with tempfile.TemporaryDirectory() as d:
            done,report=self.price(Path(d),32)
            self.assertEqual(done.returncode,2,done.stderr)
            self.assertEqual(report["actual_aggregates"]["price"],{"images":102,"unmatched_full":0,"unmatched_no_price":32,"unmatched_difference_per_image":32/102})
            self.assertEqual(report["comparison"]["price"]["unmatched_difference_per_image"]["status"],"within_display_rounding")
            done,report=self.price(Path(d),40)
            self.assertEqual(report["comparison"]["price"]["unmatched_difference_per_image"]["status"],"different")
            done,report=self.price(Path(d),32,lambda rows:rows.pop())
            self.assertTrue(any("the paired runs differ in images or in attainable objects" in text for text in report["aggregate_issues"]))
    def test_price_mode_needs_its_pair(self):
        checker=[sys.executable,"-B",str(BUNDLE/"check_diagnostics.py"),str(BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl"),"--schema-only"]
        self.assertEqual(subprocess.run(checker+["--mode","no_price"],capture_output=True).returncode,2)
        self.assertEqual(subprocess.run(checker+["--mode","full","--paired",str(BUNDLE/"diagnostics_SCHEMA_EXAMPLE.jsonl")],capture_output=True).returncode,2)

class JobTests(unittest.TestCase):
    def test_values_that_differ_are_listed(self):
        rows=[{"path":"a.b","reference":6,"actual":None,"status":"unavailable"},{"path":"c.d","reference":.31,"actual":.4,"status":"different"},
              {"path":"e.f","reference":1,"actual":1,"status":"within_tolerance"}]
        found=check_job.tables_findings({"integrity_errors":["broken"],"comparisons":rows})
        lines=[]
        check_job.show("tables",1,found,lines.append)
        self.assertEqual(lines[1:],["    unavailable: a.b: printed 6, not in the run","    different: c.d: printed 0.31, measured 0.4"])
        lines=[]
        check_job.show("tables",2,found,lines.append)
        self.assertEqual(lines[1:],["    tables: broken"])
    def test_empty_job_folder(self):
        with tempfile.TemporaryDirectory() as d:
            lines=[]
            code=check_job.main([str(Path(d)/"job"),"--reports",str(Path(d)/"reports")],log=lines.append)
            self.assertEqual(code,2)
            self.assertEqual(sum(line.split()[1:3]==["exit","2"] for line in lines if not line.startswith(" ")),7)
            self.assertTrue(any("cannot be read" in line for line in lines))
            self.assertEqual(len(list((Path(d)/"reports").glob("*.json"))),7)
            position=next(i for i,line in enumerate(lines) if line.startswith("no_price"))
            self.assertEqual(lines[position].split()[1:3],["exit","1"])
            self.assertIn("the job wrote no diagnostics of the rho = 0 run",lines[position+1])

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
            manifest=json.loads((folder/"SYNTHETIC_MANIFEST.json").read_text())
            manifest.pop("placeholder_fields")
            write(folder/"SYNTHETIC_MANIFEST.json",json.dumps(manifest))
            first=subprocess.run([sys.executable,"-B",str(ROOT/"scale_test"/"verify_SYNTHETIC.py"),str(folder)],capture_output=True,text=True)
            self.assertEqual(first.returncode,1)
            self.assertIn("first generator",first.stderr)
            self.assertNotIn("Traceback",first.stderr)

@unittest.skipUnless(CHECKOUT,"set DIALDET_CHECKOUT to a Dial-Det checkout at the pinned commit; needs numpy and scipy")
class RehearsalTests(unittest.TestCase):
    def test_fixture_passes_every_mode(self):
        checker=[sys.executable,"-B",str(BUNDLE/"check_diagnostics.py")]
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"SYNTHETIC_EXECUTED"
            subprocess.run([sys.executable,"-B",str(ROOT/"run_SYNTHETIC_fixture.py"),"--dialdet",CHECKOUT,"--output",str(out),"--images","6"],
                           check=True,capture_output=True)
            runs=out/"runs"
            focal=runs/"crowdhuman_r50_fpn_focal"
            seeds=[str(focal/f"seed{i}"/"diagnostics"/"diagnostics.jsonl") for i in range(1,6)]
            cases=[("full",seeds[:1]),("budgets",seeds),("timing",[str(runs/"timing"/"crowdhuman_r50_fpn_focal"/"diagnostics"/"diagnostics.jsonl")])]
            cases+=[(v,[str(runs/"mechanisms"/v/"seed1"/"diagnostics"/"diagnostics.jsonl")]) for v in ("no_rescue","no_transitivity","no_mass_loss")]
            cases.append(("no_price",[str(runs/"mechanisms"/"no_price"/"seed1"/"diagnostics"/"diagnostics.jsonl"),"--paired",seeds[0]]))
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
            lines=[]
            self.assertEqual(check_job.main([str(out),"--rehearsal","--reports",str(Path(d)/"job_reports")],log=lines.append),0)
            self.assertEqual(sum(line.split()[1:3]==["exit","0"] for line in lines if not line.startswith(" ")),8)
            self.assertEqual(check_job.main([str(out),"--reports",str(Path(d)/"job_reports")],log=lines.append),2)
            tool=[sys.executable,"-B",str(ROOT/"check_certificates.py"),str(out),"--dialdet",CHECKOUT,"--report",str(Path(d)/"certificates.json")]
            done=subprocess.run(tool+["--jobs","2"],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stdout+done.stderr)
            report=json.loads((Path(d)/"certificates.json").read_text())
            self.assertGreater(report["certificates"],0)
            self.assertEqual((report["valid"],report["rejected"],report["fallback_without_certificate"]),(report["certificates"],0,0))
            first=sorted(out.rglob("certificates/*.json"))[0]
            wrapped=first.parent.parent.parent/"wrapped"/"certificates"
            wrapped.mkdir(parents=True)
            record=json.loads(first.read_text())
            write(wrapped/"image0_policy00.json",json.dumps({"status":record["status"],"fallback_reason":None,"certificate":record}))
            write(wrapped/"image1_policy00.json",json.dumps({"status":"fallback","fallback_reason":"Evidence must be finite.","certificate":None}))
            done=subprocess.run(tool,capture_output=True,text=True)
            again=json.loads((Path(d)/"certificates.json").read_text())
            self.assertEqual((done.returncode,again["files"],again["certificates"],again["valid"],again["fallback_without_certificate"]),
                             (0,report["files"]+2,report["certificates"]+1,report["valid"]+1,1))
            record["lower_grid"]+=1
            write(first,json.dumps(record))
            done=subprocess.run(tool,capture_output=True,text=True)
            self.assertEqual((done.returncode,json.loads((Path(d)/"certificates.json").read_text())["rejected"]),(1,1))

def has(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None

class ExportTests(unittest.TestCase):
    @unittest.skipUnless(has("numpy"),"needs numpy")
    def test_evidence_copy(self):
        import numpy
        with tempfile.TemporaryDirectory() as d:
            job=Path(d)/"job"
            folder=job/"runs"/"x"/"seed1"/"run"/"inference"/"evidence"
            folder.mkdir(parents=True)
            write(job/"SYNTHETIC_ONLY.json",json.dumps({"synthetic_only":True}))
            for number in range(3):
                numpy.savez(folder/f"{number:06d}_a.npz",q=numpy.asarray([.5,.25]),support=numpy.asarray([[True,False],[False,True]]))
            models=job/"runs"/"comparison"/"x"/"seed1"/"decoder_models"
            models.mkdir(parents=True)
            numpy.savez(models/"iou_calibration.npz",knots=numpy.asarray([0.,1.]))
            self.assertEqual(export_artifacts.main([str(job),"--output",str(Path(d)/"out"),"--evidence","2"]),0)
            self.assertEqual(json.loads((Path(d)/"out"/"runs"/"comparison"/"x"/"seed1"/"decoder_models"/"iou_calibration.json").read_text())["arrays"]["knots"]["values"],[0.,1.])
            copies=sorted(path.name for path in (Path(d)/"out"/"runs"/"x"/"seed1"/"run"/"inference"/"evidence").iterdir())
            self.assertEqual(copies,["000000_a.json","000001_a.json"])
            copy=json.loads((Path(d)/"out"/"runs"/"x"/"seed1"/"run"/"inference"/"evidence"/"000000_a.json").read_text())
            self.assertEqual(copy["arrays"]["q"],{"shape":[2],"dtype":"float64","values":[.5,.25]})
            self.assertEqual(copy["arrays"]["support"]["values"],[[True,False],[False,True]])
            self.assertEqual(copy["sha256"],sha(folder/"000000_a.npz"))
            index=json.loads((Path(d)/"out"/"CHECKPOINTS.json").read_text())
            self.assertEqual((index["checkpoints"],index["evidence_copies"],index["other_array_copies"],index["is_synthetic"]),(0,2,1,True))
            with self.assertRaises(SystemExit):
                export_artifacts.main([str(job),"--output",str(Path(d)/"out")])
    @unittest.skipUnless(has("torch"),"needs torch")
    def test_checkpoint_description(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            job=Path(d)/"job"
            folder=job/"runs"/"x"/"seed1"/"run"/"training"
            folder.mkdir(parents=True)
            state={"layer.weight":torch.tensor([[1.,-2.],[0.,3.]]),"layer.bias":torch.tensor([0.,float("nan")])}
            torch.save({"schema":"dialdet-evidence-v1","model_config":{"hidden_dim":160},"model_state":state,"epoch":2,"temperature":1.5,
                        "history":[{"epoch":1},{"epoch":2}],"train_image_ids":[f"image{i}" for i in range(20)],
                        "optimizer_state":{"state":{0:{"step":torch.tensor(7.)}},"param_groups":[{"lr":.1}]}},folder/"last.pt")
            write(folder/"history.json",json.dumps([{"epoch":1},{"epoch":2}]))
            write(job/"tables"/"tables.json",json.dumps({"is_synthetic":False}))
            before=sha(folder/"last.pt")
            self.assertEqual(export_artifacts.main([str(job),"--output",str(Path(d)/"out")]),0)
            self.assertEqual(sha(folder/"last.pt"),before)
            out=Path(d)/"out"/"runs"/"x"/"seed1"/"run"/"training"
            metadata=json.loads((out/"last"/"checkpoint_metadata.json").read_text())
            self.assertEqual((metadata["sha256"],metadata["model_parameters"],metadata["model_tensors"],metadata["all_tensors"],metadata["epochs_in_history"],metadata["is_synthetic"]),
                             (before,6,2,3,2,False))
            self.assertEqual(metadata["content"]["model_config"],{"hidden_dim":160})
            self.assertEqual(metadata["content"]["train_image_ids"]["list_of"],20)
            self.assertNotIn("model_state",metadata["content"])
            inventory=json.loads((out/"last"/"tensor_inventory.json").read_text())["tensors"]
            self.assertEqual([(t["name"],t["shape"],t["dtype"],t["elements"]) for t in inventory],
                             [("model_state.layer.weight","2x2","float32",4),("model_state.layer.bias","2","float32",2),("optimizer_state.state.0.step","scalar","float32",1)])
            with (out/"last"/"tensor_statistics.csv").open() as stream:
                rows=list(__import__("csv").DictReader(stream))
            weight=rows[0]
            self.assertEqual((float(weight["minimum"]),float(weight["maximum"]),float(weight["mean"]),int(weight["zeros"]),int(weight["not_finite"])),(-2.,3.,.5,1,0))
            self.assertAlmostEqual(float(weight["l2_norm"]),14**.5)
            self.assertEqual((rows[1]["not_finite"],rows[1]["maximum"]),("1","0.0"))
            self.assertEqual(json.loads((out/"training_history.json").read_text())["epochs"],[{"epoch":1},{"epoch":2}])
            self.assertEqual((out/"SHA256SUMS").read_text().splitlines(),[f"{sha(folder/'history.json')}  history.json",f"{before}  last.pt"])
            index=json.loads((Path(d)/"out"/"CHECKPOINTS.json").read_text())
            self.assertEqual((index["checkpoints"],index["training_folders"],index["files"][0]["file"]),(1,1,"runs/x/seed1/run/training/last.pt"))
            self.assertEqual((index["not_described"],index["per_checkpoint"][-1]),(0,"tensor_values.json"))
            import hashlib as h
            import numpy as np
            self.assertEqual(inventory[0]["sha256"],h.sha256(np.asarray([[1.,-2.],[0.,3.]],dtype=np.float32).tobytes()).hexdigest())
            values=json.loads((out/"last"/"tensor_values.json").read_text())
            self.assertEqual((values["schema"],values["file"],values["is_synthetic"]),("dialdet-tensor-values-v1","runs/x/seed1/run/training/last.pt",False))
            self.assertEqual(values["tensors"]["model_state.layer.weight"],{"shape":[2,2],"dtype":"float32","values":[[1.,-2.],[0.,3.]]})
            self.assertEqual(values["tensors"]["model_state.layer.bias"]["values"],[0.,None])
            self.assertEqual(values["tensors"]["optimizer_state.state.0.step"],{"shape":[],"dtype":"float32","values":7.})
            torch.save({"model_state":{"w":torch.tensor([.1,1e-5,123456.79,16777217.])}},folder/"best.pt")
            torch.save([1,2],folder/"other.pt")
            write(folder.parent/"PIPELINE.json",json.dumps({"is_synthetic":True}))
            self.assertEqual(export_artifacts.main([str(job),"--output",str(Path(d)/"second"),"--jobs","2"]),0)
            second=Path(d)/"second"/"runs"/"x"/"seed1"/"run"/"training"
            stored=torch.load(folder/"best.pt",weights_only=True)["model_state"]["w"].numpy()
            text=json.loads((second/"best"/"tensor_values.json").read_text())
            self.assertTrue(np.array_equal(np.asarray(text["tensors"]["model_state.w"]["values"],dtype=np.float32),stored))
            self.assertIs(text["is_synthetic"],True)
            index=json.loads((Path(d)/"second"/"CHECKPOINTS.json").read_text())
            self.assertEqual((index["checkpoints"],index["not_described"],index["is_synthetic"]),(3,1,True))
            self.assertEqual(export_artifacts.main([str(job),"--output",str(Path(d)/"third"),"--no-values"]),0)
            self.assertFalse((Path(d)/"third"/"runs"/"x"/"seed1"/"run"/"training"/"last"/"tensor_values.json").exists())
            self.assertIsNone(json.loads((Path(d)/"third"/"runs"/"x"/"seed1"/"run"/"training"/"last"/"tensor_inventory.json").read_text())["values"])

def stress_tool():
    import importlib.util
    spec=importlib.util.spec_from_file_location("solver_stress_SYNTHETIC",ROOT/"scale_test"/"solver_stress_SYNTHETIC.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def stress_row(number,seed="1",status="certified",**changes):
    row={"image_id":f"SYNTHETIC:stress:{seed}:{number:05d}","synthetic":True,"N":300,"pairs_above_theta":600,"K":100,"status":status,"selected":100,"allocate_seconds":2.,"allocate_cpu_seconds":1.,
         "components":100,"largest_component":20,"enumerated_components":97,"split":False,"fallback_reason":None,
         "certificate":{"status":status,"exact_requested":True,"optimum_solved":True,"optimum_proof":"milp_tolerance","offline_milp_attempted":True,"offline_milp_solved":True,"returned_optimal":True},
         "offline_seconds":.5,"offline_cpu_seconds":.4}
    row.update(changes)
    return row

@unittest.skipUnless(has("numpy"),"needs numpy")
class StressTests(unittest.TestCase):
    def test_evidence_of_both_profiles(self):
        import numpy as np
        stress=stress_tool()
        for profile in ("paper","hard"):
            first=[stress.evidence(np.random.default_rng([7,3]),profile) for _ in range(2)]
            self.assertTrue(np.array_equal(first[0][0],first[1][0],equal_nan=True) and np.array_equal(first[0][1],first[1][1]))
            rng=np.random.default_rng([20261211,1])
            for q,r in (stress.evidence(rng,profile) for _ in range(12)):
                self.assertTrue(20<=len(q)<=500 and r.shape==(len(q),len(q)))
                self.assertTrue(np.array_equal(r,r.T) and np.all(np.diag(r)==1) and r.min()>=0 and r.max()<=1)
                self.assertEqual(len(q)==500,profile=="hard" or len(q)==500)
                self.assertLessEqual(int(np.isnan(q).sum()),int(profile=="hard"))
        rng=np.random.default_rng([20261211,1])
        self.assertTrue(any(np.isnan(stress.evidence(rng,"hard")[0]).any() for _ in range(120)))
    def test_merge_of_parts(self):
        stress=stress_tool()
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            parts={"a":[stress_row(0),stress_row(1,status="rounded_optimum",split=True,certificate={"status":"rounded_optimum","exact_requested":True,"optimum_solved":True,"optimum_proof":"integer_bounds"})],
                   "b":[stress_row(0,seed="2",status="fallback",fallback_reason="Evidence must be finite.",selected=37),
                        stress_row(1,seed="2",status="uncertified",certificate={"status":"uncertified","exact_requested":False,"optimum_solved":False})]}
            for row in parts["a"][1:]+parts["b"]:
                row.pop("offline_seconds"); row.pop("offline_cpu_seconds")
            parts["b"][0].pop("certificate")
            for name,rows in parts.items():
                (d/name).mkdir()
                write(d/name/"stress_rows.jsonl","".join(json.dumps(row)+"\n" for row in rows))
            with contextlib.redirect_stdout(io.StringIO()):
                stress.merge([d/"a",d/"b"],d/"merged","paper")
            summary=json.loads((d/"merged"/"STRESS_SUMMARY.json").read_text())
            self.assertTrue(summary["synthetic_only"] and summary["not_experimental_evidence"])
            self.assertEqual((summary["images"],summary["split_images"],summary["seeds"],summary["profile_name"]),(4,1,["1","2"],"paper"))
            self.assertEqual(summary["status"],{"rounded_optimum":1,"certified":1,"uncertified":1,"fallback":1})
            self.assertEqual(summary["fallback_reasons"],["Evidence must be finite."])
            self.assertEqual(summary["optimum_proof"],{"integer_bounds":1,"milp_tolerance":1,"requested_without_proof":0,"not_requested":1})
            self.assertEqual((summary["offline"]["attempted"],summary["offline"]["solved"],summary["offline"]["returned_optimal"]),(1,1,1))
            self.assertEqual(summary["allocate_cpu_seconds"]["maximum"],1.)
            self.assertEqual(summary["pairs_above_theta_per_candidate"],{"mean":2.,"maximum":2.})
            self.assertEqual(len((d/"merged"/"stress_rows.jsonl").read_text().splitlines()),4)
            (d/"c").mkdir()
            write(d/"c"/"stress_rows.jsonl",json.dumps(stress_row(0))+"\n")
            with self.assertRaises(SystemExit):
                stress.merge([d/"a",d/"c"],d/"again","paper")

@unittest.skipUnless(run_SYNTHETIC_replica,"needs numpy")
class ReplicaTests(unittest.TestCase):
    def work(self,root):
        job=root/"base"/"outputs"/"dialdet_tables"/"tables"
        focal="runs/crowdhuman_r50_fpn_focal/seed1"
        files={"exports.list":"a|b|focal|crowdhuman\n","tables/tables.json":json.dumps({"schema":"dialdet-table-values-v1","settings":[]}),
               "tables/TABLES.md":"# DIAL-Det tables\n","tables/latex/table1.tex":"\\begin{tabular}\n","tables/csv/table1.csv":"a,b\n",
               f"{focal}/run/PIPELINE.json":json.dumps({"is_synthetic":True}),f"{focal}/run/training/calibrated.pt":"binary",
               f"{focal}/run/inference/INFERENCE.json":json.dumps({"is_synthetic":True}),"runs/coco_dfine_l/seed2/union/MERGE.json":json.dumps({"is_synthetic":False}),
               "runs/coco_dfine_l/seed2/fold_0/PIPELINE.json":json.dumps({"is_synthetic":True,"list":[1,2]}),
               "runs/coco_dfine_l/seed2/fold_0/OTHER.json":json.dumps({"rows":[{"a":1}],"n":2.5}),
               "runs/coco_dfine_l/seed2/union/MERGE.json.previous_1/x.json":"{}","minimal/tables/tables.json":"{}",
               "minimal.list":"tables/tables.json\nruns/coco_dfine_l/seed2/union/MERGE.json\n",
               "ledger/figures/figure_1.png":"png","runs/timing/plot.png":"png"}
        files.update({f"{focal}/run/inference/certificates/{i:06d}_K100.json":json.dumps({"i":i}) for i in range(5)})
        for name,text in files.items():
            write(job/name,text)
        write(root/"SYNTHETIC_ONLY.json",json.dumps({"synthetic_only":True}))
        write(root/"job_SYNTHETIC_cpu.sh","#!/bin/bash\n")
        write(root/"base"/"logs"/"dialdet_tables_manual.out","[JOB]\n")
        write(root/"inputs"/"roles"/"p"/"ROLES.json","{}")
        write(root/"base"/"outputs"/"dialdet_tables_tables_manual_minimal.zip","zip")
        return job
    def test_reading_copy_and_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()/"work"
            job=self.work(root)
            target=Path(d)/"copy"
            self.assertEqual(run_SYNTHETIC_replica.reading_copy(root,target),19)
            copied=sorted(path.relative_to(target/"job").as_posix() for path in (target/"job").rglob("*") if path.is_file())
            focal="runs/crowdhuman_r50_fpn_focal/seed1/run"
            self.assertEqual(copied,sorted(["exports.list","minimal.list","tables/tables.json","tables/TABLES.md","tables/latex/table1.tex","tables/csv/table1.csv",
                                           f"{focal}/PIPELINE.json",f"{focal}/inference/INFERENCE.json","runs/coco_dfine_l/seed2/union/MERGE.json","ledger/figures/figure_1.png"]
                                          +[f"{focal}/inference/certificates/{i:06d}_K100.json" for i in range(3)]))
            listed=json.loads((target/"FILES.json").read_text())
            self.assertEqual((listed["files_of_the_job_folder"],listed["files_in_this_copy"]),(19,13))
            self.assertIn("synthetic-replica-full",listed["complete_collection"])
            for name in ("TABLES.md","tables.json","latex/table1.tex"):
                self.assertEqual((target/"job"/"tables"/name).read_bytes(),(job/"tables"/name).read_bytes())
            self.assertEqual(listed["per_image_folders"],{f"{focal}/inference/certificates/":{"files":5,"bytes":40,"files_in_this_copy":3}})
            entries={entry["path"]:entry for entry in listed["files"]}
            self.assertIs(entries[f"{focal}/training/calibrated.pt"]["in_this_copy"],False)
            self.assertIs(entries["runs/coco_dfine_l/seed2/union/MERGE.json"]["in_minimal_zip"],True)
            self.assertNotIn("outline",entries["runs/coco_dfine_l/seed2/fold_0/PIPELINE.json"])
            self.assertEqual(entries["runs/coco_dfine_l/seed2/fold_0/OTHER.json"]["outline"],{"rows":"list of 1: {\"a\": \"int\"}","n":"float"})
            self.assertEqual(listed["archives"],[{"name":"dialdet_tables_tables_manual_minimal.zip","bytes":3}])
            for name in ("SYNTHETIC_ONLY.json","job_SYNTHETIC_cpu.sh","logs/dialdet_tables_manual.out","inputs/roles/p/ROLES.json"):
                self.assertTrue((target/name).is_file(),name)
            with self.assertRaises(SystemExit):
                run_SYNTHETIC_replica.reading_copy(root,target)
    def test_files_that_say_not_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            job=self.work(Path(d).resolve()/"work")
            self.assertEqual(run_SYNTHETIC_replica.unmarked(job),["runs/coco_dfine_l/seed2/union/MERGE.json"])
    def test_role_lists(self):
        sizes=run_SYNTHETIC_replica.SIZES
        folds=run_SYNTHETIC_replica.role_lists("crossfit","p",sizes)
        self.assertEqual(set(folds["fold_0/audit"])&set(folds["fold_0/train"]+folds["fold_0/dev"]),set())
        self.assertEqual(sorted(folds["fold_0/audit"]+folds["fold_1/audit"]),sorted(folds["fold_1/train"]+folds["fold_1/dev"]+folds["fold_0/train"]+folds["fold_0/dev"]))
        focal=run_SYNTHETIC_replica.role_lists("focal","p",sizes)
        self.assertEqual({role:len(values) for role,values in focal.items()},{role:sizes[role] for role in ("fit","dev","audit","calibration")})
        self.assertNotIn("calibration",run_SYNTHETIC_replica.role_lists("replicate","p",sizes))
        self.assertTrue(all(value.startswith("SYNTHETIC:") for values in focal.values() for value in values))

TOLERANCE_PROBE="""
import json,sys
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1])
import dialdet.diagnostics as module
class Objective:
    n=3
    def value(self,selected):
        return 1000000
certificate={"status":"certified","lower_grid":1000000,"upper_grid":1500000,"epsilon_twice_grid_units":4}
results={}
for name,below in (("equal",0),("inside",500),("outside",5000),("better",-300),("attains",-500000),("above",-500001)):
    module.exact_optimum=lambda objective,budget,limit,below=below:{"selected":[0],"value":1000000-below,"optimal":True,"message":""}
    try:
        results[name]=module.certificate_statistics(certificate,[0],Objective(),2,exact=True)
    except ValueError as error:
        results[name]=str(error)
print(json.dumps(results))
"""

MODELS_PROBE="""
import argparse,json,sys
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1])
import dialdet.cli as cli
import dialdet.comparison as comparison
import dialdet.diagnostics as diagnostics
comparison.load_decoder_models=lambda directory,names=None:({"iou_calibration":"fitted"},{"schema":"record"})
diagnostics.dense_group_run=lambda run,output,sizes,overlap,iou,models:models
print(json.dumps(cli.dense_groups_command(argparse.Namespace(run="r",output="o",sizes=[2],overlap=.3,iou=.5,decoder_models="m"))))
"""

@unittest.skipUnless(CHECKOUT,"set DIALDET_CHECKOUT to a Dial-Det checkout at the pinned commit; needs numpy and scipy")
class OverlayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.clone=Path(cls.folder.name)/"Dial-Det"
        git=lambda *a:subprocess.run(["git",*a],check=True,capture_output=True,text=True).stdout
        git("clone","-q",CHECKOUT,str(cls.clone))
        git("-C",str(cls.clone),"checkout","-q","--detach",run_SYNTHETIC_fixture.PIN)
        script=[sys.executable,"-B",str(ROOT/"apply_upstream_fixes.py"),str(cls.clone)]
        cls.pinned=run_SYNTHETIC_fixture.checkout_state(cls.clone)
        cls.checked=subprocess.run(script,capture_output=True,text=True)
        cls.applied=subprocess.run(script+["--apply"],capture_output=True,text=True)
        cls.changed=sorted(line[3:] for line in git("-C",str(cls.clone),"status","--porcelain").splitlines())
        cls.again=subprocess.run(script+["--apply"],capture_output=True,text=True)
    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()
    def probe(self,code):
        done=subprocess.run([sys.executable,"-B","-c",code,str(self.clone)],capture_output=True,text=True)
        self.assertEqual(done.returncode,0,done.stderr)
        return json.loads(done.stdout)
    def test_apply_script(self):
        listed=json.loads((ROOT/"upstream_overlay"/"MANIFEST.json").read_text())["original_blobs"]
        self.assertEqual(self.pinned,"pinned")
        self.assertEqual(self.checked.returncode,0,self.checked.stderr)
        self.assertEqual(self.applied.returncode,0,self.applied.stderr)
        self.assertEqual(self.changed,sorted(set(listed)-{"LICENSE"}))
        self.assertNotEqual(self.again.returncode,0)
        self.assertEqual(run_SYNTHETIC_fixture.checkout_state(self.clone),"overlay")
        tracked=self.clone/"README.md"
        original=tracked.read_text()
        tracked.write_text(original+"\nchanged\n")
        self.assertIsNone(run_SYNTHETIC_fixture.checkout_state(self.clone))
        tracked.write_text(original)
        self.assertEqual(run_SYNTHETIC_fixture.checkout_state(self.clone),"overlay")
    def test_offline_optimum_within_the_solver_tolerance(self):
        results=self.probe(TOLERANCE_PROBE)
        self.assertEqual((results["equal"]["optimum"],results["equal"]["returned_optimal"]),(1000000,True))
        inside=results["inside"]
        self.assertEqual((inside["optimum"],inside["offline_incumbent"],inside["returned_optimal"],inside["true_gap_ratio"]),(1000000,999500,True,0.))
        self.assertEqual(exact_issues(inside),[])
        self.assertEqual(results["outside"],"MILP claimed optimum below a feasible returned objective")
        better=results["better"]
        self.assertEqual((better["optimum"],better["returned_optimal"]),(1000300,False))
        self.assertGreater(better["true_gap_ratio"],0)
        self.assertEqual(exact_issues(better),[])
        self.assertEqual({name:(results[name]["optimum_proof"],results[name]["optimum_tolerance_grid_units"]) for name in ("equal","inside","better","attains")},
                         {"equal":("milp_tolerance",1074),"inside":("milp_tolerance",1074),"better":("milp_tolerance",1074),"attains":("integer_bounds",0)})
        self.assertEqual(exact_issues(results["attains"]),[])
        self.assertEqual(results["above"],"Offline incumbent exceeds the certified upper bound")
    def test_dense_groups_receive_the_fitted_models(self):
        self.assertEqual(self.probe(MODELS_PROBE),{"iou_calibration":"fitted"})
    def test_job_script(self):
        script=self.clone/"tables"/"dialdet_tables_arrhenius.sh"
        self.assertEqual(subprocess.run(["bash","-n",str(script)],capture_output=True).returncode,0)
        text=script.read_text()
        self.assertIn('"$recorded" "$solver" "$config"',text)
        self.assertNotIn('"$DEPLOYED_CONFIG" "$solver" "$config"',text)
        self.assertIn("--sizes 2 3 4 5 6 7 8",text)
        self.assertIn('CORRUPTION="${CORRUPTION:-0 0.05 0.1 0.2 0.3}"',text)
        self.assertIn('TAG="SYNTHETIC_$TAG"',text)
        adapted,changes=run_SYNTHETIC_replica.adapted_script(self.clone)
        self.assertNotIn("--device cuda",adapted)
        self.assertNotIn("CROWDHUMAN_EVALUATOR\"",adapted.split("STAGE 6/13",1)[1].split("STAGE 7/13",1)[0])
        self.assertEqual([change["occurrences"]>0 for change in changes],[True,True])
        official,changes=run_SYNTHETIC_replica.adapted_script(self.clone,True)
        self.assertIn('--crowdhuman-evaluator "$CROWDHUMAN_EVALUATOR" --device cpu',official)
        self.assertEqual(len(changes),1)
    def test_synthetic_mark_is_carried(self):
        code="""
import importlib.util,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[1])
from dialdet.crossfit import merge_runs
from dialdet.mechanisms import register_run
root=Path(sys.argv[2])
def half(name,fold,ids,marked):
    folder=root/name/f"fold_{fold}"
    folder.mkdir(parents=True)
    entries=[{"image_id":i,"path":f"{i}.npz","role":"audit","sha256":"0"*64} for i in ids]
    entries+=[{"image_id":i,"path":f"{i}.npz","role":"train","sha256":"0"*64} for i in ("a","b","c","d") if i not in ids]
    document={"schema_version":1,"dataset":"coco","part":f"fold_{fold}","protocol":"data_roles:x","source_manifests":[{"sha256":"1"*64}],"records":entries}
    if marked:
        document["is_synthetic"]=True
    (folder/"manifest.json").write_text(json.dumps(document))
    for entry in entries:
        (folder/entry["path"]).write_text("record")
    (folder/"predictions.jsonl").write_text("".join(json.dumps({"image_id":i,"method":"dialdet","K":100})+"\\n" for i in ids))
    return folder
out={}
for name,marked in (("marked",True),("plain",False)):
    halves=[half(name,0,("a","b"),marked),half(name,1,("c","d"),marked)]
    merged=merge_runs([h/"manifest.json" for h in halves],halves,root/name/"union")
    run=register_run(merged["manifest"],root/name/"union",root/name/"registered")
    out[name]=[merged["is_synthetic"],json.loads(Path(merged["manifest"]).read_text()).get("is_synthetic"),run["is_synthetic"]]
spec=importlib.util.spec_from_file_location("dial_values",Path(sys.argv[1])/"tools"/"dial_values.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ledger=root/"ledger"
(ledger/"data").mkdir(parents=True)
(ledger/"data"/"table1.dat").write_text("x y\\n1 2\\n")
try:
    from PIL import Image
except ImportError:
    Image=None
if Image:
    Image.new("RGB",(4,4),"white").save(ledger/"figure.png")
module.write_macros({"a":1.5},ledger/"values.tex",True)
module.mark_synthetic(ledger)
if Image:
    with Image.open(ledger/"figure.png") as image:
        out["png"]=[image.text.get("Description"),image.size,image.getpixel((1,1))]
out["dat"]=(ledger/"data"/"table1.dat").read_text().splitlines()[0]
out["tex"]=(ledger/"values.tex").read_text().splitlines()[0]
out["note"]=module.SYNTHETIC_NOTE
print(json.dumps(out))
"""
        with tempfile.TemporaryDirectory() as d:
            done=subprocess.run([sys.executable,"-B","-c",code,str(self.clone),d],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr[-1500:])
            out=json.loads(done.stdout)
            self.assertEqual(out["marked"],[True,True,True])
            self.assertEqual(out["plain"],[False,None,False])
            if has("PIL"):
                self.assertEqual(out["png"],[out["note"],[4,4],[255,255,255]])
            self.assertEqual((out["dat"],out["tex"]),("# "+out["note"],"% "+out["note"]))
    def test_replica_inputs(self):
        code="""
import json,sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[2])
sys.path.insert(0,sys.argv[1])
import run_SYNTHETIC_replica as replica
from dialdet.data import classify_synthetic,load_manifest,manifest_document
from dialdet.diagnostics import dense_groups
from dialdet.native import native_decoder
root=Path(sys.argv[3])
summary=replica.build_inputs(Path(sys.argv[1]),root,{**replica.SIZES,"calibration":8})
manifest=root/"detectors"/"manifests"/"crowdhuman_focal"/"manifest.json"
audit=load_manifest(manifest,"audit")
pools=[root/"detectors"/"exports"/name/"manifest.json" for name in summary]
print(json.dumps({"exports":len(summary),"audit":len(audit),"synthetic":all(classify_synthetic(manifest_document(path)) is True for path in pools+[manifest]),
                  "ids":all(record.image_id.startswith("SYNTHETIC:") and record.metadata["synthetic"] is True for record in audit),
                  "groups":sorted(Counter(len(group) for record in audit for group in dense_groups(record,set(range(2,9)),.3))),
                  "native":sorted({native_decoder(load_manifest(path,"pool")[0])["type"] for path in pools}),
                  "roles":sorted(path.parent.name for path in (root/"roles").glob("*/ROLES.json"))}))
"""
        with tempfile.TemporaryDirectory() as d:
            done=subprocess.run([sys.executable,"-B","-c",code,str(self.clone),str(ROOT),str(Path(d)/"inputs")],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            self.assertEqual(json.loads(done.stdout),{"exports":15,"audit":32,"synthetic":True,"ids":True,"groups":[2,3,4,5,6,7,8],"native":["nms","set_nms","topk"],
                             "roles":["citypersons_val_crossfit","coco_val2017_crossfit","crowdhuman_8k","crowdhuman_focal","crowdhuman_val_crossfit"]})
    def test_fixture_and_checks_on_the_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"SYNTHETIC_EXECUTED"
            subprocess.run([sys.executable,"-B",str(ROOT/"run_SYNTHETIC_fixture.py"),"--dialdet",str(self.clone),"--output",str(out),"--images","8"],check=True,capture_output=True)
            self.assertEqual(json.loads((out/"SYNTHETIC_ONLY.json").read_text())["source_state"],"overlay")
            lines=[]
            self.assertEqual(check_job.main([str(out),"--rehearsal","--reports",str(Path(d)/"reports")],log=lines.append),0,lines)
            self.assertEqual(sum(line.split()[1:3]==["exit","0"] for line in lines if not line.startswith(" ")),8)
            tables=json.loads((out/"tables"/"tables.json").read_text())
            price=tables["diagnostics"]["price_unmatched"]
            report=json.loads((Path(d)/"reports"/"diagnostics_no_price.json").read_text())
            self.assertEqual(price["difference_per_image"],report["actual_aggregates"]["price"]["unmatched_difference_per_image"])
            self.assertEqual((price["full_count"],price["no_price_count"]),(report["actual_aggregates"]["price"]["unmatched_full"],report["actual_aggregates"]["price"]["unmatched_no_price"]))
            counted=tables["settings"][0]["native_miss_decomposition"]
            self.assertEqual(counted["allocation_shortfall"],counted["Q"]-counted["C"])
            self.assertEqual(counted["total_diagnostic_misses"],counted["G"]-counted["C"])
            self.assertEqual(counted["candidate_absence"]+counted["capacity_loss"]+counted["allocation_shortfall"],counted["total_diagnostic_misses"])
            certificates=tables["diagnostics"]["certificates"]
            self.assertEqual(certificates["offline_exact_solved_share"],100.)
            self.assertEqual(certificates["proven_integer_optimum"]+certificates["milp_optimum_within_tolerance"]+certificates["incumbent_without_proof"],certificates["images"])
            self.assertEqual(certificates["milp_tolerance_grid_units"],1074)
            self.assertIs(tables["is_synthetic"],True)
            self.assertIn("> SYNTHETIC rehearsal",(out/"tables"/"TABLES.md").read_text().splitlines()[2])
            self.assertTrue((out/"tables"/"latex"/"tableF2.tex").read_text().startswith("% SYNTHETIC rehearsal"))
            focal=out/"runs"/"crowdhuman_r50_fpn_focal"/"seed1"
            self.assertIs(json.loads((focal/"registered"/"RUN.json").read_text())["is_synthetic"],True)
            self.assertIs(json.loads((focal/"diagnostics"/"DIAGNOSTICS.json").read_text())["is_synthetic"],True)
            rows=[json.loads(line) for line in (out/"runs"/"crowdhuman_r50_fpn_focal"/"seed1"/"diagnostics"/"diagnostics.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["certificate"]["exact_requested"] is True and row["oracle_exact_solved"] is True for row in rows))
            self.assertTrue(all(row["certificate"]["optimum_proof"] in ("integer_bounds","milp_tolerance") for row in rows))
    def test_stress_tool_runs_the_solver(self):
        import numpy as np
        stress=stress_tool()
        seed=next(seed for seed in range(1,400) if np.isnan(stress.evidence(np.random.default_rng([20261211,seed]),"hard")[0]).any())
        tool=[sys.executable,"-B",str(ROOT/"scale_test"/"solver_stress_SYNTHETIC.py"),"--dialdet",str(self.clone)]
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            hard=subprocess.run(tool+["--profile","hard","--images","1","--seed",str(seed),"--output",str(d/"hard")],capture_output=True,text=True)
            self.assertEqual(hard.returncode,0,hard.stdout+hard.stderr)
            row=json.loads((d/"hard"/"stress_rows.jsonl").read_text())
            self.assertEqual((row["status"],row["image_id"],"certificate" in row),("fallback",f"SYNTHETIC:stress:hard-{seed}:00000",False))
            self.assertTrue(row["fallback_reason"])
            paper=subprocess.run(tool+["--images","2","--offline","1","--offline-seconds","20","--seed","3","--output",str(d/"paper")],capture_output=True,text=True)
            self.assertEqual(paper.returncode,0,paper.stdout+paper.stderr)
            summary=json.loads((d/"paper"/"STRESS_SUMMARY.json").read_text())
            rows=[json.loads(line) for line in (d/"paper"/"stress_rows.jsonl").read_text().splitlines()]
            self.assertEqual((summary["images"],len(rows),summary["source_files_changed"]),(2,2,8))
            self.assertTrue(all(row["status"] in ("rounded_optimum","certified","uncertified") and row["allocate_cpu_seconds"]>0 for row in rows))
            self.assertTrue(all(row["certificate"]["lower"]<=row["certificate"]["upper"] for row in rows))
            self.assertTrue(all(row["certificate"].get("optimum_proof") in ("integer_bounds","milp_tolerance") for row in rows if row["certificate"].get("optimum_solved")))
            checked=subprocess.run(tool+["--output",str(d/"paper"),"--verify","--replay","1"],capture_output=True,text=True)
            self.assertEqual(checked.returncode,0,checked.stdout+checked.stderr)
            report=json.loads(checked.stdout.splitlines()[0])
            self.assertEqual((report["images"],report["certificates_checked"],report["images_solved_again"],report["problems"]),(2,2,1,0))
            self.assertGreaterEqual(report["lps_per_image"]["maximum"],report["lps_per_image"]["median"])
            again=subprocess.run(tool+["--images","1","--output",str(d/"paper")],capture_output=True,text=True)
            self.assertEqual(again.returncode,2)

if __name__=="__main__":
    unittest.main()
