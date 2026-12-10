import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"diagnostics_reference_bundle"))
sys.path.insert(0,str(ROOT))
from verify_run import distinct_seeds,digest
from check_diagnostics import read
from check_tables import compare,integrity,load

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
        source=ROOT/"diagnostics_reference_bundle"/"diagnostics_SCHEMA_EXAMPLE.jsonl"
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
if __name__=="__main__":
    unittest.main()
