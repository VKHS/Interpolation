#!/usr/bin/env python3
"""Execute pinned DIAL-Det solver/diagnostics on independent SYNTHETIC inputs.
No real detector, trained encoder, hardware timing, or reported result is reproduced.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

PIN = "3957adbaa14c76ccfc11d37abcc5db88c3789d51"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dialdet",required=True,type=Path,help="Local DIAL-Det checkout at the pinned revision")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--images",type=int,default=12)
    args=p.parse_args()
    repo=args.dialdet.resolve()
    out=args.output.resolve()
    if args.images<1 or args.images>2370:
        p.error("images must be 1..2370")
    if out.exists():
        p.error("use a new output directory")
    actual=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if actual!=PIN:
        p.error("checkout must be "+PIN)
    if subprocess.check_output(["git","-C",str(repo),"status","--porcelain"],text=True).strip():
        p.error("checkout must be clean")
    sys.path.insert(0,str(repo))
    spec=importlib.util.spec_from_file_location("dialdet_test_fixture",repo/"tests/test_tables.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from dialdet.diagnostics import diagnose_run
    from dialdet.mechanisms import register_run
    from dialdet.tables import make_tables
    from dialdet.data import atomic_json
    from dialdet.solver import SolverConfig
    out.mkdir(parents=True)
    atomic_json(out/"SYNTHETIC_ONLY.json",{"synthetic_only":True,"not_experimental_evidence":True,"source_commit":PIN,"images":args.images,"note":__doc__})
    rng=np.random.default_rng(20261210)
    study=mod.FakeStudy(out,[mod.crowd_record(rng,f"SYNTHETIC:{i:06d}",int(rng.integers(3,10)),background=int(rng.integers(1,5))) for i in range(args.images)],"crowdhuman")
    doc=json.loads(study.manifest.read_text())
    doc["is_synthetic"]=True
    atomic_json(study.manifest,doc)
    root=out/"runs"
    focal=root/"crowdhuman_r50_fpn_focal"
    budgets=[10,25,50,100,200]
    # The upstream test helper computes allocations; its hard-coded timings are removed.
    for seed in range(1,6):
        base=focal/f"seed{seed}"
        run=study.infer(base/"inference",seed,("dialdet","local","greedy"),budgets,config=SolverConfig())
        pred=run/"predictions.jsonl"
        rows=[json.loads(line) for line in pred.read_text().splitlines()]
        for row in rows:
            row.update(stage_seconds=None,evidence_seconds=None,decode_seconds=None,is_synthetic=True)
        pred.write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
        inf=json.loads((run/"INFERENCE.json").read_text())
        inf["is_synthetic"]=True
        atomic_json(run/"INFERENCE.json",inf)
        register_run(study.manifest,run,base/"registered")
        diagnose_run(base/"registered",base/"diagnostics",budget=100,exact=(seed==1),oracles=(seed==1),corruption=(0,.05,.1,.2,.3) if seed==1 else ())
    study.native(focal/"native")
    # Use the actual table writer, but only the focal synthetic setting.
    cfg=json.loads((repo/"configs/tables.json").read_text())
    cfg["bootstrap"].update(repeats=50,regression_repeats=200)
    cfg_path=out/"SYNTHETIC_table_spec.json"
    atomic_json(cfg_path,cfg)
    make_tables(root,out/"tables",cfg_path,only=["crowdhuman_r50_fpn_focal"])
    result=out/"tables"/"tables.json"
    values=json.loads(result.read_text())
    values.update(synthetic_only=True,not_experimental_evidence=True)
    atomic_json(result,values)
    print("SYNTHETIC fixture generated with actual DIAL-Det code:",out)

if __name__=="__main__":
    main()
