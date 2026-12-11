#!/usr/bin/env python3
"""Execute pinned DIAL-Det solver/diagnostics on independent SYNTHETIC inputs.
No real detector, trained encoder, hardware timing, or reported result is reproduced.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

PIN = "3957adbaa14c76ccfc11d37abcc5db88c3789d51"
FOCAL = "crowdhuman_r50_fpn_focal"
BUDGETS = [10,25,50,100,200]
CORRUPTION = (0,.05,.1,.2,.3)
REMOVALS = {"no_rescue":{"beta":.1,"gamma":.05,"use_rescue":False},
            "no_transitivity":{"beta":.1,"gamma":0,"use_rescue":True},
            "no_mass_loss":{"beta":0,"gamma":.05,"use_rescue":True}}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def checkout_state(repo):
    git=lambda *a:subprocess.check_output(["git","-C",str(repo),*a],text=True)
    if git("rev-parse","HEAD").strip()!=PIN:
        return None
    changed=sorted(line[3:] for line in git("status","--porcelain","--untracked-files=no").splitlines() if line.strip())
    if not changed:
        return "pinned"
    overlay=Path(__file__).resolve().parent/"upstream_overlay"
    listed=json.loads((overlay/"MANIFEST.json").read_text())["original_blobs"]
    same=lambda path:(overlay/path).is_file() and (repo/path).is_file() and (overlay/path).read_bytes()==(repo/path).read_bytes()
    if set(changed)<=set(listed) and all(same(path) for path in listed):
        return "overlay"
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dialdet",required=True,type=Path,help="Local DIAL-Det checkout at the pinned revision, clean or with exactly the overlay of this workspace applied")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--images",type=int,default=12)
    args=p.parse_args()
    repo=args.dialdet.resolve()
    out=args.output.resolve()
    if args.images<2 or args.images>2370:
        p.error("images must be 2..2370")
    if out.exists():
        p.error("use a new output directory")
    state=checkout_state(repo)
    if state is None:
        p.error("checkout must be "+PIN+", clean or with exactly the overlay of this workspace applied")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(repo))
    spec=importlib.util.spec_from_file_location("dialdet_test_fixture",repo/"tests/test_tables.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from dialdet.diagnostics import diagnose_run
    from dialdet.mechanisms import register_run
    from dialdet.tables import make_tables
    from dialdet.data import atomic_json
    from dialdet.solver import SolverConfig
    quiet=lambda *a,**k:None
    out.mkdir(parents=True)
    atomic_json(out/"SYNTHETIC_ONLY.json",{"synthetic_only":True,"not_experimental_evidence":True,"source_commit":PIN,"source_state":state,"images":args.images,"note":__doc__,
                "layout":"Folders and run files follow tables/dialdet_tables_arrhenius.sh. Evidence comes from the upstream test helper, not from an encoder.",
                "stubs":"training_summary.json and calibrated.pt are labelled stand-ins so that the run-file checks can be rehearsed; no model exists.",
                "removals":"The three removal runs reuse the synthetic evidence generator with other seeds; they exercise layout and modes only.",
                "no_price":"The rho = 0 run decodes the evidence of the full model of seed 1 again, as the job does. Its diagnostics are written in both source states; the pinned job itself does not write them.",
                "timing":"All timing fields are null."})
    rng=np.random.default_rng(20261210)
    study=mod.FakeStudy(out,[mod.crowd_record(rng,f"SYNTHETIC:{i:06d}",int(rng.integers(3,10)),background=int(rng.integers(1,5))) for i in range(args.images)],"crowdhuman")
    doc=json.loads(study.manifest.read_text())
    doc["is_synthetic"]=True
    atomic_json(study.manifest,doc)
    manifest_sha=digest(study.manifest)

    def training(run,seed,settings,label):
        folder=run/"training"
        folder.mkdir(parents=True)
        checkpoint=folder/"calibrated.pt"
        checkpoint.write_text(f"SYNTHETIC STUB, no model: {label}, seed {seed}\n")
        atomic_json(folder/"training_summary.json",{"synthetic_stub":True,"checkpoint":str(checkpoint.resolve()),
                    "training_config":{"seed":seed,"beta":settings["beta"],"gamma":settings["gamma"]},
                    "model_config":{"use_rescue":settings["use_rescue"]}})
        return checkpoint

    def inference(directory,evidence_seed,methods,budgets,checkpoint,precision,config=None):
        run=study.infer(directory,evidence_seed,methods,budgets,config=config or SolverConfig())
        pred=run/"predictions.jsonl"
        rows=[json.loads(line) for line in pred.read_text().splitlines()]
        for row in rows:
            row.update(stage_seconds=None,evidence_seconds=None,decode_seconds=None,is_synthetic=True)
        pred.write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
        inf=json.loads((run/"INFERENCE.json").read_text())
        inf.update(is_synthetic=True,images=args.images,budgets=list(budgets),role="audit",precision=precision,
                   manifest_sha256=manifest_sha,checkpoint_sha256=digest(checkpoint))
        atomic_json(run/"INFERENCE.json",inf)
        return run

    def diagnose(base,**options):
        diagnose_run(base/"registered"/"RUN.json",base/"diagnostics",budget=100,log=quiet,**options)

    root=out/"runs"
    full={"beta":.1,"gamma":.05,"use_rescue":True}
    deployed=None
    for seed in range(1,6):
        base=root/FOCAL/f"seed{seed}"
        checkpoint=training(base/"run",seed,full,"full model")
        deployed=deployed or checkpoint
        run=inference(base/"run"/"inference",seed,("dialdet","local","greedy"),BUDGETS,checkpoint,"fp32")
        register_run(study.manifest,run,base/"registered")
        diagnose(base,exact=seed==1,oracles=seed==1,corruption=CORRUPTION if seed==1 else ())
    for number,(variant,settings) in enumerate(REMOVALS.items()):
        base=root/"mechanisms"/variant/"seed1"
        checkpoint=training(base/"run",1,settings,variant)
        run=inference(base/"run"/"inference",101+10*number,("dialdet","local","greedy"),[100],checkpoint,"fp32")
        register_run(study.manifest,run,base/"registered")
        diagnose(base,corruption=CORRUPTION if variant=="no_transitivity" else ())
    base=root/"mechanisms"/"no_price"/"seed1"
    priceless=SolverConfig(rho=0)
    atomic_json(base/"solver.json",{"solver":{key:value for key,value in priceless.__dict__.items() if value is not None}})
    run=inference(base/"inference",1,("dialdet","greedy"),[100],deployed,"fp32",priceless)
    register_run(study.manifest,run,base/"registered")
    diagnose(base)
    base=root/"timing"/FOCAL
    run=inference(base/"inference",1,("dialdet",),[100],deployed,"fp16")
    register_run(study.manifest,run,base/"registered")
    diagnose(base)
    study.native(root/FOCAL/"native")
    cfg=json.loads((repo/"configs/tables.json").read_text())
    cfg["bootstrap"].update(repeats=50,regression_repeats=200)
    cfg_path=out/"SYNTHETIC_table_spec.json"
    atomic_json(cfg_path,cfg)
    make_tables(root,out/"tables",cfg_path,only=[FOCAL],log=quiet)
    result=out/"tables"/"tables.json"
    values=json.loads(result.read_text())
    values.update(synthetic_only=True,not_experimental_evidence=True)
    atomic_json(result,values)
    print(f"SYNTHETIC fixture generated with actual DIAL-Det code ({state} source):",out)

if __name__=="__main__":
    main()
