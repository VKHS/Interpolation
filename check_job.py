#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
DIAGNOSTICS=HERE/"diagnostics_reference_bundle"/"check_diagnostics.py"
TABLES=HERE/"check_tables.py"
FOCAL="crowdhuman_r50_fpn_focal"
SEEDS=(1,2,3,4,5)
REMOVALS=("no_rescue","no_transitivity","no_mass_loss")
MEANING={0:"every tested comparison agrees",1:"rows and files in order; a printed value differs or cannot be computed",2:"invalid or incomplete"}
SHOWN=5

def cases(runs):
    seed=lambda number:runs/FOCAL/f"seed{number}"/"diagnostics"/"diagnostics.jsonl"
    removal=lambda name:runs/"mechanisms"/name/"seed1"/"diagnostics"/"diagnostics.jsonl"
    listed=[("full",[seed(1)],[]),("budgets",[seed(number) for number in SEEDS],[]),("timing",[runs/"timing"/FOCAL/"diagnostics"/"diagnostics.jsonl"],[])]
    listed+=[(name,[removal(name)],[]) for name in REMOVALS]
    return listed+[("no_price",[removal("no_price")],["--paired",str(seed(1))])]

def document(path):
    try:
        value=json.loads(Path(path).read_text())
    except (OSError,ValueError):
        return {}
    return value if isinstance(value,dict) else {}

def distinct(items):
    return list(dict.fromkeys(items))

def measured(value):
    return ", not in the run" if value is None else f", measured {value}"

def diagnostics_findings(report):
    checks=[entry for entry in (report.get("input_checks") or {}).values() if isinstance(entry,dict)]
    rows=[text for entry in checks for text in entry.get("issues_first_100") or []]
    files=distinct(report.get("provenance_issues") or [])
    computed=report.get("aggregate_issues") or []
    invalid=[("rows",rows,sum(entry.get("issue_count") or 0 for entry in checks)),("run files",files,len(files)),("aggregates",computed,len(computed))]
    if not rows and not files and not computed and report.get("population_count_and_shape_complete") is False:
        invalid.append(("rows",["the population is incomplete"],1))
    values={}
    for section,entries in (report.get("comparison") or {}).items():
        for name,entry in entries.items():
            if entry.get("status")!="within_display_rounding":
                values.setdefault(entry.get("status"),[]).append(f"{section}.{name}: printed {entry.get('reported')}"+measured(entry.get("actual")))
    return invalid,[(kind,texts,len(texts)) for kind,texts in values.items()]

def tables_findings(report):
    errors=report.get("integrity_errors") or []
    values={}
    for entry in report.get("comparisons") or []:
        if entry.get("status")!="within_tolerance":
            values.setdefault(entry.get("status"),[]).append(f"{entry.get('path')}: printed {entry.get('reference')}"+measured(entry.get("actual")))
    return [("tables",errors,len(errors))],[(kind,texts,len(texts)) for kind,texts in values.items()]

def show(name,code,found,log,meaning=MEANING):
    log(f"{name:<16} exit {code}   {meaning[code]}")
    invalid,values=found
    for kind,texts,total in (invalid if code==2 else values):
        for text in texts[:SHOWN]:
            log(f"    {kind}: {text}")
        if total>min(len(texts),SHOWN):
            log(f"    {kind}: {total-min(len(texts),SHOWN)} more in the report")

def run(command,report,findings):
    report.unlink(missing_ok=True)
    done=subprocess.run(command,capture_output=True,text=True)
    code=done.returncode
    found=findings(document(report))
    last=((done.stderr or done.stdout).strip().splitlines() or ["no output"])[-1]
    if code not in MEANING:
        code,found=2,([("checker",[f"stopped with exit code {done.returncode}: {last}"],1)],[])
    elif code==2 and not any(texts for _,texts,_ in found[0]):
        found=([("checker",[last],1)],[])
    return code,found

def main(argv=None,log=print):
    p=argparse.ArgumentParser(description="Run every check of this workspace on one job folder: the seven diagnostics modes and the tables.")
    p.add_argument("job",type=Path,help="folder that holds runs/ and tables/tables.json, as left by tables/dialdet_tables_arrhenius.sh")
    p.add_argument("--tables",type=Path,help="tables.json, if it is not at JOB/tables/tables.json")
    p.add_argument("--reports",type=Path,default=Path("validation_reports"),help="folder for the eight report files")
    p.add_argument("--path-map",action="append",default=[],metavar="OLD=NEW",help="for a job folder moved to another root; may be repeated")
    p.add_argument("--rehearsal",action="store_true",help="for a synthetic tree made by run_SYNTHETIC_fixture.py or run_SYNTHETIC_replica.py; never evidence")
    args=p.parse_args(argv)
    runs=args.job/"runs"
    tables=args.tables or args.job/"tables"/"tables.json"
    try:
        args.reports.mkdir(parents=True,exist_ok=True)
    except OSError as e:
        p.error(f"the reports folder cannot be made: {e}")
    extra=["--rehearsal"] if args.rehearsal else []
    meaning={**MEANING,0:"form, rows and run files are consistent"} if args.rehearsal else MEANING
    maps=[item for value in args.path_map for item in ("--path-map",value)]
    codes=[]
    for name,files,options in cases(runs):
        report=args.reports/f"diagnostics_{name}.json"
        if name=="no_price" and not files[0].is_file():
            report.unlink(missing_ok=True)
            code,found=1,([],[("unavailable",["the job wrote no diagnostics of the rho = 0 run, so the price value cannot be compared"],1)])
        else:
            code,found=run([sys.executable,"-B",str(DIAGNOSTICS),*map(str,files),"--mode",name,*options,"--output",str(report),*maps,*extra],report,diagnostics_findings)
        show(name,code,found,log,meaning)
        codes.append(code)
    report=args.reports/"tables_comparison.json"
    complete=["--complete"] if args.rehearsal and (args.job/"exports.list").is_file() else []
    code,found=run([sys.executable,"-B",str(TABLES),str(tables),"--output",str(report),*extra,*complete],report,tables_findings)
    show("tables",code,found,log,meaning)
    codes.append(code)
    log(f"reports: {args.reports}")
    log(f"exit code {max(codes)}: {meaning[max(codes)]}"+(" (rehearsal on synthetic data, never evidence)" if args.rehearsal else ""))
    return max(codes)

if __name__=="__main__":
    raise SystemExit(main())
