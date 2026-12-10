#!/usr/bin/env python3
"""Compare actual DIAL-Det tables to transcribed manuscript values.
A numerical match is not proof of empirical execution.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

REFERENCE = Path(__file__).with_name("tables_reference.json")
SECTIONS = ("settings","table1","regression","table2","mechanisms","risk","diagnostics","clone","dense_groups")
SEEDS = [1,2,3,4,5]
BUDGETS = {"10","25","50","100","200"}

def load(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def tolerance(path):
    # Printed precision only. Never infer precision from a JSON float's trailing zeros.
    k = path[-1]
    if k in ("images","replicates","n_feasible","n","seeds","p99") and ("images" == k or k in ("replicates","n_feasible","n","seeds")):
        return 0
    if path[:2] == ("diagnostics","certificates"):
        if k in ("true_gap_median","certified_gap_median","realized_misses_mean","uncertified","fallback","p50","p90"):
            return .005
        return .05 if k not in ("uncertified_optimal",) else .5
    if path[:2] == ("diagnostics","identity"):
        return .005 if k.startswith("log_mass_") else .05
    if path[:2] == ("diagnostics","budgets"):
        return .5 if k in ("binding","full","replacement_share","refill") else .005
    if path[:2] == ("diagnostics","workload"):
        if k in ("N_mean","N_p99","overlap_edges_mean","rescue_edges_mean","components_mean","component_size_weighted_median","largest_median","largest_p99","lps_median","lps_p99"):
            return .5
        return .05 if k in ("retained_per_candidate","enumerated_components","split_images","above_soft_target","max") else .5 if k=="enumerated_candidates" else .005
    if path[0]=="risk":
        return .00005 if k=="sample_variance" else .0005
    if k=="r_N":
        return .05
    return .005

def compare(ref, actual, path=(), out=None):
    if out is None:
        out=[]
    if ref is None:
        return out
    if isinstance(ref,dict):
        for k,v in ref.items():
            compare(v,actual.get(k) if isinstance(actual,dict) else None,path+(str(k),),out)
    elif isinstance(ref,list):
        key=next((k for k in ("key","method","name") if ref and all(isinstance(v,dict) and k in v for v in ref)),None)
        if key:
            index={v[key]:v for v in actual if isinstance(v,dict) and key in v} if isinstance(actual,list) else {}
            for v in ref:
                compare(v,index.get(v[key]),path+(str(v[key]),),out)
        else:
            for i,v in enumerate(ref):
                compare(v,actual[i] if isinstance(actual,list) and i<len(actual) else None,path+(str(i),),out)
    else:
        if isinstance(ref,(float,int)) and not isinstance(ref,bool):
            tol=tolerance(path)
            ok=isinstance(actual,(float,int)) and not isinstance(actual,bool) and math.isfinite(actual) and abs(actual-ref)<=tol+1e-10
        else:
            tol=None
            ok=type(actual)==type(ref) and actual==ref
        out.append({"path":".".join(path),"reference":ref,"actual":actual,"tolerance":tol,
                    "status":"unavailable" if actual is None else "within_tolerance" if ok else "different"})
    return out

def integrity(a, ref):
    errors=[]
    if a.get("schema")!="dialdet-table-values-v1" or not a.get("runs") or a.get("reference_only") or a.get("not_experimental_evidence"):
        errors.append("not a genuine pipeline-format tables document")
    settings=a.get("settings") or []
    keys=[r.get("key") for r in settings]
    if len(keys)!=16 or set(keys)!={r["key"] for r in ref["settings"]}:
        errors.append("expected 16 distinct setting keys")
    for r in settings:
        key=r.get("key")
        if r.get("seeds")!=SEEDS:
            errors.append(f"{key}: wrong seed list")
        if set(r.get("budgets",{}))!=BUDGETS:
            errors.append(f"{key}: incomplete budgets")
        for k,b in r.get("budgets",{}).items():
            for field in ("S_seeds","L_seeds"):
                v=b.get(field)
                if not isinstance(v,list) or len(v)!=5 or any(not isinstance(x,(float,int)) or not math.isfinite(x) for x in v):
                    errors.append(f"{key}/{k}: invalid {field}")
                elif not isinstance(b.get(field[0]),(float,int)) or abs(mean(v)-b[field[0]])>1e-7:
                    errors.append(f"{key}/{k}: seed mean mismatch for {field}")
            if all(isinstance(b.get(x),(float,int)) for x in ("S","L","delta")):
                delta=(b["S"]-b["L"])*(-1 if r.get("metric")=="MR-2" else 1)
                if abs(delta-b["delta"])>1e-7:
                    errors.append(f"{key}/{k}: delta mismatch")
            else:
                errors.append(f"{key}/{k}: missing metrics")
            if k in ("10","100"):
                for f in ("half_width","standard_error","p_value","holm_p"):
                    v=b.get(f)
                    if not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 or (f in ("p_value","holm_p") and v>1):
                        errors.append(f"{key}/{k}: invalid {f}")
            if k=="100":
                for f in ("r_S_seeds","r_L_seeds","misses_S_seeds","misses_L_seeds"):
                    if not isinstance(b.get(f),list) or len(b[f])!=5:
                        errors.append(f"{key}/{k}: missing {f}")
    if a.get("table1",{}).get("rows")!=settings:
        errors.append("table1 rows do not equal settings")
    for k in SECTIONS:
        if not a.get(k):
            errors.append("missing section "+k)
    return errors

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables")
    p.add_argument("--reference",default=str(REFERENCE))
    p.add_argument("--output",default="tables_comparison.json")
    args=p.parse_args()
    a,ref=load(args.tables),load(args.reference)
    errors=integrity(a,ref)
    rows=[]
    for section in SECTIONS:
        compare(ref.get(section),a.get(section),(section,),rows)
    # Two paper claims are represented in separate reference fields.
    for method,expected in ref["reported_additional"]["dense_group_b8_matched_percent"].items():
        compare(expected,(a.get("dense_groups") or {}).get("8",{}).get(method,{}).get("matched_share"),("dense_groups","8",method,"matched_share"),rows)
    expected=ref["reported_additional"]["exact_optimum_offline_obtained_percent"]
    compare(expected,((a.get("diagnostics") or {}).get("certificates") or {}).get("offline_exact_solved_share"),("diagnostics","certificates","offline_exact_solved_share"),rows)
    counts={s:sum(r["status"]==s for r in rows) for s in ("within_tolerance","different","unavailable")}
    report={"scope":"published aggregate comparison, not authenticity verification","integrity_errors":errors,"counts":counts,"comparisons":rows}
    Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"integrity_errors":len(errors),**counts}))
    return 2 if errors else 1 if counts["different"] or counts["unavailable"] else 0
if __name__=="__main__":
    raise SystemExit(main())
