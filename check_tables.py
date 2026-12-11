#!/usr/bin/env python3
"""Compare actual DIAL-Det tables to transcribed manuscript values.
A numerical match is not proof of empirical execution.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

REFERENCE = Path(__file__).with_name("tables_reference.json")
SECTIONS = ("settings","table1","regression","table2","mechanisms","risk","diagnostics","clone","dense_groups")
SEEDS = [1,2,3,4,5]
BUDGETS = {"10","25","50","100","200"}
REFERENCE_ONLY = {"estimate_source","selection_source"}
ONE_DECIMAL_BUDGETS = {("100","binding"),("200","binding"),("200","full")}
DERIVED = set()

def derived_paths(ref):
    entries=(ref.get("table2") or {}).get("external") or []
    return {("table2","external",str(e["method"]),"estimate") for e in entries if isinstance(e,dict) and e.get("half_width") is None}

def load(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def tolerance(path):
    # Printed precision only. Never infer precision from a JSON float's trailing zeros.
    k = path[-1]
    if tuple(path) in DERIVED:
        return .015
    if k in ("images","replicates","n_feasible","n","seeds","p99") and ("images" == k or k in ("replicates","n_feasible","n","seeds")):
        return 0
    if k in ("hp_images","family_size","holm_survivors"):
        return 0
    if k == "native_total_misses_thousands":
        return .05
    if path[:2] == ("diagnostics","certificates"):
        if k in ("true_gap_median","certified_gap_median","realized_misses_mean","uncertified","fallback","p50","p90"):
            return .005
        return .05 if k not in ("uncertified_optimal",) else .5
    if path[:2] == ("diagnostics","identity"):
        return .005 if k.startswith("log_mass_") else .05
    if path[:2] == ("diagnostics","budgets"):
        if tuple(path[2:4]) in ONE_DECIMAL_BUDGETS:
            return .05
        return .5 if k in ("binding","full","replacement_share","refill") else .005
    if path[:2] == ("diagnostics","workload"):
        if k in ("N_mean","N_p99","overlap_edges_mean","rescue_edges_mean","components_mean","component_size_weighted_median","largest_median","largest_p99","lps_median","lps_p99"):
            return .5
        return .05 if k in ("retained_per_candidate","enumerated_components","split_images","above_soft_target","max") else .5 if k=="enumerated_candidates" else .005
    if path[0]=="risk":
        return .00005 if k=="sample_variance" else .0005
    if path[0]=="dense_groups":
        return .5
    if "r_N" in path:
        return .05
    return .005

def compare(ref, actual, path=(), out=None):
    if out is None:
        out=[]
    if ref is None:
        return out
    if isinstance(ref,dict):
        for k,v in ref.items():
            if k in REFERENCE_ONLY:
                continue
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

def marked_beside(path):
    try:
        value=json.loads(Path(path).with_name("SYNTHETIC_ONLY.json").read_text())
    except (OSError,ValueError):
        return False
    return isinstance(value,dict) and value.get("synthetic_only") is True

def integrity(a, ref, rehearsal=False, complete=False, beside=False):
    errors=[]
    whole=complete or not rehearsal
    pipeline=a.get("schema")=="dialdet-table-values-v1" and bool(a.get("runs")) and not a.get("reference_only")
    synthetic=bool(a.get("synthetic_only") or a.get("not_experimental_evidence") or a.get("is_synthetic") is True or beside)
    if rehearsal:
        if not pipeline or not synthetic:
            errors.append("rehearsal needs a pipeline-format tables document marked synthetic")
    elif not pipeline or synthetic:
        errors.append("not a genuine pipeline-format tables document")
    settings=a.get("settings") or []
    keys=[r.get("key") for r in settings]
    known={r["key"] for r in ref["settings"]}
    if not whole:
        if not keys or len(set(keys))!=len(keys) or not set(keys)<=known:
            errors.append("rehearsal needs known, distinct setting keys")
    elif len(keys)!=16 or set(keys)!=known:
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
                untested=rehearsal and b.get("standard_error")==0
                for f in ("half_width","standard_error","p_value","holm_p"):
                    v=b.get(f)
                    if untested and v is None and f in ("p_value","holm_p"):
                        continue
                    if not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 or (f in ("p_value","holm_p") and v>1):
                        errors.append(f"{key}/{k}: invalid {f}")
            if k=="100":
                for f in ("r_S_seeds","r_L_seeds","misses_S_seeds","misses_L_seeds"):
                    if not isinstance(b.get(f),list) or len(b[f])!=5:
                        errors.append(f"{key}/{k}: missing {f}")
    if a.get("table1",{}).get("rows")!=settings:
        errors.append("table1 rows do not equal settings")
    if whole:
        for k in SECTIONS:
            if not a.get(k):
                errors.append("missing section "+k)
    return errors

def seed_deltas(row, budget):
    b=((row or {}).get("budgets") or {}).get(budget) or {}
    s,l=b.get("S_seeds"),b.get("L_seeds")
    if not isinstance(s,list) or not isinstance(l,list) or not s or len(s)!=len(l):
        return None
    if any(not isinstance(v,(float,int)) or isinstance(v,bool) for v in s+l):
        return None
    sign=-1 if (row or {}).get("metric")=="MR-2" else 1
    return [sign*(x-y) for x,y in zip(s,l)]

def number(v):
    return isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)

def native_allocation_misses(row):
    row=row if isinstance(row,dict) else {}
    b=(row.get("budgets") or {}).get("100") or {}
    rate_native=row.get("r_N")
    if not number(rate_native):
        return None
    for rates,counts in (("r_S_seeds","misses_S_seeds"),("r_L_seeds","misses_L_seeds")):
        pairs=zip(b.get(rates),b.get(counts)) if isinstance(b.get(rates),list) and isinstance(b.get(counts),list) else ()
        for rate,count in pairs:
            if number(rate) and number(count) and rate>0 and count>0:
                return rate_native*count/rate
    return None

def additional(ref, a, rows):
    extra=ref["reported_additional"]
    used=set()
    def take(name):
        used.add(name)
        return extra[name]
    diagnostics=a.get("diagnostics") or {}
    for method,expected in take("dense_group_b8_matched_percent").items():
        compare(expected,(((a.get("dense_groups") or {}).get("8") or {}).get(method) or {}).get("matched_share"),("dense_groups","8",method,"matched_share"),rows)
    compare(take("exact_optimum_offline_obtained_percent"),(diagnostics.get("certificates") or {}).get("offline_exact_solved_share"),("diagnostics","certificates","offline_exact_solved_share"),rows)
    contrasts=(a.get("mechanisms") or {}).get("contrasts")
    tested=[c for c in contrasts if isinstance(c,dict) and c.get("test")] if isinstance(contrasts,list) else []
    compare(take("mechanism_holm_survivors_count"),sum(bool(c.get("survives_holm")) for c in tested) if tested else None,("mechanisms","holm_survivors"),rows)
    family=(a.get("risk") or {}).get("family")
    compare(take("risk_configurations_count"),len(family) if isinstance(family,list) else None,("risk","family_size"),rows)
    oracle=diagnostics.get("oracle_misses") or {}
    def thousands(first,second=None):
        if not number(oracle.get(first)) or (second is not None and not number(oracle.get(second))):
            return None
        return (oracle[first]-(oracle[second] if second is not None else 0))/1000
    recovered={"learned_shortfall":thousands("learned"),"quality_recovered":thousands("learned","quality"),
               "identity_support_recovered":thousands("learned","identity_support"),"identity_recovered":thousands("learned","identity"),
               "both_recovered":thousands("learned","both"),"additional_exact_recovered":thousands("both","both_exact")}
    for name,expected in take("oracle_rounded_thousands_of_misses").items():
        compare(expected,recovered.get(name),("diagnostics","oracle_misses_thousands",name),rows)
    corruption=diagnostics.get("corruption_misses") or {}
    def rise(label,kind):
        counts=corruption.get(label) or {}
        low,high=counts.get(kind+"@0"),counts.get(kind+"@0.3")
        return (high-low)/1000 if number(low) and number(high) else None
    extra_misses={"true_links_removed":rise("deployed","fragmentation"),"false_links_added":rise("deployed","bridging"),
                  "false_links_added_no_transitivity":rise("gamma_zero","bridging")}
    for name,expected in take("corruption_30_percent_rounded_thousands_extra_misses").items():
        compare(expected,extra_misses.get(name),("diagnostics","corruption_extra_misses_thousands",name),rows)
    focal=ref["regression"]["leave_out"]["setting"]
    row=next((r for r in a.get("settings") or [] if isinstance(r,dict) and r.get("key")==focal),None)
    counted=(row or {}).get("native_miss_decomposition") or {}
    native=counted.get("allocation_shortfall") if number(counted.get("allocation_shortfall")) else native_allocation_misses(row)
    compare(take("native_focal_allocation_shortfall_thousands"),None if native is None else native/1000,("settings",focal,"native_allocation_misses_thousands"),rows)
    total=counted.get("total_diagnostic_misses")
    compare(take("native_focal_total_misses_thousands"),total/1000 if number(total) else None,("settings",focal,"native_total_misses_thousands"),rows)
    price=(diagnostics.get("price_unmatched") or {}).get("difference_per_image")
    compare(take("price_removal_unmatched_outputs_difference_per_image"),price if number(price) else None,("diagnostics","price_unmatched","difference_per_image"),rows)
    reported=take("focal_seed_deltas")
    base=("settings",focal,"budgets")
    series={}
    for label,budget in (("K100","100"),("K10","10")):
        series[budget]=seed_deltas(row,budget)
        for i,expected in enumerate(reported[label]):
            compare(expected,series[budget][i] if series[budget] and i<len(series[budget]) else None,base+(budget,"seed_delta",str(i)),rows)
    primary=((row or {}).get("budgets") or {}).get("100") or {}
    spreads={"L100":primary.get("L_seeds"),"S100":primary.get("S_seeds"),"delta100":series["100"],"delta10":series["10"]}
    for name,expected in reported["reported_sd"].items():
        values=spreads.get(name)
        usable=isinstance(values,list) and len(values)>1 and all(isinstance(v,(float,int)) and not isinstance(v,bool) for v in values)
        compare(expected,stdev(values) if usable else None,base+("seed_sd",name),rows)
    unruled=sorted(set(extra)-used)
    if unruled:
        raise LookupError("reference entries without a comparison rule: "+", ".join(unruled))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables")
    p.add_argument("--reference",default=str(REFERENCE))
    p.add_argument("--output",default="tables_comparison.json")
    p.add_argument("--rehearsal",action="store_true",help="Form checks on a tables file marked synthetic (is_synthetic or synthetic_only in the file, or SYNTHETIC_ONLY.json beside it); no comparison with reported values; never evidence")
    p.add_argument("--complete",action="store_true",help="With --rehearsal: also require all sixteen settings and every section")
    args=p.parse_args()
    if args.complete and not args.rehearsal:
        p.error("--complete goes with --rehearsal; without --rehearsal the document is always checked completely")
    try:
        ref=load(args.reference)
    except (OSError,ValueError) as e:
        p.error(f"the reference cannot be read: {e}")
    errors,rows,a=[],[],None
    try:
        a=load(args.tables)
    except (OSError,ValueError) as e:
        errors.append(f"the tables file cannot be read: {e}")
    if a is not None and not isinstance(a,dict):
        errors.append("the tables file does not hold a JSON object")
        a=None
    if a is not None:
        try:
            errors+=integrity(a,ref,args.rehearsal,args.complete,marked_beside(args.tables))
            if not args.rehearsal:
                DERIVED.clear()
                DERIVED.update(derived_paths(ref))
                for section in SECTIONS:
                    compare(ref.get(section),a.get(section),(section,),rows)
                additional(ref,a,rows)
        except (AttributeError,LookupError,TypeError,ValueError) as e:
            errors.append(f"malformed tables document: {type(e).__name__}: {e}")
    counts={s:sum(r["status"]==s for r in rows) for s in ("within_tolerance","different","unavailable")}
    scope="rehearsal on synthetic data: form only, never evidence" if args.rehearsal else "published aggregate comparison, not authenticity verification"
    report={"scope":scope,"rehearsal":args.rehearsal,"complete":args.complete or not args.rehearsal,"integrity_errors":errors,"counts":counts,"comparisons":rows}
    summary=json.dumps({"integrity_errors":len(errors),**counts})
    try:
        Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    except (OSError,ValueError) as e:
        print(summary)
        print(f"the report cannot be written: {e}")
        return 2
    print(summary)
    return 2 if errors else 1 if counts["different"] or counts["unavailable"] else 0
if __name__=="__main__":
    raise SystemExit(main())
