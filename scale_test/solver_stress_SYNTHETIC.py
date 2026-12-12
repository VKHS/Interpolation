#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

DESCRIPTION=("Run the allocation solver of a DIAL-Det checkout on SYNTHETIC evidence of the paper's size: about 312 candidates per image, at most 500, "
             "many small components and a few large ones. It records status, bounds, components, splits and time for every image, and the offline "
             "optimum with its kind of proof for the first images whose bounds differ. For every image it keeps the evidence arrays in evidence/ and the "
             "complete certificate of the solver in certificates/. The evidence is drawn at random; nothing here is evidence about the method.")
PROFILES={"paper":{"candidates":"gamma with mean 312, clipped to 20..500","component_sizes":"70% single, 25% of 2 to 6, 4.92% of 7 to 30, 0.08% of 31 to 200",
                   "split_images":"one component of 257 to 400 candidates in 1% of the images","people":"one per 3.5 candidates of a component",
                   "affinity":"Beta(9,1.5) within a person; between people of a component Beta(2,5) on min(35%, 6/size) of the pairs, else 0","budget":100},
          "hard":{"candidates":"500 in every image, the candidate limit","component_sizes":"45% single, 35% of 2 to 6, 19.5% of 7 to 30, 0.5% of 31 to 120",
                  "split_images":"one component of 257 to 400 candidates in every tenth image","people":"one per 3.5 candidates of a component",
                  "affinity":"Beta(9,1.5) within a person, but Beta(2,5) on 20% of those pairs (a fragmented person); between people of a component "
                             "Beta(2,5) on min(35%, 8/size) of the pairs, and Beta(5,2) on a twentieth of those (a strong false link), else 0",
                  "not_finite":"one quality value is NaN in 5% of the images, which the solver answers with its local rule","budget":100}}
SHAPES={"paper":{"split":.01,"cuts":(.70,.95,.9992),"large":201},"hard":{"split":.1,"cuts":(.45,.80,.995),"large":121}}

def component_sizes(rng,total,shape):
    sizes=[]
    first,second,third=shape["cuts"]
    if rng.random()<shape["split"]:
        sizes.append(int(rng.integers(257,401)))
    while sum(sizes)<total:
        u=rng.random()
        size=1 if u<first else int(rng.integers(2,7)) if u<second else int(rng.integers(7,31)) if u<third else int(rng.integers(31,shape["large"]))
        sizes.append(min(size,total-sum(sizes)))
    return sizes

def evidence(rng,profile="paper"):
    hard=profile=="hard"
    total=500 if hard else int(np.clip(round(rng.gamma(4.,78.)),20,500))
    sizes=component_sizes(rng,total,SHAPES[profile])
    n=sum(sizes)
    q,r=np.zeros(n),np.zeros((n,n))
    start=0
    for size in sizes:
        people=max(1,round(size/3.5))
        owner=rng.integers(0,people,size)
        best=rng.uniform(.6,.95,people)
        first=np.zeros(size,dtype=bool)
        for person in range(people):
            members=np.flatnonzero(owner==person)
            if len(members):
                first[members[0]]=True
        values=np.where(first,best[owner],best[owner]*rng.uniform(.5,.95,size))
        if size==1 and rng.random()<.5:
            values=rng.uniform(.02,.4,1)
        same=owner[:,None]==owner[None,:]
        block=np.where(same,rng.beta(9,1.5,(size,size)),np.where(rng.random((size,size))<min(.35,(8 if hard else 6)/size),rng.beta(2,5,(size,size)),0.))
        if hard:
            block=np.where(same&(rng.random((size,size))<.2),rng.beta(2,5,(size,size)),block)
            block=np.where(~same&(block>0)&(rng.random((size,size))<.05),rng.beta(5,2,(size,size)),block)
        block=np.triu(block,1)
        r[start:start+size,start:start+size]=block+block.T
        q[start:start+size]=values
        start+=size
    np.fill_diagonal(r,1.)
    order=rng.permutation(n)
    q,r=q[order],r[np.ix_(order,order)]
    if hard and rng.random()<.05:
        q[int(rng.integers(0,n))]=np.nan
    return q,r

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def quantiles(values,points):
    return [None if not len(values) else float(np.quantile(values,point)) for point in points]

def summarise(rows,stopped,extra,profile):
    certificates=[row["certificate"] for row in rows if "certificate" in row]
    offline=[row for row in rows if "offline_seconds" in row]
    count=lambda key,value:sum(certificate.get(key)==value for certificate in certificates)
    times=[row["allocate_seconds"] for row in rows]
    spent=lambda key:dict(zip(("mean","p50","p99","maximum"),[float(np.mean([row[key] for row in rows]))]+quantiles([row[key] for row in rows],(.5,.99,1.)))) if all(key in row for row in rows) else None
    return {"synthetic_only":True,"not_experimental_evidence":True,"note":DESCRIPTION,"profile_name":profile,"profile":PROFILES[profile],"images":len(rows),**extra,
            "candidates":{"mean":float(np.mean([row["N"] for row in rows])),"p99":quantiles([row["N"] for row in rows],(.99,))[0],"maximum":max(row["N"] for row in rows)},
            "pairs_above_theta_per_candidate":{"mean":float(np.mean([row["pairs_above_theta"]/row["N"] for row in rows])),"maximum":max(row["pairs_above_theta"]/row["N"] for row in rows)} if all("pairs_above_theta" in row for row in rows) else None,
            "components":{"mean_per_image":float(np.mean([row["components"] for row in rows])),
                          "largest_median":quantiles([row["largest_component"] for row in rows],(.5,))[0],
                          "largest_p99":quantiles([row["largest_component"] for row in rows],(.99,))[0],
                          "enumerated_share":sum(row["enumerated_components"] for row in rows)/max(1,sum(row["components"] for row in rows))},
            "status":{name:sum(row["status"]==name for row in rows) for name in ("rounded_optimum","certified","uncertified","fallback")},
            "split_images":sum(row["split"] for row in rows),
            "fallback_reasons":sorted({row["fallback_reason"] for row in rows if row["fallback_reason"]}),
            "allocate_seconds":dict(zip(("mean","p50","p99","maximum"),[float(np.mean(times))]+quantiles(times,(.5,.99,1.)))),
            "allocate_cpu_seconds":spent("allocate_cpu_seconds"),
            "time_note":"allocate_seconds is elapsed time and includes waiting when the processor is shared; allocate_cpu_seconds is the processor time of the solver process on one thread",
            "offline":{"attempted":len(offline),"solved":sum(row["certificate"].get("offline_milp_solved") is True for row in offline),
                       "seconds":dict(zip(("p50","p90","maximum"),quantiles([row["offline_seconds"] for row in offline],(.5,.9,1.)))),
                       "cpu_seconds":dict(zip(("p50","p90","maximum"),quantiles([row["offline_cpu_seconds"] for row in offline],(.5,.9,1.)))) if all("offline_cpu_seconds" in row for row in offline) else None,
                       "returned_optimal":sum(row["certificate"].get("returned_optimal") is True for row in offline)},
            "optimum_proof":{"integer_bounds":count("optimum_proof","integer_bounds"),"milp_tolerance":count("optimum_proof","milp_tolerance"),
                             "requested_without_proof":sum(certificate.get("exact_requested") is True and certificate.get("optimum_solved") is not True for certificate in certificates),
                             "not_requested":sum(certificate.get("exact_requested") is False for certificate in certificates)},
            "safeguards_that_stopped":stopped,
            "files":{"evidence":sum("evidence_file" in row for row in rows),"certificates":sum("certificate_file" in row for row in rows),
                     "evidence_arrays":"q, r, mass, candidate_ids, budget: what the solver was given","certificates_schema":"the certificate of allocate(), unchanged"}}

def write_summary(folder,summary):
    (folder/"STRESS_SUMMARY.json").write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({key:summary[key] for key in ("images","status","split_images","optimum_proof")}))

def merge(folders,output,profile):
    rows,seen=[],set()
    for folder in folders:
        for line in (folder/"stress_rows.jsonl").read_text().splitlines():
            row=json.loads(line)
            if row["image_id"] in seen:
                raise SystemExit(f"{row['image_id']} occurs twice")
            seen.add(row["image_id"])
            rows.append(row)
    output.mkdir(parents=True)
    for folder in folders:
        for row in (json.loads(line) for line in (folder/"stress_rows.jsonl").read_text().splitlines()):
            for key in ("evidence_file","certificate_file"):
                if key in row:
                    (output/row[key]).parent.mkdir(exist_ok=True)
                    try:
                        os.link(folder/row[key],output/row[key])
                    except OSError:
                        shutil.copyfile(folder/row[key],output/row[key])
    (output/"stress_rows.jsonl").write_text("".join(json.dumps(row,sort_keys=True,allow_nan=False)+"\n" for row in rows))
    stopped=[{"image_id":row["image_id"],"message":row["certificate"]["stopped"]} for row in rows if "stopped" in row.get("certificate",{})]
    parts=[json.loads((folder/"STRESS_SUMMARY.json").read_text()) for folder in folders if (folder/"STRESS_SUMMARY.json").is_file()]
    shared={key:parts[0][key] for key in ("source_commit","source_files_changed","solver","offline_time_limit_seconds","versions") if parts and all(part.get(key)==parts[0][key] for part in parts)}
    write_summary(output,summarise(rows,stopped,{"merged_from":[folder.name for folder in folders],"seeds":sorted({row["image_id"].split(":")[2] for row in rows}),**shared},profile))

def verify(folder,repo,replay):
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(repo))
    from dialdet.certificate import check_certificate
    from dialdet.solver import SolverConfig, allocate
    rows=[json.loads(line) for line in (folder/"stress_rows.jsonl").read_text().splitlines()]
    problems,checked,replayed,lps=[],0,0,[]
    chosen=set(range(len(rows))) if replay>=len(rows) else {round(index*(len(rows)-1)/max(1,replay-1)) for index in range(replay)}
    for index,row in enumerate(rows):
        if digest(folder/row["evidence_file"])!=row["evidence_sha256"]:
            problems.append(f"{row['image_id']}: evidence file differs from its recorded hash")
        certificate=None
        if "certificate_file" in row:
            if digest(folder/row["certificate_file"])!=row["certificate_sha256"]:
                problems.append(f"{row['image_id']}: certificate file differs from its recorded hash")
            certificate=json.loads((folder/row["certificate_file"]).read_text())
            lps.append(sum(entry.get("kind")=="lp_dual" for component in certificate["components"] for entry in component["upper"] if isinstance(entry,dict)))
            result=check_certificate(certificate)
            checked+=1
            if not result["valid"]:
                problems.append(f"{row['image_id']}: the independent checker rejects the certificate: {'; '.join(result['errors'])}")
            if (certificate["status"],int(certificate["lower_grid"]),int(certificate["upper_grid"]),certificate["image_id"])!=(row["status"],row["certificate"]["lower"],row["certificate"]["upper"],row["image_id"]):
                problems.append(f"{row['image_id']}: row and certificate disagree")
        elif row["status"]!="fallback":
            problems.append(f"{row['image_id']}: no certificate")
        if index in chosen:
            with np.load(folder/row["evidence_file"]) as arrays:
                again=allocate(arrays["q"],arrays["r"],int(arrays["budget"]),[int(value) for value in arrays["candidate_ids"]],SolverConfig(),arrays["mass"],image_id=row["image_id"])
            replayed+=1
            same=again["status"]==row["status"] and sorted(int(value) for value in again["selected_ids"])==sorted(row["selected_ids"])
            if certificate and again.get("certificate"):
                same=same and (again["certificate"]["lower_grid"],again["certificate"]["upper_grid"])==(certificate["lower_grid"],certificate["upper_grid"])
            if not same:
                problems.append(f"{row['image_id']}: a new run of the solver on the stored evidence gives another result")
    print(json.dumps({"images":len(rows),"certificates_checked":checked,"images_solved_again":replayed,"problems":len(problems),
                      "lps_per_image":dict(zip(("median","p99","maximum"),quantiles(lps,(.5,.99,1.)))) if lps else None}))
    for problem in problems[:50]:
        print(problem)
    return 1 if problems else 0

def main():
    p=argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("--dialdet",type=Path,help="DIAL-Det checkout whose solver is run")
    p.add_argument("--output",required=True,type=Path,help="new folder for stress_rows.jsonl and STRESS_SUMMARY.json")
    p.add_argument("--merge",nargs="+",type=Path,help="join the rows of these output folders, also of unfinished runs, and summarise them; no solver is run")
    p.add_argument("--profile",choices=sorted(PROFILES),default="paper",help="paper: the size and shape of the paper's workload; hard: every image at the candidate limit, larger and more tangled components, a few images with a value that is not finite")
    p.add_argument("--images",type=int,default=2370)
    p.add_argument("--offline",type=int,default=80,help="number of images with differing bounds whose offline optimum is computed")
    p.add_argument("--offline-seconds",type=float,default=30.,help="time limit of one offline solve")
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--verify",action="store_true",help="check the stored files of --output: hashes, every certificate with the independent checker of the checkout, row against certificate; with --replay also solve again")
    p.add_argument("--replay",type=int,default=0,help="with --verify: solve this many evenly spaced images again from their stored evidence and compare")
    args=p.parse_args()
    if args.verify:
        if not args.dialdet or not (args.output/"stress_rows.jsonl").is_file():
            p.error("--verify needs --dialdet and the folder of a finished or merged run as --output")
        return verify(args.output,args.dialdet.resolve(),args.replay)
    if args.output.exists():
        p.error("--output must be a new folder")
    if args.merge:
        merge(args.merge,args.output,args.profile)
        return 0
    if not args.dialdet:
        p.error("--dialdet is needed to run the solver")
    repo=args.dialdet.resolve()
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(repo))
    from dialdet.diagnostics import certificate_statistics
    from dialdet.objective import build_objective
    from dialdet.solver import SolverConfig, allocate
    args.output.mkdir(parents=True)
    (args.output/"evidence").mkdir()
    (args.output/"certificates").mkdir()
    config,budget=SolverConfig(),PROFILES[args.profile]["budget"]
    label=str(args.seed) if args.profile=="paper" else f"{args.profile}-{args.seed}"
    rng=np.random.default_rng([20261211,args.seed])
    rows,attempts,stopped=[],0,[]
    began=time.perf_counter()
    with (args.output/"stress_rows.jsonl").open("w") as stream:
        for number in range(args.images):
            q,r=evidence(rng,args.profile)
            mass=np.power(r,config.p).sum(axis=0)
            started,used=time.perf_counter(),time.process_time()
            result=allocate(q,r,budget,list(range(len(q))),config,mass,image_id=f"SYNTHETIC:stress:{label}:{number:05d}")
            seconds,cpu=time.perf_counter()-started,time.process_time()-used
            certificate=result.get("certificate")
            name=f"{label}_{number:05d}"
            np.savez_compressed(args.output/"evidence"/f"{name}.npz",q=q,r=r,mass=mass,candidate_ids=np.arange(len(q)),budget=np.asarray(budget))
            members=[len(component["members"]) for component in certificate["components"]] if certificate else []
            row={"image_id":f"SYNTHETIC:stress:{label}:{number:05d}","synthetic":True,"N":len(q),"pairs_above_theta":int(np.count_nonzero(np.triu(r,1)>config.theta)),"K":budget,"status":result["status"],"selected":len(result["selected"]),
                 "allocate_seconds":seconds,"allocate_cpu_seconds":cpu,"components":len(members),"largest_component":max(members,default=0),
                 "enumerated_components":sum(component["method"]=="enumeration" for component in certificate["components"]) if certificate else 0,
                 "split":bool(certificate and certificate["coefficient_cut_pairs"]),"fallback_reason":result.get("fallback_reason"),
                 "selected_ids":[int(value) for value in result["selected_ids"]],
                 "evidence_file":f"evidence/{name}.npz","evidence_sha256":digest(args.output/"evidence"/f"{name}.npz")}
            if certificate:
                (args.output/"certificates"/f"{name}.json").write_text(json.dumps(certificate,sort_keys=True,allow_nan=False)+"\n")
                row["certificate_file"],row["certificate_sha256"]=f"certificates/{name}.json",digest(args.output/"certificates"/f"{name}.json")
                differ=certificate["upper_grid"]!=certificate["lower_grid"]
                exact=not differ or attempts<args.offline
                started,used=time.perf_counter(),time.process_time()
                try:
                    row["certificate"]=certificate_statistics(certificate,result["selected"],build_objective(q,r,config,None),budget,exact,args.offline_seconds)
                except (ValueError,ArithmeticError) as error:
                    row["certificate"]={"status":certificate["status"],"lower":int(certificate["lower_grid"]),"upper":int(certificate["upper_grid"]),"stopped":str(error)}
                    stopped.append({"image_id":row["image_id"],"message":str(error)})
                if differ and exact:
                    attempts+=1
                    row["offline_seconds"],row["offline_cpu_seconds"]=time.perf_counter()-started,time.process_time()-used
            stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
            stream.flush()
            rows.append(row)
            if (number+1)%50==0 or number+1==args.images:
                print(f"[STRESS] {number+1}/{args.images} images, {time.perf_counter()-began:.0f} s, {attempts} offline solves",flush=True)
    git=lambda *a:subprocess.run(["git","-C",str(repo),*a],capture_output=True,text=True).stdout.strip()
    write_summary(args.output,summarise(rows,stopped,{"seed":args.seed,"source_commit":git("rev-parse","HEAD"),
                  "source_files_changed":len(git("status","--porcelain","--untracked-files=no").splitlines()),
                  "solver":{key:value for key,value in config.__dict__.items()},"offline_time_limit_seconds":args.offline_seconds,
                  "versions":{"python":sys.version.split()[0],"numpy":np.__version__,"scipy":__import__("scipy").__version__},
                  "total_seconds":time.perf_counter()-began},args.profile))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
