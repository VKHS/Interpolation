#!/usr/bin/env python3
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np

from run_SYNTHETIC_fixture import PIN, checkout_state

DESCRIPTION=("Run the DIAL-Det tables job itself on SYNTHETIC candidates, on a CPU, and keep a reading copy of what it writes. "
             "The job script, its commands and the code are those of the checkout. Every candidate, role list and number is synthetic; "
             "nothing is fitted to a reported value, and nothing here is evidence.")
LABEL="SYNTHETIC rehearsal output of run_SYNTHETIC_replica.py. Not a result of the paper."
SEED=20261211
SIZES={"crossfit_half":12,"crossfit_dev":3,"fit":48,"dev":12,"audit":32,"calibration":800}
FIRST=("manifests","settings","native","mechanisms","comparison","risk","timing","diagnostics","clone","dense","tables")
ADAPTATIONS=(("--device cuda","--device cpu","the replica runs without a GPU"),
             ('--crowdhuman-annotations "$CROWDHUMAN_TRAIN_ODGT" --crowdhuman-evaluator "$CROWDHUMAN_EVALUATOR"',"--allow-matching-proxy",
              "synthetic images have no CrowdHuman annotation file, so the development score of the 24 rules is the command's own matching proxy"))
TEXT={".json",".jsonl",".md",".csv",".tex",".dat",".txt",".list",".out",".err",".sh"}
PER_IMAGE={"certificates","evidence","crowdhuman_predictions","records"}
EXAMPLES=("runs/crowdhuman_r50_fpn_focal/seed1","runs/crowdhuman_r50_fpn_focal/native","runs/coco_yolov8n/seed1","runs/coco_yolov8n/native",
          "runs/mechanisms/no_price/seed1","runs/mechanisms/quadratic/seed1",
          "runs/comparison/crowdhuman_r50_fpn_focal/seed1","runs/timing","runs/risk",
          "runs/clone/dialdet/seed1","runs/dense/seed1")
WHOLE=("tables","ledger","manifests")
LIMIT=2*1024*1024

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")

def scene(rng,image_id,dataset,export,native,record_type):
    classes=3 if dataset=="coco" else 1
    label=lambda:int(rng.integers(1,classes+1))
    people=[]
    number=int(image_id.rsplit(":",1)[1])
    every=4 if dataset=="coco" else 2
    if number%every==0:
        x,y,w,h,shared=rng.uniform(40,700),rng.uniform(40,420),rng.uniform(46,56),rng.uniform(104,118),label()
        people+=[(x+3.2*i,y+i,w,h,shared) for i in range(2+(number//every)%7)]
    group=len(people)
    for _ in range(int(rng.integers(2,9))):
        people.append((rng.uniform(20,900),rng.uniform(20,520),rng.uniform(30,70),rng.uniform(70,140),label()))
    boxes,scores,features,labels=[],[],[],[]
    for position,(x,y,w,h,kind) in enumerate(people):
        if position>=group and rng.random()<.05:
            continue
        identity=rng.normal(size=16)
        identity/=np.linalg.norm(identity)
        top=rng.uniform(.55,.98)
        for copy in range(3 if position<group else int(rng.integers(1,4))):
            jitter=rng.normal(0,1.5+1.5*copy,4)
            boxes.append([x+jitter[0],y+jitter[1],x+w+jitter[2],y+h+jitter[3]])
            scores.append(top if copy==0 else top*rng.uniform(.45,.9))
            features.append(identity+rng.normal(0,.08,16))
            labels.append(kind)
    for _ in range(int(rng.integers(1,6))):
        x,y=rng.uniform(0,900),rng.uniform(0,520)
        boxes.append([x,y,x+rng.uniform(25,70),y+rng.uniform(50,130)])
        scores.append(rng.uniform(.05,.35))
        features.append(rng.normal(0,.3,16))
        labels.append(label())
    order=np.argsort(-np.asarray(scores),kind="stable")
    truth=np.asarray([[x,y,x+w,y+h] for x,y,w,h,_ in people])
    return record_type(image_id=image_id,ids=np.arange(len(order)),boxes=np.asarray(boxes)[order],classes=np.asarray(labels)[order],
                       scores=np.asarray(scores)[order],features=np.asarray(features)[order],image_size=(700,1000),gt_boxes=truth,
                       gt_classes=np.asarray([kind for *_,kind in people]),gt_ids=np.arange(len(people)),gt_ignore=np.zeros(len(people),dtype=bool),
                       metadata={"synthetic":True,"dataset":dataset,"exporter":"SYNTHETIC_generator","detector":export,
                                 "purpose":"form rehearsal only, never evidence","native_decoder":native,
                                 "export_contract":{"exporter":"SYNTHETIC_generator","native_decoder":native}})

def role_lists(kind,protocol,sizes):
    name=lambda role,number:f"SYNTHETIC:{protocol}:{role}:{number:04d}"
    if kind=="crossfit":
        half,dev=sizes["crossfit_half"],sizes["crossfit_dev"]
        a=[name("evaluation",i) for i in range(half)]
        b=[name("evaluation",i) for i in range(half,2*half)]
        return {"fold_0/audit":a,"fold_0/train":b[:-dev],"fold_0/dev":b[-dev:],"fold_1/audit":b,"fold_1/train":a[:-dev],"fold_1/dev":a[-dev:]}
    lists={role:[name(role,i) for i in range(sizes[role])] for role in ("fit","dev","audit")}
    if kind=="focal":
        lists["calibration"]=[name("calibration",i) for i in range(sizes["calibration"])]
    return lists

def build_inputs(checkout,root,sizes):
    from dialdet.data import CandidateRecord, save_record
    from dialdet.data_roles import MANIFEST_ROLES, ROLES_SCHEMA, apply_roles
    tables=json.loads((checkout/"configs"/"tables.json").read_text())
    roles=json.loads((checkout/"configs"/"data_roles.json").read_text())
    detectors=json.loads((checkout/"configs"/"detectors.json").read_text())
    sources={entry["setting"]:entry for entry in detectors["settings"]}
    exports={}
    for setting in tables["settings"]:
        source=sources[setting["setting"]]
        exports.setdefault(source["export"],(source["protocol"],roles["protocols"][source["protocol"]]["type"],setting["dataset"]))
    listed,summary={},{}
    for number,(export,(protocol,kind,dataset)) in enumerate(exports.items()):
        if protocol not in listed:
            listed[protocol]=role_lists(kind,protocol,sizes)
            entries={}
            for role,values in listed[protocol].items():
                path=root/"roles"/protocol/f"{role}.txt"
                path.parent.mkdir(parents=True,exist_ok=True)
                data="".join(f"{value}\n" for value in values).encode()
                path.write_bytes(data)
                entries[role]={"file":f"{role}.txt","count":len(values),"sha256":hashlib.sha256(data).hexdigest()}
            write_json(root/"roles"/protocol/"ROLES.json",{"schema":ROLES_SCHEMA,"name":protocol,"type":kind,"title":"SYNTHETIC role lists","lists":entries,
                                                       "manifest_roles":MANIFEST_ROLES[kind],"is_synthetic":True})
        described=detectors["exports"][export]
        native=described.get("native_decoder") or ({"type":"set_nms","iou":.5,"set_divisor":2} if described.get("kind")=="multi_instance"
                                                     else {"type":"topk","max_detections":300})
        rng=np.random.default_rng([SEED,number])
        folder=root/"detectors"/"exports"/export
        entries=[]
        for image_id in sorted({value for values in listed[protocol].values() for value in values}):
            path=save_record(scene(rng,image_id,dataset,export,native,CandidateRecord),folder/"records"/(image_id.replace(":","_")+".npz"))
            entries.append({"image_id":image_id,"path":str(path.relative_to(folder)),"role":"pool","sha256":digest(path)})
        write_json(folder/"manifest.json",{"schema_version":1,"dataset":dataset,"quality_mode":"coco" if dataset=="coco" else "iou50","is_synthetic":True,
                                          "warning":"SYNTHETIC candidates for a form rehearsal; never evidence.","records":entries})
        if kind in ("focal","replicate"):
            apply_roles(root/"roles"/protocol/"ROLES.json",[folder/"manifest.json"],root/"detectors"/"manifests"/protocol)
        summary[export]={"protocol":protocol,"type":kind,"dataset":dataset,"images":len(entries),"native_decoder":native}
    return summary

def adapted_script(checkout):
    text=(checkout/"tables"/"dialdet_tables_arrhenius.sh").read_text()
    changes=[]
    for old,new,reason in ADAPTATIONS:
        count=text.count(old)
        if not count:
            raise SystemExit(f"the job script of the checkout no longer holds: {old}")
        text=text.replace(old,new)
        changes.append({"from":old,"to":new,"occurrences":count,"reason":reason})
    return text,changes

def run_job(work,checkout,stages,options):
    logs=work/"base"/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    env={key:value for key,value in os.environ.items() if not key.startswith(("SLURM_","DIAL_")) and key not in
         ("EXPORTS","SEEDS","BUDGETS","CORRUPTION","RUN_NAME","DEPLOYED_SEED","RISK_PROVENANCE","PYTHONPATH")}
    env.update(DIAL_BASE=str(work/"base"),DIAL_CODE_DIR=str(checkout),DIAL_PYTHON=sys.executable,DETECTORS_RUN=str(work/"inputs"/"detectors"),
               ROLES_DIR=str(work/"inputs"/"roles"),STAGES=" ".join(stages),EPOCHS=str(options.epochs),WARMUP=str(options.warmup),
               TABLE_WORKERS=str(options.workers),PYTHONDONTWRITEBYTECODE="1")
    with (logs/"dialdet_tables_manual.out").open("ab") as out,(logs/"dialdet_tables_manual.err").open("ab") as err:
        return subprocess.run(["bash","-c",'module() { :; }; export -f module; exec bash "$0"',str(work/"job_SYNTHETIC_cpu.sh")],
                              env=env,stdout=out,stderr=err,cwd=work).returncode

def label_texts(folder):
    marked=[]
    for path in sorted(folder.rglob("*")):
        if path.is_file() and ".previous_" not in str(path) and path.suffix in (".md",".tex"):
            first="> "+LABEL+"\n\n" if path.suffix==".md" else "% "+LABEL+"\n"
            text=path.read_text()
            if not text.startswith(first):
                path.write_text(first+text)
                marked.append(str(path.relative_to(folder.parent)))
    return marked

def mark_archives(work,job,marker):
    shutil.copyfile(marker,job/"minimal"/"SYNTHETIC_ONLY.json")
    for archive in sorted((work/"base"/"outputs").glob("*_minimal.zip")):
        with zipfile.ZipFile(archive,"a") as stream:
            if "minimal/SYNTHETIC_ONLY.json" not in stream.namelist():
                stream.write(marker,"minimal/SYNTHETIC_ONLY.json")

def per_image(relative):
    return any(part in PER_IMAGE for part in relative.parts[:-1])

def unmarked(job):
    found=[]
    for path in sorted(job.rglob("*.json")):
        if ".previous_" in str(path) or per_image(path.relative_to(job)) or path.stat().st_size>LIMIT:
            continue
        try:
            value=json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(value,dict) and (value.get("is_synthetic") is False or value.get("synthetic") is False):
            found.append(str(path.relative_to(job)))
    return found

def outline(value,depth=0):
    if isinstance(value,dict):
        if depth>=3 or len(value)>40:
            return f"object of {len(value)} keys"
        return {key:outline(item,depth+1) for key,item in value.items()}
    if isinstance(value,list):
        return f"list of {len(value)}"+(": "+json.dumps(outline(value[0],depth+1)) if value and depth<3 else "")
    return type(value).__name__

def chosen(relative,size,minimal):
    parts,text=relative.parts,relative.as_posix()
    if relative.suffix not in TEXT or size>LIMIT:
        return False
    return len(parts)==1 or parts[0] in WHOLE or text in minimal or any(text.startswith(example+"/") for example in EXAMPLES)

def reading_copy(work,target):
    job=work/"base"/"outputs"/"dialdet_tables"/"tables"
    if target.exists():
        raise SystemExit(f"{target} exists; give a new folder for the reading copy")
    listed=job/"minimal.list"
    minimal=set(listed.read_text().split()) if listed.is_file() else set()
    files,folders,shown=[],{},set()
    for path in sorted(p for p in job.rglob("*") if p.is_file()):
        relative=path.relative_to(job)
        if ".previous_" in str(relative) or relative.parts[0]=="minimal":
            continue
        size=path.stat().st_size
        keep=chosen(relative,size,minimal)
        if per_image(relative):
            folder=folders.setdefault(relative.parent.as_posix()+"/",{"files":0,"bytes":0,"files_in_this_copy":0})
            folder["files"]+=1
            folder["bytes"]+=size
            keep=keep and folder["files_in_this_copy"]<3
            folder["files_in_this_copy"]+=keep
        else:
            files.append({"path":relative.as_posix(),"bytes":size,"in_minimal_zip":relative.as_posix() in minimal,"in_this_copy":keep})
        if keep:
            destination=target/"job"/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,destination)
            shown.add(relative.name)
    for entry in files:
        path=job/entry["path"]
        if not entry["in_this_copy"] and path.suffix==".json" and path.name not in shown and entry["bytes"]<=64*1024*1024:
            shown.add(path.name)
            try:
                entry["outline"]=outline(json.loads(path.read_text()))
            except ValueError:
                pass
    labelled=[name for folder in ("tables","ledger") if (target/"job"/folder).is_dir() for name in label_texts(target/"job"/folder)]
    for name in ("SYNTHETIC_ONLY.json","job_SYNTHETIC_cpu.sh"):
        shutil.copyfile(work/name,target/name)
    for folder,source in (("logs",work/"base"/"logs"),("validation_reports",work/"validation_reports"),("inputs/roles",work/"inputs"/"roles")):
        if source.is_dir():
            shutil.copytree(source,target/folder)
    archives=[{"name":path.name,"bytes":path.stat().st_size} for path in sorted((work/"base"/"outputs").glob("*.zip"))]
    count=len(files)+sum(folder["files"] for folder in folders.values())
    copied=sum(entry["in_this_copy"] for entry in files)+sum(folder["files_in_this_copy"] for folder in folders.values())
    write_json(target/"FILES.json",{"synthetic_only":True,"not_experimental_evidence":True,"job_folder":str(job),"files_of_the_job_folder":count,
                                   "bytes_of_the_job_folder":sum(entry["bytes"] for entry in files)+sum(folder["bytes"] for folder in folders.values()),
                                   "files_in_this_copy":copied,"archives":archives,
                                   "rule":"In this copy: every file of the job's minimal zip, all of tables/, ledger/ and manifests/, and every text file of the example runs "
                                          "named in EXAMPLES of run_SYNTHETIC_replica.py; of each per-image folder the first three files; no file above 2 MB and no binary file. "
                                          "A JSON file whose name appears nowhere in this copy is outlined once. The files named under "
                                          "label_line_added_in_this_copy start with one label line that the job folder does not have; every other file is a plain copy.",
                                   "label_line_added_in_this_copy":labelled,"per_image_folders":folders,"files":files})
    return count

def main():
    p=argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("--dialdet",required=True,type=Path,help="DIAL-Det checkout at the pinned revision, clean or with exactly the overlay of this workspace applied")
    p.add_argument("--work",required=True,type=Path,help="folder of the replica: inputs/, base/ (job outputs and logs) and the adapted job script")
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--audit-images",type=int,default=SIZES["audit"])
    p.add_argument("--calibration-images",type=int,default=SIZES["calibration"])
    p.add_argument("--resume",action="store_true",help="continue in an existing --work folder; the job keeps what is finished")
    p.add_argument("--copy",type=Path,help="after the job, write the reading copy and FILES.json to this new folder")
    p.add_argument("--copy-only",action="store_true",help="write the reading copy of a finished --work folder and do nothing else")
    args=p.parse_args()
    work=args.work.resolve()
    if args.copy_only:
        if not args.copy:
            p.error("--copy-only needs --copy")
        print(f"reading copy: {reading_copy(work,args.copy.resolve())} files of the job folder listed in {args.copy}/FILES.json")
        return 0
    repo=args.dialdet.resolve()
    state=checkout_state(repo)
    if state is None:
        p.error("checkout must be "+PIN+", clean or with exactly the overlay of this workspace applied")
    if importlib.util.find_spec("torch") is None:
        p.error("the job trains its encoders with PyTorch; install torch (the CPU build is enough)")
    if args.audit_images<8 or args.calibration_images<8:
        p.error("at least 8 images per list")
    marker=work/"SYNTHETIC_ONLY.json"
    if work.exists() and not (args.resume and marker.is_file()):
        p.error("use a new --work folder, or --resume for a folder this script made")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(repo))
    sizes={**SIZES,"audit":args.audit_images,"calibration":args.calibration_images}
    text,changes=adapted_script(repo)
    record={"synthetic_only":True,"not_experimental_evidence":True,"note":DESCRIPTION,"source_commit":PIN,"source_state":state,"sizes":sizes,
            "epochs":args.epochs,"generator_seed":SEED,
            "candidates":"Each image holds 2 to 16 boxes of people. Every second image of the person datasets and every fourth COCO image holds one tight group "
                         "of 2 to 8 people with three candidates each. Any other person has one to three candidates, one in twenty of them has none, and each image "
                         "has one to five background candidates. Features are a random direction per person plus noise.",
            "job_script":{"copy":"job_SYNTHETIC_cpu.sh","source":"tables/dialdet_tables_arrhenius.sh","changes":changes,
                          "environment":"module is a shell function that does nothing; DIAL_BASE, DIAL_CODE_DIR, DIAL_PYTHON, DETECTORS_RUN, ROLES_DIR, EPOCHS, WARMUP and TABLE_WORKERS are set"},
            "not_in_the_replica":["a detector, images or annotation files","the official CrowdHuman and COCO evaluators","a GPU and its timing","risk-report (it needs RISK_PROVENANCE)"],
            "marker_files":"This file is copied into the job folder, into its tables/, ledger/ and minimal/ folders and into the minimal zip. No file that the job wrote is changed."}
    if not work.exists():
        work.mkdir(parents=True)
        write_json(marker,record)
        record["inputs"]=build_inputs(repo,work/"inputs",sizes)
        (work/"job_SYNTHETIC_cpu.sh").write_text(text)
    else:
        earlier=json.loads(marker.read_text())
        if (earlier.get("sizes"),earlier.get("epochs"),earlier.get("source_state"))!=(sizes,args.epochs,state):
            p.error("--resume needs the sizes, epochs and source state of the first run")
        record["inputs"]=earlier.get("inputs")
    write_json(marker,record)
    job=work/"base"/"outputs"/"dialdet_tables"/"tables"
    print(f"job folder: {job}")
    print(f"monitor:    tail -f {work/'base'/'logs'/'dialdet_tables_manual.out'}   and   .err",flush=True)
    def stage(names,required=True):
        code=run_job(work,repo,names,args)
        if code:
            lines=(work/"base"/"logs"/"dialdet_tables_manual.err").read_text(errors="replace").strip().splitlines()
            last=lines[-1] if lines else "no message"
            print(f"the job stopped with exit code {code} in: {' '.join(names)}: {last}",flush=True)
            if required:
                raise SystemExit(code)
            record.setdefault("stages_that_stopped",[]).append({"stages":list(names),"exit_code":code,"last_line":last})
        return code
    stage(FIRST)
    stage(["ledger"],required=False)
    record["files_the_code_wrote_with_is_synthetic_false"]=unmarked(job)
    write_json(marker,record)
    for folder in ("","tables","ledger"):
        if (job/folder).is_dir():
            shutil.copyfile(marker,job/folder/"SYNTHETIC_ONLY.json")
    stage(["pack"])
    mark_archives(work,job,marker)
    print(f"finished: {job}")
    print(f"check:    python check_job.py {job} --rehearsal --reports {work/'validation_reports'}")
    if args.copy:
        print(f"reading copy: {reading_copy(work,args.copy.resolve())} files of the job folder listed in {args.copy}/FILES.json")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
