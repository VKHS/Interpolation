#!/usr/bin/env python3
"""Synthetic block-graph scale test; NOT measured detector outputs.
No paper result is a generation target. No real images, neural inference, LP
solver, certificate checker, or latency benchmark are used. Python 3.9+.
"""
import argparse, hashlib, json, math, random
from pathlib import Path
S=1<<30
KS=(10,25,50,100,200)
PLACEHOLDERS=['exchanges.robust','miss_bound.bound','miss_bound.nonvacuous']

def row(rng, shard, i):
    n = 0 if i==0 else 500 if i==1 else rng.randrange(1,501)
    groups=[]; remaining=n
    while remaining:
        m=min(remaining,rng.randint(1,12)); remaining-=m
        q=round(rng.uniform(.20,.99),7); affinity=round(rng.uniform(.94,1.0),7); r=affinity**2
        d=1+(m-1)*r
        a=round((q-.08)*S); self_b=round(.2*q/d*S); other_b=round(.2*q*r/d*S); c=round(1.25*r*q*S)
        values=[0]+[t*a+t*self_b+(m-t)*other_b-t*(t-1)//2*c for t in range(1,m+1)]
        assert values[1]>0 and all(v<values[1] for v in values[2:])
        groups.append((m,q,affinity,values[1],round(abs(math.log(d)-math.log(m)),5)))
    h=len(groups); order=sorted(range(h),key=lambda j:(-groups[j][3],j))
    loc_order=sorted(range(h),key=lambda j:(-groups[j][1],j))
    local_candidates=[j for j in loc_order for _ in range(groups[j][0] if groups[j][2]<.97 else 1)]
    budgets={}
    for k in KS:
        chosen=set(order[:k]); local=local_candidates[:k]; lset=set(local); recovered=len(chosen-lset)
        duplicates=len(local)-len(lset); added=recovered; freed=duplicates
        budgets[str(k)]={'Q':min(k,h),'H':h,'C':len(chosen),'C_local':len(lset),'selected':len(chosen),'full':len(chosen)==k,'binding':h>k,'admissions':recovered if len(local)<k else 0,'replacements':recovered if len(local)==k else 0,'removals':max(0,duplicates-added),'freed':freed,'refilled':min(freed,added)}
    selected=order[:100]; c=len(selected); value=sum(groups[j][3] for j in selected)
    budget=min(100,n); eps=budget+n+math.comb(budget,2)
    same=sum(g[0]*(g[0]-1)//2 for g in groups); multi=sum(g[0]>1 for g in groups)
    return {'image_id':f'SCHEMA_EXAMPLE_SYNTHETIC_{shard:03d}_{i:04d}', 'synthetic':True,'not_experimental_evidence':True,'fixture_kind':'analytical_symmetric_block_graph_not_detector_output','placeholder_fields':PLACEHOLDERS,'synthetic_block_parameters':[list(g[:3]) for g in groups],'K':100,'status':'rounded_optimum','stage_seconds':None,'evidence_seconds':None,'decode_seconds':None,
    'workload':{'N':n,'overlap_edges':same,'rescue_edges':0,'retained_edges':same,'components':h,'component_sizes':[g[0] for g in groups],'largest':max((g[0] for g in groups),default=0),'split':False,'solver_components':h,'enumerated_components':h,'enumerated_candidates':n,'lps':0},
    'identity':{'same_pairs':same,'same_joined':same,'object_recall':[1.0]*multi,'objects_multi':multi,'objects_fragmented':0,'selected':c,'bridging':0,'distinct_support':0,'merges':0,'same_support':same,'splits':0,'log_mass_errors':[g[4] for g in groups for _ in range(g[0])]},'exchanges':{'exchanges':sum(groups[j][0]-1 for j in selected),'robust':0},
    'certificate':{'status':'rounded_optimum','lower':value,'upper':value,'gate_ratio':2*eps/max(2*value+eps,2*S),'optimum':value,'optimum_solved':True,'returned_optimal':True,'true_gap_ratio':0.0},'miss_bound':{'bound':c,'Q':c,'C':c,'nonvacuous':False},'budgets':budgets}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-mb',type=float,default=300);p.add_argument('--rows-per-shard',type=int,default=2370);p.add_argument('--seed',type=int,default=81927);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed); total=0; shard=0; files=[]
    while total<a.target_mb*1_000_000:
        shard+=1; path=a.out/f'SYNTHETIC_shard_{shard:03d}.jsonl'; sha=hashlib.sha256(); size=0
        with path.open('wb') as f:
            for i in range(a.rows_per_shard):
                b=(json.dumps(row(rng,shard,i),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();f.write(b);sha.update(b);size+=len(b)
        total+=size; files.append({'file':path.name,'rows':a.rows_per_shard,'bytes':size,'sha256':sha.hexdigest()})
    m={'synthetic':True,'not_experimental_evidence':True,'purpose':'I/O scaling, schema and controlled mathematical sanity tests ONLY','generator_seed':a.seed,'rows':shard*a.rows_per_shard,'uncompressed_bytes':total,'files':files,'placeholder_fields':PLACEHOLDERS,'limitations':['No real images or model outputs.','No measured timing: fields are null.','Analytical grid optimum is not a replayed DIAL-Det certificate.','No oracle or corruption runs; optional fields omitted.','No attempt to fit reported paper statistics.','Shards are independent test populations, not experimental seeds.','The fields named in placeholder_fields hold fixed stand-in values, not computed ones.']}
    (a.out/'SYNTHETIC_MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps({k:m[k] for k in ('rows','uncompressed_bytes')},indent=2),flush=True)
if __name__=='__main__':main()
