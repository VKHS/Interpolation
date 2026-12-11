#!/usr/bin/env python3
"""Read-only schema/aggregate comparison. Does not verify original predictions or certificates."""
import argparse, json, math, statistics as st, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_run import verify, distinct_seeds, digest

STAGES=('support','encoder','transfer','allocation','checking')
STATUSES=('rounded_optimum','certified','uncertified','fallback')
BUDGETS=(10,25,50,100,200)
AUDIT_IMAGES=2370
TARGET=Path(__file__).with_name('published_diagnostics_targets.json')
def avg(x): return st.fmean(x) if x else None
def ratio(n,d): return 100*n/d if d else None
def quant(x,p):
    if not x:return None
    a=sorted(x); t=(len(a)-1)*p; i=int(t); return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(t-i)
RESULTS=('optimum','returned_optimal','true_gap_ratio')
FLAGS=('exact_requested','optimum_solved','offline_milp_attempted','offline_milp_solved')
def exact_issues(c):
    found=[]
    def need(ok,msg):
        if not ok:found.append(msg)
    results=[key in c for key in RESULTS]; fallback=c.get('status')=='fallback'; equal=not fallback and c.get('lower')==c.get('upper')
    if 'exact_requested' in c:
        solved=c.get('optimum_solved') is True; asked=c.get('exact_requested') is True; tried=c.get('offline_milp_attempted') is True
        need(all(isinstance(c.get(key),bool) for key in FLAGS),'exact-status flags incomplete')
        need(all(results) if solved else not any(results),'exact-solution fields do not follow optimum_solved')
        need(('optimum_source' in c)==solved,'optimum_source does not follow optimum_solved')
        need(asked or not (solved or tried),'exact result without an exact request')
        need(tried or c.get('offline_milp_solved') is not True,'offline solve without an attempt')
        need(tried==(asked and not fallback and not equal),'offline attempt does not follow the request and the bounds')
        if solved:
            need(c.get('optimum_source')==('equal_certificate_bounds' if equal else 'milp'),'optimum_source does not fit the bounds')
            need(equal or c.get('offline_milp_solved') is True,'optimum without a solved offline problem')
            if 'offline_incumbent' in c and 'optimum' in c:need(c['optimum']>=c['offline_incumbent'],'optimum below the offline incumbent')
            if 'optimum' in c and 'upper' in c:need(c['optimum']<=c['upper'],'optimum above the certified upper bound')
            if 'optimum_proof' in c or 'optimum_tolerance_grid_units' in c:
                proof,tolerance=c.get('optimum_proof'),c.get('optimum_tolerance_grid_units')
                need(proof in ('integer_bounds','milp_tolerance'),'unknown optimum_proof')
                need(isinstance(tolerance,int) and not isinstance(tolerance,bool) and (tolerance==0)==(proof=='integer_bounds'),'optimum tolerance does not fit optimum_proof')
                if 'optimum' in c and 'upper' in c:need((proof=='integer_bounds')==(c['optimum']==c['upper']),'optimum_proof does not fit the certified upper bound')
        else:
            need('optimum_proof' not in c and 'optimum_tolerance_grid_units' not in c,'optimum_proof without an established optimum')
        if 'offline_incumbent' in c and 'upper' in c:need(c['offline_incumbent']<=c['upper'],'offline incumbent above the certified upper bound')
        need(solved or not (asked and equal),'equal bounds not recorded as the optimum')
    else:
        fields=results+['optimum_solved' in c]
        need(all(fields) or not any(fields),'incomplete exact-solution fields')
    if all(results):
        need(c['true_gap_ratio']>=0 and c['returned_optimal']==(c['true_gap_ratio']==0),'exact-solution fields disagree')
        if equal:need(c['returned_optimal'] is True and c.get('optimum_solved') is True and c['optimum']==c['lower'],'equal bounds not marked optimal')
    return found
def read(path, mode="full", rehearsal=False):
    out=[]; seen=set(); issues=[]
    with Path(path).open() as stream:lines=list(stream)
    for i,line in enumerate(lines,1):
        if not line.strip():continue
        try:
            r=json.loads(line,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            id=str(r['image_id']); k=int(r['K']); w=r['workload']; d=r['identity']; c=r['certificate']; m=r['miss_bound']; x=r['exchanges']
            def check(ok,msg):
                if not ok:issues.append(f'{i} {id}: {msg}')
            check(id not in seen,'duplicate image ID in file');seen.add(id)
            marked=id.startswith(('SCHEMA_EXAMPLE','SYNTHETIC')) or r.get('synthetic') is True or r.get('not_experimental_evidence') is True
            check(marked if rehearsal else not marked,'rehearsal accepts only rows marked synthetic' if rehearsal else 'illustrative or synthetic row; not measured evidence')
            check(k==100,'expected focal diagnostic K=100')
            check(r['status'] in STATUSES and r['status']==c['status'],'status mismatch')
            n=w['N']; sizes=w['component_sizes']; check(0<=n<=500,'candidate count outside 0..500')
            check(sum(sizes)==n and len(sizes)==w['components'] and max(sizes,default=0)==w['largest'] and all(s>0 for s in sizes),'component partition mismatch')
            check(w['split']==any(s>256 for s in sizes),'split flag mismatch')
            check(0<=w['overlap_edges']+w['rescue_edges']<=n*(n-1)//2 and 0<=w['retained_edges']<=w['overlap_edges']+w['rescue_edges'],'edge count mismatch')
            for lo,hi in [('same_joined','same_pairs'),('objects_fragmented','objects_multi'),('bridging','selected'),('merges','distinct_support'),('splits','same_support')]:check(0<=d[lo]<=d[hi],f'identity {lo}/{hi} invalid')
            check(d['same_support']==d['same_joined'],'same_support differs from same_joined')
            check(len(d['object_recall'])==d['objects_multi'] and all(0<=z<=1 for z in d['object_recall']),'object recall invalid')
            check(len(d['log_mass_errors'])<=n and all(math.isfinite(z) and z>=0 for z in d['log_mass_errors']),'log mass errors invalid')
            check(0<=x['robust']<=x['exchanges'],'exchange count invalid')
            check(0<=m['C']<=m['Q']<=k and m['Q']-m['C']<=m['bound']<=m['Q'],'matching bound invalid')
            check(m['nonvacuous']==(m['bound']<m['Q']),'nonvacuous flag mismatch')
            if c['status']!='fallback':
                check(c['lower']<=c['upper'] and c['gate_ratio']>=0,'invalid certificate bounds')
                if c['status']=='rounded_optimum':check(c['lower']==c['upper'],'rounded optimum not equal')
                if c['status']=='certified':check(c['gate_ratio']<=.015+1e-12,'gate exceeded')
                if c['status']=='uncertified':check(c['gate_ratio']>.015,'uncertified below gate')
            for message in exact_issues(c):check(False,message)
            if 'oracle_exact_solved' in r:check(isinstance(r['oracle_exact_solved'],bool) and r['oracle_exact_solved']==('both_exact' in r.get('oracle',{})),'oracle exact flag does not follow the oracle outcomes')
            required_budgets = BUDGETS if mode in ('full','budgets') else ()
            for bk in sorted(set(required_budgets) | {int(v) for v in r['budgets']}):
                b=r['budgets'].get(str(bk))
                if b is None:check(False,f'missing budget {bk}');continue
                check(b['Q']==min(bk,b['H']) and 0<=b['C']<=min(b['selected'],b['Q']) and 0<=b['C_local']<=b['Q'] and 0<=b['selected']<=min(bk,n) and b['H']<=n,f'budget {bk} invalid counts')
                check(b['full']==(b['selected']==bk) and b['binding']==(b['H']>bk),f'budget {bk} flag mismatch')
                check(0<=b['refilled']<=b['freed'] and b['admissions']>=0 and b['replacements']>=0 and b['admissions']*b['replacements']==0,f'budget {bk} recovery invalid')
                if bk==k:check((b['Q'],b['C'],b['selected'])==(m['Q'],m['C'],d['selected']),'primary budget mismatch')
            for family in ('oracle','corruption'):
                for name,o in r.get(family,{}).items():check(0<=o['C']<=o['Q']==m['Q'],f'{family} {name} invalid')
            if 'oracle' in r and 'learned' in r['oracle']:check(r['oracle']['learned']=={'Q':m['Q'],'C':m['C']},'learned oracle differs from deployed matching')
            for key in ('fragmentation@0','bridging@0'):
                if key in r.get('corruption',{}):check(r['corruption'][key]=={'Q':m['Q'],'C':m['C']},'zero corruption differs from deployed matching')
            for stage,val in (r.get('stage_seconds') or {}).items():check(val is None or math.isfinite(val) and val>=0,f'invalid timing {stage}')
            out.append(r)
        except (KeyError,ValueError,TypeError,AttributeError,OverflowError) as e:issues.append(f'{i}: invalid row: {e}')
    return out,issues

def aggregates(rows):
    w=[r['workload'] for r in rows]; d=[r['identity'] for r in rows]; x=[r['exchanges'] for r in rows]; c=[r['certificate'] for r in rows]; m=[r['miss_bound'] for r in rows]; n=len(rows)
    sums=lambda seq,key:sum(z[key] for z in seq)
    g=[100*z['gate_ratio'] for z in c if z['status'] not in ('rounded_optimum','fallback')]; ex=[z for z in c if 'returned_optimal' in z]; solved=[z for z in ex if z.get('optimum_solved')]; ce=[z for z in ex if z['status']=='certified']; un=[z for z in ex if z['status']=='uncertified']; un_solved=[z for z in un if z.get('optimum_solved')]
    cert={'images':n,'status':{s:ratio(sum(z['status']==s for z in c),n) for s in STATUSES},'gate_ratio_percent':{f'p{int(p*100)}':quant(g,p) for p in (.5,.9,.99)},'certified_gap_median':quant([100*z['gate_ratio'] for z in ce],.5),'true_gap_median':quant([100*z['true_gap_ratio'] for z in ce],.5),'uncertified_optimal':ratio(sum(z['returned_optimal'] for z in un),len(un)),'uncertified_optimal_proven_only':ratio(sum(z['returned_optimal'] for z in un_solved),len(un_solved)),'offline_exact_solved_share':ratio(len(solved),n),'repository_exact_optimum_statistic':ratio(sum(z['returned_optimal'] for z in ex),len(ex)),'miss_bound_nonvacuous':ratio(sum(z['nonvacuous'] for z in m if z['Q']>0),sum(z['Q']>0 for z in m)),'miss_bound_mean':avg([z['bound'] for z in m]),'realized_misses_mean':avg([z['Q']-z['C'] for z in m])}
    solver=[z for z in w if 'solver_components' in z]; weighted=[s for z in w for s in z['component_sizes'] for _ in range(s)]; ts=[r['stage_seconds'] for r in rows if isinstance(r.get('stage_seconds'),dict) and all(r['stage_seconds'].get(k) is not None for k in STAGES)]; total=[1000*math.fsum(z[k] for k in STAGES) for z in ts]
    work={'images':n,'N_mean':avg([z['N'] for z in w]),'N_p99':quant([z['N'] for z in w],.99),'overlap_edges_mean':avg([z['overlap_edges'] for z in w]),'rescue_edges_mean':avg([z['rescue_edges'] for z in w]),'retained_per_candidate':sums(w,'retained_edges')/sums(w,'N') if sums(w,'N') else None,'components_mean':avg([z['components'] for z in w]),'component_size_weighted_median':quant(weighted,.5),'largest_median':quant([z['largest'] for z in w],.5),'largest_p99':quant([z['largest'] for z in w],.99),'enumerated_components':ratio(sums(solver,'enumerated_components'),sums(solver,'solver_components')),'enumerated_candidates':ratio(sums(solver,'enumerated_candidates'),sums(solver,'N')),'split_images':ratio(sums(w,'split'),n),'lps_median':quant([z['lps'] for z in solver],.5),'lps_p99':quant([z['lps'] for z in solver],.99),'stages_ms':{k:avg([1000*z[k] for z in ts]) for k in STAGES},'total_ms':{'mean':avg(total),'p99':quant(total,.99),'max':max(total,default=None)},'above_soft_target':ratio(sum(z>8 for z in total),len(total)),'timed_images':len(total)}
    err=[v for z in d for v in z['log_mass_errors']]; ident={'images':n,'pair_recall':ratio(sums(d,'same_joined'),sums(d,'same_pairs')),'pair_recall_object_balanced':ratio(math.fsum(v for z in d for v in z['object_recall']),sum(len(z['object_recall']) for z in d)),'fragmentation':ratio(sums(d,'objects_fragmented'),sums(d,'objects_multi')),'bridging':ratio(sums(d,'bridging'),sums(d,'selected')),'merges':ratio(sums(d,'merges'),sums(d,'distinct_support')),'splits':ratio(sums(d,'splits'),sums(d,'same_support')),'log_mass_p50':quant(err,.5),'log_mass_p90':quant(err,.9),'log_mass_units':len(err),'mass_robust':ratio(sums(x,'robust'),sums(x,'exchanges'))}
    def outcomes(family):
        keys=set().union(*(r.get(family,{}) for r in rows));return {k:sum(r[family][k]['Q']-r[family][k]['C'] for r in rows) for k in sorted(keys) if all(k in r.get(family,{}) for r in rows)}
    return {'certificates':cert,'workload':work,'identity':ident,'oracle_misses':outcomes('oracle'),'corruption_misses':outcomes('corruption')}

def budget_aggregates(rows):
    result={}
    for k in BUDGETS:
        b=[r['budgets'][str(k)] for r in rows if str(k) in r['budgets']]; s=lambda key:sum(z[key] for z in b)
        result[str(k)]={'images':len(b),'binding':ratio(s('binding'),len(b)),'full':ratio(s('full'),len(b)),'admissions':ratio(s('admissions'),s('Q')),'replacements':ratio(s('replacements'),s('Q')),'replacement_share':ratio(s('replacements'),s('admissions')+s('replacements')),'refill':ratio(s('refilled'),s('freed')),'removals_per_image':avg([z['removals'] for z in b])}
    return result

def compare(actual,target):
    out={}
    for key,spec in target.items():
        a=actual
        for k in ([key] if isinstance(actual,dict) and key in actual else key.split('.')):a=a.get(k) if isinstance(a,dict) else None
        value=spec['reported']; tol=spec['resolution']/2+1e-9
        out[key]={'actual':a,'reported':value,'rounding_half_width':tol,'difference':None if a is None else a-value,'status':'unavailable' if a is None else 'within_display_rounding' if abs(a-value)<=tol else 'different'}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('files',nargs='+',help='One diagnostics.jsonl per seed (five for budgets)');p.add_argument('--mode',choices=['full','timing','no_rescue','no_transitivity','no_mass_loss','no_price','budgets'],default='full');p.add_argument('--paired',help='With --mode no_price: diagnostics.jsonl of the full model of the same seed');p.add_argument('--output',default='diagnostics_comparison.json');p.add_argument('--schema-only',action='store_true',help='Skip provenance only for schema tests; never evidence');p.add_argument('--rehearsal',action='store_true',help='Form and run-file checks on a run marked synthetic; no comparison with reported values; never evidence');p.add_argument('--path-map',action='append',default=[],metavar='OLD=NEW');a=p.parse_args(); sets=[]; issues={}; provenance=[]; provenance_issues=[]; maps=[tuple(v.split('=',1)) for v in a.path_map]
    if any(len(v)!=2 for v in maps):p.error('--path-map needs OLD=NEW')
    if a.rehearsal and a.schema_only:p.error('--rehearsal checks the run files; do not combine it with --schema-only')
    if (a.mode=='no_price')!=bool(a.paired):p.error('--paired goes with --mode no_price and only with it')
    try:t=json.loads(TARGET.read_text())
    except (OSError,ValueError) as e:p.error(f'the targets file cannot be read: {e}')
    digests=[]
    for path in a.files:
        try:rows,errs=read(path, a.mode, a.rehearsal);digests.append(digest(path))
        except (OSError,UnicodeError) as e:rows,errs=[],[f'the file cannot be read: {e}']
        sets.append(rows);issues[path]={'rows':len(rows),'issue_count':len(errs),'issues_first_100':errs[:100]}
        if not a.schema_only:
            info,errs=verify(path,rows,a.mode,maps,expected_images=AUDIT_IMAGES,rehearsal=a.rehearsal);provenance.append(info);provenance_issues.extend(errs)
    paired=[]
    if a.paired:
        try:paired,errs=read(a.paired,'budgets',a.rehearsal);digests.append(digest(a.paired))
        except (OSError,UnicodeError) as e:paired,errs=[],[f'the file cannot be read: {e}']
        issues[a.paired]={'rows':len(paired),'issue_count':len(errs),'issues_first_100':errs[:100]}
        if not a.schema_only:
            info,errs=verify(a.paired,paired,'budgets',maps,expected_images=AUDIT_IMAGES,rehearsal=a.rehearsal);provenance_issues.extend('paired run: '+e for e in errs)
            for key,text in (('seed','seed'),('manifest_sha256','candidate manifest'),('checkpoint_sha256','checkpoint')):
                if info.get(key) is None or info.get(key)!=provenance[0].get(key):provenance_issues.append(f'the paired runs differ in {text}')
            provenance.append(info)
    if len(set(digests))!=len(digests):provenance_issues.append('Repeated input file contents')
    if a.mode=='budgets' and not a.schema_only:provenance_issues.extend(distinct_seeds(provenance))
    aggregate_issues=[]; count=[len(r) for r in sets]; expected=5 if a.mode=='budgets' else 1; complete=len(sets)==expected and all(n>0 if a.rehearsal else n==AUDIT_IMAGES for n in count)
    try:
        if a.mode=='budgets':
            same_population=all({str(r['image_id']) for r in s}=={str(r['image_id']) for r in sets[0]} for s in sets);complete=complete and same_population
            measured=budget_aggregates([r for s in sets for r in s]); comparison={k:compare(measured[k],t['budgets'][k]) for k in measured}
        else:
            measured=aggregates(sets[0]);comparison={}
            if a.mode=='timing':comparison['workload']=compare(measured['workload'],t['workload'])
            elif a.mode=='no_price':
                left={str(r['image_id']):r for r in paired};right={str(r['image_id']):r for r in sets[0]}
                if not left or set(left)!=set(right) or any(left[k]['miss_bound']['Q']!=right[k]['miss_bound']['Q'] for k in left):raise ValueError('the paired runs differ in images or in attainable objects')
                unmatched=lambda rows:sum(r['identity']['selected']-r['miss_bound']['C'] for r in rows.values())
                measured['price']={'images':len(left),'unmatched_full':unmatched(left),'unmatched_no_price':unmatched(right),'unmatched_difference_per_image':(unmatched(right)-unmatched(left))/len(left)}
                comparison['price']=compare(measured['price'],t['price'])
            else:
                comparison['identity']=compare(measured['identity'],t['identity'][a.mode])
                if a.mode=='full':
                    comparison['certificates']=compare(measured['certificates'],t['certificates']);comparison['offline_exact_solved_share']=compare(measured['certificates'],{'offline_exact_solved_share':{'reported':99.6,'resolution':.1}})
                    o=measured['oracle_misses']; vals={'learned':o.get('learned')};
                    for k in ('quality','identity_support','identity','both'):
                        if 'learned' in o and k in o:vals['reduction_'+k]=o['learned']-o[k]
                    if 'both' in o and 'both_exact' in o:vals['reduction_exact_after_both']=o['both']-o['both_exact']
                    comparison['oracle_misses']=compare(vals,t['oracle_misses']);cor=measured['corruption_misses'];diff={}
                    for k in ('fragmentation','bridging'):
                        if k+'@0' in cor and k+'@0.3' in cor:diff[k+'@0.3_increase']=cor[k+'@0.3']-cor[k+'@0']
                    comparison['corruption_misses']=compare(diff,{k:v for k,v in t['corruption_misses'].items() if not k.startswith('gamma_zero')})
                elif a.mode=='no_transitivity':
                    cor=measured['corruption_misses'];diff={'gamma_zero_bridging@0.3_increase':cor['bridging@0.3']-cor['bridging@0']} if 'bridging@0.3' in cor and 'bridging@0' in cor else {};comparison['corruption_misses']=compare(diff,{'gamma_zero_bridging@0.3_increase':t['corruption_misses']['gamma_zero_bridging@0.3_increase']})
    except (AttributeError,LookupError,TypeError,ValueError,ArithmeticError) as e:
        measured,comparison,complete={},{},False;aggregate_issues.append(f'the aggregates cannot be computed from these rows: {type(e).__name__}: {e}')
    report={'reference_only':True,'mode':a.mode,'input_checks':issues,'population_count_and_shape_complete':complete,'aggregate_comparison_interpretable':complete and not any(v['issue_count'] for v in issues.values()),'actual_aggregates':measured,'comparison':comparison,'limitations':['Checks arithmetic and schema only; cannot establish authenticity or verify model predictions and certificates.','Image counts/ID equality do not establish correct audit split or independent seeds; check manifests.','Differences from rounded published values are diagnostic, not proof of error; use the original unrounded values when available.','Timing comparisons require the same hardware and protocol.','Offline exact-solve rate and repository returned-optimal statistic have different denominators.']}
    report['provenance']=provenance;report['provenance_issues']=provenance_issues;report['aggregate_issues']=aggregate_issues;report['schema_only']=a.schema_only;report['rehearsal']=a.rehearsal
    if a.rehearsal:report['comparison']=comparison={};report['rehearsal_scope']='Synthetic run: row form, run files and hashes only. No comparison with reported values. Never evidence.'
    report['aggregate_comparison_interpretable']=report['aggregate_comparison_interpretable'] and not provenance_issues and not a.schema_only and not a.rehearsal
    report['provenance_checked_not_authenticity_proven']=not a.schema_only and not provenance_issues
    summary=f'Wrote {a.output}; rows per file={count}; issues={sum(v["issue_count"] for v in issues.values())}; expected population complete={complete}'
    try:Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    except (OSError,ValueError) as e:print(f'The report cannot be written: {e}; {summary[summary.index("rows per file"):]}');return 2
    print(summary)
    if provenance_issues or aggregate_issues or any(v['issue_count'] for v in issues.values()) or not complete:return 2
    if a.rehearsal:return 0
    if any(v['status']!='within_display_rounding' for section in comparison.values() for v in section.values()):return 1
    return 0
if __name__=='__main__':raise SystemExit(main())
