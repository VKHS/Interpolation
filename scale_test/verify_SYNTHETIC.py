#!/usr/bin/env python3
"""Verify synthetic fixture integrity and analytically replay each block objective."""
import argparse, hashlib, json, math
from pathlib import Path

def verify(folder):
    m=json.loads((folder/'SYNTHETIC_MANIFEST.json').read_text()); count=0; total=0; seen=set(); S=1<<30
    if 'placeholder_fields' not in m: raise SystemExit(f"{folder}: this set does not declare its placeholder fields (exchanges.robust, miss_bound.bound, miss_bound.nonvacuous). It comes from the first generator, as the archive of the release synthetic-benchmark-v1.0 does, and its gate ratio differs from the solver's for images with fewer than 100 candidates. The verifier inside that archive reads it. Write a current set with generate_SYNTHETIC.py.")
    for item in m['files']:
        sha=hashlib.sha256(); nbytes=0; nrows=0
        with (folder/item['file']).open('rb') as f:
            for b in f:
                sha.update(b); nbytes+=len(b); nrows+=1; r=json.loads(b)
                assert r['synthetic'] is True and r['not_experimental_evidence'] is True and r['image_id'].startswith('SCHEMA_EXAMPLE_SYNTHETIC_')
                assert r.get('placeholder_fields')==m['placeholder_fields']==['exchanges.robust','miss_bound.bound','miss_bound.nonvacuous'] and r['exchanges']['robust']==0 and r['miss_bound']['nonvacuous'] is False and r['miss_bound']['bound']==r['miss_bound']['Q']
                assert r['image_id'] not in seen; seen.add(r['image_id']); w=r['workload']; d=r['identity']; c=r['certificate']; blocks=r['synthetic_block_parameters']; sizes=[z[0] for z in blocks]
                assert w['N']==sum(sizes)<=500 and w['component_sizes']==sizes and w['components']==len(sizes) and w['largest']==max(sizes,default=0)
                pairs=sum(z*(z-1)//2 for z in sizes); assert w['retained_edges']==w['overlap_edges']==d['same_pairs']==d['same_joined']==pairs
                assert len(d['log_mass_errors'])==w['N'] and len(d['object_recall'])==sum(z>1 for z in sizes)
                gains=[]; errs=[]
                for size,q,aff in blocks:
                    r2=aff*aff; mass=1+(size-1)*r2
                    aa=round((q-.08)*S); selfb=round(.2*q/mass*S); offb=round(.2*q*r2/mass*S); penalty=round(1.25*r2*q*S)
                    vals=[0]+[k*aa+k*selfb+(size-k)*offb-math.comb(k,2)*penalty for k in range(1,size+1)]
                    assert vals[1]>0 and max(vals)==vals[1]; gains.append(vals[1]); errs.extend([round(abs(math.log(mass)-math.log(size)),5)]*size)
                assert errs==d['log_mass_errors']; opt=sum(sorted(gains,reverse=True)[:100]); assert c['lower']==c['upper']==c['optimum']==opt
                budget=min(100,w['N']); eps=budget+w['N']+math.comb(budget,2); assert c['gate_ratio']==2*eps/max(2*opt+eps,2*S)
                for k in (10,25,50,100,200):
                    t=r['budgets'][str(k)]; assert t['H']==len(sizes) and t['Q']==t['C']==t['selected']==min(k,len(sizes)) and 0<=t['C_local']<=t['Q']; assert t['full']==(t['selected']==k) and t['binding']==(t['H']>k) and 0<=t['refilled']<=t['freed'] and t['admissions']*t['replacements']==0
                assert r['miss_bound']['C']==r['budgets']['100']['C']==d['selected']; assert r['stage_seconds'] is None and r['evidence_seconds'] is None and r['decode_seconds'] is None
        assert (nrows,nbytes,sha.hexdigest())==(item['rows'],item['bytes'],item['sha256']); count+=nrows; total+=nbytes
    assert count==m['rows'] and total==m['uncompressed_bytes']; return {'synthetic':True,'not_experimental_evidence':True,'files_verified':len(m['files']),'rows_verified':count,'uncompressed_bytes_verified':total,'duplicate_ids':0,'fixture_invariant_failures':0,'scope':'File hashes, schema, synthetic graph counts, analytic objective, budget invariants. No real-data verification or certificate replay.'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--output',type=Path);a=p.parse_args(); result=verify(a.folder); out=json.dumps(result,indent=2)+'\n';print(out); a.output.write_text(out) if a.output else None
