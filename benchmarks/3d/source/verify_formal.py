"""Recompute formal records from raw round medians and check manifest/accuracy coverage."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def main(root):
    folder=root/'formal'
    protocol=json.loads((folder/'protocol.json').read_text())
    marker=json.loads((folder/'complete.json').read_text())
    manifest=rows(root/'manifest.csv')
    case_labels=[r['case'] for r in manifest]
    arms=protocol['case_arms']
    assert case_labels==list(arms) and marker['cases']==len(manifest)==33
    assert Counter(r['group'] for r in manifest)=={'sweep':32,'pdebench_3dcfd':1}
    for filename,digest in protocol['source_sha256'].items():
        file=(root/'source'/filename if filename.endswith('.py') else root/filename)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest, filename
    expected={(k,a) for k in arms for a in arms[k]}
    assert len(expected)==66 and all(len(a)==2 and a[0]=='cuda_libraries' for a in arms.values())
    samples=defaultdict(lambda:defaultdict(dict))
    for r in rows(folder/'raw_samples.csv'):
        by_trial=samples[r['case'],r['arm']][int(r['trial'])]
        index=int(r['sample'])
        assert index not in by_trial
        by_trial[index]=float(r['ms'])
    assert samples.keys()==expected
    medians={}
    for key, trials in samples.items():
        assert trials.keys()==set(range(protocol['trials']))
        assert all(t.keys()==set(range(protocol['samples'])) and all(math.isfinite(x) and x>0 for x in t.values()) for t in trials.values())
        medians[key]=statistics.median(statistics.median(t.values()) for t in trials.values())
    detail=rows(folder/'per_arm.csv')
    assert len(detail)==66
    for r in detail:
        key=(r['case'],r['arm'])
        assert math.isclose(float(r['ms']),medians[key],rel_tol=1e-12)
    checks=[json.loads(l) for l in (folder/'correctness.jsonl').read_text().splitlines()]
    assert len(checks)==66 and {(r['case'],r['arm']) for r in checks}==expected
    errors={}
    for r in checks:
        assert r['passed'] and all(math.isfinite(r[x]) and r[x]<=1e-4 for x in ('spectral_rel_l2','output_rel_l2'))
        errors[r['case'],r['arm']]=r
    audit=[json.loads(l) for l in (folder/'gpu_audit.jsonl').read_text().splitlines()]
    assert len(audit)==len(manifest)*(2+protocol['trials'])
    assert all(not r['foreign'] and r['gpu_uuid']==protocol['gpu'] for r in audit)
    paired=[]
    for m in manifest:
        case=m['case']
        ref,cand=arms[case]
        base_ms=medians[case,ref]
        cand_ms=medians[case,cand]
        err=errors[case,cand]
        paired.append(dict(**m,backend=cand,cuda_libraries_ms=base_ms,fnobridge_ms=cand_ms,
                      speedup=base_ms/cand_ms,spectral_rel_l2=err['spectral_rel_l2'],output_rel_l2=err['output_rel_l2']))
    with (folder/'per_configuration.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=paired[0].keys())
        writer.writeheader()
        writer.writerows(paired)
    groups={}
    for g in ('sweep','pdebench_3dcfd'):
        subset=[r for r in paired if r['group']==g]
        ratios=[r['speedup'] for r in subset]
        groups[g]=dict(configurations=len(ratios),wins=sum(x>1 for x in ratios),geomean=statistics.geometric_mean(ratios),
            median=statistics.median(ratios),minimum=min(ratios),maximum=max(ratios),
            losses=[r['case'] for r in subset if r['speedup']<=1])
        assert math.isclose(groups[g]['geomean'],marker['groups'][g]['geomean'],rel_tol=1e-12)
    report=dict(groups=groups,raw_samples=len(expected)*protocol['trials']*protocol['samples'],
          verified_accuracy_checks=len(checks),max_spectral_rel_l2_all=max(r['spectral_rel_l2'] for r in checks),
          max_output_rel_l2_all=max(r['output_rel_l2'] for r in checks),gpu_audits=len(audit),
          audits_with_foreign_processes=sum(bool(a['foreign']) for a in audit),
          backend_counts=Counter(r['backend'] for r in paired))
    (folder/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
