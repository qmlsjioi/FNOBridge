"""Verify source provenance, measurements and endpoints for the four-arm 3-D comparison."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


ARMS = ('cuda_libraries','v1','v2','library_scatter')
METRICS = ('spectral_rel_l2','output_rel_l2')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def summary(values):
    return dict(count=len(values),geomean=statistics.geometric_mean(values),
                median=statistics.median(values),minimum=min(values),maximum=max(values),
                above_one=sum(x>1 for x in values),at_least_1_2=sum(x>=1.2 for x in values))


def main(formal):
    root=Path(__file__).resolve().parent
    manifest=read_csv(root/'manifest.csv')
    meta=json.loads((formal/'protocol.json').read_text())
    freeze=json.loads((root/'freeze.json').read_text())
    complete=json.loads((formal/'complete.json').read_text())
    assert len(manifest)==complete['cases']==33
    labels=[m['case'] for m in manifest]
    assert set(labels)==meta['case_arms'].keys()
    assert all(tuple(a)==ARMS for a in meta['case_arms'].values())
    assert Counter(m['group'] for m in manifest)=={'sweep':32,'pdebench_3dcfd':1}
    assert meta['trials']==freeze['trials']==8 and meta['samples']==freeze['samples']==5
    assert meta['target_ms']==freeze['target_ms']==60 and tuple(freeze['arms'])==ARMS
    assert hashlib.sha256((root/'manifest.csv').read_bytes()).hexdigest()==freeze['manifest_sha256']==meta['manifest_sha256']
    for name,h in freeze['core_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h==meta['core_sha256'][name],name
    raw=read_csv(formal/'raw_samples.csv')
    samples=defaultdict(lambda:defaultdict(dict))
    positions=defaultdict(dict)
    repeats_by_case=defaultdict(set)
    for row in raw:
        key=(row['case'],row['arm'])
        t=int(row['trial'])
        i=int(row['sample'])
        assert i not in samples[key][t]
        assert int(row['position'])==positions[key].setdefault(t,int(row['position']))
        repeats_by_case[row['case']].add(int(row['repeats']))
        assert int(row['repeats'])>0 and math.isfinite(float(row['ms'])) and float(row['ms'])>0
        samples[key][t][i]=float(row['ms'])
    expected={(k,a) for k in labels for a in ARMS}
    assert samples.keys()==expected and len(raw)==5280
    assert all(len(v)==1 for v in repeats_by_case.values())
    medians={}
    trial_medians={}
    for key, trials in samples.items():
        assert len(trials)==8 and all(set(r)==set(range(5)) for r in trials.values())
        assert Counter(positions[key].values())=={0:2,1:2,2:2,3:2}
        case,arm=key
        for t,position in positions[key].items():
            rotation=(t//2)%4
            order=ARMS[rotation:]+ARMS[:rotation]
            if t%2: order=order[::-1]
            assert order[position]==arm
        trial_medians[key]=[statistics.median(trials[t].values()) for t in range(8)]
        medians[key]=statistics.median(trial_medians[key])
    stored=read_csv(formal/'per_arm.csv')
    assert len(stored)==len(expected)
    for r in stored:
        assert math.isclose(medians[r['case'],r['arm']],float(r['ms']),rel_tol=1e-13)
    checks=[json.loads(l) for l in (formal/'correctness.jsonl').read_text().splitlines()]
    assert len(checks)==132 and {(r['case'],r['arm']) for r in checks}==expected
    check={(r['case'],r['arm']):r for r in checks}
    for r in checks:
        assert r['passed'] and all(math.isfinite(r[m]) and r[m]<=1e-4 for m in METRICS)
    audits=json.loads((formal/'gpu_audit_summary.json').read_text())
    assert audits['checks']==330 and audits['checks_with_foreign_processes']==0
    assert 0<=audits['checks_with_own_process']<=audits['checks']
    prior=set(freeze['prior_v1_pilot_indices'])
    p2=set(freeze['v2_pilot1_indices'])|set(freeze['v2_pilot2_indices'])
    paired=[]
    for index,m in enumerate(manifest):
        case=m['case']
        r=dict(**m,v1_pilot=index in prior,v2_any_pilot=index in p2,
               schedule_v1=meta['v1_schedule'][case],schedule_v2=meta['v2_schedule'][case])
        for arm in ARMS:
            r[arm+'_ms']=medians[case,arm]
            for metric in METRICS:
                r[arm+'_'+metric]=check[case,arm][metric]
            if arm!='cuda_libraries':
                r[arm+'_vs_baseline']=medians[case,'cuda_libraries']/medians[case,arm]
            if arm in ('v2','library_scatter'):
                r[arm+'_vs_v1']=medians[case,'v1']/medians[case,arm]
                r[arm+'_trials_faster_than_v1']=sum(a<b for a,b in zip(trial_medians[case,arm],trial_medians[case,'v1']))
        paired.append(r)
    groups={'sweep':paired[:32], 'historical_v1_nonpilot_24':[r for r in paired[:32] if not r['v1_pilot']],
        'outside_both_optimization_rounds_19':[r for r in paired[:32] if not r['v1_pilot'] and not r['v2_any_pilot']],
        'pdebench_shaped':paired[32:]}
    assert [len(v) for v in groups.values()]==[32,24,19,1]
    stats=[]
    for group, rows in groups.items():
        for arm,ref in [('v1','baseline'),('library_scatter','baseline'),('v2','baseline'),('library_scatter','v1'),('v2','v1')]:
            key=arm+'_vs_'+ref
            stats.append(dict(group=group,arm=arm,compared_to=ref,**summary([r[key] for r in rows])))
    assert math.isclose(stats[2]['geomean'],complete['groups']['sweep']['geomean'],rel_tol=1e-12)
    write_csv(formal/'per_configuration.csv',paired)
    write_csv(formal/'group_summary.csv',stats)
    for arm,filename in [('library_scatter','library_preserving.csv'),('v2','optional_custom_contraction.csv')]:
        release=[]
        for m,r in zip(manifest,paired):
            release.append(dict(**m,transform_and_projection=r['schedule_v1'],
                spectral_schedule=('cuBLAS with fused scatter and zero fill' if arm=='library_scatter' or
                                   r['schedule_v2']=='scatter' else 'custom FP32 complex contraction'),
                cuda_libraries_ms=r['cuda_libraries_ms'],previous_fnobridge_ms=r['v1_ms'],
                fnobridge_ms=r[arm+'_ms'],speedup_vs_cuda_libraries=r[arm+'_vs_baseline'],
                speedup_vs_previous_fnobridge=r[arm+'_vs_v1'],
                spectral_rel_l2=r[arm+'_spectral_rel_l2'],output_rel_l2=r[arm+'_output_rel_l2']))
        write_csv(formal/filename,release)
    sensitivity=[]
    for arm in ('v2','library_scatter'):
        for r in paired:
            if r[arm+'_vs_v1']<1:
                sensitivity.append(dict(case=r['case'],arm=arm,speedup_vs_v1=r[arm+'_vs_v1'],
                                        faster_trials=r[arm+'_trials_faster_than_v1']))
    report=dict(configurations=len(paired),raw_samples=len(raw),correctness_checks=len(checks),
                gpu_audit_checks=audits['checks'],audits_with_foreign_processes=0,
                counts_by_v2_schedule=Counter(r['schedule_v2'] for r in paired),
                max_errors={a:{m:max(r[a+'_'+m] for r in paired) for m in METRICS} for a in ARMS},
                results=stats,regressions_against_same_run_v1=sensitivity)
    (formal/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python verify.py RESULT_DIRECTORY')
    main(Path(sys.argv[1]))
