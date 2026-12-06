"""Recompute the published Darcy board power, energy and latency from the NVML windows."""
import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(value, message):
    if not value:
        raise ValueError(message)


def close(a,b):
    require(math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-12),f"Mismatch: {a} vs {b}")


def verify(directory):
    p=json.loads((directory/"protocol.json").read_text())
    arms=("cuda_libs","previous","sep_both")
    phases=list(p["phase_calibration"])
    orders=p["orders"]
    require(set(map(tuple,orders))==set(itertools.permutations(arms)),"unbalanced orders")
    require(p["tf32"] is False and p["batch"]==4,"unexpected precision or batch")
    measured=rows(directory/"windows.csv")
    by_key={}
    expected=set(itertools.product(phases,range(6),arms))
    for r in measured:
        phase,rep,arm=r["phase"],int(r["replicate"]),r["backend"]
        expected.remove((phase,rep,arm))
        require(orders[rep][int(r["position"])]==arm,"backend order")
        n=int(r["iterations"])
        require(n==p["phase_calibration"][phase]["calibration"]["iterations"],"unequal iterations")
        e=(int(r["energy_end_mj"])-int(r["energy_start_mj"]))/1000
        wall=float(r["window_s"])
        require(e>0 and wall>=1,"counter or duration")
        close(e/n,r["board_j_per_batch"]);close(e/wall,r["board_mean_w"]);close(1000*wall/n,r["wall_ms_per_batch"])
        require(0<float(r["gpu_ms_per_batch"])<1.01*float(r["wall_ms_per_batch"]),"GPU interval")
        by_key[phase,rep,arm]=r
    require(not expected,"missing measurement window")
    summaries=rows(directory/"summary.csv")
    expected_s=set(itertools.product(phases,arms))
    for row in summaries:
        phase,arm=row["phase"],row["backend"]
        expected_s.remove((phase,arm))
        arm_rows=[by_key[phase,i,arm] for i in range(6)]
        keys=("wall_ms_per_batch","gpu_ms_per_batch","board_mean_w","board_j_per_batch")
        for name in keys:
            v=[float(r[name]) for r in arm_rows]
            close(statistics.median(v),row[name]);close(min(v),row[name+"_min"]);close(max(v),row[name+"_max"])
        for base in arms[:2]:
            for name,key in (("latency_speedup","wall_ms_per_batch"),("mean_power_change_pct","board_mean_w"),
                             ("energy_reduction_pct","board_j_per_batch")):
                ratio=[float(r[key])/float(by_key[phase,i,base][key]) for i,r in enumerate(arm_rows)]
                if name=="latency_speedup": ratio=[1/r for r in ratio]
                elif name=="mean_power_change_pct": ratio=[100*(r-1) for r in ratio]
                else: ratio=[100*(1-r) for r in ratio]
                label=name+"_vs_"+base
                close(statistics.median(ratio),row[label]);close(min(ratio),row[label+"_min"]);close(max(ratio),row[label+"_max"])
    require(not expected_s,"missing summary")
    telemetry=rows(directory/"telemetry.csv")
    observations={}
    for r in telemetry:
        k=(r["phase"],int(r["replicate"]),r["backend"])
        require(k in by_key and int(r["position"])==int(by_key[k]["position"]),"telemetry arm")
        require(int(r["foreign_compute_count"])==0 and float(r["instantaneous_board_w"])>0, "foreign GPU use or invalid power reading")
        observations.setdefault(k,[]).append(int(r["sample"]))
    require(set(observations)==set(by_key) and all(sorted(v)==list(range(len(v))) and len(v)>=3 for v in observations.values()),
            "incomplete telemetry")
    numerical=rows(directory/"correctness.csv")
    dims={"inference":1,"training":24}
    populations={}
    for r in numerical:
        require(0<=float(r["relative_l2"])<=1e-4 and 0<=float(r["max_abs"])<math.inf,"numerical error")
        populations.setdefault((r["mode"],r["backend"],r["when"]),[]).append(r["tensor"])
    modes={"inference" if ph=="checkpoint_inference" else "training" for ph in phases}
    require(set(populations)==set(itertools.product(modes,arms,("before","after"))),"incomplete numerical checks")
    for (mode,_,_),values in populations.items():
        require(len(values)==len(set(values))==dims[mode],"numerical tensor coverage")
    print(f"Verified {len(measured)} NVML windows, {len(telemetry)} power samples, {len(numerical)} numerical checks.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    verify(parser.parse_args().directory)
