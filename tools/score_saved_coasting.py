"""CPU-only publication-filter counterfactuals on saved exact-joined tracker output.

Never starts NvDCF, reads video, opens sockets, or changes tracker configuration.
Probation is an output-delay proxy: internal NvDCF association/termination effects
cannot be recreated from published tracks. Sparse histories preserve unknown cases.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tools.swarm_track_probe import match
from jetson.deepstream.coasting_filter import allow_coast

OPTIONS = {
    "baseline": {},
    "a_N2": {"confirmed": 2},
    "a_N3": {"confirmed": 3},
    "a_N5": {"confirmed": 5},
    "b_young15_low0.4_cap3": {"cap": 3},
    "b_young15_low0.4_cap10": {"cap": 10},
    "b_young15_low0.4_cap30": {"cap": 30},
    "c_probation5_proxy": {"probation": 5},
    "c_probation10_proxy": {"probation": 10},
    "d_N3_cap3": {"confirmed": 3, "cap": 3},
    "d_N3_cap10_probation5_proxy": {"confirmed": 3, "cap": 10, "probation": 5},
}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline(track):
    return track["missed"] == 0 or (track["conf"] >= .2 and track["missed"] <= 120)


def annotate(rows):
    """Count associated detections (missed=0); never use truth in filter state."""
    history = {}
    previous = None
    for row in rows:
        index = row["index"]
        contiguous = previous is not None and index == previous + 1
        old = history if contiguous else {}
        history = {}
        for t in row["tracks"]:
            state = old.get(t["id"])
            if state is None:
                # A preceding complete frame without this ID proves a visible birth.
                # The clip start is known too; a sparse tail's first ID is censored.
                known = contiguous or row.get("stream_start", False)
                state = dict(birth=index, confirmed=0, last_conf=None, known=known)
            state = dict(state)
            if t["missed"] == 0:
                state["confirmed"] += 1
                state["last_conf"] = t["conf"]
            t["evidence"] = dict(state, age=index-state["birth"]+3)
            history[t["id"]] = state
        previous = index
    return rows


def keep(track, option):
    e = track["evidence"]
    if not baseline(track):
        return False
    # Unknown past history is not evidence of a young track. Preserve it and
    # report censoring; sparse results are only a conservative partial score.
    known = e["known"]
    if option.get("probation") and known and e["age"] <= option["probation"]:
        return False
    if track["missed"] > 0:
        if option == OPTIONS["d_N3_cap3"] and known:
            return allow_coast(confirmed=e["confirmed"], age=e["age"],
                last_confidence=e["last_conf"], missed=track["missed"])
        if option.get("confirmed") and known and e["confirmed"] < option["confirmed"]:
            return False
        young = known and e["age"] < 15
        low = e["last_conf"] is not None and e["last_conf"] < .4
        if option.get("cap") and (young or low) and track["missed"] > option["cap"]:
            return False
    return True


def evaluate(rows, option):
    counts = defaultdict(int)
    previous = None
    last_truth = {}
    runs = {}
    switches = 0
    longest = 0
    for row in rows:
        contiguous = previous is not None and row["index"] == previous+1
        if not contiguous:
            last_truth, runs = {}, {}
        base = [t for t in row["tracks"] if baseline(t)]
        tracks = [t for t in base if keep(t, option)]
        bm, fm = match(row["truth_boxes"], base), match(row["truth_boxes"], tracks)
        retained_ids = {t["id"] for t in tracks}
        counts["frames"] += 1
        counts["baseline_boxes"] += len(base)
        counts["baseline_truth_matched"] += len(bm)
        counts["baseline_extra_unmatched"] += len(base)-len(bm)
        counts["extra_unmatched_removed"] += sum(t["id"] not in retained_ids for j,t in enumerate(base) if j not in bm.values())
        counts["truth_matched_boxes_removed"] += sum(base[j]["id"] not in retained_ids for j in bm.values())
        counts["truth_coverage_lost"] += len(set(bm)-set(fm))
        counts["remaining_extra_unmatched"] += len(tracks)-len(fm)
        counts["remaining_truth_matched"] += len(fm)
        counts["baseline_coast_boxes"] += sum(t["missed"]>0 for t in base)
        counts["coast_boxes_removed"] += sum(t["missed"]>0 and t["id"] not in retained_ids for t in base)
        counts["censored_history_boxes"] += sum(not t["evidence"]["known"] for t in base)
        selected = row.get("selected")
        if selected in {t["id"] for t in base}:
            counts["saved_selection_observations"] += 1
            counts["saved_selection_suppressed"] += selected not in retained_ids
        current_truth = {}
        current_runs = {}
        for i, truth_id in enumerate(row["truth_ids"]):
            if i in fm:
                tid = tracks[fm[i]]["id"]
                if truth_id in last_truth and last_truth[truth_id] != tid:
                    switches += 1
                current_truth[truth_id] = tid
            else:
                length = runs.get(truth_id,0)+1
                current_runs[truth_id] = length
                longest = max(longest,length)
                if length == 1:
                    counts["truth_gap_episodes"] += 1
        last_truth, runs = current_truth, current_runs
        previous = row["index"]
    counts["truth_track_id_switches"] = switches
    counts["longest_observed_truth_gap_frames"] = longest
    return dict(counts)


def live_dataset(root, name, relative):
    data_path = root/(relative+".json")
    truth_path = root/(relative+".truth.jsonl")
    truth = {}
    for line in truth_path.open():
        t=json.loads(line)["truth"]
        key=(t["source_session"],t["frame_id"],t["source_time_ns"])
        if key in truth and truth[key] != t:
            raise ValueError("conflicting exact truth key")
        truth[key]=t
    data=json.loads(data_path.read_text())
    groups=[]; missing=0; detection_extra=0
    for cy in data["result"]["cycles"]:
        for row in cy["rows"]:
            if row["mode"] != "sim":continue
            rows=[];seen=set()
            for z in row.get("frames",[])+row.get("tail_frames",[]):
                snap=z["envelope"]["snapshot"];f=snap["frame"]
                key=(f["tracker_session"],f["frame_id"],f["source_time_ns"])
                if key in seen:continue
                seen.add(key)
                if key not in truth:missing+=1;continue
                t=truth[key]
                detections=[dict(box=[v["box"][k] for k in "xywh"]) for v in snap["detections"]]
                detection_extra+=len(detections)-len(match(t["boxes"],detections))
                sel=snap.get("selection")
                rows.append(dict(index=f["frame_id"],truth_boxes=t["boxes"],truth_ids=t["ids"],
                    selected=sel.get("track_id") if sel else None,
                    tracks=[dict(id=v["track_id"],box=[v["box"][k] for k in "xywh"],missed=v["missed_frames"],conf=v["confidence"]) for v in snap["tracks"]]))
            groups.append(annotate(sorted(rows,key=lambda x:x["index"])))
    # Unique artificial offsets keep sessions and sparse boundaries independent.
    rows=[]
    for n,g in enumerate(groups):
        for r in g:
            r["index"] += n*10**18
            rows.append(r)
    return dict(name=name,kind="sparse installed snapshots; unknown history preserved",rows=rows,
        exact_join_missing=missing,extra_detector_boxes=detection_extra,
        inputs={str(q):file_sha(q) for q in [data_path,truth_path]})


def replay_dataset(root, name, directory, truth_file):
    d=root/directory;fp=d/"frames.json";rp=d/"result.json";tp=root/truth_file
    result=json.loads(rp.read_text());alignment=result["score"]["alignment"]
    if not alignment["exact_frame_ids"] or alignment["frame_offset"] != 0 or alignment["replay_headers_unmatched"]:
        raise ValueError("exact decoded-frame identity required")
    frames=json.loads(fp.read_text());truth=[json.loads(s) for s in tp.read_text().splitlines()]
    if set(map(int,frames)) != set(range(len(truth))):raise ValueError("complete replay history required")
    rows=[dict(index=i,truth_boxes=t["boxes"],truth_ids=t["ids"],tracks=frames[str(i)],selected=None,stream_start=i==0) for i,t in enumerate(truth)]
    return dict(name=name,kind="complete exact-index saved raw NvDCF publication",rows=annotate(rows),
        exact_join_missing=0,alignment=alignment,inputs={str(q):file_sha(q) for q in [fp,rp,tp]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handoff-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();root=a.handoff_root
    datasets=[live_dataset(root,"r165 soak","r165-soak-20261117/r165-soak30"),
        live_dataset(root,"r167 startup/tail","pva-20261117/stale/r167-stale-smoke")]
    e="pva-20261117/jetson-evidence/"
    for backend in ["cuda","pva"]:
        datasets.append(replay_dataset(root,"Swarm saved "+backend,e+"nvdcf-swarm-"+backend+"-native",e+"swarm-30s/truth.jsonl"))
        datasets.append(replay_dataset(root,"Fast saved "+backend,e+"nvdcf-fast-"+backend+"-exact2",e+"fast-truth.jsonl"))
    report=dict(scope=__doc__,baseline="associated tracks plus coasts confidence>=0.2 and missed<=120; probationAge=2",
        definitions=dict(confirmed="missed=0 observations of the same ID; truth never informs filtering",age="first published frame is age 3 (baseline probation 2); larger probation is publication-delay proxy",continuity="saved selection suppression for installed samples; truth gaps/ID switches are proxies for replay with no saved selections"),options=OPTIONS,datasets=[])
    for d in datasets:
        rows=d.pop("rows");d["results"]={name:evaluate(rows,opt) for name,opt in OPTIONS.items()};report["datasets"].append(d)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    lines=["# Saved coasting counterfactuals", "", "CPU publication filters only; c is a probation proxy, not an NvDCF retest.", ""]
    for d in report["datasets"]:
        lines += ["## "+d["name"],"",d["kind"],"", "| Option | Extra removed | Matched boxes removed | Truth coverage lost | Saved selections suppressed / observations | Truth gap episodes / max frames | ID switches |", "|---|---:|---:|---:|---:|---:|---:|"]
        for name,r in d["results"].items():
            lines.append(f"| {name} | {r.get('extra_unmatched_removed',0)} | {r.get('truth_matched_boxes_removed',0)} | {r.get('truth_coverage_lost',0)} | {r.get('saved_selection_suppressed',0)} / {r.get('saved_selection_observations',0)} | {r.get('truth_gap_episodes',0)} / {r['longest_observed_truth_gap_frames']} | {r['truth_track_id_switches']} |")
        b=d["results"]["baseline"]
        lines += ["",f"Baseline: {b.get('frames',0)} frames; {b.get('baseline_truth_matched',0)} truth-matched, {b.get('baseline_extra_unmatched',0)} extra track boxes; {b.get('baseline_coast_boxes',0)} coasts; {b.get('censored_history_boxes',0)} boxes have censored histories; {d['exact_join_missing']} missing truth joins.",""]
    a.output.with_suffix('.md').write_text("\n".join(lines))
    print(a.output)

if __name__=="__main__":main()
