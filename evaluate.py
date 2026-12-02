"""Evaluate MOT identities or manually marked crossing events."""
import argparse
import csv
import json
from pathlib import Path


def evaluate_events(predicted, truth, tolerance):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    def read(path):
        with open(path,encoding='utf-8-sig',newline='') as f:
            return [r for r in csv.DictReader(f) if r['type'] == 'cross']
    pred, gt = read(predicted), read(truth)
    matches = []
    if pred and gt:
        # Large penalty makes assignment maximize valid match count before timing precision.
        penalty = (len(pred)+len(gt)+1)*(tolerance+1)
        cost = np.full((len(gt),len(pred)),penalty)
        for i,g in enumerate(gt):
            for j,r in enumerate(pred):
                dt = abs(float(g['time'])-float(r['time']))
                if g['direction'] == r['direction'] and dt <= tolerance:
                    cost[i,j] = dt
        rows,cols = linear_sum_assignment(cost)
        matches = [(int(i),int(j),float(cost[i,j])) for i,j in zip(rows,cols) if cost[i,j] < penalty]
    tp = len(matches)
    matched_gt = {a for a,b,c in matches}; matched_pred = {b for a,b,c in matches}
    return dict(tp=tp,fp=len(pred)-tp,fn=len(gt)-tp,precision=tp/len(pred) if pred else None,recall=tp/len(gt) if gt else None,mean_time_error_seconds=sum(c for a,b,c in matches)/tp if tp else None,missed=[g for i,g in enumerate(gt) if i not in matched_gt],false_events=[r for i,r in enumerate(pred) if i not in matched_pred])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode',required=True)
    event = sub.add_parser('events')
    event.add_argument('--prediction',required=True); event.add_argument('--gt',required=True)
    event.add_argument('--tolerance',type=float,default=0.5)
    mot = sub.add_parser('mot')
    mot.add_argument('--prediction',required=True); mot.add_argument('--gt',required=True)
    mot.add_argument('--iou',type=float,default=0.5)
    p.add_argument('--output',default='reports/evaluation.json')
    args = p.parse_args()
    if args.mode == 'events':
        if args.tolerance < 0:
            p.error('tolerance must be nonnegative')
        result = evaluate_events(args.prediction,args.gt,args.tolerance)
    else:
        if not 0 < args.iou <= 1:
            p.error('iou must be in (0,1]')
        import motmetrics as mm
        import numpy as np

        # motmetrics 1.4 uses asfarray, which NumPy 2 removed.
        if not hasattr(np, "asfarray"):
            np.asfarray = lambda values: np.asarray(values, dtype=float)
        # Input: MOTChallenge 10 columns, frame/id are 1-based, GT confidence=1.
        gt = mm.io.loadtxt(args.gt,fmt='mot15-2D',min_confidence=1)
        pred = mm.io.loadtxt(args.prediction,fmt='mot15-2D')
        # Ignore predictions after the last annotated frame.
        if not gt.empty:
            last_frame = gt.index.get_level_values(0).max()
            pred = pred[pred.index.get_level_values(0) <= last_frame]
        accumulator = mm.utils.compare_to_groundtruth(gt,pred,'iou',distth=1-args.iou)
        metrics = ['idf1','idp','idr','mota','motp','num_switches','num_misses','num_false_positives','num_objects']
        table = mm.metrics.create().compute(accumulator,metrics=metrics,name='video')
        result = json.loads(table.to_json(orient='index'))['video']
        result['note'] = 'MOTP is mean IoU distance (lower is better). Scores are fractions. Single-class fully annotated video only; no MOTChallenge distractor/ignore-region filtering.'
    output = Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
