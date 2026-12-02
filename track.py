"""Video tracking, trajectory export and event analysis. See README.md."""
import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path


def side(point, line):
    x, y = point
    a, b, c, d = line
    return ((c-a)*(y-b)-(d-b)*(x-a))/max(math.hypot(c-a, d-b), 1e-9)


class Analytics:
    def __init__(self, line=None, roi=None, margin=8, max_gap=1.0):
        self.line, self.roi, self.margin, self.max_gap = line, roi, margin, max_gap
        self.states = {}

    def update(self, identity, point, timestamp, frame):
        state = self.states.setdefault(identity, {})
        events = []
        if timestamp-state.get('last', timestamp) > self.max_gap:
            state.clear()  # An unseen interval is not evidence of a crossing or dwell.
        state['last'] = timestamp
        if self.line:
            distance = side(point, self.line)
            current = 1 if distance > self.margin else -1 if distance < -self.margin else 0
            previous = state.get('side', 0)
            if current and previous and current != previous:
                a,b,c,d = self.line
                old = state['point']
                old_distance = side(old, self.line)
                ratio = old_distance/(old_distance-distance)
                intersection = (old[0]+ratio*(point[0]-old[0]), old[1]+ratio*(point[1]-old[1]))
                along = ((intersection[0]-a)*(c-a)+(intersection[1]-b)*(d-b))/((c-a)**2+(d-b)**2)
                if 0 <= along <= 1:
                    events.append(dict(frame=frame,time=timestamp,id=identity,type='cross',direction=f'{previous}_to_{current}',duration=''))
            if current:
                state['side'], state['point'] = current, point
        if self.roi:
            x1,y1,x2,y2 = self.roi
            inside = x1 <= point[0] <= x2 and y1 <= point[1] <= y2
            if inside and 'entered' not in state:
                state['entered'] = timestamp
                events.append(dict(frame=frame,time=timestamp,id=identity,type='enter',direction='',duration=''))
            elif not inside and 'entered' in state:
                events.append(dict(frame=frame,time=timestamp,id=identity,type='exit',direction='',duration=timestamp-state.pop('entered')))
        return events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='One local video; each run starts a fresh tracker')
    p.add_argument('--model', default='yolo26n.pt')
    p.add_argument('--tracker', default='bytetrack.yaml')
    p.add_argument('--output', default='results/stage')
    p.add_argument('--classes', type=int, nargs='+', default=[0])
    p.add_argument('--conf', type=float, default=0.4)
    p.add_argument('--iou', type=float, default=0.7)
    p.add_argument('--imgsz', type=int, default=1920)
    p.add_argument('--device', default='0', help='0 for CUDA; cpu for CPU')
    p.add_argument('--line', type=float, nargs=4, help='Normalized x1 y1 x2 y2')
    p.add_argument('--roi', type=float, nargs=4, help='Normalized rectangular x1 y1 x2 y2')
    p.add_argument('--margin', type=float, default=8, help='Line dead band in source pixels')
    p.add_argument('--max-gap', type=float, default=1.0)
    p.add_argument('--trail', type=int, default=40)
    p.add_argument('--no-video', action='store_true')
    args = p.parse_args()
    if args.margin < 0 or args.max_gap <= 0 or args.trail < 1:
        p.error('margin must be nonnegative; max-gap and trail must be positive')
    import time
    import cv2
    from ultralytics import YOLO
    source = Path(args.source).resolve()
    if not source.is_file():
        p.error(f'Video does not exist: {source}')
    for name in ('line','roi'):
        values = getattr(args,name)
        if values and (any(v < 0 or v > 1 for v in values) or values[:2] == values[2:]):
            p.error(f'Invalid normalized {name}')
    if args.roi and (args.roi[0] >= args.roi[2] or args.roi[1] >= args.roi[3]):
        p.error('ROI must have x1<x2 and y1<y2')
    requested = Path(args.output).resolve()
    out = requested
    suffix = 1
    # Reserve a new directory atomically, including when two runs start together.
    while True:
        try:
            out.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            out = requested.with_name(f'{requested.name}{suffix}')
            suffix += 1
    args.output = str(out)
    print(f'Results directory: {out}', flush=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError('Cannot open video')
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Video FPS is unavailable; convert to constant-frame-rate video first')
    w,h = int(capture.get(3)), int(capture.get(4))
    def pixels(values):
        return [v*(w if i%2 == 0 else h) for i,v in enumerate(values)] if values else None
    analytics = Analytics(pixels(args.line),pixels(args.roi),args.margin,args.max_gap)
    model = YOLO(args.model)
    writer = None
    if not args.no_video:
        writer = cv2.VideoWriter(str(out/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():
            raise RuntimeError('Cannot initialize mp4v video writer; try --no-video')
    trails = defaultdict(lambda: deque(maxlen=args.trail))
    last_seen = {}
    counts = defaultdict(int)
    frame_index = 0
    inference_seconds = 0.0
    start = time.perf_counter()
    try:
        with (out/'tracks.csv').open('w',newline='',encoding='utf-8-sig') as tf, (out/'events.csv').open('w',newline='',encoding='utf-8-sig') as ef, (out/'mot.txt').open('w',encoding='utf-8') as mf:
            tracks = csv.DictWriter(tf,fieldnames=['frame','time','id','class','confidence','x1','y1','x2','y2'])
            events = csv.DictWriter(ef,fieldnames=['frame','time','id','type','direction','duration'])
            tracks.writeheader(); events.writeheader()
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                frame_index += 1
                timestamp = (frame_index-1)/fps
                for identity in list(last_seen):
                    if timestamp-last_seen[identity] > args.max_gap:
                        state = analytics.states.pop(identity,{})
                        if 'entered' in state:
                            events.writerow(dict(frame=frame_index,time=last_seen[identity],id=identity,type='interrupted',direction='',duration=last_seen[identity]-state['entered']))
                            counts['interrupted'] += 1
                        trails.pop(identity,None)
                        last_seen.pop(identity,None)
                before = time.perf_counter()
                result = model.track(image,persist=True,tracker=args.tracker,classes=args.classes,conf=args.conf,iou=args.iou,imgsz=args.imgsz,device=args.device,verbose=False)[0]
                inference_seconds += time.perf_counter()-before
                canvas = result.plot() if writer else None
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    for box, identity, cls, confidence in zip(boxes.xyxy.cpu().tolist(),boxes.id.int().cpu().tolist(),boxes.cls.int().cpu().tolist(),boxes.conf.cpu().tolist()):
                        x1,y1,x2,y2 = box
                        tracks.writerow(dict(frame=frame_index,time=timestamp,id=identity,**{'class':cls},confidence=confidence,x1=x1,y1=y1,x2=x2,y2=y2))
                        mf.write(f'{frame_index},{identity},{x1:.3f},{y1:.3f},{x2-x1:.3f},{y2-y1:.3f},{confidence:.6f},-1,-1,-1\n')
                        point = ((x1+x2)/2,y2)
                        if timestamp-last_seen.get(identity,timestamp) > args.max_gap:
                            trails[identity].clear()
                        last_seen[identity] = timestamp
                        trails[identity].append(tuple(map(int,point)))
                        for event in analytics.update(identity,point,timestamp,frame_index):
                            events.writerow(event)
                            counts[event['type']+(':'+event['direction'] if event['direction'] else '')] += 1
                        if writer and len(trails[identity]) > 1:
                            import numpy as np
                            cv2.polylines(canvas,[np.array(trails[identity],dtype=np.int32)],False,(0,255,255),2)
                # Bound memory for long videos. Tracker identity re-use after this gap is a new visit.
                for identity in list(last_seen):
                    if timestamp-last_seen[identity] > max(10,args.max_gap):
                        del last_seen[identity]; trails.pop(identity,None); analytics.states.pop(identity,None)
                if writer:
                    if analytics.line:
                        a,b,c,d = map(int,analytics.line)
                        cv2.line(canvas,(a,b),(c,d),(255,0,255),2)
                    if analytics.roi:
                        a,b,c,d = map(int,analytics.roi)
                        cv2.rectangle(canvas,(a,b),(c,d),(255,255,0),2)
                    cv2.putText(canvas,str(dict(counts)),(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),2)
                    writer.write(canvas)
                if frame_index%100 == 0:
                    print(f'Processed {frame_index} frames',flush=True)
    finally:
        capture.release()
        if writer:
            writer.release()
    elapsed = time.perf_counter()-start
    if frame_index == 0:
        raise RuntimeError('No frames decoded')
    summary = dict(source=str(source),frames=frame_index,source_fps=fps,counts=dict(counts),wall_seconds=elapsed,end_to_end_fps=frame_index/elapsed,tracking_fps_including_first_call=frame_index/max(inference_seconds,1e-9),unfinished_roi_visits=[dict(id=i,observed_duration=(frame_index-1)/fps-s['entered'],censored=True) for i,s in analytics.states.items() if 'entered' in s],arguments=vars(args))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
