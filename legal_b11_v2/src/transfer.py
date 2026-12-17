"""Export optimizer-event scalars into W for local-only TensorBoard."""
import json,os,sys
from pathlib import Path
W=Path(os.environ['W']);sys.path.insert(0,str(W/'deps/tensorboard'))
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
import time
for p in (W/'checkpoints').glob('*/*/*/events.jsonl'):
    target=W/'logs/tensorboard'/p.parent.relative_to(W/'checkpoints');target.mkdir(exist_ok=True,parents=True)
    marker=target/'offset';offset=int(marker.read_text()) if marker.exists() else 0
    data=p.read_bytes()[offset:];data=data[:data.rfind(b'\n')+1]
    if not data:continue
    writer=EventFileWriter(str(target))
    for line in data.splitlines():
        r=json.loads(line)
        if 'step' not in r:continue
        vals=[Summary.Value(tag=k,simple_value=float(v)) for k,v in r.items() if type(v) in (float,int) and k!='step']
        writer.add_event(Event(wall_time=time.time(),step=r['step'],summary=Summary(value=vals)))
    writer.close();marker.write_text(str(offset+len(data)))
