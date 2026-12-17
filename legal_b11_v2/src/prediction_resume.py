"""Recover only an interrupted final append to an unfinished prediction journal."""
import json
import os

from pack import digest


def verified_ids(path, allowed, model_hash):
    if not path.exists():
        return set()
    complete=path.parent/'complete.json'
    if complete.exists():
        data=json.loads(complete.read_text())
        if data['sha256']!=digest(path) or data['n']!=len(allowed):
            raise ValueError(f'completed prediction journal changed: {path}')
    done=set()
    with path.open('r+b') as stream:
        while True:
            start=stream.tell()
            line=stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                if complete.exists():
                    raise ValueError(f'incomplete final line in committed run: {path}')
                # Each generate call appends precisely one JSON row and one newline.
                recovered=path.with_name(f'interrupted-tail-{start}.bin')
                recovered.write_bytes(line)
                stream.truncate(start)
                stream.flush()
                os.fsync(stream.fileno())
                break
            row=json.loads(line)
            key=row['id']
            if key not in allowed or key in done or row['model_hash']!=model_hash:
                raise ValueError(f'inconsistent prediction row at {start}: {path}')
            done.add(key)
    return done
