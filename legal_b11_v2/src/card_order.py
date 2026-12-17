"""List eligible cards, preferring devices without a project job and low utilization."""
import fcntl
import os
from pathlib import Path
import sys


def occupied(path):
    try:
        with path.open('r') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def candidates(rows,logs):
    cards=[]
    for line in rows:
        try:
            name,mem,load=map(str.strip,line.split(','))
            free=int(mem)
        except ValueError:
            continue
        if not name.startswith('GPU-') or free<61440:continue
        active=any(occupied(logs/f'{kind}-{name}.lock') for kind in ('card','secondary'))
        cards.append((active,int(load) if load.isdigit() else 101,-free,name))
    return [card[-1] for card in sorted(cards)]


if __name__=='__main__':
    for name in candidates(sys.stdin,Path(os.environ['W'])/'logs'):
        print(name)
