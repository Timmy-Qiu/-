from pathlib import Path
import json
from reward import citation as original,reward as original_reward
ALIASES=json.loads((Path(__file__).resolve().parents[1]/'configs/legal_aliases.json').read_text())
def citation(s):
    ref=original(s)
    return (ALIASES.get(ref[0],ref[0]),*ref[1:]) if ref else None
def reward(task,pred,gold):
    if task!='citation':return original_reward(task,pred,gold)
    ref=citation(pred);g={v for a in gold if (v:=citation(a))}
    if not ref or not g:return 0.
    return 1. if ref in g else (.5 if any(a[0]==ref[0] for a in g) else .1)/1.1
