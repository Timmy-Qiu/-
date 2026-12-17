import json,re,unicodedata
NUM=r'[零〇一二两三四五六七八九十百千万\d]+'
CIT=re.compile(rf'《(?P<law>[^《》\n]{{2,100}})》第(?P<article>{NUM})条(?:之(?P<sub>{NUM}))?(?:第(?P<clause>{NUM})款)?(?:第(?P<item>{NUM})项)?')
def number(s):
    if s is None:return None
    chars='零一二三四五六七八九';s=s.replace('〇','零').replace('两','二')
    if s.isdigit():return int(s)
    if all(c in chars for c in s):return int(''.join(str(chars.index(c)) for c in s))
    n=sec=d=0
    for c in s:
        if c in chars:d=chars.index(c)
        elif c=='万':n+=(sec+d)*10000;sec=d=0
        elif c in '十百千':sec+=(d or 1)*{'十':10,'百':100,'千':1000}[c];d=0
        else:return None
    return n+sec+d
def citation(s):
    s=unicodedata.normalize('NFKC',s).strip()
    m=CIT.fullmatch(s)
    if not m:return None
    law=m['law']; aliases={'刑法':'中华人民共和国刑法','民法典':'中华人民共和国民法典','劳动法':'中华人民共和国劳动法','劳动合同法':'中华人民共和国劳动合同法'}
    return (aliases.get(law,law),*(number(m[k]) for k in ['article','sub','clause','item']))
def cite_reward(pred,golds):
    parsed=citation(pred)
    if not parsed:return 0.
    targets={c for g in golds if (c:=citation(g)) is not None}
    if not targets:return 0.
    if parsed in targets:return 1.1
    if any(c[0]==parsed[0] for c in targets):return .5
    return .1
def set_f1(a,b):
    a,b=set(a),set(b)
    return 2*len(a&b)/(len(a)+len(b)) if a or b else 1.
def reward(task,pred,gold):
    if task=='citation':return cite_reward(pred,gold)/1.1
    if task=='choice':return float(pred.strip()==gold)
    if task=='joint':
        try:
            j=json.loads(pred)
            if not all(isinstance(j.get(k),list) for k in ('articles','charges')):return 0.
            return .5*set_f1(j['articles'],gold['articles'])+.5*set_f1(j['charges'],gold['charges'])
        except (ValueError,TypeError,KeyError,AttributeError):return 0.
    raise ValueError(task)
