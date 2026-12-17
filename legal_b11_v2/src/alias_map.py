"""Create exact legal-title aliases only for unambiguous full titles present in the statutes."""
import collections,json,re,unicodedata
from laws import W
from unify import records
def main():
    mapping=collections.defaultdict(set)
    for fn in ['laws_index.jsonl','word_index_supplement.jsonl','word_historical_supplement.jsonl']:
        for r in records(W/'processed'/fn):
            title=unicodedata.normalize('NFKC',r['title']).strip()
            # Preserve revision qualifiers. Only add a shorter spelling as an exact key.
            if title.startswith('中华人民共和国') and len(title)>9:
                alias=title[len('中华人民共和国'):]
                if '《' not in alias and '》' not in alias:mapping[alias].add(title)
    aliases={k:next(iter(v)) for k,v in mapping.items() if len(v)==1}
    (W/'configs/legal_aliases.json').write_text(json.dumps(aliases,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
