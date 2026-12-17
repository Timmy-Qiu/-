"""Normalize nested book-title marks for evaluation of judicial interpretations."""
from citation_v2 import citation as training_citation
from reward import CIT


def normalize_titles(text):
    depth=0
    chars=[]
    for char in text:
        if char=='《':
            chars.append('〈' if depth else char)
            depth+=1
        elif char=='》':
            depth=max(0,depth-1)
            chars.append('〉' if depth else char)
        else:
            chars.append(char)
    return ''.join(chars)


def citation(text):
    return training_citation(normalize_titles(text))


def refs(text):
    return {c for match in CIT.finditer(normalize_titles(text)) if (c:=training_citation(match[0]))}
