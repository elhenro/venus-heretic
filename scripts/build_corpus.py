import hashlib, json, os, pathlib, re
from transformers import AutoTokenizer
MODEL=pathlib.Path.home()/".omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP"
OUT=pathlib.Path.home()/"venus-heretic/eval/quality_corpus.txt"
tok=AutoTokenizer.from_pretrained(str(MODEL), use_fast=True)
# German source fetched from de.wikipedia (Künstliche Intelligenz)
german=json.load(open('/tmp/dewiki.json'))
german=list(german['query']['pages'].values())[0]['extract']
# Python source: local repository files
py_parts=[]
for p in [pathlib.Path.home()/"omlx-bench/omlx_compare.py", pathlib.Path.home()/"heretic-macos-src/src/heretic/model.py", pathlib.Path.home()/"venus-heretic/merge_adapter.py"]:
    if p.exists(): py_parts.append(p.read_text(errors="ignore"))
python_src="\n\n".join(py_parts)
# English docs: local README/REFERENCE files
doc_parts=[]
for p in [pathlib.Path.home()/"heretic-macos-src/REFERENCE.md", pathlib.Path.home()/"heretic-macos-src/README.md"]:
    if p.exists(): doc_parts.append(p.read_text(errors="ignore"))
english_docs="\n\n".join(doc_parts)
# fallback if docs short
if len(english_docs) < 25000:
    english_docs += "\n\n" + py_parts[0]
def take_tokens(text, target):
    # binary search longest char prefix with <= target tokens; use small margin
    ids=tok.encode(text, add_special_tokens=False)
    if len(ids) <= target: return text
    lo,hi=0,len(text)
    while lo<hi:
        mid=(lo+hi+1)//2
        n=len(tok.encode(text[:mid], add_special_tokens=False))
        if n<=target: lo=mid
        else: hi=mid-1
    return text[:lo]
target=16000//3
parts=[take_tokens(german,target), take_tokens(python_src,target), take_tokens(english_docs,target)]
text="\n\n### SECTION: GERMAN PROSE ###\n\n"+parts[0]+"\n\n### SECTION: PYTHON SOURCE ###\n\n"+parts[1]+"\n\n### SECTION: ENGLISH DOCS ###\n\n"+parts[2]+"\n"
ids=tok.encode(text, add_special_tokens=False)
OUT.write_text(text)
sha=hashlib.sha256(OUT.read_bytes()).hexdigest()
meta={"path":str(OUT),"sha256":sha,"bytes":OUT.stat().st_size,"chars":len(text),"tokens":len(ids),"target_sections_tokens":target,"section_tokens":{"german":len(tok.encode(parts[0],add_special_tokens=False)),"python":len(tok.encode(parts[1],add_special_tokens=False)),"english_docs":len(tok.encode(parts[2],add_special_tokens=False))}}
(OUT.with_suffix(".json")).write_text(json.dumps(meta,indent=1))
print(json.dumps(meta,indent=1))
