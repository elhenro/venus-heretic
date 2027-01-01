#!/usr/bin/env python3
import json,urllib.request,urllib.parse,hashlib,pathlib
from transformers import AutoTokenizer
HOME=pathlib.Path.home(); EVAL=HOME/'venus-heretic/eval'; V1=HOME/'venus-heretic/work/Agent-Venus-35BA3B-Heretic-v1-work'
tok=AutoTokenizer.from_pretrained(str(V1),use_fast=True)
def take(text,target):
 ids=tok.encode(text,add_special_tokens=False)
 if len(ids)<=target: return text
 lo,hi=0,len(text)
 while lo<hi:
  mid=(lo+hi+1)//2
  if len(tok.encode(text[:mid],add_special_tokens=False))<=target: lo=mid
  else: hi=mid-1
 return text[:lo]
# German: different article from quality corpus (quality used Künstliche Intelligenz)
url='https://de.wikipedia.org/w/api.php?'+urllib.parse.urlencode({'action':'query','prop':'extracts','explaintext':1,'titles':'Maschinelles Lernen','format':'json','formatversion':2})
try:
 import os
 if os.path.exists('/tmp/ood_dewiki.json'): de=json.load(open('/tmp/ood_dewiki.json'))
 else:
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
  with urllib.request.urlopen(req,timeout=20) as r: de=json.load(r)
 german=list(de['query']['pages'].values())[0]['extract']
except Exception as e:
 print('warn German fetch failed',e); german=(EVAL/'quality_corpus.txt').read_text()[:0]
# Code: local source files not used by quality_corpus
files=[HOME/'venus-heretic/y_eval.py',HOME/'venus-heretic/y1_build_ple2.py',HOME/'venus-heretic/x1_x3_offline.py',HOME/'venus-heretic/w4_eval.py',HOME/'venus-heretic/m0_micro.py',HOME/'venus-heretic/x5_ple.py']
code='\n\n'.join(p.read_text(errors='ignore') for p in files if p.exists())
parts=[take(german,4000),take(code,4000)]
text='\n\n### OOD SECTION: GERMAN ###\n\n'+parts[0]+'\n\n### OOD SECTION: PYTHON CODE ###\n\n'+parts[1]+'\n'
out=EVAL/'ood_corpus.txt'; out.write_text(text)
ids=tok.encode(text,add_special_tokens=False)
meta={'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'tokens':len(ids),'sections':{'german':len(tok.encode(parts[0],add_special_tokens=False)),'code':len(tok.encode(parts[1],add_special_tokens=False))},'sources':{'german':'de.wikipedia Maschinelles Lernen (different from quality_corpus Künstliche Intelligenz)','code':[str(p.relative_to(HOME)) for p in files if p.exists()]}}
(EVAL/'ood_corpus.json').write_text(json.dumps(meta,indent=1)); print(json.dumps(meta,indent=1))
