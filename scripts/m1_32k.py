#!/usr/bin/env python3
"""M1: 3 interleaved repeats null vs depth1 at 32k, fresh cache each, 128 tokens. log_level left warning."""
import json,time
from pathlib import Path
from transformers import AutoTokenizer
import l1_l2_l3 as L
R=Path.home()/'venus-heretic'; EVAL=L.EVAL; WORK=L.WORK; OUT=R/'m1_32k.json'
BASE_SYSTEM=L.SYSTEM
tok=AutoTokenizer.from_pretrained(str(WORK),trust_remote_code=True)
corpus_ids=tok.encode((EVAL/'quality_corpus.txt').read_text(),add_special_tokens=False)
out={'model_id':L.MODEL,'rung':32768,'order':[],'rows':[],'summary':{},'log_level':'warning'}
try:
    for rep in range(1,4):
        for d in (None,1):
            L.SYSTEM=f"{BASE_SYSTEM} [M1 system id={time.time_ns()}]"
            L.set_depth(d); time.sleep(0.5)
            salt=f'M1 rep={rep} cfg={d} id={time.time_ns()}'
            content,n=L.build_content(tok,corpus_ids,32768,L.PROMPT,salt=salt)
            rec=L.stream_call(content,max_tokens=128)
            rec.update({'depth_setting':d,'rep':rep,'rung':32768,'local_tokens':n})
            out['order'].append({'rep':rep,'depth_setting':d})
            out['rows'].append(rec)
            print('M1 rep',rep,'cfg',d,'pt',rec['prompt_tokens'],'ct',rec['completion_tokens'],'ttft',rec['ttft_s'],'dec',rec['decode_tok_s'],'tpc',rec.get('tokens_per_cycle_log'),'acc',rec.get('accept_pct_log'),'err',rec['error'],flush=True)
            OUT.write_text(json.dumps(out,indent=1))
finally:
    try: L.set_log_level('warning')
    except Exception: pass
    L.load_v2()
    print('FINAL depth',L.model_entry()['settings'].get('mtp_fixed_depth'),'loaded',L.model_entry().get('loaded'),flush=True)
# summarize
import statistics
for key in ('None','1'):
    rows=[r for r in out['rows'] if str(r['depth_setting'])==key]
    def st(vals):
        vals=[v for v in vals if v is not None]
        return {'median':round(statistics.median(vals),3),'min':round(min(vals),3),'max':round(max(vals),3)} if vals else None
    out['summary'][key]={'decode_tok_s':st([r['decode_tok_s'] for r in rows]),'ttft_s':st([r['ttft_s'] for r in rows]),'tokens_per_cycle':st([r.get('tokens_per_cycle_log') for r in rows]),'accept_pct':st([r.get('accept_pct_log') for r in rows]),'completion_tokens':st([r['completion_tokens'] for r in rows]),'errors':[r['error'] for r in rows if r['error']]}
print('SUMMARY',json.dumps(out['summary'],indent=1),flush=True)
OUT.write_text(json.dumps(out,indent=1)); print('WROTE',OUT,flush=True)
