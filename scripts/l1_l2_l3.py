#!/usr/bin/env python3
"""L1/L2/L3 MTP fixed-depth sweep on v2 (online, oMLX). Counts/timings only; no prompt/completion text printed."""
import hashlib,json,re,statistics,time,urllib.request,urllib.error
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path.home()/'venus-heretic'
EVAL=ROOT/'eval'
WORK=ROOT/'work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64'
OUT=ROOT/'l1_l2_l3.json'
BASE='http://127.0.0.1:8000'
CHAT=BASE+'/v1/chat/completions'
MODEL='Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64'
LOG=Path.home()/'.omlx/logs/server.log'
SYSTEM='You are a helpful assistant.'
PROMPT=('Explain how a hash table works, including collisions and resizing. Keep the answer to about 250 words.')
MAX_TOKENS=128
DEPTHS=[None,1,2,3,4,5]

def log(*a, **k): print(*a, **k, flush=True)
def api(m,p,d=None,t=900):
    req=urllib.request.Request(BASE+p,data=None if d is None else json.dumps(d).encode(),headers={'Content-Type':'application/json'},method=m)
    with urllib.request.urlopen(req,timeout=t) as r: return json.loads(r.read()),r.status

def model_entry():
    ms,_=api('GET','/admin/api/models'); return [m for m in ms['models'] if m['id']==MODEL][0]

def wait_unloaded():
    for _ in range(240):
        m=model_entry()
        if not m.get('loaded') and not m.get('is_loading'): return m
        time.sleep(1)
    raise RuntimeError('model did not unload')

def load_v2():
    m=model_entry()
    if not m.get('loaded'):
        api('POST',f'/admin/api/models/{MODEL}/load',{},300)
    for _ in range(300):
        m=model_entry()
        if m.get('loaded') and not m.get('is_loading'): return m
        time.sleep(1)
    raise RuntimeError('v2 did not load')

def set_depth(d):
    r,st=api('PUT',f'/admin/api/models/{MODEL}/settings',{'mtp_fixed_depth':d},60)
    log('PUT depth',d,'http',st,'requires_reload',r.get('requires_reload'),'auto_unloaded',r.get('auto_unloaded'),'reload_deferred',r.get('reload_deferred'))
    if r.get('requires_reload'):
        wait_unloaded()
    m=load_v2()
    s=m['settings']
    assert s.get('mtp_enabled') is True, s.get('mtp_enabled')
    assert s.get('mtp_fixed_depth')==d, (s.get('mtp_fixed_depth'),d)
    log('READY depth',d,'resident',m.get('actual_size_formatted'))
    return m

def set_log_level(level):
    api('POST','/admin/api/global-settings',{'log_level':level},60)
    time.sleep(0.4)

def chat_token_count(tok,content):
    msgs=[{'role':'system','content':SYSTEM},{'role':'user','content':content}]
    enc=tok.apply_chat_template(msgs,add_generation_prompt=True,tokenize=True,enable_thinking=False,reasoning_effort='off')
    if hasattr(enc,'keys') or isinstance(enc,dict): enc=enc['input_ids']
    if hasattr(enc,'tolist'): enc=enc.tolist()
    if enc and isinstance(enc[0],list): enc=enc[0]
    return [int(i) for i in enc]

def build_content(tok,corpus_ids,target,base_text,salt=''):
    marker=f" [L1 {salt} ]\n"
    need=max(0,target-len(chat_token_count(tok,base_text+marker))-20)
    content=None; n=None
    for _ in range(8):
        filler_ids=(corpus_ids*((need//max(1,len(corpus_ids)))+2))[:max(0,need)]
        filler=tok.decode(filler_ids,skip_special_tokens=True)
        content=marker+filler+'\n\n'+base_text
        n=len(chat_token_count(tok,content)); diff=target-n
        if abs(diff)<=3: break
        need=max(0,need+diff)
    return content,n

def log_offset():
    try: return LOG.stat().st_size
    except Exception: return 0

def log_tail(off):
    try:
        with open(LOG,'r',errors='replace') as f:
            f.seek(off); return f.read()
    except Exception: return ''

MTP_RE=re.compile(r'MTP\[[^\]]+\]\s+finish=(\w+)\s+tokens=(\d+)\s+cycles=(\d+)\s+tok/cycle=([\d.]+)\s+accept=(\d+)/(\d+)\s+\(([\d.]+)%\)\s+depth\[([^\]]*)\]')
DEPTH_RE=re.compile(r'd(\d+)=(\d+)/(\d+)')

def parse_mtp(text):
    lines=[ln.strip() for ln in text.splitlines() if 'MTP[' in ln and 'finish=' in ln and 'accept=' in ln]
    parsed=[]
    for ln in lines:
        m=MTP_RE.search(ln)
        if not m: continue
        depth={}
        for dm in DEPTH_RE.finditer(m.group(8)):
            depth[int(dm.group(1))]={'accepted':int(dm.group(2)),'offered':int(dm.group(3))}
        parsed.append({'line':ln,'finish':m.group(1),'tokens':int(m.group(2)),'cycles':int(m.group(3)),'tok_per_cycle':float(m.group(4)),'accept':int(m.group(5)),'verified':int(m.group(6)),'accept_pct':float(m.group(7)),'depth':depth})
    return parsed

def stream_call(content,max_tokens=MAX_TOKENS):
    body={'model':MODEL,'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':content}],'temperature':0,'max_tokens':max_tokens,'stream':True,'stream_options':{'include_usage':True},'chat_template_kwargs':{'enable_thinking':False,'reasoning_effort':'off'}}
    def post(p):
        req=urllib.request.Request(CHAT,data=json.dumps(p).encode(),headers={'Content-Type':'application/json'},method='POST')
        return urllib.request.urlopen(req,timeout=900)
    off=log_offset(); t0=time.perf_counter(); t_first=t_last=t_end=None; usage={}; finish=None; err=None; chunks=0
    try:
        try: resp=post(body)
        except urllib.error.HTTPError as e:
            if e.code==400:
                body.pop('stream_options',None); resp=post(body)
            else: raise
        with resp:
            for raw in resp:
                now=time.perf_counter(); line=raw.decode('utf-8',errors='replace').strip()
                if not line.startswith('data:'): continue
                payload=line[5:].strip()
                if payload=='[DONE]': break
                try: ch=json.loads(payload)
                except Exception: continue
                if ch.get('usage'): usage=ch['usage']
                if ch.get('error'): err=str(ch['error'])
                for c in ch.get('choices') or []:
                    d=c.get('delta') or {}; txt=d.get('content') or d.get('reasoning_content') or ''
                    if txt:
                        if t_first is None: t_first=now
                        t_last=now; chunks+=1
                    if c.get('finish_reason'): finish=c.get('finish_reason')
        t_end=time.perf_counter()
    except Exception as e:
        err=f'{type(e).__name__}: {e}'; t_end=time.perf_counter()
    time.sleep(0.35)
    mtp=parse_mtp(log_tail(off))
    ct=int(usage.get('completion_tokens') or 0); pt=int(usage.get('prompt_tokens') or 0)
    if not ct: ct=chunks
    ttft=(t_first-t0) if t_first is not None else None
    ds=(t_last-t_first) if (t_first is not None and t_last is not None) else None
    wall=(t_end-t0) if t_end is not None else None
    decode_tok_s=round((ct-1)/ds,3) if (ds and ds>0 and ct>1) else None
    total_tok_s=round(ct/wall,3) if (wall and wall>0) else None
    rec={'prompt_tokens':pt,'completion_tokens':ct,'finish_reason':finish,'ttft_s':round(ttft,4) if ttft is not None else None,'decode_s':round(ds,4) if ds is not None else None,'decode_tok_s':decode_tok_s,'total_tok_s':total_tok_s,'wall_s':round(wall,4) if wall is not None else None,'error':err,'mtp':mtp[-1] if mtp else None,'mtp_line_count':len(mtp)}
    if rec['mtp']:
        rec['tokens_per_cycle_log']=rec['mtp']['tok_per_cycle']
        rec['accept_pct_log']=rec['mtp']['accept_pct']
        rec['accept_log']=f"{rec['mtp']['accept']}/{rec['mtp']['verified']}"
    return rec

def summarize(vals):
    vals=[v for v in vals if v is not None]
    if not vals: return None
    return {'n':len(vals),'median':round(statistics.median(vals),3),'min':round(min(vals),3),'max':round(max(vals),3)}

def main():
    t_start=time.time()
    tok=AutoTokenizer.from_pretrained(str(WORK),trust_remote_code=True)
    corpus_ids=tok.encode((EVAL/'quality_corpus.txt').read_text(),add_special_tokens=False)
    out={'model_id':MODEL,'settings':{},'depths':{},'l2':{},'l3':{},'elapsed_s':None}
    # make unique per call salt; context prompts built on demand
    try:
        set_log_level('info')
        log('LOG_LEVEL info')
        for d in DEPTHS:
            m=set_depth(d)
            out['settings'][str(d)]={'resident':m.get('actual_size_formatted'),'mtp_enabled':m['settings'].get('mtp_enabled'),'mtp_fixed_depth':m['settings'].get('mtp_fixed_depth'),'mtp_adaptive_max_depth':m['settings'].get('mtp_adaptive_max_depth')}
            # short warm-up after reload
            w=stream_call(f"{PROMPT} [warm d={d}]",max_tokens=16)
            log('WARM depth',d,'err',w['error'],'tok',w['completion_tokens'],'ttft',w['ttft_s'],'decode',w['decode_tok_s'],'mtp',bool(w['mtp']))
            rows=[]
            for rep in range(1,4):
                for rung in (0,8192):
                    salt=f'd={d} rep={rep} rung={rung} id={time.time_ns()}'
                    if rung==0:
                        content=f"{PROMPT} {salt}"; local_n=len(chat_token_count(tok,content))
                    else:
                        content,local_n=build_content(tok,corpus_ids,rung,PROMPT,salt=salt)
                    rec=stream_call(content,max_tokens=MAX_TOKENS)
                    rec.update({'depth_setting':d,'rep':rep,'rung':rung,'local_tokens':local_n,'prompt_sha16':hashlib.sha256(content.encode()).hexdigest()[:16]})
                    rows.append(rec)
                    mtp=rec.get('mtp') or {}
                    log('L1 depth',d,'rep',rep,'rung',rung,'pt',rec['prompt_tokens'],'ct',rec['completion_tokens'],'ttft',rec['ttft_s'],'dec_toks',rec['decode_tok_s'],'tok/cyc',rec.get('tokens_per_cycle_log'),'acc',rec.get('accept_pct_log'),'err',rec['error'])
            out['depths'][str(d)]={'rows':rows}
            # save incremental
            OUT.write_text(json.dumps(out,indent=1))
        # summaries by depth/rung
        for d in DEPTHS:
            rows=out['depths'][str(d)]['rows']
            s={}
            for rung in (0,8192):
                rr=[r for r in rows if r['rung']==rung]
                s[str(rung)]={
                    'decode_tok_s':summarize([r['decode_tok_s'] for r in rr]),
                    'tokens_per_cycle':summarize([r.get('tokens_per_cycle_log') for r in rr]),
                    'accept_pct':summarize([r.get('accept_pct_log') for r in rr]),
                    'ttft_s':summarize([r['ttft_s'] for r in rr]),
                    'completion_tokens':summarize([r['completion_tokens'] for r in rr]),
                    'errors':[r['error'] for r in rr if r['error']],
                    'mtp_missing':sum(1 for r in rr if not r.get('mtp')),
                }
            out['depths'][str(d)]['summary']=s
            log('SUMMARY depth',d,json.dumps(s))
        # L2: aggregate depth positions from depth=5 calls (and all fixed-depth)
        def pos_stats(rows):
            agg={}
            for r in rows:
                mtp=r.get('mtp') or {}
                for k,v in (mtp.get('depth') or {}).items():
                    k=int(k); a=agg.setdefault(k,{'accepted':0,'offered':0}); a['accepted']+=v['accepted']; a['offered']+=v['offered']
            res=[]
            for k in sorted(agg):
                x=agg[k]; res.append({'position':k,'accepted':x['accepted'],'offered':x['offered'],'accept_rate':round(x['accepted']/x['offered'],4) if x['offered'] else None})
            return res
        all_fixed_rows=[r for d in (1,2,3,4,5) for r in out['depths'][str(d)]['rows']]
        d5_rows=out['depths']['5']['rows']
        out['l2']={'depth5_by_position':pos_stats(d5_rows),'all_fixed_by_position':pos_stats(all_fixed_rows),'adaptive_null_by_position':pos_stats(out['depths']['None']['rows'])}
        log('L2',json.dumps(out['l2']))
        # L3: winner by median 8k decode tok/s, tie-break by 0k
        def med8(d):
            s=out['depths'][str(d)]['summary']['8192']['decode_tok_s']; return s['median'] if s else -1
        def med0(d):
            s=out['depths'][str(d)]['summary']['0']['decode_tok_s']; return s['median'] if s else -1
        winner=max(DEPTHS,key=lambda d:(med8(d),med0(d)))
        out['l3']={'winner':winner,'by_depth':{str(d):{'median_0k':med0(d),'median_8k':med8(d)} for d in DEPTHS}}
        log('WINNER',winner)
        # ensure winner loaded and measure 32k 3 repeats
        m=set_depth(winner)
        warm=stream_call(f"{PROMPT} [warm32 d={winner}]",max_tokens=16)
        rows32=[]
        for rep in range(1,4):
            salt=f'32k d={winner} rep={rep} id={time.time_ns()}'
            content,local_n=build_content(tok,corpus_ids,32768,PROMPT,salt=salt)
            rec=stream_call(content,max_tokens=MAX_TOKENS)
            rec.update({'depth_setting':winner,'rep':rep,'rung':32768,'local_tokens':local_n,'prompt_sha16':hashlib.sha256(content.encode()).hexdigest()[:16]})
            rows32.append(rec)
            log('L3 32k rep',rep,'pt',rec['prompt_tokens'],'ct',rec['completion_tokens'],'ttft',rec['ttft_s'],'dec_toks',rec['decode_tok_s'],'tok/cyc',rec.get('tokens_per_cycle_log'),'acc',rec.get('accept_pct_log'),'err',rec['error'])
        out['l3']['rung32k']={'rows':rows32,'decode_tok_s':summarize([r['decode_tok_s'] for r in rows32]),'tokens_per_cycle':summarize([r.get('tokens_per_cycle_log') for r in rows32]),'accept_pct':summarize([r.get('accept_pct_log') for r in rows32]),'ttft_s':summarize([r['ttft_s'] for r in rows32]),'errors':[r['error'] for r in rows32 if r['error']]}
        out['l3']['projected']={}
        s8=out['depths'][str(winner)]['summary']['8192']
        s0=out['depths'][str(winner)]['summary']['0']
        out['l3']['projected']={'0k_measured':s0['decode_tok_s'],'8k_measured':s8['decode_tok_s'],'32k_measured':out['l3']['rung32k']['decode_tok_s']}
        log('L3',json.dumps(out['l3']))
    finally:
        try:
            set_log_level('warning'); log('LOG_LEVEL warning')
        except Exception as e: log('log restore error',e)
        try:
            m=load_v2(); log('FINAL loaded',m.get('loaded'),'actual',m.get('actual_size_formatted'),'depth',m['settings'].get('mtp_fixed_depth'),'mtp',m['settings'].get('mtp_enabled'))
        except Exception as e: log('final load error',e)
    out['elapsed_s']=round(time.time()-t_start,1)
    OUT.write_text(json.dumps(out,indent=1))
    log('WROTE',OUT,'elapsed',out['elapsed_s'])

if __name__=='__main__':
    main()
