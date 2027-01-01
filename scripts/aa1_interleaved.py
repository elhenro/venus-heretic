#!/usr/bin/env python3
"""AA1: interleaved offline decode speed, v1 vs ple2bit-gs64, 0k/32k, 3 repeats, salted prompts, 128 tokens."""
import gc,importlib,json,statistics,time
from pathlib import Path
import mlx.core as mx
ROOT=Path.home()/'venus-heretic'; EVAL=ROOT/'eval'; OUT=ROOT/'aa1_interleaved.json'
V1=ROOT/'work/Agent-Venus-35BA3B-Heretic-v1-work'
GS64=ROOT/'work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64'
SYSTEM='You are a helpful assistant.'
BASE=("Explain how a hash table works, including collisions and resizing. Keep the answer to about 250 words.")
RUNGS=[0,32768]; NTOK=128; REPS=3
def log(*a, **k): print(*a, **k, flush=True)
def load_dir(model_dir):
    from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch, configure_qwen4_exp_runtime
    apply_mlx_vlm_qwen4_exp_compat_patch()
    try:
        from omlx.patches.qwen35_ssm_mask import apply_qwen35_ssm_mask_patch; apply_qwen35_ssm_mask_patch()
    except Exception: pass
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch,set_mtp_active,set_mtp_depth
    set_mtp_active(True); set_mtp_depth(3); apply_mlx_lm_mtp_patch()
    try:
        from omlx.patches.mlx_vlm_mtp import apply_mlx_vlm_mtp_patch,apply_mlx_vlm_mtp_runtime_patch,set_mtp_attach_enabled
        set_mtp_attach_enabled(True); apply_mlx_vlm_mtp_patch(); apply_mlx_vlm_mtp_runtime_patch('qwen4_moe')
    except Exception: pass
    configure_qwen4_exp_runtime(model_dir,mode='resident',mtp_enabled=True)
    import mlx_vlm.utils as vu
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load,_strip_audio_config_if_orphaned,_strip_vision_config_if_orphaned
    with (_strip_audio_config_if_orphaned(model_dir),_strip_vision_config_if_orphaned(model_dir),_force_qwen4_exp_sanitize_on_load(model_dir)):
        model,processor=vu.load(str(model_dir),lazy=True,trust_remote_code=True)
    lm_mod=importlib.import_module('mlx_vlm.models.qwen4_exp.language'); lm_mod._prefill_moe=lambda mlp,x: mlp(x)
    return model,processor.tokenizer,lm_mod
def encode_chat(tok,text):
    msgs=[{'role':'system','content':SYSTEM},{'role':'user','content':text}]
    enc=tok.apply_chat_template(msgs,add_generation_prompt=True,tokenize=True,enable_thinking=False,reasoning_effort='off')
    if hasattr(enc,'keys') or isinstance(enc,dict): enc=enc['input_ids']
    if hasattr(enc,'tolist'): enc=enc.tolist()
    if enc and isinstance(enc[0],list): enc=enc[0]
    return [int(i) for i in enc]
def main():
    t0=time.time(); runs=[]
    for rep in range(1,REPS+1):
        for cfg,mdir in [('v1',V1),('gs64',GS64)]:
            st=time.time(); log('loading',cfg,'rep',rep)
            model,tok,lm_mod=load_dir(mdir); lm=model.language_model; layers=lm.model.layers
            ArraysCache=lm_mod.ArraysCache; QSAKVCache=lm_mod.QSAKVCache
            def new_cache():
                return [ArraysCache(size=4 if 'ple' in l else 2) if l.is_linear else QSAKVCache() for l in layers]
            corpus=tok.encode((EVAL/'quality_corpus.txt').read_text(),add_special_tokens=False)
            def prefill(ids,chunk=2048):
                cache=new_cache(); outm=None
                for i in range(0,len(ids),chunk):
                    outm=lm(mx.array([ids[i:i+chunk]]),cache=cache,logits_to_keep=1); mx.eval(outm.logits)
                return cache,outm
            # warm-up decode at 0k with a salted short prompt
            w_ids=encode_chat(tok,BASE+f' [AA1 warmup {cfg} r{rep}]')
            cache,outm=prefill(w_ids)
            for _ in range(8):
                t=int(mx.argmax(outm.logits[:,-1,:],axis=-1).item()); o2=lm(mx.array([[t]]),cache=cache,logits_to_keep=1); mx.eval(o2.logits); outm=o2
            del cache,outm,o2; mx.clear_cache()
            for rung in RUNGS:
                prompt=BASE+f' [AA1 salt {cfg} r{rep} rung{rung}]'
                p_ids=encode_chat(tok,prompt)
                if rung>0:
                    need=max(0,rung-len(p_ids)); filler=(corpus*((need//max(1,len(corpus)))+1))[:need]; ids=filler+p_ids
                else: ids=p_ids
                tpre=time.perf_counter(); cache,outm=prefill(ids); prefill_s=time.perf_counter()-tpre
                t1=time.perf_counter(); toks=[int(mx.argmax(outm.logits[:,-1,:],axis=-1).item())]
                while len(toks)<NTOK:
                    outm=lm(mx.array([[toks[-1]]]),cache=cache,logits_to_keep=1); mx.eval(outm.logits)
                    toks.append(int(mx.argmax(outm.logits[:,-1,:],axis=-1).item()))
                ds=time.perf_counter()-t1; n=len(toks)
                rec={'rep':rep,'config':cfg,'rung_tokens':rung,'context_tokens':len(ids),'prompt_tokens':len(p_ids),'prefill_s':round(prefill_s,4),'decode_tokens':n,'decode_s':round(ds,4),'decode_tok_s':round(n/ds,3),'ms_per_token':round(1000*ds/n,3)}
                runs.append(rec); log('RUN',rec)
                del cache,outm; mx.clear_cache()
            del model,lm; gc.collect(); mx.clear_cache(); log('cycle',cfg,rep,'elapsed',round(time.time()-st,1))
    summary={}
    for cfg in ('v1','gs64'):
        summary[cfg]={}
        for rung in RUNGS:
            vals=sorted(r['decode_tok_s'] for r in runs if r['config']==cfg and r['rung_tokens']==rung)
            summary[cfg][str(rung)]={'values':vals,'median':round(statistics.median(vals),3),'min':round(min(vals),3),'max':round(max(vals),3)}
    deltas={}
    for rung in RUNGS:
        v1m=summary['v1'][str(rung)]['median']; gm=summary['gs64'][str(rung)]['median']
        deltas[str(rung)]={'v1_median':v1m,'gs64_median':gm,'delta_pct':round(100.0*(gm-v1m)/v1m,2)}
    out={'harness':'offline full-model forward; 128 greedy tokens; salted prompts; warm-up at 0k per config load; 3 interleaved repeats v1/gs64; 0k and 32k','runs':runs,'summary':summary,'median_delta':deltas,'gap_above_5pct':any(abs(v['delta_pct'])>5 for v in deltas.values()),'elapsed_s':round(time.time()-t0,1)}
    OUT.write_text(json.dumps(out,indent=1)); log('SUMMARY',json.dumps(summary,indent=1)); log('DELTA',json.dumps(deltas,indent=1)); log('WROTE',OUT,'elapsed',out['elapsed_s'])
if __name__=='__main__': main()
