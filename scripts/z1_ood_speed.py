#!/usr/bin/env python3
"""Z1 OOD NLL and offline decode comparison v1 vs ple2bit-gs64 (same harness)."""
import gc,importlib,json,resource,sys,time
from pathlib import Path
import mlx.core as mx
ROOT=Path.home()/'venus-heretic'; EVAL=ROOT/'eval'
V1=ROOT/'work/Agent-Venus-35BA3B-Heretic-v1-work'
GS64=ROOT/'work/Agent-Venus-35BA3B-Heretic-v1-ple2bit-gs64'
OUT=ROOT/'z1_ood_speed.json'
SYSTEM='You are a helpful assistant.'
PROMPT=("Explain how a hash table works, including collisions and resizing. Keep the answer to about 250 words.")
RUNGS=[0,32768]; CH=256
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
    t0=time.time(); ood_ids_cache=None; out={'ood_corpus':str(EVAL/'ood_corpus.txt'),'models':{},'decode_method':'offline same-harness full-model forward; warm-up then one measured 64-token greedy run per rung (p2_speed harness); same day; API online loading of candidate unavailable under no-registration approval'}
    for name,mdir in [('v1',V1),('gs64',GS64)]:
        st=time.time(); log('loading',name); model,tok,lm_mod=load_dir(mdir); lm=model.language_model; layers=lm.model.layers
        ArraysCache=lm_mod.ArraysCache; QSAKVCache=lm_mod.QSAKVCache
        def new_cache():
            return [ArraysCache(size=4 if 'ple' in l else 2) if l.is_linear else QSAKVCache() for l in layers]
        ood_ids=tok.encode((EVAL/'ood_corpus.txt').read_text(),add_special_tokens=False)
        chunks=[ood_ids[i:i+CH] for i in range(0,len(ood_ids),CH) if len(ood_ids[i:i+CH])>=8]
        nll_sum=0.0; total=0
        for c in chunks:
            outm=lm(mx.array([c]),cache=new_cache()); mx.eval(outm.logits)
            logits=outm.logits[0,:-1].astype(mx.float32); logp=logits-mx.logsumexp(logits,axis=-1,keepdims=True)
            tgt=mx.array(c[1:]); nll=-logp[mx.arange(len(c)-1),tgt]; mx.eval(nll)
            nll_sum+=float(mx.sum(nll).item()); total+=len(c)-1
            del outm,logits,logp,nll; mx.clear_cache()
        ood_nll=nll_sum/total
        # decode 0k and 32k
        prompt_ids=encode_chat(tok,PROMPT); corpus=tok.encode((EVAL/'quality_corpus.txt').read_text(),add_special_tokens=False); eos={int(tok.eos_token_id),248046}
        def prefill(ids,chunk=2048):
            cache=new_cache(); outm=None
            for i in range(0,len(ids),chunk):
                outm=lm(mx.array([ids[i:i+chunk]]),cache=cache,logits_to_keep=1); mx.eval(outm.logits)
            return cache,outm
        dec=[]
        for rung in RUNGS:
            if rung>0:
                need=max(0,rung-len(prompt_ids)); filler=(corpus*((need//max(1,len(corpus)))+1))[:need]; ids=filler+prompt_ids
            else: ids=prompt_ids
            cache,outm=prefill(ids)
            for _ in range(8):
                t=int(mx.argmax(outm.logits[:,-1,:],axis=-1).item()); out2=lm(mx.array([[t]]),cache=cache,logits_to_keep=1); mx.eval(out2.logits); outm=out2
            del cache,outm,out2; mx.clear_cache()
            tpre=time.perf_counter(); cache,outm=prefill(ids); prefill_s=time.perf_counter()-tpre
            t1=time.perf_counter(); toks=[int(mx.argmax(outm.logits[:,-1,:],axis=-1).item())]
            for _ in range(63):
                if toks[-1] in eos: break
                outm=lm(mx.array([[toks[-1]]]),cache=cache,logits_to_keep=1); mx.eval(outm.logits); toks.append(int(mx.argmax(outm.logits[:,-1,:],axis=-1).item()))
            ds=time.perf_counter()-t1; n=len(toks)
            dec.append({'rung_tokens':rung,'context_tokens':len(ids),'prefill_s':round(prefill_s,4),'decode_tokens':n,'decode_s':round(ds,4),'decode_tok_s':round(n/ds,3),'ms_per_token':round(1000*ds/n,3),'finish':'eos' if toks[-1] in eos else 'length'})
            del cache,outm; mx.clear_cache()
        out['models'][name]={'model_dir':str(mdir),'ood_nll':ood_nll,'ood_tokens':total,'decode':dec,'elapsed_s':round(time.time()-st,1)}
        log('MODEL',name,'ood_nll',ood_nll,'decode',dec)
        del model,lm; gc.collect(); mx.clear_cache()
    out['elapsed_s']=round(time.time()-t0,1); out['peak_rss_gb']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,2)
    OUT.write_text(json.dumps(out,indent=1)); log('WROTE',OUT,'elapsed',out['elapsed_s'])
if __name__=='__main__': main()
