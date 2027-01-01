#!/usr/bin/env python3
"""Y1: clone v1 work; requant all ngram_embedding PLE shards to 2-bit gs32 or gs64; compact touched shards."""
import argparse,json,math,os,shutil,struct,time
from pathlib import Path
import numpy as np
import mlx.core as mx
ROOT=Path.home()/'venus-heretic'; WORK=ROOT/'work'; SRC=WORK/'Agent-Venus-35BA3B-Heretic-v1-work'
DSIZE={'U32':4,'BF16':2,'I64':8,'F32':4}; CHUNK=8*1024*1024
def log(*a, **k): print(*a, **k, flush=True)
def read_header(path):
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n))
    return n,hdr
def copy_range(src,dst,start,end):
    src.seek(start); left=end-start
    while left>0:
        b=src.read(min(CHUNK,left))
        if not b: raise EOFError
        dst.write(b); left-=len(b)
def is_ple_base(k):
    return '.ngram_embedding.shards.' in k and k.rsplit('.',1)[-1] in ('weight','scales','biases')
def base_of(k): return k.rsplit('.',1)[0]
def raw_to_mx(raw,dtype,shape):
    if dtype=='U32': return mx.array(np.frombuffer(raw,dtype=np.uint32).reshape(shape))
    if dtype=='BF16': return mx.array(np.frombuffer(raw,dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    raise ValueError(dtype)
def mx_to_raw(arr,dtype):
    if dtype=='U32': return np.array(arr,dtype=np.uint32).tobytes()
    if dtype=='BF16': return np.array(arr.view(mx.uint16),dtype=np.uint16).tobytes()
    raise ValueError(dtype)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bits',type=int,default=2); ap.add_argument('--gs',type=int,default=32); ap.add_argument('--dst',default=None); ap.add_argument('--out',default=None)
    a=ap.parse_args(); dst=Path(a.dst) if a.dst else WORK/f'Agent-Venus-35BA3B-Heretic-v1-ple{a.bits}bit-gs{a.gs}'
    out=Path(a.out) if a.out else ROOT/f'y1_build_{a.bits}bit_gs{a.gs}.json'
    t0=time.time(); log('free_gb',round(shutil.disk_usage('/').free/1e9,1),'src',SRC,'dst',dst)
    if dst.exists(): shutil.rmtree(dst)
    rc=os.system(f'cp -cR "{SRC}" "{dst}"')
    if rc!=0: raise SystemExit('clone failed')
    cfgp=dst/'config.json'; cfg=json.loads(cfgp.read_text()); q=cfg['quantization']; qc=cfg['quantization_config']
    entries=0
    for i in range(128):
        base=f'language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{i}'
        ent={'bits':a.bits,'group_size':a.gs,'mode':'affine'}
        q[base]=ent; qc[base]=ent; entries+=1
    cfgp.write_text(json.dumps(cfg,indent=2))
    shard_stats=[]; old_total=new_total=0; base_stats=0
    for shp in sorted(dst.glob('*.safetensors')):
        n,hdr=read_header(shp); hdr={k:v for k,v in hdr.items() if k!='__metadata__'}
        touched=[k for k in hdr if is_ple_base(k)]
        old_size=shp.stat().st_size; old_total+=old_size
        if not touched:
            new_total+=old_size; continue
        bases=sorted({base_of(k) for k in touched})
        for b in bases:
            for suf in ('.weight','.scales','.biases'):
                if b+suf not in hdr: raise RuntimeError('missing '+b+suf)
        untouched=[k for k in sorted(hdr,key=lambda k:hdr[k]['data_offsets'][0]) if not is_ple_base(k)]
        out_order=untouched+[b+suf for b in bases for suf in ('.weight','.scales','.biases')]
        new_hdr={}; off=0
        for k in out_order:
            if is_ple_base(k):
                b=base_of(k); suf='.'+k.rsplit('.',1)[1]
                if suf=='.weight':
                    sc=hdr[b+'.scales']; rows=sc['shape'][0]; groups=math.ceil(128/a.gs)
                    shape=[rows, math.ceil(128*a.bits/32)]; dtype='U32'
                else:
                    shape=list(hdr[k]['shape']); dtype='BF16'
                    if suf=='.scales':
                        # new group count per row
                        shape=[shape[0], math.ceil(128/a.gs)]
                    elif suf=='.biases':
                        shape=[shape[0], math.ceil(128/a.gs)]
            else:
                shape=list(hdr[k]['shape']); dtype=hdr[k]['dtype']
            nb=math.prod(shape)*DSIZE[dtype]
            new_hdr[k]={'dtype':dtype,'shape':shape,'data_offsets':[off,off+nb]}; off+=nb
        header_bytes=json.dumps(new_hdr,separators=(',',':')).encode(); tmp=shp.with_name(shp.name+'.new')
        log('rewriting',shp.name,'bases',len(bases),'old',old_size,'new',8+len(header_bytes)+off)
        with open(shp,'rb') as srcf, open(tmp,'wb') as dstf:
            dstf.write(struct.pack('<Q',len(header_bytes))); dstf.write(header_bytes); data0=8+n
            for k in untouched:
                v=hdr[k]; s0,e0=v['data_offsets']; copy_range(srcf,dstf,data0+s0,data0+e0)
            for bi,b in enumerate(bases):
                keys=[b+'.weight',b+'.scales',b+'.biases']
                wv,sv,bv=hdr[keys[0]],hdr[keys[1]],hdr[keys[2]]
                srcf.seek(data0+wv['data_offsets'][0]); rw=srcf.read(wv['data_offsets'][1]-wv['data_offsets'][0])
                srcf.seek(data0+sv['data_offsets'][0]); rs=srcf.read(sv['data_offsets'][1]-sv['data_offsets'][0])
                srcf.seek(data0+bv['data_offsets'][0]); rb=srcf.read(bv['data_offsets'][1]-bv['data_offsets'][0])
                w=raw_to_mx(rw,'U32',wv['shape']); sc=raw_to_mx(rs,'BF16',sv['shape']); bi_m=raw_to_mx(rb,'BF16',bv['shape'])
                W=mx.dequantize(w,sc,bi_m,group_size=32,bits=4,mode='affine').astype(mx.bfloat16); mx.eval(W)
                w2,s2,b2=mx.quantize(W,group_size=a.gs,bits=a.bits,mode='affine'); mx.eval(w2,s2,b2)
                wr=mx_to_raw(w2,'U32'); sr=mx_to_raw(s2,'BF16'); br=mx_to_raw(b2,'BF16')
                assert w2.shape==tuple(new_hdr[keys[0]]['shape']),(b,w2.shape,new_hdr[keys[0]]['shape'])
                assert s2.shape==tuple(new_hdr[keys[1]]['shape']),(b,s2.shape,new_hdr[keys[1]]['shape'])
                assert b2.shape==tuple(new_hdr[keys[2]]['shape']),(b,b2.shape,new_hdr[keys[2]]['shape'])
                assert len(wr)==new_hdr[keys[0]]['data_offsets'][1]-new_hdr[keys[0]]['data_offsets'][0]
                assert len(sr)==new_hdr[keys[1]]['data_offsets'][1]-new_hdr[keys[1]]['data_offsets'][0]
                assert len(br)==new_hdr[keys[2]]['data_offsets'][1]-new_hdr[keys[2]]['data_offsets'][0]
                dstf.write(wr); dstf.write(sr); dstf.write(br); base_stats+=1
                del W,w,sc,bi_m,w2,s2,b2,rw,rs,rb,wr,sr,br; mx.clear_cache()
                if (bi+1)%10==0 or bi+1==len(bases): log('  base',bi+1,'/',len(bases),'elapsed',round(time.time()-t0,1))
            dstf.flush(); os.fsync(dstf.fileno())
        new_size=tmp.stat().st_size; os.replace(tmp,shp); new_total+=new_size
        shard_stats.append({'shard':shp.name,'old_bytes':old_size,'new_bytes':new_size,'delta_bytes':new_size-old_size,'bases':len(bases)})
        log('done',shp.name,'delta',new_size-old_size)
    idxp=dst/'model.safetensors.index.json'; idx=json.loads(idxp.read_text()); idx.setdefault('metadata',{})['total_size']=new_total; idxp.write_text(json.dumps(idx,indent=2))
    res={'src':str(SRC),'dst':str(dst),'bits':a.bits,'group_size':a.gs,'bases_changed':base_stats,'config_entries_changed':entries,
         'old_total_shard_bytes':old_total,'new_total_shard_bytes':new_total,'delta_bytes':new_total-old_total,'delta_gb':round((new_total-old_total)/1e9,3),
         'shards':shard_stats,'elapsed_s':round(time.time()-t0,1)}
    out.write_text(json.dumps(res,indent=1)); log('WROTE',out,'old_gb',round(old_total/1e9,3),'new_gb',round(new_total/1e9,3),'delta_gb',res['delta_gb'],'elapsed',res['elapsed_s'])
if __name__=='__main__': main()
