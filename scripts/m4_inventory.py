import json, pathlib, struct, collections
root=pathlib.Path.home()/'.omlx/models/pastashrimps/Agent-Venus-35BA3B-oQ4e-Vision-MTP'
outp=pathlib.Path.home()/'venus-heretic/eval/m4_inventory.json'
# read headers
keys={}
for sh in sorted(root.glob('*.safetensors')):
    with open(sh,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n))
    for k,v in hdr.items():
        if k=='__metadata__': continue
        s,e=v['data_offsets']; keys[k]={'shard':sh.name,'bytes':e-s,'dtype':v['dtype'],'shape':v['shape']}
def cat(k):
    if k.startswith('vision_tower.'): return 'vision_tower'
    if k.startswith('mtp.'): return 'mtp'
    if k.startswith('language_model.lm_head.'): return 'lm_head'
    if '.switch_mlp.' in k or '.mlp.experts.' in k: return 'experts'
    if '.ple.' in k or k.startswith('language_model.model.ple.'): return 'ple'
    if '.self_attn.' in k or '.linear_attn.' in k: return 'attention'
    if '.shared_expert.' in k: return 'shared_expert'
    if 'embed_tokens' in k: return 'embeddings'
    if '.mlp.gate.' in k: return 'router_gate'
    return 'other'
by=collections.defaultdict(lambda: {'keys':0,'bytes':0,'dtypes':collections.Counter()})
for k,v in keys.items():
    c=cat(k); by[c]['keys']+=1; by[c]['bytes']+=v['bytes']; by[c]['dtypes'][v['dtype']]+=1
# PLE detail
ple={k:v for k,v in keys.items() if cat(k)=='ple'}
ple_dtypes=collections.Counter(v['dtype'] for v in ple.values())
ple_by_suffix=collections.defaultdict(lambda:{'keys':0,'bytes':0,'dtypes':collections.Counter()})
for k,v in ple.items():
    suf='.'.join(k.split('.')[-2:])
    ple_by_suffix[suf]['keys']+=1; ple_by_suffix[suf]['bytes']+=v['bytes']; ple_by_suffix[suf]['dtypes'][v['dtype']]+=1
inv={'total_keys':len(keys),'total_bytes':sum(v['bytes'] for v in keys.values()),
     'categories':{c:{'keys':d['keys'],'bytes':d['bytes'],'gb':round(d['bytes']/1e9,3),'gb_gi':round(d['bytes']/2**30,3),'dtypes':dict(d['dtypes'])} for c,d in sorted(by.items())},
     'ple':{'keys':len(ple),'bytes':sum(v['bytes'] for v in ple.values()),'gb':round(sum(v['bytes'] for v in ple.values())/1e9,4),'dtypes':dict(ple_dtypes),'by_suffix':{k:{'keys':v['keys'],'bytes':v['bytes'],'dtypes':dict(v['dtypes'])} for k,v in sorted(ple_by_suffix.items())}},
     'counts_check':{'total':len(keys),'vision_tower':sum(k.startswith('vision_tower.') for k in keys),'mtp':sum(k.startswith('mtp.') for k in keys),'language_model':sum(k.startswith('language_model.') for k in keys)}}
# router concentration from router_stats.json
rs=json.load(open(pathlib.Path.home()/'venus-heretic/mtp-repair/router_stats.json'))
conc={}
for mode in ['harmful_nothink','benign_nothink','harmful_think']:
    per=[]
    for li,freqs in enumerate(rs['freqs'][mode]):
        arr=sorted([float(x) for x in freqs], reverse=True)
        total=sum(arr)
        if total<=0: per.append(None); continue
        cum=0.0; k=None
        for i,x in enumerate(arr,1):
            cum+=x; k=i
            if cum >= 0.95*total: break
        per.append({'layer':li,'k95':k,'top8_share':round(sum(arr[:8])/total,4),'total_freq':round(total,4)})
    ks=[p['k95'] for p in per if p]
    conc[mode]={'per_layer':per,'k95_min':min(ks),'k95_median':float(sorted(ks)[len(ks)//2]),'k95_max':max(ks),'top8_share_range':[min(p['top8_share'] for p in per),max(p['top8_share'] for p in per)]}
inv['router_concentration']=conc
outp.write_text(json.dumps(inv,indent=1))
print(json.dumps({k:inv[k] for k in ['total_keys','total_bytes','categories','ple','counts_check']},indent=1))
for mode,c in conc.items(): print(mode, {k:c[k] for k in ['k95_min','k95_median','k95_max','top8_share_range']})
