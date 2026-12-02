"""C42 train-only paired contrast selection, operating on verified image caches."""
import hashlib, json, math, os, sys, time
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open

WORK=Path(os.environ["AGRI_WORKSPACE"]).resolve(strict=True)
ROOT=Path(os.environ.get("AGRI_SELECTION_DIR",WORK/"anchor_contrast_20261121_01"/"selection")).resolve()
A=WORK/'anchor_design_20261120_01'
CACHE=WORK/'sclip_20261118_01/cache'
DATA=WORK/'searchagriculture11.16'
MODEL=WORK/'results_20261115_2000/models/fgclip2'
N=7322
K=732
CORE=600

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path,data):
    p=path.with_suffix(path.suffix+'.partial')
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    p.replace(path)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**21),b''):h.update(b)
    return h.hexdigest()

def guard():
    protected=[DATA/'annotations',DATA/'images/validation',DATA/'images/test',
        A/'subsets', A/'audit_key.json', A/'mapping_rerank/unblind_key.json', A/'validation_supervised', CACHE/'text_l.pt']
    protected=[os.path.normcase(str(x.resolve())) for x in protected]
    def hook(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if any(path==p or path.startswith(p+os.sep) for p in protected):
                raise PermissionError('Protected data: '+path)
    sys.addaudithook(hook)
    try:
        with (DATA/'annotations/train.jsonl').open(): pass
    except PermissionError:
        return
    raise AssertionError('guard failed')

def recover(p0,s,prior,groups):
    """Replay the exact original objective restricted to known eventual winners."""
    pos=torch.tensor(prior)
    f=s.topk(6,dim=1,largest=True,sorted=True).values[:,5]
    cnt=Counter(groups.tolist())
    w=(f.median().sub(.6).clamp(min=.04)/(f-.6).clamp(min=.04)).sqrt().clamp(.75,1.5)
    w=w/torch.tensor([cnt[g] for g in groups]).sqrt()
    sims=s[pos].sub(.72).clamp_min_(0).div_(1-.72).square_()
    current=torch.zeros(N)
    rows=sims.clone()
    active=torch.ones(K,dtype=torch.bool)
    picked=[]
    for t in range(CORE):
        torch.sub(sims,current,out=rows); rows.clamp_min_(0)
        score=(rows@w).masked_fill_(~active,-torch.inf)
        i=int(score.argmax())
        assert active[i]
        picked.append(int(pos[i])); active[i]=False
        torch.maximum(current,sims[i],out=current)
    tail=[]
    for _ in range(K-CORE):
        score=(1-current[pos])*w[pos]
        legal=active & (f[pos]>=.76)
        if not bool(legal.any()):legal=active
        i=int(score.masked_fill_(~legal,-torch.inf).argmax())
        assert active[i]
        tail.append(int(pos[i])); active[i]=False
        torch.maximum(current,sims[i],out=current)
    assert sorted(picked+tail)==prior and len({groups[i] for i in picked+tail})==K
    return picked,tail,f.numpy()

@lru_cache(maxsize=None)
def spatial(height,width):
    # SigLIP2 image size search, equivalent to the processor frozen in this cache.
    def hw(scale):
        return max(1,math.ceil(height*scale/16)),max(1,math.ceil(width*scale/16))
    lo,hi=.000001,100.
    while hi-lo>=.00001:
        mid=(lo+hi)/2
        h,w=hw(mid)
        if h*w<=256:lo=mid
        else:hi=mid
    return hw(lo)

@lru_cache(maxsize=None)
def windows(h,w):
    xs=(torch.arange(w)+.5)/w; ys=(torch.arange(h)+.5)/h
    y,x=torch.meshgrid(ys,xs,indexing='ij'); x=x.reshape(-1); y=y.reshape(-1)
    mats=[]
    for scale,sigma in ((3,.13),(4,.105)):
        ax=torch.linspace(.23,.77,scale)
        gy,gx=torch.meshgrid(ax,ax,indexing='ij')
        dist=(x[None]-gx.reshape(-1,1))**2+(y[None]-gy.reshape(-1,1))**2
        mats.append(torch.exp(-dist/(2*sigma*sigma)))
    edge=(torch.maximum((x-.5).abs(),(y-.5).abs())>=.36).float()
    assert int(edge.sum())>0
    return torch.cat([*mats,edge[None]],dim=0)

def probe_weights():
    config=read(MODEL/'config.json')
    heads=int(config['vision_config']['num_attention_heads']); assert 768%heads==0
    with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as f:
        probe=f.get_tensor('vision_model.head.probe').float().reshape(-1)
        w=f.get_tensor('vision_model.head.attention.in_proj_weight').float()
        b=f.get_tensor('vision_model.head.attention.in_proj_bias').float()
    q=F.linear(probe,w[:768],b[:768]).reshape(heads,-1)
    # The per-head projection of a key onto the fixed probe query.
    k=w[768:1536].reshape(heads,-1,768)
    return torch.einsum('hd,hdi->ih',q,k)/math.sqrt(768//heads)

def descriptors(rows,lookup,needed,sizes,index):
    target=ROOT/'image_windows.pt'
    meta_path=ROOT/'image_windows.json'
    if target.exists() and meta_path.exists():
        meta=read(meta_path)
        assert meta['sha256']==sha(target) and meta['source_sha256']==sha(Path(__file__))
        assert meta['needed_count']==len(needed) and meta['input_index_sha256']==sha(CACHE/'index.json')
        data=torch.load(target,map_location='cpu',weights_only=True)
        assert data['indices'].tolist()==sorted(needed)
        return data['descriptors'],meta
    probe=probe_weights()
    d=torch.zeros(N,26,768,dtype=torch.float16)
    verified=[]
    seen=set()
    for shard in index['image_shards']:
        selected=[(j,lookup[k]) for j,k in enumerate(shard['image_ids']) if lookup[k] in needed]
        if not selected:continue
        path=CACHE/shard['path']
        assert path.parent==CACHE and path.name.startswith('image_') and path.suffix=='.pt'
        assert sha(path)==shard['sha256']
        x=torch.load(path,map_location='cpu',weights_only=True)
        assert set(x)=={'image_ids','hidden','attention_mask'} and x['image_ids']==shard['image_ids']
        assert x['hidden'].dtype==torch.float16 and x['hidden'].shape==(shard['count'],256,768)
        assert bool(torch.isfinite(x['hidden']).all())
        grouped={}
        for j,i in selected:
            w,h=sizes[i]; hh,ww=spatial(int(h),int(w))
            assert bool(x['attention_mask'][j,:hh*ww].all()) and not bool(x['attention_mask'][j,hh*ww:].any())
            grouped.setdefault((hh,ww),[]).append((j,i))
            assert i not in seen
            seen.add(i)
        for (hh,ww), arr in grouped.items():
            j,i=zip(*arr)
            hidden=x['hidden'][list(j),:hh*ww].float()
            _,m,_=hidden.shape
            weights=(hidden@probe).softmax(dim=1).mean(-1)
            # Center-window content uses learned pooling attention with a uniform floor.
            weights=(.5+.5*(weights*m).clamp(max=4))
            base=windows(hh,ww)
            coeff=base[None]*weights[:,None]
            coeff[:,-1]=base[-1]  # background comparison is the unweighted outer rim
            coeff=coeff/coeff.sum(-1,keepdim=True)
            rep=F.normalize(coeff@F.normalize(hidden,dim=-1),dim=-1)
            d[list(i)]=rep.half()
        verified.append({'file':shard['path'],'sha256':shard['sha256'],'images_used':len(selected)})
        if len(verified)%10==0:print('verified local descriptors',len(seen),'/',len(needed),flush=True)
    assert seen==needed
    tmp=target.with_suffix('.partial')
    torch.save({'indices':torch.tensor(sorted(needed)),'descriptors':d},tmp)
    tmp.replace(target)
    meta={'sha256':sha(target),'source_sha256':sha(Path(__file__)),'needed_count':len(needed),
          'input_index_sha256':sha(CACHE/'index.json'),'verified_shards':verified}
    write(meta_path,meta)
    return d,meta

def region_metric(x,y,g):
    q=(x@y.transpose(1,2)).clamp(-1,1)
    r=torch.arange(g); a,b=torch.meshgrid(r,r,indexing='ij')
    coords=torch.stack([a.flatten(),b.flatten()],dim=1)
    close=(coords[:,None]-coords[None]).abs().amax(-1)<=1
    matched=q.masked_fill(~close[None],-1)
    u=1-matched.max(-1).values
    v=1-matched.max(-2).values
    delta=torch.minimum(torch.quantile(u,.75,dim=1),torch.quantile(v,.75,dim=1))
    # The best cross-image core match is a coarse check for shared substrate.
    common=matched.flatten(1).max(-1).values
    return delta.numpy(),common.numpy()

def score_edges(edges,s,patch,rgb,sizes,d,cover):
    out=[]
    edge_rgb=rgb.reshape(N,8,8,3)
    rim=np.ones((8,8),dtype=bool); rim[2:6,2:6]=False
    rim_rgb=edge_rgb[:,rim]
    bg_mean=rim_rgb.mean(1)
    bg_std=rim_rgb.std(1)
    ar=np.log(sizes[:,0]/sizes[:,1])
    for start in range(0,len(edges),512):
        sel=edges[start:start+512]; i=np.array([x[0] for x in sel]); j=np.array([x[1] for x in sel])
        a=F.normalize(d[i].float(),dim=-1); b=F.normalize(d[j].float(),dim=-1)
        c3,k3=region_metric(a[:,:9],b[:,:9],3); c4,k4=region_metric(a[:,9:25],b[:,9:25],4)
        pb=(a[:,-1]*b[:,-1]).sum(1).numpy()
        pc=np.sum(patch[i]*patch[j],1)
        gl=s[i,j].numpy()
        bg=.72*np.abs(bg_mean[i]-bg_mean[j]).mean(1)+.28*np.abs(bg_std[i]-bg_std[j]).mean(1)
        az=np.abs(ar[i]-ar[j])
        for z,(x,y,rk) in enumerate(sel):
            common=float(min(k3[z],k4[z])); stable=float(min(c3[z],c4[z]))
            bg_loss=max(0.,1-float(pb[z]))
            # Penalize strong peripheral differences and excessive crop differences.
            loc=stable-.4*bg_loss
            both=float(max(c3[z],c4[z]))
            tier=0
            if (rk<=24 and .91<=gl[z]<=.977 and pc[z]>=.94 and common>=.935 and
                pb[z]>=.92 and bg[z]<=.13 and az[z]<=.44 and stable>=max(.020,.55*bg_loss) and both<=.16):tier=1
            elif (rk<=36 and .885<=gl[z]<=.978 and pc[z]>=.925 and common>=.905 and
                pb[z]>=.875 and bg[z]<=.19 and az[z]<=.58 and stable>=max(.014,.40*bg_loss) and both<=.18):tier=2
            elif (rk<=48 and .865<=gl[z]<=.980 and pc[z]>=.91 and common>=.88 and
                pb[z]>=.84 and bg[z]<=.24 and az[z]<=.72 and stable>=.009 and both<=.21):tier=3
            # A small preference for attributes in pockets undercovered by the inherited core.
            coverage=(float(cover[x])+float(cover[y]))/2
            merit=float(loc+.20*(float(gl[z])-.89)+.035*(.96-coverage)-.10*float(bg[z])-.009*float(az[z]))
            out.append((x,y,tier,merit,{'p0_cosine':float(gl[z]),'patch_mean_cosine':float(pc[z]),
                'mutual_topk_required':int(rk),'core_same_part_proxy':common,'center_3x3_cost':float(c3[z]),
                'center_4x4_cost':float(c4[z]),'stable_center_cost':stable,'outer_patch_cosine':float(pb[z]),
                'outer_rgb_moment_gap':float(bg[z]),'log_aspect_ratio_gap':float(az[z]),
                'inherited_core_cosine_mean':coverage,'score':merit}))
    return out

@torch.inference_mode()
def main():
    guard()
    t=time.perf_counter(); torch.set_num_threads(5)
    assert not (ROOT/'splits_frozen.json').exists()
    tracked=[A/x for x in ('splits_frozen.json','select_anchors.py','image_features.json','image_features.npz',
             'train_pixels.json','near_duplicate_proxy.json','mapping_rerank/reserved_ids.json')]
    tracked += [CACHE/'index.json',MODEL/'config.json',MODEL/'model.safetensors',ROOT/'policy.json']
    hashes={str(x.relative_to(WORK).as_posix()):sha(x) for x in tracked}
    h=lambda x:hashes[x.relative_to(WORK).as_posix()]
    prior=read(A/'splits_frozen.json'); meta=read(A/'image_features.json')
    assert prior['status']=='frozen' and prior['no_captions_or_classes_in_selection']
    assert prior['source_sha256']==h(A/'select_anchors.py')
    assert prior['features_sha256']==meta['features_sha256']==h(A/'image_features.npz')
    assert prior['train_pixels_sha256']==meta['train_pixels_sha256']==h(A/'train_pixels.json')
    assert meta['image_cache_index_sha256']==h(CACHE/'index.json')
    index=read(CACHE/'index.json')
    assert index['metadata']['image_only'] and index['metadata']['u_semantic_fields']==0
    assert index['metadata']['model_files_sha256']['model.safetensors']==meta['base_weights_sha256']==h(MODEL/'model.safetensors')
    rows=read(A/'train_pixels.json')['rows']; assert all(set(x)=={'image_id','image'} for x in rows)
    assert all(Path(x['image']).parts[:2]==('images','train') for x in rows)
    keys=[x['image_id'] for x in rows]; assert keys==sorted(set(keys)) and len(keys)==N
    lookup={key:i for i,key in enumerate(keys)}
    assert sorted(k for e in index['image_shards'] for k in e['image_ids'])==keys
    group_map=read(A/'near_duplicate_proxy.json')['groups']; assert set(group_map)==set(keys)
    group=np.array([lookup[group_map[k]] for k in keys])
    assert np.array_equal(group[group],group)
    reserve=set(prior['audit']['uniform_U_ids']+prior['audit']['stress_U_ids'])|set(read(A/'mapping_rerank/reserved_ids.json'))
    assert len(reserve)==108 and reserve<=set(keys)
    res_ix={lookup[k] for k in reserve}
    p_ix=sorted(lookup[k] for k in prior['labels']['D42'])
    ds=np.load(A/'image_features.npz',allow_pickle=False)
    p0=torch.from_numpy(ds['p0']); patch=ds['patch_mean']; rgb=ds['rgb8']; sizes=ds['sizes']
    s=p0@p0.T
    core,old_tail,fifth=recover(p0,s,p_ix,group)
    cover=s[:,core].max(1).values.numpy()
    ban={group[i] for i in p_ix} | {group[i] for i in res_ix}
    elig=np.array([group[i] not in ban for i in range(N)])
    print('replayed core/tail',len(core),len(old_tail),'candidate images',int(elig.sum()),flush=True)
    write(ROOT/'inherited_core_replay.json',{'D42_sha256':h(A/'splits_frozen.json'),'core_ids':[keys[i] for i in core],
        'old_tail_ids':[keys[i] for i in old_tail],'method':'Restrict original facility maximization to its eventual D42 winners; every original strict winner belongs to this set. Replay original supported tail among its remaining winners.',
        'old_tail_fifth_neighbor_min':float(min(fifth[old_tail])),'labels_union_equals_original_D42':True})
    es=np.flatnonzero(elig); ss=s[es][:,es].clone()
    ss.masked_fill_(torch.as_tensor(group[es,None]==group[None,es]),-torch.inf)
    top=ss.topk(48,dim=1,largest=True,sorted=True); del ss
    local=top.indices.numpy(); p=top.values.numpy()
    neighbors=[{int(j):i+1 for i,j in enumerate(row)} for row in local]
    graph=[]
    for a,row in enumerate(local):
        for rk,b in enumerate(row,1):
            if a>=b or p[a,rk-1]<.865 or p[a,rk-1]>.980:continue
            back=neighbors[b].get(a)
            if back:graph.append((int(es[a]),int(es[b]),max(rk,back)))
    assert graph
    print('mutual near-neighbor candidates',len(graph),flush=True)
    d,patchinfo=descriptors(rows,lookup,{i for a,b,_ in graph for i in (a,b)},sizes,index)
    scores=score_edges(graph,s,patch,rgb,sizes,d,cover)
    level_counts=Counter(z[2] for z in scores)
    used=[]; pairs=[]; centers=[]; selected_groups=set()
    p0=p0.numpy()
    for tier in (1,2,3):
        arr=sorted((z for z in scores if z[2]==tier),key=lambda z:(-z[3],z[0],z[1]))
        for i,j,tier,merit,detail in arr:
            if len(pairs)==66:break
            if group[i] in selected_groups or group[j] in selected_groups:continue
            center=p0[i]+p0[j]; center/=np.linalg.norm(center)
            if centers and int((np.asarray(centers)@center>=.964).sum())>=2:continue
            centers.append(center); selected_groups.update((group[i],group[j])); used.extend((i,j))
            pairs.append({'ids':[keys[i],keys[j]],'tier':tier,**detail})
        if len(pairs)==66:break
    fallback=[]
    for i in sorted(es,key=lambda i:(-(1-float(cover[i])),i)):
        if len(used)==K-CORE:break
        if group[i] in selected_groups or fifth[i]<.76:continue
        selected_groups.add(group[i]); used.append(int(i)); fallback.append(keys[i])
    assert len(used)==len(set(used))==K-CORE
    c=set(core)|set(used)
    assert len(c)==len({group[i] for i in c})==K and not (set(used)&set(p_ix))
    assert not (c&res_ix)
    policy=read(ROOT/'policy.json')
    measurements={
      'D42':{'mean_nearest_cosine_on_common_u':float(s[:,p_ix].max(1).values[(common:=[i for i in range(N) if i not in c and i not in p_ix])].mean())},
      'C42':{'mean_nearest_cosine_on_common_u':float(s[:,sorted(c)].max(1).values[common].mean())}}
    for name,ix in [('D42',p_ix),('C42',sorted(c))]:
        vals=s[:,ix].max(1).values[common].numpy()
        measurements[name].update(cosine_p10=float(np.quantile(vals,.10)),coverage_at_0_90=float(np.mean(vals>=.90)))
    evidence={'status':'frozen','train_count':N,'paired_budget':K,'U_count':N-K,'seed':42,
       'no_captions_or_classes_in_selection':True,'validation_opened':False,'test_opened':False,
       'labels':{'C42':sorted(keys[i] for i in c)},'U_ids':[k for i,k in enumerate(keys) if i not in c],
       'inherited_core_ids':[keys[i] for i in core],'old_tail_ids':[keys[i] for i in old_tail],
       'contrast_pairs':pairs,'fallback_single_ids':fallback,'candidate_pair_count_by_tier':dict(level_counts),
       'prior_audit_reserved_count':len(reserve),'prior_audit_ids_in_C42':0,'input_sha256':hashes,
       'source_sha256':sha(Path(__file__)),'image_windows_sha256':patchinfo['sha256'],
       'policy':policy,'features_sha256':h(A/'image_features.npz'),'train_pixels_sha256':h(A/'train_pixels.json'),
       'common_u_count':len(common),'common_u_geometry':measurements,'elapsed_seconds':time.perf_counter()-t}
    write(ROOT/'splits_frozen.json',evidence)
    print(json.dumps({'selected':len(c),'pairs':len(pairs),'selected_pair_tiers':dict(Counter(z['tier'] for z in pairs)),
          'fallback':len(fallback),'tier_counts':dict(level_counts),'common_u_geometry':measurements,'seconds':evidence['elapsed_seconds']}),flush=True)

if __name__=='__main__':main()
