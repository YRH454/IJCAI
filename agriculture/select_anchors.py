"""Train-only visual selection and common-U diagnostics, before opening any captions."""
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

from common import ROOT, protect_raw_annotations, sha256, write_json
import numpy as np
import torch

N=7322
K=732
CORE=600
SEED=42
AUDIT_SEED=20261120
TAU=.72


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def dup_groups(data, knn, cos):
    bits=np.unpackbits(data['dhash'].view(np.uint8).reshape(N,16),axis=1).astype(bool)
    sizes=data['sizes']; aspects=sizes[:,0]/sizes[:,1]
    rgb=data['rgb8']
    parent=list(range(N));sz=[1]*N
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    candidate_edges=[]
    for i,vs in enumerate(knn):
        for j,s in zip(vs,cos[i]):
            j=int(j)
            if i==j or s<.98 or abs(math.log(aspects[i]/aspects[j]))>.10:continue
            if np.count_nonzero(bits[i]!=bits[j])>12 or float(np.mean(np.abs(rgb[i]-rgb[j])))>.075:continue
            candidate_edges.append((min(i,j),max(i,j)))
    links=sorted(set(candidate_edges))
    for i,j in links:
        a,b=root(i),root(j)
        if a!=b:
            if sz[a]<sz[b]:a,b=b,a
            parent[b]=a;sz[a]+=sz[b]
    groups=np.asarray([root(i) for i in range(N)])
    magnitudes=Counter(groups.tolist())
    return groups,np.array([magnitudes[x] for x in groups]),links


def design(s, groups, dup_size, fifth):
    device=s.device
    # Mild down-weighting of dense areas, based exclusively on the train geometry.
    f=torch.as_tensor(fifth,device=device,dtype=torch.float32)
    weight=(f.median().sub(.6).clamp(min=.04) / (f-.6).clamp(min=.04)).sqrt().clamp(.75,1.5)
    weight=weight / torch.as_tensor(dup_size,device=device,dtype=torch.float32).sqrt()
    sims=s.sub(TAU).clamp_min_(0).div_(1-TAU).square_()
    current=torch.zeros(N,device=device)
    picked=[]
    excluded=torch.zeros(N,device=device,dtype=torch.bool)
    by_group={g:np.flatnonzero(groups==g).tolist() for g in set(groups)}
    def pick(i):
        picked.append(i)
        excluded[by_group[groups[i]]]=True
        torch.maximum(current,sims[i],out=current)
    for i in range(CORE):
        gains=((sims-current).clamp_min_(0) @ weight).masked_fill_(excluded,-torch.inf)
        pick(int(gains.argmax()))
        if i%100==99:print('facility steps',i+1,flush=True)
    # Reserve the last 132 places for undercovered visual pockets with support;
    # require multiple neighbors and prefer places with lower local density.
    supported=f>=.76
    for _ in range(K-CORE):
        candidate=(1-current)*weight
        legal=~excluded & supported
        if not bool(legal.any()):legal=~excluded
        pick(int(candidate.masked_fill_(~legal,-torch.inf).argmax()))
    assert len(picked)==len(set(picked))==K
    assert len({groups[p] for p in picked})==K
    return picked


def summaries(mat, rows, keys, candidates, groups, patch, ix):
    assert len(candidates)==K
    sims=mat[ix][:,candidates]
    values, local=sims.max(1)
    dest=np.asarray(candidates)[local.cpu().numpy()]
    pcos=np.sum(patch[ix]*patch[dest],axis=1)
    c=values.cpu().numpy()
    stat={'common_U_count':len(c),'p0_cosine_mean':float(c.mean()),
          'p0_cosine_quantiles':np.quantile(c,[.01,.05,.10,.25,.5,.9,.99]).tolist(),
          'p0_cosine_threshold_coverage':{str(x):float(np.mean(c>=x)) for x in (.75,.80,.85,.9,.95)},
          'alternate_patch_cosine_same_pairs_mean':float(pcos.mean()),
          'alternate_patch_cosine_same_pairs_p10':float(np.quantile(pcos,.10)),
          'visually_duplicate_group_pairs':int(np.sum(groups[ix]==groups[dest])),
          'selection_group_count':len(set(groups[candidates])),
          'common_U_nondup_nearest_mean':float(c[groups[ix]!=groups[dest]].mean()),
          'common_U_nondup_nearest_p10':float(np.quantile(c[groups[ix]!=groups[dest]],.10))}
    edges={keys[i]:{'anchor_id':keys[d],'cosine':float(v),'patch_cosine':float(p),
                         'duplicate_proxy':bool(groups[i]==groups[d])} for i,d,v,p in zip(ix,dest,c,pcos)}
    return stat,edges


@torch.inference_mode()
def main():
    t=time.perf_counter()
    assert protect_raw_annotations()
    assert not (ROOT/'splits_frozen.json').exists()
    deps=read(ROOT/'image_features.json')
    assert deps['status']=='complete' and deps['features_sha256']==sha256(ROOT/'image_features.npz')
    assert deps['train_pixels_sha256']==sha256(ROOT/'train_pixels.json')
    rows=read(ROOT/'train_pixels.json')['rows']
    assert all(set(r)=={'image_id','image'} for r in rows)
    keys=[r['image_id'] for r in rows];assert keys==sorted(set(keys)) and len(keys)==N
    data=np.load(ROOT/'image_features.npz',allow_pickle=False)
    f=torch.from_numpy(data['p0']).cuda()
    torch.backends.cuda.matmul.allow_tf32=False
    s=f@f.T
    nn=s.topk(25,dim=1,largest=True,sorted=True)
    near=nn.indices.cpu().numpy(); vals=nn.values.cpu().numpy()
    # Self included as the top item; near numerical ties do not change the density proxy.
    groups, gs, links=dup_groups(data,near,vals)
    p=design(s,groups,gs,vals[:,5])
    r=random.Random(SEED).sample(range(N),K)
    held_pool=sorted(set(range(N))-set(p)-set(r))
    assert len(held_pool)>=N-2*K
    stats={};pairs={};patch=data['patch_mean']
    for name,ix in [('R42',r),('D42',p)]:
        stats[name],pairs[name]=summaries(s,rows,keys,sorted(ix),groups,patch,held_pool)
    rng=random.Random(AUDIT_SEED)
    uniform=sorted(rng.sample(held_pool,48))
    # Separate illustrative set: most different similarity margins and weak-tail proposals.
    candidates=set(held_pool)-set(uniform)
    diff=lambda i:abs(pairs['D42'][keys[i]]['cosine']-pairs['R42'][keys[i]]['cosine'])
    stress=sorted(candidates,key=lambda i:(-diff(i),i))[:6]
    stress+=sorted(candidates-set(stress),key=lambda i:(max(pairs[n][keys[i]]['cosine'] for n in pairs),i))[:6]
    split={'status':'frozen','seed':SEED,'train_count':N,'paired_budget':K,'partition_universe':'unchanged train images only',
           'no_captions_or_classes_in_selection':True,'design':{'core_facility_count':CORE,'tail_count':K-CORE,
                  'utility_cosine_floor':TAU,'tail_fifth_neighbor_floor':.76,
                  'dup_description':'P0 top24 cosine≥.98, aspect log ratio≤.10, luma horizontal/vertical dHash≤12/128 and RGB-thumb mean abs diff≤.075; components are a risk proxy',
                  'suspected_duplicate_edges':len(links),'suspected_duplicate_groups_multiple':len(set(groups[gs>1])),
                  'images_in_multiple_member_groups':int((gs>1).sum())},
           'labels':{'R42':sorted(keys[i] for i in r),'D42':sorted(keys[i] for i in p)},
           'common_U_ids':[keys[i] for i in held_pool], 'audit':{'seed':AUDIT_SEED,'uniform_U_ids':[keys[i] for i in uniform],
                  'stress_U_ids':[keys[i] for i in stress]},
           'overlap':len(set(r)&set(p)),'train_pixels_sha256':deps['train_pixels_sha256'],
           'features_sha256':deps['features_sha256'],'source_sha256':sha256(Path(__file__)),
           'selection_wall_seconds':time.perf_counter()-t}
    write_json(ROOT/'alignment_pairs.json',{'pairs':pairs,'measurement':stats,'warning':'train image geometry; P0 cosine also served selection, not a semantic metric; patch average shares backbone'})
    write_json(ROOT/'near_duplicate_proxy.json',{'groups':{keys[i]:keys[int(g)] for i,g in enumerate(groups)}})
    write_json(ROOT/'splits_frozen.json',split)
    print(json.dumps({'frozen':True,'overlap':split['overlap'],'common_U_count':len(held_pool),'statistics':stats},ensure_ascii=True))


if __name__=='__main__':main()
