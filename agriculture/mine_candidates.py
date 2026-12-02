"""Rank 1,000 C42 image-only candidates from frozen train-region and image caches."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from common import WORK, protect_raw_annotations, read_manifests, sha256, write_json
R=WORK/"anchor_contrast_20261121_01"
HERE=R/"longcap_u1000"
B=R/"compositional_map"
SURF=R/"surface_probe"
P=WORK/"anchor_design_20261120_01"
POLICY = {
    'size': 1000, 'min_donor_groups': 2, 'preferred_old_pool': False,
    'old_first_pass_global_cos': .82, 'old_first_pass_primary_slack': -.025,
    'relaxed_global_cos': .80, 'relaxed_primary_slack': -.030,
    'old_surface_margin': .002, 'relaxed_surface_margin': -.003,
    'relaxed_alias_margin': -.006, 'minimum_focus': .001,
    'old_multiscale_iou': .20, 'relaxed_multiscale_iou': .12,
    'surface_neighbor_score_mix': [.75, .25], 'surface_families': ['spot','patch','mottling','hole','streak','coating'],
    'morph_global_cos': .80, 'morph_patch_mean_cos': .70, 'host_min_detection': .28,
    'image_only_shape_proxy_weight_ceiling': .52, 'local_weights_ceiling': .90,
    'max_candidate_facts_per_image': 5, 'same_image_distinct_donor_penalty': .10,
    'scope_values': ['scene','whole_organ','local'],
    'testing_purpose': 'Compare candidate pseudo-caption arm, not manual oracle or calibrated confidence.'}

# ID-only exclusion metadata; these snapshots refer to old train queries/cards.
EXCLUDE_EXACT = (
    'selection/independent_review_key.json',
    'compositional_map/global/audit_U_ids.json',
    'compositional_map/mapping_examples/continuation_v1/private_key.json',
    'compositional_map/verified_single_local_examples_scout.json',
    'compositional_map/same_instance_joint/plan.json',
    'compositional_map/optical_marks/plan.json',
    'compositional_map/dino_corr/frozen_corr_plan.json',
    'compositional_map/qwen_vqa/probe_key.json',
    'compositional_map/tokencut_probe/pixelmatched_audit_plan.json',
    'surface_probe/verified_oracle/plan.json',
    'surface_probe/verified_oracle_cohort2/plan.json',
)
EXCLUDE_PATTERNS = ('**/*audit_key*.json', '**/*blind_key*.json', '**/*excluded_proxy_groups*.json')
SCENE_ATOMS = {'leaf_multiple_foreground','leaf_single_dominant','leaf_overlap'}


def j(path):
    return json.loads(path.read_text('utf-8-sig'))


def jl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(l) for l in f if l.strip()]


def label_groups(r, u, g):
    ui = {x['image_id'] for x in u}
    group_ids = set(g.values())
    labeled = {g[x['image_id']] for x in r}
    hits = set()
    def rec(x):
        if isinstance(x,str):
            if x in ui: hits.add(g[x])
            elif x in group_ids: hits.add(x)
        elif isinstance(x,dict):
            for v in x.values(): rec(v)
        elif isinstance(x,list):
            for v in x: rec(v)
    paths = {R/p for p in EXCLUDE_EXACT}
    for pattern in EXCLUDE_PATTERNS: paths.update(R.glob(pattern))
    paths.add(P/'audit_key.json')
    paths.add(P/'mapping_rerank'/'unblind_key.json')
    # Small private exclusion list from prior training-image audits. Never publish IDs.
    extra=j(R/'selection/prior_visual_exclusions.json')
    if not isinstance(extra,list) or len(set(extra))!=3 or not set(extra)<=ui: raise ValueError('Expected three prior audit exclusions')
    hits.update(g[k] for k in extra)
    history = {}
    for p in sorted(paths):
        if not p.is_file() or any('valida' in s.lower() or s.lower()=='test' for s in p.relative_to(R.parent).parts): continue
        before = len(hits)
        rec(j(p))
        history[str(p.relative_to(R.parent))] = {'sha256': sha256(p), 'additional_groups': len(hits)-before}
    return hits | labeled, history


def box_scale(txy, hw, wh):
    a,b,c,d = map(int,txy); h,w = map(int,hw); iw,ih = map(int,wh)
    assert 0<=a<c<=w and 0<=b<d<=h
    return [a*iw//w,b*ih//h,(c*iw+w-1)//w,(d*ih+h-1)//h]


def overlap_np(a,b,contain=False):
    a=np.asarray(a,dtype=np.int32); b=np.asarray(b,dtype=np.int32)
    z=np.maximum(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2]),0).prod(axis=-1)
    area_a=np.maximum(a[...,2:]-a[...,:2],0).prod(axis=-1)
    area_b=np.maximum(b[...,2:]-b[...,:2],0).prod(axis=-1)
    return z/np.maximum(1,area_a if contain else area_a+area_b-z)


def donors(data, frozen, relative, groups):
    tree=defaultdict(dict)
    for k, container in frozen['l_facts']['C42'].items():
        for atom,span in container.items():
            text=data[k]['captions']['detailed']['en']; assert text.count(span)==1
            tree[atom][k]={'span':span,'start':text.index(span),'group':groups[k]}
    for r in relative:
        k,atom,span=r['l_id'],r['candidate'],r['source_span']
        text=data[k]['captions']['detailed']['en']; assert text[r['start']:r['end']]==span
        tree[atom][k]={'span':span,'start':r['start'],'group':groups[k]}
    return {a:dd for a,dd in tree.items() if len({x['group'] for x in dd.values()})>=POLICY['min_donor_groups']}


def input_hashes(files):
    return {str(f.relative_to(R.parent)) if f.is_relative_to(R.parent) else 'code/'+f.name:sha256(f) for f in files}


def select(opts):
    """Limited fact packing with duplicate/contradiction checks before realizing clauses."""
    def allowed(a,b):
        if a['atom']==b['atom']: return False
        if a['organ']!=b['organ']: return True
        if a['scores']['kind']==b['scores']['kind']=='surface':
            if a['family']==b['family']: return False
            # Do not count mostly the same pixels twice as spot/patch/mottling.
            if {a['family'],b['family']}<={'spot','patch','mottling','streak'} and overlap_np(a['box'],b['box'])>=.23: return False
        if a['scores']['kind']==b['scores']['kind']=='semantic_proxy':
            if a['family']==b['family']: return False
            if a['scope']==b['scope']=='scene': return False
        # A morphology perforation and a surface hole are a single observation.
        if 'hole' in (a['family'],b['family']) and ({a['family'],b['family']}&{'opening'}): return False
        return True

    # Score quality first, then choose complementary axes rather than repetitions.
    by_best=[]; used=set(); options=sorted(opts,key=lambda x:(-x['rank_score'],x['atom']))
    for prefer in ('local','whole_organ','scene','any','any'):
        pool=[x for x in options if (prefer=='any' or x['scope']==prefer) and all(allowed(x,y) for y in by_best)]
        if not pool: continue
        x=max(pool, key=lambda e:e['rank_score']-POLICY['same_image_distinct_donor_penalty']*(e['options'][0]['group'] in used))
        dest=dict(x); near=x['options'][0]['quality'] - .025
        d=next((d for d in x['options'] if d['quality']>=near and d['group'] not in used),x['options'][0]); used.add(d['group'])
        dest.pop('options'); dest.update(donor_id=d['id'],donor_group=d['group'],donor_span=d['span'],
            donor_span_offsets=[d['start'],d['start']+len(d['span'])], donor_global_cos=d['global_cos'], donor_patch_mean_cos=d['patch_mean_cos'])
        by_best.append(dest)
    return by_best


def pack_by_length(opts,wh):
    """Check the actual assembler's clause slots after the common image gates."""
    from assemble import MORPH, surface_sentence, compose, words, location, realize
    best_by_slot={}
    for r in opts:
        parsed=MORPH.get(r['atom']) or surface_sentence(r['atom'])
        if parsed is None: continue
        slot,sentence=parsed
        key=(slot,r['family']) if slot.endswith('_marks') else (slot,'')
        candidate={**r,'slot':slot,'sentence':sentence,'location_phrase':location(r,*wh)}
        old=best_by_slot.get(key)
        if old is None or (r['weight'],r['rank_score'])>(old['weight'],old['rank_score']): best_by_slot[key]=candidate
    best=[]; used=set()
    for z in sorted(best_by_slot.values(),key=lambda x:(-x['weight'],x['atom']))[:12]:
        d=next((d for d in z['options'] if d['quality']>=z['options'][0]['quality']-.025 and d['group'] not in used),z['options'][0]); used.add(d['group'])
        selected={k:v for k,v in z.items() if k!='options'}
        selected.update(donor_id=d['id'],donor_group=d['group'],donor_span=d['span'],
                        donor_span_offsets=[d['start'],d['start']+len(d['span'])],donor_global_cos=d['global_cos'],donor_patch_mean_cos=d['patch_mean_cos'])
        best.append(selected)
    if not best: return [],0
    selected=compose(best)
    words_selected=sum(words(x['sentence']) for x in realize(selected))
    return [{k:v for k,v in z.items() if k not in ('sentence','slot','location_phrase')} for z in selected],words_selected


def group_order(r,by_length):
    old_order=(-r['mining_rank'],r['image_id'])
    if not by_length: return old_order
    n=len(r['facts']); w=r['assembly_estimated_words']; diff=max(26-w,w-38,0)
    return (int(n<3),diff,-min(n,4),*old_order)


def mining(output,rank_length=False):
    assert protect_raw_annotations()
    assert not output.exists(), output
    L,U=read_manifests(R/'subset')
    l={x['image_id']:x for x in L}; u={x['image_id']:x for x in U}
    assert (len(l),len(u))==(732,6590)
    fs_path=SURF/'frozen_surface.json'; np_path=SURF/'window_surface.npz'
    feature_path=P/'image_features.npz'; pix_path=P/'train_pixels.json'; gpath=P/'near_duplicate_proxy.json'
    fi_path=P/'image_features.json'; s_path=B/'morphology_v2/private_evidence/C42_candidate_spans.jsonl'; voc_path=B/'morphology_v2_vocab.json'
    idx_path=B/'anchor_index_expanded.json'
    cache_m=j(fi_path); fs=j(fs_path); g=j(gpath)['groups']; atoms=fs['atoms']; vocab=j(voc_path)['candidate_rows']
    assert fs['train_only'] and fs['raw_annotation_guard'] and sha256(R/'subset/L.jsonl')==fs['sources']['C42']['L_sha256']
    assert sha256(pix_path)==cache_m['train_pixels_sha256'] and sha256(feature_path)==cache_m['features_sha256']
    assert sha256(np_path)==fs['score_sha256'] and len(g)==len(l)+len(u)
    banned,history=label_groups(L,U,g)
    assert banned.issuperset(g[k] for k in l)
    candidate_ids=sorted(k for k in fs['eligible_u'] if k in u and g[k] not in banned)
    assert len({g[k] for k in candidate_ids})>=POLICY['size']
    sf_ix={k:i for i,k in enumerate(fs['ordered_ids'])}; vi={x['image_id']:i for i,x in enumerate(j(pix_path)['rows'])}
    ll=sorted(l); li={k:i for i,k in enumerate(ll)}; ui=np.asarray([sf_ix[k] for k in candidate_ids]); gvi=[vi[k] for k in candidate_ids]
    with np.load(np_path,allow_pickle=False) as cache:
        values=cache['values']; windows=cache['boxes']; shapes=cache['shapes']
    with np.load(feature_path,allow_pickle=False) as f:
        globalv=f['p0']; patches=f['patch_mean']; wh=f['sizes']
    lv=[vi[k] for k in ll]
    gs=globalv[gvi]@globalv[lv].T; ps=patches[gvi]@patches[lv].T
    mix=.75*gs+.25*ps
    stock=donors(l,fs,jl(s_path),g)
    detector_files=[]; hosts={}
    for d in ('organ_grounder','organ_grounder_cross_budget'):
        journal=B/d/'detections.jsonl'; manifest=B/d/'complete.json'
        if not journal.is_file(): continue
        assert j(manifest)['journal_sha256']==sha256(journal)
        detector_files.extend((journal,manifest))
        for rr in jl(journal):
            if rr['id'] in u and rr['role']=='U':
                h,w=rr['image_hw']; assert tuple(wh[vi[rr['id']]])==(w,h)
                for org, boxes in rr['organ_boxes'].items():
                    clean=[d for d in boxes if d['score']>=POLICY['host_min_detection'] and 0<=d['box'][0]<d['box'][2]<=w and 0<=d['box'][1]<d['box'][3]<=h]
                    if clean: hosts[(rr['id'],org)]=sorted(clean,key=lambda x:-x['score'])

    def source_option(k,r,i):
        p=li[k];return {'id':k,**r,'quality':float(mix[i,p]),'global_cos':float(gs[i,p]),'patch_mean_cos':float(ps[i,p])}

    def source_options(atom, candidate_donors, i, n=4):
        opts=list(dict.fromkeys(candidate_donors))
        out=[]; seen=set()
        for k in sorted(opts,key=lambda k:(-float(mix[i,li[k]]),k)):
            if g[k] in seen: continue
            seen.add(g[k]); out.append(source_option(k,stock[atom][k],i))
            if len(out)==n: break
        return out

    def box_for(k, organ, xy=None):
        for i,d in enumerate(hosts.get((k,organ),())):
            if xy is None or overlap_np(xy,d['box'],True)>=.70:
                return d['box'],f'{organ}:host{i+1}',float(d['score'])
        return None,'',None

    by=[[] for _ in candidate_ids]
    arows=defaultdict(set)
    index=j(idx_path); assert index['train_only'] and index['other_caption_rows_opened']==0
    for r in index['rows']: arows[r['fact']['atom']].add(r['l_id'])
    old_add=Counter()
    for a,x in enumerate(atoms):
        atom=x['atom']; org=x['organ']; family=x['family']
        if org not in ('leaf','fruit_skin') or family not in POLICY['surface_families'] or atom not in stock: continue
        ref=sorted(k for k in stock[atom] if k in sf_ix)
        supported=sorted(set(ref)&arows[atom])
        source= supported if len({g[k] for k in supported})>=2 else ref
        if len({g[k] for k in source})<2: continue
        ref_idx=[sf_ix[k] for k in ref]
        floor=np.quantile(values[ref_idx,:,a,0],.25,axis=0)
        gsub=gs[:,[li[k] for k in source]]
        top=gsub.max(1)
        zu=values[ui,:,a]
        win=windows[ui,:,a]
        z=zu[:,1]
        slack=z[:,0]-floor[1]
        iou02=np.maximum(overlap_np(win[:,0],win[:,1]),overlap_np(win[:,2],win[:,1]))
        threshold=(top>=POLICY['relaxed_global_cos'])&(slack>=POLICY['relaxed_primary_slack'])&(z[:,1]>=POLICY['relaxed_surface_margin'])&(z[:,2]>=POLICY['minimum_focus'])&(z[:,3]>=POLICY['relaxed_alias_margin'])&(iou02>=POLICY['relaxed_multiscale_iou'])
        old_mask=(top>=POLICY['old_first_pass_global_cos'])&(slack>=POLICY['old_first_pass_primary_slack'])&(z[:,1]>=POLICY['old_surface_margin'])&(z[:,3]>=0)&(iou02>=POLICY['old_multiscale_iou'])
        for i in np.flatnonzero(threshold):
            k=candidate_ids[i]; hw=shapes[ui[i]]; xy=box_scale(win[i,1],hw,wh[vi[k]])
            passing=[d for d,v in zip(source,gsub[i]) if v>=POLICY['relaxed_global_cos']]
            opts=source_options(atom,passing,i)
            rank=.55+.40*float(np.clip((z[i,1]+.003)/.035,0,1))+.24*float(np.clip((top[i]-.80)/.15,0,1))+.10*float(iou02[i])
            host,instance,host_score=box_for(k,org,xy)
            by[i].append({'atom':atom,'claim':x['prompt'],'organ':org,'family':family,'scope':'local','box':xy,'instance':instance,
                'host_box':host,'rank_score':rank,'weight':float(min(.90,.26+rank*.42)),
                'scores':{'kind':'surface','primary':float(z[i,0]),'primary_l25':float(floor[1]),'primary_slack':float(slack[i]),
                    'same_organ_margin':float(z[i,1]),'alias_margin':float(z[i,3]),'spatial_focus':float(z[i,2]),
                    'multiscale_iou':float(iou02[i]),'max_donor_global_cos':float(top[i]),'host_detector_score':host_score,
                    'passes_old_style_cache_screen':bool(old_mask[i]),'source_donor_pool_visual_fallback':source==ref and source!=supported},'options':opts})
            old_add.update([bool(old_mask[i])])

    # Morphology is a distinctly weaker proposal lane. A cached detector host can
    # suggest a box; with no detector, record a scene-level proxy, never instance binding.
    vby={v['id']:v for v in vocab}
    rival_id = {'leaf_outline_broad':'leaf_outline_slender','leaf_outline_slender':'leaf_outline_broad',
         'leaf_venation_parallel':'leaf_venation_reticulate','leaf_venation_reticulate':'leaf_venation_parallel',
         'leaf_multiple_foreground':'leaf_single_dominant','leaf_single_dominant':'leaf_multiple_foreground'}
    for atom,x in sorted(vby.items()):
        if atom not in stock or x['family'] in ('distribution',) or atom in ('leaf_open_perforation',): continue
        org='fruit_skin' if atom.startswith('fruit') else 'stem' if atom.startswith('stem') else 'leaf'
        members=sorted(stock[atom]); inx=[li[k] for k in members]
        all_v=mix[:,inx]
        n=min(3,all_v.shape[1]); best=np.argpartition(all_v,all_v.shape[1]-n,axis=1)[:,-n:]
        tops=np.take_along_axis(all_v,best,axis=1); prom=tops.max(1); consistency=tops.mean(1)
        rival=stock.get(rival_id.get(atom),{}); alt=mix[:,[li[k] for k in rival]].max(1) if rival else np.zeros(len(by))
        for i,z in enumerate(by):
            local=[q for q in z if q['scores']['kind']=='surface']
            if not local: continue
            k=candidate_ids[i]; w,h=map(int,wh[vi[k]])
            host,instance,host_score=box_for(k,org)
            # Without an independent organ box, require a same-organ local proposal.
            if not host and not any(q['organ']==org for q in local): continue
            if rival and prom[i]-alt[i]<(-.004 if host else .0): continue
            if consistency[i]<(.77 if host else .80): continue
            hit=[members[j] for j in best[i] if gs[i,inx[j]]>=POLICY['morph_global_cos'] and ps[i,inx[j]]>=POLICY['morph_patch_mean_cos']]
            if not hit: continue
            opts=source_options(atom,hit,i)
            scope='scene' if (atom in SCENE_ATOMS or x['family']=='organ' or not host) else 'whole_organ'
            box=host if scope=='whole_organ' else [0,0,w,h]
            rank=.25+.95*float(np.clip((prom[i]-.76)/.20,0,1))+(0.12 if host else 0.0)
            z.append({'atom':atom,'claim':x['prompt'],'organ':org,'family':x['family'],'scope':scope,'box':box,
                'instance':instance if scope=='whole_organ' else '', 'host_box':host, 'rank_score':rank,
                'weight':float(min(.66 if host else .52,.19+rank*.37)),
                'scores':{'kind':'semantic_proxy','nearest_image_similarity':float(prom[i]),'top3_mean_similarity':float(consistency[i]),
                    'nearest_rival_similarity':float(alt[i]) if rival else None,'host_detector_score':host_score,
                    'box_is_direct_morphology_localizer':False,'passes_old_style_cache_screen':None},'options':opts})

    packed={}; per_group=Counter(); target_with_local=0
    for k,opts in zip(candidate_ids,by):
        if not opts or not any(o['scope']=='local' for o in opts): continue
        target_with_local+=1
        width,height=map(int,wh[vi[k]])
        zz,nwords=pack_by_length(opts,(width,height)) if rank_length else (select(opts),None)
        if not any(x['scope']=='local' for x in zz): continue
        use=[x for x in zz if x['scope']=='local']; independent=len({x['donor_group'] for x in zz})
        rank=1.7*max(x['rank_score'] for x in use)+.16*sum(x['rank_score'] for x in zz)+.11*len(zz)+.06*min(3,independent)
        row={'image_id':k,'proxy_group':g[k],'image':u[k]['image'],'image_wh':[width,height], 'facts':zz,
            'mining_rank':float(rank),'training_candidate_only':True,'host_identity_confirmed':False,
            'any_surface_above_old_style_screen':any(x['scores']['passes_old_style_cache_screen'] for x in use)}
        if rank_length: row['assembly_estimated_words']=nwords
        per_group[g[k]]+=1
        old=packed.get(g[k]);
        if old is None or group_order(row,rank_length)<group_order(old,rank_length): packed[g[k]]=row
    top=sorted(packed.values(),key=lambda r:group_order(r,rank_length))[:POLICY['size']]
    assert len(top)==POLICY['size'], f'Only {len(top)} qualified groups; report shortfall, do not silently weaken.'
    assert not {r['proxy_group'] for r in top}&banned and len({r['proxy_group'] for r in top})==len(top)
    for r in top:
        w,h=r['image_wh']; assert r['image']==u[r['image_id']]['image'] and len(r['facts'])<=POLICY['max_candidate_facts_per_image']
        for k in r['facts']:
            assert k['donor_id'] in l and k['donor_group']==g[k['donor_id']] and k['donor_group']!=r['proxy_group']
            tx=l[k['donor_id']]['captions']['detailed']['en']; a,b=k['donor_span_offsets']; assert tx[a:b]==k['donor_span']
            a,b,c,d=k['box']; assert 0<=a<c<=w and 0<=b<d<=h
    files=[R/'subset'/f for f in ('L.jsonl','U.jsonl','preflight.json')]+[fs_path,np_path,feature_path,pix_path,gpath,fi_path,s_path,voc_path,idx_path,*detector_files]
    files += [R/'selection/prior_visual_exclusions.json']
    if rank_length: files += [Path(__file__).with_name('assemble.py')]
    output.mkdir(parents=True,exist_ok=False)
    path=output/'candidates.jsonl'
    with path.open('x',encoding='utf-8',newline='\n') as file:
        file.writelines(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in top)
    summary={'status':'complete','train_only':True,'caption_reads':{'legal_l':len(L),'hidden_u':0},
        'policy':POLICY,'inputs_sha256':input_hashes(files),'historical_group_exclusions':history,'excluded_groups_including_L':len(banned),
        'eligible_cached_u_images':len(candidate_ids),'images_with_relaxed_local_proposal':target_with_local,
        'eligible_proposal_groups':len(packed),'selected_images':len(top),'rows_sha256':sha256(path),
        'source_code_sha256':sha256(Path(__file__)), 'length_priority_ranking':rank_length,
        'all_pool_candidate_facts_per_image':dict(sorted(Counter(len(r['facts']) for r in packed.values()).items())),
        'all_pool_words_in_26_38':sum(26<=r['assembly_estimated_words']<=38 for r in packed.values()) if rank_length else None,
        'selected_words_in_26_38':sum(26<=r['assembly_estimated_words']<=38 for r in top) if rank_length else None,
        'facts_per_image':dict(sorted(Counter(len(r['facts']) for r in top).items())),
        'facts_per_scope':dict(Counter(f['scope'] for r in top for f in r['facts'])),
        'local_fact_organ_histogram':dict(Counter(f['organ'] for r in top for f in r['facts'] if f['scope']=='local')),
        'facts_per_evidence_kind':dict(Counter(f['scores']['kind'] for r in top for f in r['facts'])),
        'at_least_one_old_style_cache_screen':sum(r['any_surface_above_old_style_screen'] for r in top),
        'all_local_proposals_old_style_screen_counts':{'pass':old_add[True],'new_relaxation_only':old_add[False]},
        'images_with_multiple_donor_groups':sum(len({f['donor_group'] for f in r['facts']})>=2 for r in top),
        'unique_selected_donors':len({f['donor_id'] for r in top for f in r['facts']}),
        'for_training_children': {'target_pixels_scope':'train_only','not_from_human_review':True,'may_treat_instance_as_confirmed':False, 'weight_is_probability':False},
        'interpretation':'Broad nomination from cached features. Old-style screen uses comparable first-pass cache statistics only; it cannot replay the old four independent verifier outputs outside their 621 rows. Local and whole-image rank weights are heuristic, not empirical correctness probabilities.'}
    write_json(output/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ('eligible_cached_u_images','eligible_proposal_groups','selected_images','all_pool_candidate_facts_per_image','all_pool_words_in_26_38','selected_words_in_26_38','facts_per_image','facts_per_scope','local_fact_organ_histogram','at_least_one_old_style_cache_screen','images_with_multiple_donor_groups')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',type=Path,default=HERE/'mining')
    ap.add_argument('--rank-length',action='store_true',help='Rank potential caption length and distinct slots without changing the image score gates.')
    args=ap.parse_args(); mining(args.out,args.rank_length)
