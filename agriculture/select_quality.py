"""Select new C42 weak captions by local evidence, not description length.

Reads only the remaining captions mined from legal L, U train pixels, and frozen
image scores. Pixel cues are conservative measurements, not visual labels.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

import cv2
import numpy as np
from PIL import Image

from common import WORK
R=WORK/"anchor_contrast_20261121_01"
HERE=R/"longcap_u2000_quality"
UP=R/"longcap_u1000"
PRIOR=WORK/"anchor_design_20261120_01"
from assemble import DATA, fingerprint, incompatible, load_lines, location, normalized_span, protect_raw_annotations, realize, surface_sentence, words
from common import read_manifests, write_json
from mine_candidates import label_groups

UPSTREAM_SHA='c0f9c21847fb9c47cd18ebbbb7d9c466d1a7ac649925771a8a802c0aa87838bb'
U1000_SHA='4d874bee3f38636b1257490e08cadecf827fe8b04e1cfbae27aeeea2478d631d'
ATTR={'brown','yellow','green','dark','black','red','reddish_brown','brown_black','yellow_green',
      'yellow_brown','gray_white','pale','irregular'}
FAM={'patch','spot','mottling'}
N=1000
POLICY={
 'A':{'primary_slack':-.025,'margin':.020,'alias':.005,'donor_cos':.82,'focus':.012,
      'stable_scales':2,'pixel_strength':.30,'pixel_control_gap':-.12,'need_visual_donor':True},
 'B':{'primary_slack':-.035,'margin':.015,'alias':.0,'donor_cos':.80,'focus':.005,
      'stable_scales':1,'pixel_strength':.16,'pixel_control_gap':-.35,'need_visual_donor':True},
 'C':{'primary_slack':-.040,'margin':.010,'alias':-.001,'donor_cos':.80,'focus':.002,
      'stable_scales':1,'pixel_strength':.08,'pixel_control_gap':-.55,'need_visual_donor':False},
 'D':{'primary_slack':-.040,'margin':.010,'alias':-.001,'donor_cos':.80,'focus':.002,
      'stable_scales':1,'pixel_strength':.00,'pixel_control_gap':-1.,'need_visual_donor':False}}
TIER={k:i for i,k in enumerate(POLICY)}


def read(p): return json.loads(p.read_text('utf-8-sig'))


def iou(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1.,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter))


def coords(b,hw,size):
    x,y,r,s=map(int,b); h,w=map(int,hw); iw,ih=size
    return [x*iw//w,y*ih//h,(r*iw+w-1)//w,(s*ih+h-1)//h]


def patch_rgb(im,box):
    x,y,a,b=box
    assert 0<=x<a<=im.width and 0<=y<b<=im.height
    patch=im.crop(box); patch.thumbnail((124,124),Image.Resampling.BILINEAR)
    if min(patch.size)<20:
        patch=patch.resize(tuple(max(v,20) for v in patch.size),Image.Resampling.BILINEAR)
    return np.asarray(patch)


def pixel_cue(rgb,attr,fam,organ):
    h,w=rgb.shape[:2]; hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    L,a,b=np.moveaxis(cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32),-1,0)
    hue,S,V=np.moveaxis(hsv.astype(np.float32),-1,0)
    sm=max(1.1,min(h,w)*(.035 if fam=='spot' else .07))
    dL=L-cv2.GaussianBlur(L,(0,0),sm); da=a-cv2.GaussianBlur(a,(0,0),sm); db=b-cv2.GaussianBlur(b,(0,0),sm)
    delta=np.sqrt((.68*dL)**2+da**2+db**2)
    greens=(hue>=19)&(hue<=104)&(S>=40)&(V>=45)
    yellow=(hue>=15)&(hue<=40)&(S>=45)&(V>=115)
    warm=((hue<=29)|(hue>=173))&(S>=37)&(V>=38)&(V<=219)
    red=((hue<14)|(hue>166))&(S>=57)&(V>=40)
    colour={
       'irregular': (np.abs(dL)>=6)|(np.hypot(da,db)>=3.8),
       'brown': warm & ((da>=1.4)|(dL<=-3.5)|(db>=1.8)),
       'brown_black': (warm|(V<=85)) & (dL<=-3.8),
       'reddish_brown': red & ((da>=1.8)|(dL<=-4)),
       'yellow_brown': (warm|yellow) & ((db>=2.0)|(np.abs(dL)>=5)),
       'black': (V<=100)&(dL<=-4.8), 'dark': (V<=153)&(dL<=-4.8),
       'yellow': yellow & ((db>=2.8)|(dL>=3.8)),
       'green': greens & ((da<=-1.7)|(db<=-2.1)|(dL<=-4.8)),
       'yellow_green': (greens|yellow)&((db>=2.1)|(da>=1.8)|(np.abs(dL)>=5)),
       'gray_white': (S<=99)&(V>=146)&(dL>=3.5),
       'pale': (V>=154)&(dL>=3.8),
       'red': red & (da>=2.2),
    }[attr]
    # The components check for a local marking, not just a uniformly colored crop.
    mask=(colour&(delta>=4.6)); labels,nlabels,data,cen=None,None,None,None
    nlabels,labels,data,cen=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    components=[]
    for i in range(1,nlabels):
        x,y,ww,hh,n=map(int,data[i]); portion=n/(w*h)
        xy=cen[i]; contains_interior=w*.08<=xy[0]<=w*.92 and h*.08<=xy[1]<=h*.92
        if not contains_interior or portion < (.0009 if fam=='spot' else .0015) or portion>.27:continue
        if max(ww/max(hh,1),hh/max(ww,1))> (4.0 if fam=='spot' else 6.):continue
        components.append((n,float(np.median(delta[labels==i]))))
    plausible=float(greens.mean()) if organ=='leaf' else float(((S>=35)&(V>=40)).mean())
    tissue=min(1.,plausible/(.36 if organ=='leaf' else .49))
    density=sum(n for n,_ in components)/(w*h)
    contrast=max((x for _,x in components),default=0.)
    # Independent support from relative local color/contrast, not a fitted species classifier.
    score=(min(1.,density/(.054 if fam=='spot' else .085))*.48+min(1.,contrast/16.)*.40+
           min(1.,len(components)/6.)*.12)*(.42+.58*tissue)
    return {'cue_strength':float(score),'component_count':len(components),'component_fraction':density,
            'strongest_component_lab_contrast':contrast,'plausible_tissue_pixel_fraction':plausible}


def pixel_evidence(im,box,attr,fam,organ):
    x,y,a,b=box; w,h=a-x,b-y
    alt=[]
    for sx in (0,(im.width-w)//2,im.width-w):
        for sy in (0,(im.height-h)//2,im.height-h):
            r=[sx,sy,sx+w,sy+h]
            if iou(box,r)<=.08 and r not in alt: alt.append(r)
    # Reproducible same-size nonoverlapping controls, not hand-selected negatives.
    alt=sorted(alt,key=lambda r:(-((r[0]-x)**2+(r[1]-y)**2),r))[:2]
    p=pixel_cue(patch_rgb(im,box),attr,fam,organ)
    scores=[pixel_cue(patch_rgb(im,r),attr,fam,organ)['cue_strength'] for r in alt]
    p['control_boxes']=alt; p['control_cue_median']=statistics.median(scores) if scores else None
    p['control_gap']=p['cue_strength']-p['control_cue_median'] if scores else 0.
    return p


def atom_rank(q):
    scores=q['scores']; p=q['quality_measurements']; c=p['pixels']
    return (
      TIER[q['quality_tier']],
      -(.24*min(1.,scores['same_organ_margin']/.052)+.10*min(1.,max(0.,scores['alias_margin'])/.034)+
        .10*min(1.,scores['spatial_focus']/.065)+.11*(p['other_scale_confirmations']/2)+
        .19*c['cue_strength']+.11*(.5+.5*float(np.clip(c['control_gap'],-1,1)))+
        .09*float(np.clip((q['donor_global_cos']-.80)/.16,0,1))+.06*bool(p['indexed_visual_donor'])),
      q['atom'],q['donor_id'])


def quality_tier(f,info):
    s=f['scores']; p=info['pixels']
    for label, t in POLICY.items():
        if (s['primary_slack']>=t['primary_slack'] and s['same_organ_margin']>=t['margin'] and
            s['alias_margin']>=t['alias'] and f['donor_global_cos']>=t['donor_cos'] and s['spatial_focus']>=t['focus'] and
            info['other_scale_confirmations']>=t['stable_scales'] and p['cue_strength']>=t['pixel_strength'] and
            p['control_gap']>=t['pixel_control_gap'] and (not t['need_visual_donor'] or info['indexed_visual_donor'])): return label
    return None


def classify_features(t,rgb,ix,cx,atoms,donor,source,vals,allboxes,shapes,fails):
    targets=[]
    for orig in t['evidence']:
        organ,fam,att=(orig['atom'].split(':') if orig['atom'].count(':')==2 else ('','',''))
        if orig['scope']!='local':fails['unsupported_context_only']+=1;continue
        if fam not in FAM or att not in ATTR:fails['excluded_family_or_modifier']+=1;continue
        j=cx[orig['atom']]; s=orig['scores']; bx=allboxes[ix,:,j].astype(int); v=vals[ix,:,j]
        if s['same_organ_margin']<.010 or s['alias_margin']<-.001 or s['primary_slack']<-.040 or s['spatial_focus']<.002:
            fails['base_cache_floors']+=1;continue
        b=coords(bx[1],shapes[ix],rgb.size); assert b==orig['box'],(t['image_id'],b,orig['box'])
        other=[iou(bx[1],bx[k]) for k in (0,2)]
        confirmations=sum(x>=.16 and v[k,1]>=.002 and v[k,3]>=-.006 for x,k in zip(other,(0,2)))
        if not confirmations:fails['no_second_scale']+=1;continue
        # Same-location perforation rival, only when a hole scores very well on its own
        # appearance and strongly overlaps. This cannot establish the presence of a hole.
        rivals=[]
        for k in atoms[organ]['hole']:
            w=vals[ix,1,k]; overlap=iou(bx[1],allboxes[ix,1,k]);
            if overlap>=.75 and w[1]>=.018 and w[3]>=.003 and w[0]>=v[1,0]+.012: rivals.append(k)
        if rivals:fails['possible_perforation_conflict']+=1;continue
        dv=donor.get((orig['donor_id'],orig['atom']));
        auth=source[orig['donor_id']]
        assert normalized_span(orig['donor_span']) in normalized_span(auth['captions']['detailed']['en'])
        p=pixel_evidence(rgb,b,att,fam,organ)
        info={'other_scale_ious':other,'other_scale_confirmations':int(confirmations),'other_scale_same_organ_margins':[float(v[k,1]) for k in (0,2)],
              'indexed_visual_donor':bool(dv),'indexed_donor_grid_hw':dv.get('l_shape') if dv else None,
              'indexed_donor_box_xyxy':dv.get('l_box') if dv else None,'indexed_donor_box_coordinates':'patch_grid' if dv else None,
              'pixels':p,'pixel_content_note':'Relative optical support only; does not prove organ identity or the exact descriptor.'}
        tier=quality_tier(orig,info)
        if tier is None:fails['no_quality_tier']+=1;continue
        sc,txt=surface_sentence(orig['atom']); txt=txt.replace('are visible','can be seen') if False else txt
        targets.append({**orig,'slot':sc,'sentence':txt,'location_phrase':location(orig,*rgb.size),
             'quality_measurements':info,'quality_tier':tier})
    return sorted(targets,key=atom_rank)


def make_caption(t,options,rank):
    p=options[0]; selected=[p]
    for z in options[1:]:
        # Another independently supported window, not a duplicate perspective or a
        # weaker claim introduced just to make a long text.
        if TIER[z['quality_tier']]>min(TIER[p['quality_tier']]+1,TIER['B']):continue
        if z['donor_group']==p['donor_group'] or incompatible(p,z) or iou(p['box'],z['box'])>=.18:continue
        selected.append(z);break
    evidence=realize(selected)
    text=' '.join(z['sentence'] for z in evidence); n=words(text)
    # Hold image-side weight constant with the previous caption so a same-images control
    # can change only the text, rather than upweighting the selected examples twice.
    return {'image_id':t['image_id'],'image':t['image'],'proxy_group':t['proxy_group'],'caption':text,'weight':t['weight'],
            'word_count':n,'fact_count':len(evidence),'donor_groups':len({z['donor_group'] for z in evidence}),
            'evidence':evidence,'verification':'locally_screened_weak_captions_not_manual_labels',
            'quality_tier':p['quality_tier'],'quality_selection_rank':rank}


def main(output):
    assert protect_raw_annotations() and not output.exists()
    full=R/'longcap_uall/assembly/Uall.jsonl'; old=UP/'assembly_length/U1000.jsonl'
    assert fingerprint(full)==UPSTREAM_SHA and fingerprint(old)==U1000_SHA and full.read_bytes().startswith(old.read_bytes())
    pool=load_lines(full);source_old=load_lines(old); ids={x['image_id'] for x in source_old}
    remaining=[x for x in pool if x['caption'] is not None and x['image_id'] not in ids]; assert len(remaining)==2296
    l,u=read_manifests(R/'subset'); L={x['image_id']:x for x in l};U={x['image_id']:x['image'] for x in u};groups=read(PRIOR/'near_duplicate_proxy.json')['groups']
    banned,_=label_groups(l,u,groups)
    assert all(r['image_id'] not in ids and r['proxy_group'] not in banned and r['image']==U[r['image_id']] for r in remaining)
    f=R/'surface_probe/frozen_surface.json';v=R/'surface_probe/window_surface.npz';d=R/'compositional_map/anchor_index_expanded.json'; doc=read(f)
    assert doc['raw_annotation_guard'] and doc['train_only'] and doc['score_sha256']==fingerprint(v)
    dw=read(d); assert dw['train_only'] and dw['other_caption_rows_opened']==0
    donor={(z['l_id'],z['fact']['atom']):z for z in dw['rows']}
    cache=np.load(v,allow_pickle=False);vals,boxes,shapes=cache['values'],cache['boxes'],cache['shapes']; del cache
    ix={k:i for i,k in enumerate(doc['ordered_ids'])}; cx={k['atom']:i for i,k in enumerate(doc['atoms'])}
    atoms=defaultdict(lambda:defaultdict(list))
    for j,p in enumerate(doc['atoms']):atoms[p['organ']][p['family']].append(j)
    passed=[]; fail=Counter()
    cv2.setNumThreads(1)
    for i,t in enumerate(remaining,1):
        path=Path(t['image']); assert path.parts[:2]==('images','train')
        with Image.open(DATA/path) as im:
            evidence=classify_features(t,im.convert('RGB'),ix[t['image_id']],cx,atoms,donor,L,vals,boxes,shapes,fail)
        if evidence:passed.append((t,evidence))
        if i%500==0: print('train-only evidence',i,'/',len(remaining),'eligible',len(passed),flush=True)
    passed.sort(key=lambda u:(*atom_rank(u[1][0])[:2],u[0]['image_id']))
    manifest=[make_caption(t,z,i) for i,(t,z) in enumerate(passed[:N],1)]
    assert len({x['image_id'] for x in manifest})==len({x['proxy_group'] for x in manifest})==len(manifest)
    output.mkdir(exist_ok=False,parents=True)
    target=output/'additional1000.jsonl'; pairs=output/'same_images_old_captions.jsonl'; ranked=output/'eligible_index.jsonl'
    with target.open('x',encoding='utf-8',newline='\n') as fp:
        fp.writelines(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in manifest)
    with pairs.open('x',encoding='utf-8',newline='\n') as fp:
        fp.writelines(json.dumps(t,ensure_ascii=False,allow_nan=False)+'\n' for t,z in passed[:N])
    with ranked.open('x',encoding='utf-8',newline='\n') as fp:
        fp.writelines(json.dumps({'image_id':t['image_id'],'best_tier':z[0]['quality_tier'],'facts':z},ensure_ascii=False,allow_nan=False)+'\n' for t,z in passed)
    info={'status':'complete' if len(manifest)==N else 'partial_strict_manifest', 'requested':N,'selected':len(manifest), 'candidate_images':len(remaining),
          'inputs_sha256':{str(k.relative_to(R)):fingerprint(k) for k in (full,old,f,v,d)},
          'script_sha256':fingerprint(Path(__file__)),'policy':POLICY,
          'eligible_image_tiers':dict(Counter(z[0]['quality_tier'] for t,z in passed)),
          'selected_image_tiers':dict(Counter(t['quality_tier'] for t in manifest)),
          'selected_fact_tiers':dict(Counter(e['quality_tier'] for t in manifest for e in t['evidence'])),
          'selected_atoms':dict(Counter(e['atom'] for t in manifest for e in t['evidence'])),
          'selected_fact_count_histogram':dict(Counter(t['fact_count'] for t in manifest)),
          'selected_word_count_histogram':dict(Counter(t['word_count'] for t in manifest)),
          'selected_fact_organ':dict(Counter(e['organ'] for t in manifest for e in t['evidence'])),
          'excluded_evidence_counts':dict(fail),'removed_old_fact_total':sum(len(t['evidence']) for t,z in passed[:N])-sum(t['fact_count'] for t in manifest),
          'selected_unique_captions':len({t['caption'] for t in manifest}),'compared_old_captions_median_words':statistics.median(t['word_count'] for t,z in passed[:N]),
          'new_captions_median_words':statistics.median(t['word_count'] for t in manifest),
          'source_manifest_sha256':fingerprint(target),'same_images_old_captions_sha256':fingerprint(pairs),'ranked_eligible_index_sha256':fingerprint(ranked),
          'label_scope':'C42 train L English donor provenance; U train pixels; zero U original captions; no validation/test or old audit ratings.',
          'confidence_note':'Multiple independent types of proxy evidence, no claim of manual verification. D indicates positive frozen-model score evidence but no independent optical support floor; report its count.'}
    write_json(output/'summary.json',info)
    print(json.dumps(info,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE/'quality_candidates'); a=p.parse_args();main(a.output)
