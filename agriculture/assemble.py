"""Build source-linked weak English captions from nominated training-image facts."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import statistics
import sys

from PIL import Image

from common import WORK, DATA, protect_raw_annotations, read_manifests
ROOT=WORK/"anchor_contrast_20261121_01"
HERE=ROOT/"longcap_u1000"
DESIGN=WORK/"anchor_design_20261120_01"
PAT = re.compile(r"[A-Za-z0-9]+(?:[-’'][A-Za-z0-9]+)*")
SEED = 20261121183
TARGET = 32
N = 1000
MAX_FACTS = 5

# Templates only express the property represented by their keys. Word count is used to
# choose among distinct compatible facts, never to add image attributes or filler.
MORPH = {
  'leaf_organ_foreground': ('organ_leaf', 'A leaf blade is visible in the foreground.'),
  'fruit_organ_foreground': ('organ_fruit', 'A fruit is visible in the foreground.'),
  'stem_organ_foreground': ('organ_stem', 'A stem is visible in the foreground of the image.'),
  'leaf_single_dominant': ('leaf_layout', 'One leaf blade dominates the foreground of the image.'),
  'leaf_multiple_foreground': ('leaf_layout', 'Several separate leaf blades are visible in the foreground.'),
  'leaf_overlap': ('leaf_layout', 'One of the visible leaf blades overlaps another blade.'),
  'leaf_outline_broad': ('leaf_outline', 'A leaf blade has a broad outline.'),
  'leaf_outline_slender': ('leaf_outline', 'A leaf blade is slender and elongated along its length.'),
  'leaf_outline_lobed': ('leaf_lobes', 'A leaf blade has distinct lobes along its outline.'),
  'leaf_edge_serrated': ('leaf_edge', 'The outer edge of a leaf blade shows visible teeth.'),
  'leaf_edge_curl': ('leaf_edge', 'The edge of a leaf blade visibly curls or rolls.'),
  'leaf_midrib_prominent': ('leaf_veins', 'A prominent central vein is visible on a leaf blade.'),
  'leaf_venation_parallel': ('leaf_veins', 'Several veins run parallel along the length of a leaf blade.'),
  'leaf_venation_reticulate': ('leaf_veins', 'A leaf blade shows a visible branching network of veins.'),
  'leaf_open_perforation': ('leaf_opening', 'An open perforation is visible through a leaf blade.'),
  'leaf_marks_scattered': ('leaf_distribution', 'Separate marks are scattered across the surface of a leaf blade.'),
  'leaf_marks_clustered': ('leaf_distribution', 'A localized cluster of marks appears on a leaf blade.'),
  'fruit_skin_marks_scattered': ('fruit_distribution', 'Separate marks are scattered over the surface of a fruit.'),
  'fruit_skin_marks_clustered': ('fruit_distribution', 'A localized cluster of marks is visible on the fruit skin.'),
}
COLORS = dict.fromkeys(('black','blue','brown','dark','green','orange','pale','red','yellow','gray'), None)
COLORS.update(gray_white='gray-white', brown_black='brown-black', red_purple='red-purple',
              reddish_brown='reddish-brown', yellow_brown='yellow-brown', yellow_green='yellow-green')
CLEAN_PROPERTY = {'fuzzy','granular','rough','wrinkled','powdery'}


def words(x): return len(PAT.findall(x))


def load_lines(path):
    with path.open(encoding='utf-8-sig') as f: return [json.loads(x) for x in f if x.strip()]


def fingerprint(path): return sha256(path.read_bytes()).hexdigest()


def normalized_span(text):
    return ' '.join(text.strip().casefold().translate(str.maketrans('–—‘’“”','--\'\'""')).split())


def surface_sentence(atom):
    if atom.count(':') != 2: return None
    organ,kind,value=atom.split(':')
    if organ not in ('leaf','fruit_skin'): return None
    host = 'a leaf blade' if organ=='leaf' else 'the skin of a fruit'
    c = (COLORS[value] or value) if value in COLORS else None
    if kind in ('patch','spot','stripe','mottling') and c:
        noun={'patch':'patches','spot':'spots','stripe':'stripes','mottling':'mottling'}[kind]
        verb='is' if kind=='mottling' else 'are'
        return (f'{organ}_marks',f'{c.capitalize()} {noun} {verb} visible on {host}.')
    if kind=='coating' and (c or value in CLEAN_PROPERTY):
        return (f'{organ}_surface', f'A {c or value} coating is visible on {host}.')
    if kind=='surface' and value in CLEAN_PROPERTY:
        return (f'{organ}_surface', f'A {value} texture is visible on the surface of {"a leaf blade" if organ=="leaf" else "a fruit"}.')
    if kind=='hole':
        phr={'through_tissue':'An opening passes through the tissue of', 'irregular':'An irregular opening is visible in',
             'round':'A round opening is visible in', 'brown_rim':'An opening with a brown rim is visible in',
             'rough_rim':'An opening with a rough rim is visible in'}.get(value)
        if phr: return (f'{organ}_opening',f'{phr} {host}.')
    if kind in ('patch','spot','stripe','tear','hole') and value in ('along_margin','along_vein','between_veins') and organ=='leaf':
        base={'patch':'Patches','spot':'Spots','stripe':'Stripes','tear':'Tears','hole':'Holes'}[kind]
        where={'along_margin':'along the margin of a leaf blade','along_vein':'along a vein on a leaf blade',
               'between_veins':'between veins on a leaf blade'}[value]
        fam='leaf_opening' if kind in ('tear','hole') else 'leaf_marks'
        return (fam, f'{base} are visible {where}.')
    if kind=='spot' and value in ('rough','round','irregular','yellow_halo'):
        phr={'rough':'Rough spots','round':'Round spots','irregular':'Irregular spots','yellow_halo':'Spots with yellow halos'}[value]
        return (f'{organ}_marks', f'{phr} are visible on {host}.')
    if kind=='patch' and value in ('rough','powdery'):
        return (f'{organ}_marks', f'{value.capitalize()} patches are visible on {host}.')
    return None


def overlap(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1]));
    return x*y/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))


def incompatible(a,b):
    aa,bb=a['atom'],b['atom']; fa,fb=a['slot'],b['slot']
    if aa==bb: return True
    if fa==fb:
        if fa not in ('leaf_marks','fruit_skin_marks'): return True
        # Distinct local pattern families can both be described when their windows are
        # spatially separate. No second credit for two names for the same patch.
        if not (a.get('scope') == b.get('scope') == 'local' and aa.split(':')[1] != bb.split(':')[1]
                and overlap(a['box'],b['box']) < .2): return True
    # No double credit for leaf presence whenever a richer foreground leaf assertion already supplies it.
    if {fa,fb} == {'organ_leaf','leaf_layout'}: return True
    if cap_scope(a) == cap_scope(b) and overlap(a['box'],b['box']) >= .6:
        if {fa,fb} in ({'leaf_marks','leaf_distribution'},{'fruit_skin_marks','fruit_distribution'}):
            return True
    return False


def cap_scope(f):
    return f['atom'].split(':')[0] if ':' in f['atom'] else ('fruit_skin' if f['atom'].startswith('fruit') else 'leaf')


def order(f):
    s=f['slot']
    return (0 if 'layout' in s or s.startswith('organ_') else 1 if s in ('leaf_outline','leaf_lobes','leaf_edge','leaf_veins') else 2,
            0 if cap_scope(f)=='leaf' else 1, -f['weight'],f['atom'])


def location(ne, width, height):
    if ne.get('scope') != 'local': return ''
    x,y,a,b=ne['box']
    horizontal='left' if a<=width*.50 else 'right' if x>=width*.50 else ''
    vertical='upper' if b<=height*.50 else 'lower' if y>=height*.50 else ''
    if vertical and horizontal: return f'In the {vertical} {horizontal} of the image'
    if horizontal: return f'On the {horizontal} side of the image'
    if vertical: return f'In the {vertical} part of the image'
    return ''


def realize(facts):
    used=set(); ans=[]
    for f in facts:
        loc=f.get('location_phrase','')
        if loc and loc not in used and len(used)<2:
            used.add(loc)
            s=f['sentence']
            ans.append({**f,'sentence':f'{loc}, {s[:1].lower()+s[1:]}','frame_location_used':True})
        else:
            ans.append({**f,'frame_location_used':False})
    return ans


def compose(facts):
    # No inferred same-leaf connections for machine-only geometry. Clauses can be bound
    # after independent verification, which this weak-label pilot does not assume.
    options=[]
    for n in range(1,min(MAX_FACTS,len(facts))+1):
        for subset in combinations(facts,n):
            if any(incompatible(a,b) for a,b in combinations(subset,2)): continue
            ordered=tuple(sorted(subset,key=order))
            length=sum(words(f['sentence']) for f in realize(ordered))
            if length>42: continue
            unique=len({f['donor_group'] for f in subset})
            min_w=min(f['weight'] for f in subset)
            # Within ordinary caption lengths, favor quality, then distinct sources;
            # accept a shorter caption when all compatible candidates are weak or few.
            cost=(max(0,26-length)+max(0,length-38))*0.085 + abs(length-TARGET)*0.007
            score=sum(f['weight'] for f in subset)*.38 + unique*.055 + min_w*.28 - cost
            options.append((score,ordered))
    assert options, 'No usable source-linked clause; expand the proposal pool instead of fabricating text.'
    return max(options,key=lambda z:(z[0], tuple(f['atom'] for f in z[1])))[1]


def apply(l, u, groups, source, dest, n):
    refs={x['image_id']:x for x in l}; us={x['image_id']:x for x in u}
    known_l_groups={groups[x] for x in refs}; cand=load_lines(source)
    assert len(cand)>=n and len({z['image_id'] for z in cand})==len(cand)
    assert len({z['proxy_group'] for z in cand})==len(cand)
    hist=Counter(); dropped=Counter(); rows=[]
    for item in cand:
        uid=item['image_id']; gid=item['proxy_group']
        assert uid in us and gid==groups[uid] and gid not in known_l_groups
        assert item['image']==us[uid]['image']
        with Image.open(DATA/item['image']) as im: width,height=im.size
        facts=[]
        for x in item['facts']:
            k=x['donor_id']; atom=x['atom']; pos=x['box']
            assert k in refs and groups[k]!=gid
            english=refs[k]['captions']['detailed']['en']
            assert x['donor_span'] and normalized_span(x['donor_span']) in normalized_span(english),(k,atom,x['donor_span'])
            assert len(pos)==4 and 0<=pos[0]<pos[2]<=width and 0<=pos[1]<pos[3]<=height,(uid,pos,(width,height),atom)
            raw=float(x['weight']); assert math.isfinite(raw) and 0<raw<=1
            rendered=MORPH.get(atom) or surface_sentence(atom)
            if rendered is None:
                dropped[atom]+=1; continue
            slot,sentence=rendered
            facts.append({**x,'weight':raw,'slot':slot,'sentence':sentence,'donor_group':groups[k],
                          'location_phrase':location(x,width,height)})
        if not facts:
            dropped['__no_usable_facts__']+=1;continue
        candidate_facts=sorted(facts,key=lambda z:(-z['weight'],z['atom'],z['donor_id']))[:12]
        evidence=realize(compose(candidate_facts))
        text=' '.join(f['sentence'] for f in evidence)
        nw=words(text); count=len(evidence); gathered=len({f['donor_group'] for f in evidence})
        assert nw<=42 and all(t['sentence'] in text for t in evidence) and len(text)>0
        # Bounded evidence/length weights, with a nonzero contribution from every selected target.
        # The interval is deliberately narrow enough to let the paired/shuffled arms share one auxiliary dose.
        least=min(f['weight'] for f in evidence); mid=statistics.mean(f['weight'] for f in evidence)
        weight=round((.30+.36*mid+.14*least+.2*min(count,3)/3)*min(1.,.73+.27*nw/26),6)
        assert 0<weight<=1
        weak={'image_id':uid,'image':item['image'],'proxy_group':gid,'caption':text,'weight':weight,
              'word_count':nw,'fact_count':count,'donor_groups':gathered,'evidence':evidence,
              'verification':'automatic_nomination_unverified','source_nomination_rank':len(rows)+1}
        if 'mining_rank' in item: weak['nomination_rank_score']=item['mining_rank']
        rows.append(weak)
        if len(rows)==n:break
    assert len(rows)==n, (len(rows),n,dropped)
    for r in rows: hist[r['fact_count']]+=1
    counts=Counter(r['caption'].casefold() for r in rows)
    primary=[r['word_count'] for r in rows]; real=[words(x['captions']['detailed']['en']) for x in l]
    result={
      'status':'frozen_weak_pilot', 'matched_training_is_authorized':True, 'candidate_rows':len(cand),'C42_L':len(l),
      'distinct_U_groups':len(rows),'distinct_generated_captions':len(counts), 'duplicated_caption_rows':sum(v for v in counts.values() if v>1),
      'max_caption_multiplicity':max(counts.values()),'target_word_count':TARGET,
      'within_26_to_38':sum(26<=x<=38 for x in primary),'median_U_words':statistics.median(primary),'min_U_words':min(primary),'max_U_words':max(primary),
      'orig_L_median_words':statistics.median(real),'fact_count_histogram':dict(sorted(hist.items())),
      'captions_with_frame_position':sum(any(f['frame_location_used'] for f in r['evidence']) for r in rows),
      'distinct_source_groups_histogram':dict(sorted(Counter(r['donor_groups'] for r in rows).items())),
      'weight_min_median_max':[min(r['weight'] for r in rows),statistics.median(r['weight'] for r in rows),max(r['weight'] for r in rows)],
      'source_manifest_sha256':fingerprint(source),'script_sha256':fingerprint(Path(__file__)), 'excluded_unexpressible_facts':dict(dropped),
      'notes':'One grammatical clause per evidence slot, with optional frame position when the entire local box lies on one side of an image midline. Unknown instance identities are not linked; annotations for U and held-out data are never opened. Weight is heuristic, not a probability.',
    }
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x',encoding='utf-8',newline='\n') as out:
        for r in rows: out.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    result['manifest_sha256']=fingerprint(dest)
    summary=dest.with_name('assembly_summary.json')
    with summary.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE/'mining/candidates.jsonl')
    p.add_argument('--output',type=Path,default=HERE/'assembly/U1000.jsonl')
    a=p.parse_args()
    assert protect_raw_annotations()
    l,u=read_manifests(ROOT/'subset'); assert (len(l),len(u))==(732,6590)
    groups=json.loads((DESIGN/'near_duplicate_proxy.json').read_text(encoding='utf-8-sig'))['groups']
    apply(l,u,groups,a.input,a.output,N)


if __name__=='__main__':main()
