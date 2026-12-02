"""Extract atomic, visually observable leaf and fruit-skin facts from legal L captions."""
from dataclasses import asdict, dataclass
import re


_LEAF = r'leaf(?:\s+(?:blade|surface|tissue|margins?|edges?|lobes?))?s?|leaves|leaflets?|lobes?'
_FRUIT = r'(?:fruit|berr(?:y|ies)|grape|banana|apple|pear|tomato|peach|melon)s?'
_FRUIT_SKIN = rf'(?:{_FRUIT})(?:\x27s)?\s+(?:skins?|rinds?|peels?|surfaces?)'
_FOREIGN = (r'panicles?|spikes?|spikelets?|grains?|seed\s+heads?|kernels?|seeds?|flowers?|petals?|'
            r'petioles?|stalks?|stems?|pseudostems?|sheaths?|branches?|twigs?|trunks?|bracts?|sepals?|calyx|pedicels?|'
            r'larvae|larva|insects?|caterpillars?|beetles?|soil|concrete|buildings?|walls?|roots?|'
            r'interior|flesh|pulp|cross[- ]section|wood|rocks?|stones?')
_REF = re.compile(rf'\b(?:(?P<leaf>{_LEAF})|(?P<fruit_skin>{_FRUIT_SKIN}|{_FRUIT})|(?P<foreign>{_FOREIGN}))\b',re.I)
_FOLLOW_OWNER = re.compile(
    rf'^\s*(?:(?:are|is|were|lie|lies|sit|sits|appear|appears|can\s+be)\s+)?'
    rf'(?:(?:visible|scattered|distributed|located|present|seen|arranged)\s+)?'
    rf'(?:on|across|over|through|in)\s+(?:(?:the|some|several|many|multiple|each|its|their|a|'
    rf'upper|lower|right|left|front|central|foreground|centralmost|green|yellow|orange|visible|outer)\s+){{0,7}}'
    rf'(?:(?P<leaf>{_LEAF})|(?P<fruit_skin>{_FRUIT_SKIN}|{_FRUIT}))\b',re.I)
_SURFACE_REF = re.compile(r'\b(?:skin|peel|rind|surface)s?\b',re.I)
_FRUIT_INHERITED_SURFACE = re.compile(r'\b(?:skins?|peels?|rinds?)\b',re.I)
_SCENE_START = re.compile(r'^\s*(?:the\s+|a\s+)?(?:(?:blurred|surrounding|distant)\s+)?background\b|'
                          r'^\s*(?:against|behind|in the background|set against|surrounded by)\b',re.I)
_SCENE = re.compile(r'\b(?:set\s+against|against\s+(?:a|the|an)\b|background\s+(?:shows|has|reveals|contains|is)|'
                    r'in\s+the\s+background|surrounded\s+by|backdrop|in\s+front\s+of)\b',re.I)
_NEG = re.compile(r'\b(?:not|no|without|absence|absent|missing|lack(?:s|ing)?|possibly|maybe|could|might|'
                  r'seem(?:s|ed)?|(?:appear|appears|appeared)\s+(?:to|hole\-like)|'
                  r'cannot|hard to|possibly|or\s+(?:holes?|tears?|patches?|speckles?|spots?|streaks?))\b',re.I)
_INTERIOR = re.compile(r'\b(?:inside(?:\s+of)?|within)\s+(?:the\s+)?(?:fruit|hole|pit|core|lesion|patch|tear)\b|'
                       r'\b(?:cross[- ]section|fruit\s+interior|visible\s+flesh)\b',re.I)
_WORD = re.compile(
    r'\b(?P<spot>spots?|speckl(?:e|es|ing)|specks?|dots?|flecks?)\b|'
    r'\b(?P<stripe>stripes?|streaks?|bands?|striations?)\b|'
    r'\b(?P<patch>patch(?:es)?|blotch(?:es)?|discolor(?:ation|ations|ation band))\b|'
    r'\b(?P<mottling>mottl(?:ing|ed(?:\s+patterns?)?)|mosaic(?:[- ]like)?(?:\s+(?:patterns?|mottling))?)\b|'
    r'\b(?P<hole>holes?|perforations?|pits?)\b|'
    r'\b(?P<tear>tears?|tearing|splits?|cracks?|fissures?|notches)\b|'
    r'\b(?P<coating>coatings?|deposits?|materials?|substances?|layers?|masses|growth|mold|fuzz)\b|'
    r'\b(?P<wrinkle>wrinkles|puckering)\b',re.I)
_COLOURS = {
    'brown_black':r'blackish[- ]brown|brown(?:ish)?[- ]black|brown\s+to\s+black',
    'reddish_brown':r'(?:reddish|red)[- ]brown|rust[- ]brown',
    'red_purple':r'(?:reddish|red)[- ]purpl(?:e|ish)|purpl(?:e|ish)[- ]red',
    'yellow_brown':r'yellow(?:ish)?[- ]brown|yellow\s+to\s+brown|brown\s+to\s+yellow',
    'yellow_green':r'yellow(?:ish)?[- ]green|green[- ]yellow',
    'gray_white':r'gr[ea]y(?:ish)?[- ]white',
    'black':r'black(?:ish)?',
    'blue':r'blue(?:ish)?|bluish',
    'brown':r'brown(?:ish)?|(?:(?:light|dark|pale|deep)\s+)?brown|tan',
    'dark':r'dark(?:[- ]colored)?',
    'gray':r'gr[ea]y(?:ish)?',
    'green':r'green(?:ish)?',
    'orange':r'orange(?:[- ]colored)?',
    'pale':r'pale[- ]yellow(?:ish)?[- ]white|yellow(?:ish)?[- ]white|'
           r'white\s+to\s+pale\s+yellow|pale(?:[- ]colored)?|light[- ]colored|white|whitish',
    'purple':r'purpl(?:e|ish)',
    'red':r'red(?:dish)?|rusty|rust(?:[- ]colored)?',
    'yellow':r'yellow(?:ish)?',
}
_COLOUR_RE = {key:re.compile(rf'\b(?:{rgx})\b',re.I) for key,rgx in _COLOURS.items()}
_COLOR_TOKEN = r'black(?:ish)?|blue(?:ish)?|bluish|brown(?:ish)?|tan|gr[ae]y(?:ish)?|green(?:ish)?|orange|pale|white|whitish|purple|purplish|red(?:dish)?|rusty?|yellow(?:ish)?'
_ALLOWED_MOD = (
    r'(?:a|an|such|many|some|thin|thick|larger|large|small|tiny|pinhead[- ]sized|pinpoint|little|'
    r'translucent|mostly|numerous|dense|densely|scattered|clusters?|several|sparse|varying|'
    r'pronounced|distinct|distinctly|light|dark|bright|deep|very|round|rounded|oval|circular|'
    r'irregular|irregularly(?:\s+shaped)?|elongated|long|vertical|longitudinal|short|fine|'
    r'rough|coarse|raised|granular|powdery|fuzzy|dry|dried|flat|discrete|uneven|soft|'
    rf'{"|".join([_COLOR_TOKEN])}|(?:of|or|and|to))')
_MODIFIER_HEAD = re.compile(rf'(?P<m>(?:\b{_ALLOWED_MOD}(?:[\s-]+|,\s*|$)){{1,10}})$',re.I)
_SHAPES = {'round':re.compile(r'\b(?:round(?:ed)?|circular)\b',re.I),
           'irregular':re.compile(r'\birregular(?:ly)?(?:\s+shaped)?\b',re.I)}
_TEXTURES = {'raised':re.compile(r'\braised\b',re.I),
             'rough':re.compile(r'\b(?:rough|coarse|rugose)\b',re.I),
             'granular':re.compile(r'\b(?:granular|grainy)\b',re.I),
             'fuzzy':re.compile(r'\b(?:fuzzy|fluffy)\b',re.I),
             'powdery':re.compile(r'\bpowdery\b',re.I)}
_PLACE_WORD = {'along_vein':r'(?:main|central|lateral|parallel|leaf)?\s*(?:veins?|midribs?|venation)(?:\s+direction)?',
               'along_margin':r'(?:(?:the|leaf|blade|right|left|upper|lower|outer|inner|long)\s+){0,5}(?:edges?|margins?)',
               'between_veins':r'(?:(?:main|side|lateral|leaf|parallel)\s+){0,3}veins?'}
_PLACE_RE = {
    'along_vein':re.compile(rf'\b(?:along|parallel\s+to|following|in\s+the\s+direction\s+of)\s+(?:the\s+)?{_PLACE_WORD["along_vein"]}\b',re.I),
    'along_margin':re.compile(rf'\b(?:along|on|at|around)\s+(?:the\s+)?{_PLACE_WORD["along_margin"]}\b',re.I),
    'between_veins':re.compile(rf'\bbetween\s+(?:the\s+)?{_PLACE_WORD["between_veins"]}\b|\binterveinal\b',re.I)}
_RIM = re.compile(r'^\s*(?:(?:,\s*)?(?:some(?:\s+of\s+which)?\s+)?(?:with|having|have|edged\s+in|rimmed\s+in|rimmed\s+with)\s+|'
                  r'(?:with|having)\s+)(?:a\s+)?(?P<rim>rough|ragged|brown|dark|black|yellow|pale)\s+(?:\w+\s+)?(?:rims?|edges?|borders?)\b',re.I)
_HALO = re.compile(r'^\s*(?:(?:with|surrounded by|show(?:ing)?|have|exhibit)\s+)?(?:distinct\s+)?(?P<c>yellow|pale|white|brown)\s+halos?\b',re.I)
_SURF_TEXTURE = re.compile(
    r'\b(?:(?P<t1>rough|rugose|granular|wrinkled|puckered|fuzzy)\s+(?:leaf\s+)?(?:surface|skin|rind|peel|texture)s?|'
    r'(?P<thing>(?:leaf\s+)?(?:surface|skin|rind|peel)s?)\s+(?:(?:is|are|was|were|appears?)\s+)?'
    r'(?:(?:distinctly|markedly|noticeably|heavily|relatively|very|visibly)\s+)?'
    r'(?P<t2>rough|rugose|granular|wrinkled|puckered|fuzzy)(?![\w-]))\b',re.I)
_POSITION_PFX = re.compile(r'\b(?:marginal|interveinal)\s*$',re.I)
_SPLIT = re.compile(r'[.;!?\n]+|\b(?:whereas|while|but|however)\b',re.I)
_ATTACHMENT = re.compile(
    r'\b(?:show(?:s|ing)?|display(?:s|ing)?|exhibit(?:s|ing)?|has|have|has\s+developed|'
    r'with|bearing|featur(?:e|es|ing)|cover(?:ed|ing|s)?|scatter(?:ed|ing)?|'
    r'mark(?:ed|ing)?|is|are|contain(?:s|ing)?|dominat(?:es|ing)|present|visible|'
    r'distribut(?:ed|ing)|populated|characterized|laden)\b',re.I)
_BOUNDARY = re.compile(r'[,;.]|\b(?:and|with|accompanied by|adjacent|interspersed with)\b',re.I)
_AND_OR = re.compile(r'\s+(?:and|or)\s+',re.I)
_FEATURE_EXTENT = {'spot':'patch', 'stripe':'patch', 'patch':'patch', 'mottling':'part',
                   'hole':'patch', 'tear':'part', 'coating':'part', 'surface':'part'}


@dataclass(frozen=True)
class VisualFact:
    atom: str
    organ: str
    family: str
    feature: str
    descriptor: str
    prompt: str
    aliases: list
    challenges: list
    span: str
    trigger: str
    extent: str


def _scope_text(text):
    if not isinstance(text, str):
        raise TypeError('caption must be a string')
    text = (text.replace('\u2019', "'").replace('\u2018', "'").replace('\u2010','-')
            .replace('\u2011','-').replace('\u2013','-').replace('\u2014',' - '))
    return re.sub(r'[\t ]+', ' ', text).strip()


def _parts(text):
    for part in _SPLIT.split(_scope_text(text)):
        part = part.strip(" ,")
        if not part:
            continue
        if _SCENE_START.search(part):
            comma = part.find(',')
            # A leading backdrop clause can be skipped when a foreground
            # subject follows; sentence-level background descriptions cannot inherit.
            if comma < 0 or not re.match(r'^\s*(?:against|behind|in the background)\b',part,re.I):
                yield '', part
                continue
            part = part[comma + 1:].strip()
        scene = _SCENE.search(part)
        if scene:
            yield part[:scene.start()].rstrip(" ,"), part[scene.start():]
        else:
            yield part, ''


def _mods(value):
    m = _MODIFIER_HEAD.search(value)
    return m.group('m').strip(' ,-') if m else ''


def _colour(value):
    if not value:
        return None
    # Keep the closest most specific colour span; ties resolve hard families first.
    cases = [(m.end(),len(m.group()),-i,key) for i,(key,rgx) in enumerate(_COLOUR_RE.items())
             for m in rgx.finditer(value)]
    return max(cases)[-1] if cases else None


def _anchor(part, refs, start, end, carry, feature=None):
    after = part[end:]
    explicit = _FOLLOW_OWNER.match(after)
    if explicit:
        return ('leaf' if explicit.group('leaf') else 'fruit_skin'), 'explicit_post_owner'
    before = [r for r in refs if r.end() <= start]
    after_refs = [r for r in refs if r.start() >= end]
    prev = before[-1] if before else None
    fruit_context=any(r.lastgroup=='fruit_skin' for r in before) or carry=='fruit_skin'
    if fruit_context:
        left_scope=part[max(0,start-100):start]
        surfaces=list(_FRUIT_INHERITED_SURFACE.finditer(left_scope))
        if surfaces:
            surface_offset=max(0,start-100)+surfaces[-1].start()
            conflict=any(r.lastgroup!='fruit_skin' and r.start()>surface_offset for r in before)
            if not conflict and not _INTERIOR.search(left_scope):
                return 'fruit_skin', 'explicit_skin_with_fruit_owner'
    if prev and prev.lastgroup == 'foreign':
        return None, 'nearer_other_organ'
    if prev:
        gap = part[prev.end():start]
        if len(gap) > 180:
            return None, 'binding_too_distant'
        if feature == 'hole' and _INTERIOR.search(part[max(0, prev.start()-40):start]):
            return None, 'internal_cross_section'
        if _ATTACHMENT.search(gap) or _SURFACE_REF.search(gap) or len(gap.strip()) <= 44:
            if after_refs and after_refs[0].lastgroup == 'foreign':
                next_gap = part[end:after_refs[0].start()]
                # 'spots on the grains' belongs to the grains, other organ may
                # occur after a contrast delimiter without invalidating the first.
                if re.match(r'^\s*(?:(?:are|were|visible)\s+)*(?:on|in|across|over|through)\b[^,;]{0,40}$',next_gap,re.I):
                    return None, 'explicit_other_organ'
            return prev.lastgroup, 'same_local_owner'
        return None, 'weak_local_binding'
    if carry:
        scoped_left=part[:start]
        if _INTERIOR.search(scoped_left):
            return None, 'internal_cross_section'
        if after_refs and after_refs[0].lastgroup == 'foreign' and re.search(r'\b(?:on|in|across|over|through)\s+(?:the\s+)?$',part[end:after_refs[0].start()],re.I):
            return None, 'explicit_other_organ'
        if _ATTACHMENT.search(scoped_left) or _SURFACE_REF.search(scoped_left) or re.match(
            r'^\s*(?:the\s+|a\s+|an\s+|several\s+|many\s+|some\s+|individual\s+|two\s+|multiple\s+|each\s+|'
            r'one\s+|its\s+|their\s+|more than\s+\w+\s+)?'+_ALLOWED_MOD+r'\b',scoped_left,re.I):
            return carry, 'unique_prior_surface'
        if feature in ('spot','hole') and re.fullmatch(r'\s*(?:(?:most|other|some|several|these|the)\s+)?',scoped_left,re.I):
            if re.match(r'^\s*(?:have|exhibit|show|are|present|occur)\b',after,re.I):
                return carry, 'unique_prior_surface'
    return None, 'no_unambiguous_surface_owner'


def _forms(organ, feat, desc):
    owner = 'leaf' if organ == 'leaf' else 'fruit skin'
    colors = {k:k for k in _COLOURS}
    term = {'spot':'spots', 'stripe':'streaks', 'patch':'patches', 'mottling':'mottling',
            'hole':'holes', 'tear':'tears' if organ=='leaf' else 'splits',
            'coating':'surface material', 'surface':'surface'}[feat]
    if desc in colors:
        hue={'brown_black':'brown-black','reddish_brown':'reddish-brown','red_purple':'reddish-purple',
             'yellow_brown':'yellow-brown','yellow_green':'yellow-green','gray_white':'grayish-white'}.get(desc,desc)
        positive=f'{owner} with {hue} {term}'
        alt_noun = {'spot':'speckles','stripe':'stripes','patch':'blotches','mottling':'mottled areas',
                    'coating':'deposits'}.get(feat,term)
        aliases=[f'{owner} showing {hue} {alt_noun}']
        rival_color={'black':'white','blue':'brown','brown':'white','dark':'pale','gray':'orange',
                     'green':'brown','orange':'gray','pale':'dark','purple':'yellow','red':'pale','yellow':'dark',
                     'brown_black':'pale yellow','reddish_brown':'pale white','red_purple':'pale yellow',
                     'yellow_brown':'grayish-white','yellow_green':'reddish-brown','gray_white':'reddish-brown'}[desc]
        non_color=(f'{owner} with {hue} patches' if feat=='spot' else
                   f'{owner} with {hue} round spots' if feat in ('stripe','patch','mottling') else
                   f'{owner} with a smooth bare surface' if feat=='coating' else None)
        challenges=[f'{owner} with {rival_color} {term}']+([non_color] if non_color else [])
    elif desc in _PLACE_RE:
        where={'along_vein':'along its veins','along_margin':'along its margin','between_veins':'between its veins'}[desc]
        alias={'along_vein':'aligned with the leaf veins','along_margin':'at the leaf edge',
               'between_veins':'within the areas between the veins'}[desc]
        positive=f'{owner} with {term} {where}'
        aliases=[f'{owner} with {term} {alias}']
        challenges=[f'{owner} with {term} '+('along its margin' if desc!='along_margin' else 'along its veins'),
                    f'{owner} with {term} '+('between its veins' if desc!='between_veins' else 'along its veins')]
        challenges=list(dict.fromkeys(challenges))
    elif desc.endswith('_rim'):
        descr=desc.removesuffix('_rim')
        positive=f'{owner} with {term} edged in {descr}' if descr not in ('rough','ragged') else f'{owner} with {term} with jagged rims'
        aliases=[f'{owner} with {descr}-rimmed {term}' if descr not in ('rough','ragged') else f'{owner} with irregular-edged {term}']
        challenges=[f'{owner} with smooth-edged holes',f'{owner} with dark round spots' if descr!='dark' else f'{owner} with pale round spots']
    elif desc.endswith('_halo'):
        hue=desc.removesuffix('_halo')
        positive=f'{owner} with spots ringed by {hue} halos'
        aliases=[f'{owner} with {hue}-rimmed spots']
        challenges=[f'{owner} with plain solid-colored spots',f'{owner} with irregular {hue} patches']
    elif desc=='through_tissue':
        positive=f'{owner} with holes through its tissue'
        aliases=[f'{owner} with open perforations through the tissue']
        challenges=[f'{owner} with solid dark spots',f'{owner} with shallow surface pits']
    elif feat=='surface':
        positive=f'{owner} with a {desc} texture'
        aliases=[f'{desc} surface texture on a {owner}']
        match={'rough':'smooth','puckered':'flat','wrinkled':'smooth','granular':'smooth','fuzzy':'smooth'}[desc]
        challenges=[f'{owner} with a {match} texture']
    else:
        positive=f'{owner} with {desc} {term}'
        aliases=[f'{owner} showing {desc} {term}']
        other={'round':'irregular','irregular':'round','rough':'smooth','raised':'flat',
               'granular':'smooth','powdery':'smooth','fuzzy':'smooth'}[desc]
        challenges=([f'{owner} with {other} {term}'] if feat!='coating' else
                    [f'{owner} with a smooth bare surface', f'{owner} with dense flat spots'])
    return positive, aliases, challenges


def _append(facts, organ, feat, desc, span, trigger):
    if organ=='fruit_skin' and desc in _PLACE_RE:
        return
    atom=f'{organ}:{feat}:{desc}'
    if atom in facts:
        return
    prompt, aliases, challenges = _forms(organ, feat, desc)
    facts[atom] = VisualFact(atom,organ,feat,feat,desc,prompt,aliases,challenges,span.strip(),
                             trigger,_FEATURE_EXTENT[feat])


def _next_feature(part,end):
    later=_WORD.search(part,end)
    return later.start() if later else len(part)


def analyze_surface_caption(caption):
    """Return added facts plus auditable omitted trigger fragments, without inferring labels."""
    out={}
    skips=[]
    carry=None
    for part,scene in _parts(caption):
        if scene and _WORD.search(scene):
            skips.append({'reason':'background_or_context','span':scene.strip()})
        if not part:
            carry=None
            continue
        refs=list(_REF.finditer(part))
        for hit in _WORD.finditer(part):
            start,end=hit.span()
            feat=hit.lastgroup
            modifiers=_mods(part[:start])
            # The current feature owns only its own post-noun phrase.
            lookahead=part[end:min(_next_feature(part,end),end+110)]
            left_boundary=max(part.rfind(',',0,start),part.rfind(':',0,start),0)
            left=part[max(left_boundary,start-90):start]
            scoped=left+hit.group()+lookahead
            span=part[max(0,start-95):min(len(part),end+105)]
            if _NEG.search(modifiers+' '+hit.group()) or _NEG.search(left[-42:]) or re.search(
                r'^\s*(?:or\s+(?:holes?|spots?|patches?|tears?)|like(?=\b)|[- ]like(?=\b))',part[end:],re.I):
                skips.append({'reason':'negation_or_uncertainty','span':span})
                continue
            if feat=='hole' and _INTERIOR.search(scoped):
                skips.append({'reason':'internal_cross_section','span':span})
                continue
            organ,trigger=_anchor(part,refs,start,end,carry,feat)
            if not organ:
                skips.append({'reason':trigger,'span':span})
                continue
            if feat=='wrinkle':
                _append(out,organ,'surface','wrinkled' if hit.group().lower()=='wrinkles' else 'puckered',span,trigger)
                continue
            descriptors=[]
            color=_colour(modifiers)
            if not color and feat=='mottling':
                after_color=re.match(r'^\s+((?:[a-z-]+\s+){1,4})(?:coloration|patterns?|areas?)\b',lookahead,re.I)
                if after_color:
                    color=_colour(after_color.group(1))
            if color and feat in ('spot','stripe','patch','mottling','coating'):
                descriptors.append(color)
            if feat in ('spot','hole'):
                descriptors.extend(k for k,v in _SHAPES.items() if v.search(modifiers))
            if feat in ('spot','patch','coating'):
                descriptors.extend(k for k,v in _TEXTURES.items() if v.search(modifiers))
            if feat in ('stripe','patch','mottling','spot','tear','hole') and organ=='leaf':
                loc_clause = _BOUNDARY.split(lookahead, maxsplit=1)[0]
                descriptors.extend(k for k,v in _PLACE_RE.items() if v.search(loc_clause))
                pfx=_POSITION_PFX.search(part[:start])
                if pfx and pfx.group().strip().lower() in ('marginal','interveinal'):
                    descriptors.append('along_margin' if pfx.group().strip().lower()=='marginal' else 'between_veins')
            if feat == 'hole':
                rim=_RIM.match(part[end:])
                if rim:
                    descriptors.append(rim.group('rim').lower()+'_rim')
                if re.match(r'^\s+(?:(?:piercing|penetrating|extending)(?:\s+through)?|through)\s+'
                            r'(?:the\s+)?(?:leaf\s+)?(?:tissue|leaf|it)\b',part[end:],re.I):
                    descriptors.append('through_tissue')
                if not descriptors and organ=='leaf':
                    edge=_PLACE_RE['along_margin'].search(left)
                    if edge and end-edge.end() <= 25:
                        descriptors.append('along_margin')
            if feat=='spot':
                halo=_HALO.match(part[end:])
                if halo:
                    descriptors.append(halo.group('c').lower()+'_halo')
            if not descriptors:
                skips.append({'reason':'insufficient_surface_specificity','span':span})
            for desc in descriptors:
                _append(out,organ,feat,desc,span,trigger)
        for hit in _SURF_TEXTURE.finditer(part):
            start,end=hit.span()
            tex=(hit.group('t1') or hit.group('t2')).lower()
            tex={'rugose':'rough'}.get(tex,tex)
            if tex=='rough' and re.search(r'\b(?:discolored|patch|spot)\b',part[end:end+24],re.I):
                continue
            span=part[max(0,start-75):end+55]
            prefix=part[max(0,start-55):start]
            # 'leaf lies on a rough surface' describes what the leaf rests
            # against. A bare surface in that position is not leaf texture.
            if hit.group('t1') and not re.search(r'\b(?:leaf|skin|rind|peel)\b',hit.group(),re.I):
                if re.search(r'\b(?:on|onto|against|above|over|beside)\s+(?:(?:a|an|the)\s+)?$',prefix,re.I):
                    skips.append({'reason':'background_or_context','span':span})
                    continue
            if _NEG.search(part[max(0,start-45):start]):
                skips.append({'reason':'negation_or_uncertainty','span':span})
                continue
            inside=next((r for r in refs if r.lastgroup in ('leaf','fruit_skin') and r.start()<=start+8 and r.end()>=start),None)
            organ,trigger=(inside.lastgroup,'explicit_surface_texture') if inside else _anchor(part,refs,start,end,carry)
            if not organ or _INTERIOR.search(part[max(0,start-65):end]):
                skips.append({'reason':trigger if not organ else 'internal_cross_section','span':span})
                continue
            _append(out,organ,'surface',tex,span,trigger)
        types={r.lastgroup for r in refs}
        has_background = bool(scene and re.match(r'^(?:background|surrounded by|backdrop)',scene,re.I))
        if len(types)==1 and 'foreign' not in types:
            carry=next(iter(types))
        elif types:
            carry=None
        elif has_background:
            carry=None
    return {'facts':[asdict(x) for x in out.values()], 'skips':skips}


def extract_surface_facts(caption):
    """Public interface: stable dicts, each limited to one organ and one descriptor."""
    return analyze_surface_caption(caption)['facts']
