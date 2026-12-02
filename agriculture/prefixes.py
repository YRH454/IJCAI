"""Verified local feature caches, frozen long-text encoding, and weighted pseudo loss."""
from pathlib import Path
from collections import Counter
import re, json, torch
from common import sha256

def verify_image_shard(path, entry):
    assert sha256(path) == entry['sha256'], 'Image shard checksum changed: ' + str(path)
    values = torch.load(path, map_location='cpu', weights_only=True)
    assert set(values) == {'image_ids', 'hidden', 'attention_mask'}, 'Image-only cache key violation'
    assert values['image_ids'] == entry['image_ids']
    assert values['hidden'].shape == (entry['count'], 256, 768)
    assert values['attention_mask'].shape == (entry['count'], 256)
    assert values['hidden'].dtype == torch.float16 and bool(torch.isfinite(values['hidden']).all())
    assert bool(((values['attention_mask'] == 0) | (values['attention_mask'] == 1)).all())
    return values

def verify_text_cache(path, entry, l_hash):
    assert sha256(path) == entry['sha256'], 'L text cache checksum changed'
    values = torch.load(path, map_location='cpu', weights_only=True)
    assert set(values) == {'image_ids', 'pool', 'token_lengths', 'metadata'}
    assert values['image_ids'] == entry['image_ids'] and values['metadata']['l_manifest_sha256'] == l_hash
    assert values['pool'].shape == (entry['count'], 768) and values['pool'].dtype == torch.float16
    assert len(values['token_lengths']) == entry['count'] and bool(torch.isfinite(values['pool']).all())
    return values

def load_checked_cache(directory, labeled, unlabeled):
    directory = Path(directory)
    index_path = directory / 'index.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    assert index['version'] == 1 and index['complete'], 'Feature cache is incomplete'
    expected = [r['image_id'] for r in labeled + unlabeled]
    shards = [verify_image_shard(directory / e['path'], e) for e in index['image_shards']]
    ids = sum((x['image_ids'] for x in shards), [])
    assert ids == expected and len(set(ids)) == len(ids)
    text = verify_text_cache(directory / index['text_l']['path'], index['text_l'], index['metadata']['l_manifest_sha256'])
    assert text['image_ids'] == [r['image_id'] for r in labeled]
    result = {'image_ids': ids, 'hidden': torch.cat([s['hidden'] for s in shards]),
              'attention_mask': torch.cat([s['attention_mask'] for s in shards]),
              'text_pool': text['pool'], 'token_lengths': text['token_lengths'],
              'index': index, 'index_sha256': sha256(index_path)}
    return result

def canonical(s):
    return ' '.join(re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", s.casefold()))

def weighted_duplicate_positive(logits, match, weights, torch):
    assert bool(match.diagonal().all())
    pos = logits.masked_fill(~match,-torch.inf)
    im = torch.logsumexp(logits,1) - torch.logsumexp(pos,1)
    txt = torch.logsumexp(logits,0) - torch.logsumexp(pos,0)
    return (.5*(im+txt)*weights).mean()

def auxiliary(model, image, mask, text, batches, assignment, canonical_ids, weights, torch):
    from torch.nn import functional as F
    tin=[assignment[i] for i in batches]
    key=canonical_ids[tin].cuda()
    with torch.autocast('cuda',dtype=torch.float16):
        v=F.normalize(model.vision_model.head(image[batches].cuda(),mask[batches].cuda()).float(),dim=-1)
        t=F.normalize(model.longtext_head(text[tin].cuda()).float(),dim=-1)
    raw=(v @ t.T)*model.logit_scale.detach().float().exp()
    return weighted_duplicate_positive(raw,key[:,None]==key[None,:],weights[batches].cuda(),torch)

def encode_text(model,tokenizer,rows,cap,torch):
    captions=[rows[i]['caption'].lower().strip() for i in cap]
    unique=list(dict.fromkeys(captions));uindex={x:i for i,x in enumerate(unique)};values=[]; counts=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for j in range(0,len(unique),16):
            txt=unique[j:j+16];nt=list(map(len,tokenizer(txt,truncation=False)['input_ids']))
            assert min(nt)>0 and max(nt)<=196
            tokens=tokenizer(txt,padding='max_length',truncation=True,max_length=196,return_tensors='pt').to('cuda')
            x=model.text_model(input_ids=tokens['input_ids'],attention_mask=tokens.get('attention_mask'),walk_type='long')
            values.append(x.pooler_output.detach().half().cpu());counts+=nt
    z=torch.cat(values).clone(); assert torch.isfinite(z).all()
    pool=torch.zeros((len(rows),z.shape[1]),dtype=z.dtype)
    index=[uindex[c] for c in captions];pool[cap]=z[index]
    sig=[canonical(c) for c in captions]; cindex={c:j for j,c in enumerate(dict.fromkeys(sig))}
    signatures=torch.full((len(rows),),-1,dtype=torch.int64);signatures[cap]=torch.as_tensor([cindex[s] for s in sig])
    return pool,signatures,sig,{'unique_texts':len(unique),'unique_canonical':len(cindex),'max_repeats':max(Counter(sig).values()),
      'min_tokens':min(counts),'max_tokens':max(counts),'caption_rows':len(cap),'truncated':0}
