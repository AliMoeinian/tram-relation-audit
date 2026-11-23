"""Pinned TRAM source reader and canonical_unique_v1 repair."""
import csv, hashlib, io, random, re, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS = ['BEFORE','AFTER','INCLUDES','IS_INCLUDED','DURING','SIMULTANEOUS',
          'IAFTER','IBEFORE','IDENTITY','BEGINS','ENDS','BEGUN_BY','ENDED_BY']
LETTERS = 'ABC'
EXPECTED_SHA = '62a6f39e1f3aab3f55086a11fd611184676b7a36d8494f48a4c715c600536dc7'

def canon(value):
    v = re.sub(r'[\s-]+', '_', value.strip().upper())
    return {'IMMEDIATELY_AFTER':'IAFTER','IMMEDIATELY_BEFORE':'IBEFORE'}.get(v,v)

def sha(b): return hashlib.sha256(b).hexdigest()
def load_source():
    archive=ROOT/'input/relation.zip';b=archive.read_bytes()
    if sha(b)!=EXPECTED_SHA:
        raise ValueError('Source hash differs from the pinned release. Review it before changing EXPECTED_SHA.')
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        data={n:list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
              for n in ['relation_mcq.csv','relation_saq.csv','relation_shots_mcq.csv']}
    return data

def repair(row, index):
    """Preserve question, silver key, key position, and every distinct distractor.
    Canonicalize all labels; replace only a non-key duplicate of an existing
    canonical option. RNG depends only on source hash, row and repair version.
    This is structural repair, NOT a clean gold dataset or a shortcut-free MCQ.
    """
    old=[row['Option '+a] for a in LETTERS];new=[canon(x) for x in old]
    gi=LETTERS.index(row['Answer']);gold=new[gi];used={gold};patches=[]
    rng=random.Random(f'{EXPECTED_SHA}:{index}:canonical_unique_v1')
    for j in [x for x in range(3) if x!=gi]:
        if new[j] in used:
            candidates=[x for x in LABELS if x not in set(new) and x not in used]
            replacement=rng.choice(candidates)
            patches.append({'position':LETTERS[j], 'old':old[j], 'canonical_old':new[j],
                            'new':replacement, 'reason':'duplicate_canonical_option'})
            new[j]=replacement
        used.add(new[j])
    assert len(set(new))==3 and new[gi]==gold
    return new,patches

def record(row,i):
    opts=[row['Option '+a] for a in LETTERS];fixed,patches=repair(row,i)
    gi=LETTERS.index(row['Answer']);gold=canon(opts[gi])
    ending=re.search(r"What is the relationship between the event '(.*?)' and the (event|time) '(.*?)'\?\s*$",row['Question'],re.S)
    return {'item_id':f'tram-rel-{i:06d}-{sha(row["Question"].encode())[:10]}',
            'source_row_0based':i,'question':row['Question'],'source':row['Source'],
            'gold_letter':row['Answer'],'silver_label':gold,
            'original_options':opts,'normalized_options':[canon(x) for x in opts],
            'repaired_options':fixed,'option_replacements':patches,
            'has_duplicate_canonical_options':len(set(map(canon,opts)))<3,
            'has_unknown_marker':'Unknown' in row['Question'],
            'has_repeated_year':bool(re.search(r'\b(19\d{2}|20\d{2})\s*,\s*\1\b',row['Question'])),
            'entity1_text':ending.group(1) if ending else '',
            'entity2_type':ending.group(2) if ending else '',
            'entity2_text':ending.group(3) if ending else '',
            'query_template_parse_ok':bool(ending)}

