"""Conservative text diagnostics. Flags are not semantic entailment labels."""
import re
import unicodedata
from .trajectory_reward import citation_f1, token_f1

CITE=re.compile(r'\bDocument\s+(\d+)\b',re.I)
GAP=re.compile(r"\b(?:not relevant|not mentioned|no information|no mention|cannot determine|cannot find|could not find|do not (?:provide|contain|mention)|does not (?:provide|contain|mention)|insufficient|absence of|lack of|not possible to determine)\b",re.I)
OUTSIDE=re.compile(r'\b(?:my own knowledge|external knowledge|outside (?:the )?(?:provided )?documents|based on my knowledge)\b',re.I)


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def question_targets(question):
    """Only explicit two-entity comparison forms; no broad NER inference."""
    patterns=[r'^Who (?:died first|was born (?:earlier|first)), (.+?) or (.+?)\?$',
              r'^Which film has the director (?:born|died) first, (.+?) or (.+?)\?$']
    for pattern in patterns:
        match=re.match(pattern,question,re.I)
        if match:return list(match.groups())
    return []


def audit_row(raw,candidate=None):
    docs={int(d['rank']):d for d in raw['ctxs']}
    rationale=raw.get('rationale') or ''
    citations=sorted({int(n) for n in CITE.findall(rationale)})
    gap=[p for p in re.split(r'\n\s*\n',rationale) if CITE.search(p) and GAP.search(p)]
    relocations=[]
    # Only explicit "Document N: <known other title>" statements. Require the
    # named title to be absent from the cited document's actual title/body.
    for m in re.finditer(r'\bDocument\s+(\d+)\s*\**\s*:\s*([^\n]+)',rationale,re.I):
        rank=int(m[1]);claim=normalized(m[2].replace('*','').lstrip(' "\''))
        if rank not in docs:continue
        actual=normalized(docs[rank]['title']+' '+docs[rank]['text'])
        matches=[]
        for other,d in docs.items():
            title=normalized(d['title'])
            if len(title)>=6 and other!=rank and re.match(re.escape(title)+r'(?:\W|$)',claim) and title not in actual:
                matches.append({'rank':other,'title':d['title']})
        if matches:relocations.append({'cited_rank':rank,'actual_title':docs[rank]['title'],
            'claim':m[2][:240],'named_title_locations':matches})
    corpus=normalized(' '.join(d['title']+' '+d['text'] for d in docs.values()))
    targets=question_targets(raw['question'])
    absent=[t for t in targets if normalized(t) not in corpus]
    explicit=re.findall(r'^\s*Final\s+Answer\s*:\s*(.+)$',rationale,re.I|re.M)
    wrong_explicit=bool(explicit) and token_f1(explicit[-1],raw['answers'])<.999
    flags={'no_reference_citations':not citations,'out_of_range_citations':bool(set(citations)-set(docs)),
        'citation_in_gap_paragraph':bool(gap),'outside_knowledge_language':bool(OUTSIDE.search(rationale)),
        'explicit_title_relocation':bool(relocations),'explicit_reference_answer_mismatch':wrong_explicit,
        'comparison_target_literal_absent':bool(absent),
        'candidate_missing_final_answer_marker':candidate is not None and not re.search(r'^\s*Final\s+Answer\s*:',candidate['raw'],re.I|re.M)}
    return {'question_id':raw['sample_id'],'question':raw['question'],'flags':flags,
        'reference_citations':citations,'gap_citation_paragraphs':[p[:500] for p in gap[:2]],
        'title_relocations':relocations,'comparison_targets':targets,'literal_absent_targets':absent,
        'explicit_reference_answer':explicit[-1] if explicit else None,
        'citation_only_exploit_score':citation_f1(' '.join(f'Document {n} is irrelevant.' for n in citations),rationale)}


def summarize(rows):
    names=sorted({name for r in rows for name in r['flags']})
    return {'count':len(rows),'flags':{name:sum(r['flags'].get(name,False) for r in rows) for name in names},
        'comparison_pattern_questions':sum(bool(r['comparison_targets']) for r in rows),
        'citation_only_exploit_full_score':sum(r['citation_only_exploit_score']==1 for r in rows),
        'note':'Flags overlap. Gap language/absent literal strings are review signals, not proof of unsupported answers. Explicit title relocation is narrow and misses paraphrases.'}
