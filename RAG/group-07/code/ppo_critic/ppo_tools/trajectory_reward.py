"""Project-maintained implementation of Hua's five-component reward.

Fixes enabled switches, repeated-token F1 and explanations following Final Answer.
Gold fields are used only by the external scorer, never added to model prompts.
"""
import math
import re
import string
from collections import Counter
from .common import require

DEFAULT_WEIGHTS = {'final_correctness': 1.0, 'f1_improvement': 1.0,
                   'stop_judgment': 1.0, 'evidence_support': 1.0, 'revision_penalty': 0.5}
FINAL = re.compile(r'^\s*Final\s+Answer\s*:\s*(.+)$', re.I | re.M)


def normalize(text):
    text = ''.join(c for c in str(text).lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def split_answer(text):
    text = text.strip()
    matches = list(FINAL.finditer(text))
    if not matches:
        return text, ''
    match = matches[-1]
    reasoning = (text[:match.start()] + '\n' + text[match.end():]).strip()
    return reasoning, match.group(1).strip()


def token_f1(pred, refs):
    tokens = normalize(pred).split()
    scores = []
    for ref in refs:
        target = normalize(ref).split()
        common = sum((Counter(tokens) & Counter(target)).values())
        scores.append(2 * common / (len(tokens) + len(target)) if tokens and target else 0.0)
    return max(scores, default=0.0)


def citation_f1(reasoning, gold):
    def cites(text):
        return {int(n) for n in re.findall(r'\bDocument\s+(\d+)\b', text, flags=re.I) if 1 <= int(n) <= 10}
    predicted, reference = cites(reasoning), cites(gold)
    return 2 * len(predicted & reference) / (len(predicted) + len(reference)) if predicted and reference else 0.0


def trajectory_reward(answers, gold_answers, gold_rationale, stopped, weights=None, enabled=None, answer_parts=None):
    require(bool(answers) and bool(gold_answers), 'Reward needs answers and nonempty references.')
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    enabled = {**{key: True for key in DEFAULT_WEIGHTS}, **(enabled or {})}
    require(set(weights) == set(enabled) == set(DEFAULT_WEIGHTS), 'Unknown reward component.')
    require(all(type(v) is bool for v in enabled.values()), 'Reward switches must be booleans.')
    require(all(type(v) in (int, float) and math.isfinite(v) for v in weights.values()), 'Invalid reward weight.')
    parts = answer_parts if answer_parts is not None else [split_answer(a) for a in answers]
    require(len(parts) == len(answers), 'Answer parsing metadata length mismatch.')
    initial_rationale, initial_answer = parts[0]
    final_rationale, final_answer = parts[-1]
    initial_f1, final_f1 = token_f1(initial_answer, gold_answers), token_f1(final_answer, gold_answers)
    correct = bool(normalize(final_answer)) and any(normalize(final_answer) == normalize(r) for r in gold_answers)
    correct = correct or final_f1 >= 0.999
    components = {'final_correctness': final_f1, 'f1_improvement': final_f1 - initial_f1,
                  'stop_judgment': (1.0 if stopped else 0.5) if correct else -1.0,
                  'evidence_support': citation_f1(final_rationale, gold_rationale),
                  'revision_penalty': -float(len(answers) - 1)}
    return {'total': sum(weights[k] * value for k, value in components.items() if enabled[k]),
            'components': components, 'weights': weights, 'enabled': enabled}
