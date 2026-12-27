"""Frozen coarse E-to-text rules calibrated on two reviewed training sources.

Only the closed-eye rule differs from the preserved geometry_caption_v1.
No models, images, GPU, training or automatic threshold fitting are used here.
"""
from __future__ import annotations
import hashlib
from course.ab_caption_probe_v1.conditions import make_caption as original_caption
from course.ab_caption_probe_v1.conditions import RULES as ORIGINAL_RULES

SCHEMA = 'bcanvas_coarse_caption_traincalibrated_v1'
RULES = dict(ORIGINAL_RULES, closed_blink_both_min=.50, closed_eye_ratio_both_max=.10)
CALIBRATION = dict(
    fixed_train_sources=['train_18061', 'train_14583'],
    candidate_ids=['LP32_002', 'LP32_005'],
    observation='Root reviewed the actual training-source A images as closed eyes; the prior conjunctive rule omitted this action.',
    changed_rule='min(left blink,right blink)>=.50 AND max(left eye ratio,right eye ratio)<=.10',
    previous_rule='min(left blink,right blink)>=.70 AND max(left eye ratio,right eye ratio)<=.12',
    all_other_rules_unchanged=True,
    root_explicitly_selected_one_rule=True,
    grid_or_automatic_threshold_search=False,
    human_ground_truth=False,
    calibration_kind='AI native training-source observations plus frozen course E measurements',
    validation_or_test_used=False,
    student_generated_outputs_used_for_threshold=False,
    limitation='Two training-source engineering observations, not a calibrated universal expression classifier.')


def make_caption(features, *, valid):
    result = original_caption(features, valid=valid)
    named = result['source_named_expression']
    geometry = [float(v) for v in features['geometry']]
    closed = (min(named['eyeBlinkLeft'], named['eyeBlinkRight']) >= RULES['closed_blink_both_min']
              and max(geometry[1:]) <= RULES['closed_eye_ratio_both_max'])
    decisions = dict(result['decisions'], eyes_closed=closed)
    phrases = [phrase for phrase in result['attribute_phrases']
               if phrase not in ('eyes closed', 'eyes looking downward')]
    if decisions['looking_downward']:
        phrases.append('eyes looking downward')
    elif closed:
        phrases.append('eyes closed')
    prompt = ', '.join([result['prefix']] + phrases) + '.'
    result.update(schema=SCHEMA, prompt=prompt,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        rules=dict(RULES), original_rules=dict(ORIGINAL_RULES),
        original_caption_schema='geometry_caption_v1',
        rule_origin='One explicit root-selected training-source AI calibration; frozen before native-caption pilot generation.',
        calibration_provenance=dict(CALIBRATION), decisions=decisions,
        attribute_phrases=phrases, head_rotation_used=False,
        continuous_E63_preserved=False,
        E_condition_coverage='Coarse subset of expression51 and geometry3; rotation9 is not encoded, and different E63 values can share a caption.',
        limitation='Frozen source-only engineering template. Native text conditioning does not guarantee naturalness, main-action fidelity, pose preservation or anonymity.')
    return result
