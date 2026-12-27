"""Source-only geometry_caption_v1; engineering rules, no models or GPU."""
import hashlib, math
from course.diffusion_sft_v1.caption_conditions import PREFIX, verified_expression_names
RULES = dict(smile_both_min=.5, mouth_open_min=.20, mouth_parted_min=.05,
             look_down_both_min=.35, look_down_blink_both_below=.5,
             closed_blink_both_min=.7, closed_eye_ratio_both_max=.12)
RULE_ORIGIN = ('Fixed once after inspection of the four training-source E measurements, before probe generation; '
               'project engineering thresholds, not official semantic calibration or held-out validation.')

def make_caption(features, *, valid):
    if valid is not True: raise ValueError('Source attributes must be valid')
    names, provenance = verified_expression_names()
    expression = [float(x) for x in features['expression']]
    geom = [float(x) for x in features['geometry']]
    if len(expression)!=51 or len(geom)!=3 or not all(math.isfinite(x) for x in expression+geom):
        raise ValueError('Invalid source E dimensions/values')
    if not all(0<=x<=1 for x in expression) or not all(x>=0 for x in geom):
        raise ValueError('Invalid source E ranges')
    named=dict(zip(names,expression)); mouth,left_eye,right_eye=geom
    smile=min(named['mouthSmileLeft'],named['mouthSmileRight'])>=RULES['smile_both_min']
    opened=mouth>=RULES['mouth_open_min']
    parted=RULES['mouth_parted_min']<=mouth<RULES['mouth_open_min']
    downward=(min(named['eyeLookDownLeft'],named['eyeLookDownRight'])>=RULES['look_down_both_min']
              and max(named['eyeBlinkLeft'],named['eyeBlinkRight'])<RULES['look_down_blink_both_below'])
    closed=(min(named['eyeBlinkLeft'],named['eyeBlinkRight'])>=RULES['closed_blink_both_min']
            and max(left_eye,right_eye)<=RULES['closed_eye_ratio_both_max'])
    phrases=[]
    if smile: phrases.append('smiling')
    if opened: phrases.append('open mouth')
    elif parted: phrases.append('slightly parted lips')
    if downward: phrases.append('eyes looking downward')
    elif closed: phrases.append('eyes closed')
    prompt=', '.join([PREFIX]+phrases)+'.'
    return dict(schema='geometry_caption_v1',prompt=prompt,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),prefix=PREFIX,
        rules=dict(RULES),rule_origin=RULE_ORIGIN,attribute_phrases=phrases,
        decisions=dict(smiling=smile,open_mouth=opened,parted_lips=parted,looking_downward=downward,eyes_closed=closed),
        source_features=features,source_named_expression=named,expression_names_provenance=provenance,
        geometry_names=['mouth_13_14_over_61_291','eye_33_133','eye_362_263'],
        geometry_formula='mouth=d(13,14)/d(61,291); eye33_133=(d(159,145)+d(158,153))/(2*d(33,133)); eye362_263=(d(386,374)+d(385,380))/(2*d(362,263)); d=2D Euclidean distance',
        low_jawOpen_implies_closed_mouth=False,no_identity_descriptors_added=True,
        source_only=True,generated_images_used_for_rules=False,
        limitation='Thresholds are source-reviewed engineering heuristics. Generic and attribute arms share the fixed prefix; only source action phrases differ. No guaranteed naturalness or exact action preservation.')
