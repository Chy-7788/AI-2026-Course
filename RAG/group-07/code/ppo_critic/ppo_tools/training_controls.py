"""PPO generation checks and actual (post-accumulation) optimizer accounting."""
from .common import require


def check_sampling(config, contract):
    if contract is None:
        return
    require(contract == 'raw_policy_v1', 'Unknown sampling contract.')
    expected = {'do_sample': True, 'temperature': 1.0, 'top_p': 1.0, 'top_k': 0,
                'num_beams': 1, 'repetition_penalty': 1.0}
    for key, value in expected.items():
        require(config.get(key) == value, f'Raw-policy sampling requires {key}={value}.')
    for key in ('min_length', 'min_new_tokens', 'no_repeat_ngram_size'):
        require(config.get(key) in (None, 0), f'Unexpected generation constraint: {key}.')
    for key in ('forced_bos_token_id', 'forced_eos_token_id', 'bad_words_ids', 'suppress_tokens',
                'begin_suppress_tokens', 'force_words_ids', 'sequence_bias', 'constraints'):
        require(config.get(key) is None, f'Unexpected generation constraint: {key}.')
    for key, default in (('typical_p', 1.0), ('epsilon_cutoff', 0.0), ('eta_cutoff', 0.0),
                         ('min_p', None)):
        require(config.get(key, default) == default, f'Unexpected generation warper: {key}.')


class OptimizerCounter:
    def __init__(self, optimizer):
        # AcceleratedOptimizer skips its wrapped step while accumulating/overflowing.
        while hasattr(optimizer, 'optimizer'):
            optimizer = optimizer.optimizer
        require(hasattr(optimizer, 'register_step_post_hook'), 'Optimizer cannot report real updates.')
        self.count = 0
        self.handle = optimizer.register_step_post_hook(self._after_step)

    def _after_step(self, optimizer, args, kwargs):
        self.count += 1
