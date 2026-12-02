"""Placeholder for pygmtools (team homi, MIT). ms-pred uses it only in training losses; inference never calls it."""


def _unsupported(*a, **k):
    raise NotImplementedError('pygmtools is not available in the CASMI forward-model runner (training-only)')


hungarian = sinkhorn = _unsupported
BACKEND = 'pytorch'
