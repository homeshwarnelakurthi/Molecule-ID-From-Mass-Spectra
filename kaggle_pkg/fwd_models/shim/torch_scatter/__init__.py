"""Pure-PyTorch stand-in for the torch_scatter functions used by ms-pred inference (team homi, MIT).

Empty output positions are 0 (as in torch_scatter); arg-outputs of empty positions are src.size(dim).
"""
import torch


def _broadcast(src, index, dim):
    dim = dim % src.dim()
    if index.dim() == 1:
        shape = [1] * src.dim()
        shape[dim] = -1
        index = index.view(shape)
    while index.dim() < src.dim():
        index = index.unsqueeze(-1)
    return index.expand_as(src), dim


def _out_shape(src, index, dim, dim_size):
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    return shape


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):
    if reduce in ('sum', 'add'):
        return scatter_sum(src, index, dim, out, dim_size)
    if reduce == 'mean':
        return scatter_mean(src, index, dim, out, dim_size)
    if reduce == 'max':
        return scatter_max(src, index, dim, out, dim_size)[0]
    if reduce == 'min':
        return scatter_min(src, index, dim, out, dim_size)[0]
    if reduce == 'mul':
        index, dim = _broadcast(src, index, dim)
        base = src.new_ones(_out_shape(src, index, dim, dim_size)) if out is None else out
        return base.scatter_reduce(dim, index, src, 'prod', include_self=True)
    raise ValueError(reduce)


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    index, dim = _broadcast(src, index, dim)
    if out is None:
        out = src.new_zeros(_out_shape(src, index, dim, dim_size))
        return out.scatter_add_(dim, index, src)
    return out.scatter_add_(dim, index, src)


scatter_add = scatter_sum


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    s = scatter_sum(src, index, dim, out, dim_size)
    index_b, d = _broadcast(src, index, dim)
    cnt = scatter_sum(torch.ones_like(src), index, dim, None, s.shape[d])
    return s / cnt.clamp(min=1)


def _scatter_ext(src, index, dim, out, dim_size, red):
    index, dim = _broadcast(src, index, dim)
    shape = _out_shape(src, index, dim, dim_size)
    base = src.new_zeros(shape) if out is None else out
    vals = base.scatter_reduce(dim, index, src, red, include_self=out is not None)
    # arg: smallest position along `dim` whose value equals the reduced value
    pos_shape = [1] * src.dim()
    pos_shape[dim] = -1
    pos = torch.arange(src.shape[dim], device=src.device).view(pos_shape).expand_as(src)
    hit = src == vals.gather(dim, index)
    cand = torch.where(hit, pos, torch.full_like(pos, src.shape[dim]))
    arg = torch.full(shape, src.shape[dim], dtype=torch.long, device=src.device)
    arg = arg.scatter_reduce(dim, index, cand, 'amin', include_self=True)
    return vals, arg


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    return _scatter_ext(src, index, dim, out, dim_size, 'amax')


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    return _scatter_ext(src, index, dim, out, dim_size, 'amin')


def scatter_softmax(src, index, dim=-1, dim_size=None):
    if not torch.is_floating_point(src):
        raise ValueError('scatter_softmax needs a floating point tensor')
    index_b, d = _broadcast(src, index, dim)
    shape = _out_shape(src, index_b, d, dim_size)
    mx = src.new_zeros(shape).scatter_reduce(d, index_b, src, 'amax', include_self=False)
    e = (src - mx.gather(d, index_b)).exp()
    s = src.new_zeros(shape).scatter_add_(d, index_b, e)
    return e / s.gather(d, index_b)


def scatter_log_softmax(src, index, dim=-1, dim_size=None, eps=1e-12):
    return torch.log(scatter_softmax(src, index, dim, dim_size).clamp(min=eps))
