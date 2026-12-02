"""Builtin message / reduce function descriptors for the DGL shim (team homi, MIT)."""


class _Message:
    def __init__(self, kind, lhs, rhs, out):
        self.kind, self.lhs, self.rhs, self.out = kind, lhs, rhs, out

    def compute(self, g):
        src = g._src
        if self.kind == 'copy_u':
            return g.ndata[self.lhs][src]
        if self.kind == 'copy_e':
            return g.edata[self.lhs]
        a = g.ndata[self.lhs][src]
        b = g.edata[self.rhs]
        while b.dim() < a.dim():
            b = b.unsqueeze(-1)
        while a.dim() < b.dim():
            a = a.unsqueeze(-1)
        if self.kind == 'u_mul_e':
            return a * b
        if self.kind == 'u_add_e':
            return a + b
        if self.kind == 'u_sub_e':
            return a - b
        if self.kind == 'u_div_e':
            return a / b
        raise NotImplementedError(self.kind)


class _Reduce:
    def __init__(self, op, msg, out):
        self.op, self.msg, self.out = op, msg, out


def copy_u(u, out):
    return _Message('copy_u', u, None, out)


copy_src = copy_u


def copy_e(e, out):
    return _Message('copy_e', e, None, out)


copy_edge = copy_e


def u_mul_e(lhs, rhs, out):
    return _Message('u_mul_e', lhs, rhs, out)


def u_add_e(lhs, rhs, out):
    return _Message('u_add_e', lhs, rhs, out)


def u_sub_e(lhs, rhs, out):
    return _Message('u_sub_e', lhs, rhs, out)


def u_div_e(lhs, rhs, out):
    return _Message('u_div_e', lhs, rhs, out)


src_mul_edge = u_mul_e


def sum(msg, out):  # noqa: A001
    return _Reduce('sum', msg, out)


def mean(msg, out):
    return _Reduce('mean', msg, out)


def max(msg, out):  # noqa: A001
    return _Reduce('max', msg, out)


def min(msg, out):  # noqa: A001
    return _Reduce('min', msg, out)
