"""Minimal pure-PyTorch stand-in for the small part of the DGL API that ms-pred ICEBERG / GLACIER inference uses.

Written from scratch for team homi (CASMI 2026); MIT licence (see ../../LICENSE). It is NOT the DGL library: only
homogeneous graphs, the batched-graph bookkeeping, node subgraphs / reordering, builtin message passing
(copy_u / copy_e / u_mul_e / u_add_e with sum / mean / max / min) and edge UDFs are implemented. Anything else raises.

Semantics follow DGL 2.x as checked against dgl 2.2.1 on small graphs:
  * node_subgraph / subgraph return an un-batched graph and store parent ids in ndata/edata['_ID'];
  * induced edges keep the parent edge-id order; bool masks select nodes in ascending id order;
  * reorder_graph('custom') relabels nodes by `nodes_perm` and orders edges by new source id;
  * readouts over empty graphs give 0; reduce over nodes without in-edges gives 0.
"""
from contextlib import contextmanager

import torch

NID = '_ID'
EID = '_ID'
ALL = None


def _as_long(x, device=None):
    if isinstance(x, torch.Tensor):
        t = x.long()
    else:
        t = torch.as_tensor(list(x) if not isinstance(x, (int,)) else [x], dtype=torch.long)
    return t.to(device) if device is not None else t


class _NodeView:
    """edges.src / edges.dst: lazily indexed node features."""

    def __init__(self, data, idx):
        self._d, self._i = data, idx

    def __getitem__(self, k):
        return self._d[k][self._i]

    def __contains__(self, k):
        return k in self._d


class _EdgeView:
    def __init__(self, data, eids):
        self._d, self._e = data, eids

    def __getitem__(self, k):
        v = self._d[k]
        return v if self._e is None else v[self._e]

    def __contains__(self, k):
        return k in self._d


class EdgeBatch:
    def __init__(self, g, eids):
        s, d = g._src, g._dst
        if eids is not None:
            s, d = s[eids], d[eids]
        self.src = _NodeView(g.ndata, s)
        self.dst = _NodeView(g.ndata, d)
        self.data = _EdgeView(g.edata, eids)
        self._n = int(s.numel())

    def batch_size(self):
        return self._n


class DGLGraph:
    is_homogeneous = True
    idtype = torch.int64
    ntypes = ['_N']
    etypes = ['_E']

    def __init__(self, src, dst, num_nodes):
        self._src = src.long()
        self._dst = dst.long()
        self._n = int(num_nodes)
        self.ndata = {}
        self.edata = {}
        self._bnn = None
        self._bne = None

    # ---- basic info --------------------------------------------------------------------------------------------
    @property
    def device(self):
        return self._src.device

    def num_nodes(self, ntype=None):
        return self._n

    number_of_nodes = num_nodes

    def num_edges(self, etype=None):
        return int(self._src.numel())

    number_of_edges = num_edges

    def nodes(self, ntype=None):
        return torch.arange(self._n, device=self.device)

    def edges(self, form='uv', order='eid', etype=None):
        if form == 'uv':
            return self._src, self._dst
        if form == 'all':
            return self._src, self._dst, torch.arange(self.num_edges(), device=self.device)
        if form == 'eid':
            return torch.arange(self.num_edges(), device=self.device)
        raise ValueError(form)

    def in_degrees(self, v=None):
        deg = torch.bincount(self._dst, minlength=self._n)
        return deg if v is None else deg[v]

    def out_degrees(self, u=None):
        deg = torch.bincount(self._src, minlength=self._n)
        return deg if u is None else deg[u]

    # ---- batching ----------------------------------------------------------------------------------------------
    def batch_num_nodes(self, ntype=None):
        if self._bnn is None:
            return torch.tensor([self._n], dtype=torch.long, device=self.device)
        return self._bnn

    def batch_num_edges(self, etype=None):
        if self._bne is None:
            return torch.tensor([self.num_edges()], dtype=torch.long, device=self.device)
        return self._bne

    def set_batch_num_nodes(self, val):
        self._bnn = _as_long(val, self.device)

    def set_batch_num_edges(self, val):
        self._bne = _as_long(val, self.device)

    @property
    def batch_size(self):
        return int(self.batch_num_nodes().numel())

    # ---- device ------------------------------------------------------------------------------------------------
    def to(self, device, **kw):
        g = DGLGraph(self._src.to(device), self._dst.to(device), self._n)
        g.ndata = {k: v.to(device) for k, v in self.ndata.items()}
        g.edata = {k: v.to(device) for k, v in self.edata.items()}
        g._bnn = None if self._bnn is None else self._bnn.to(device)
        g._bne = None if self._bne is None else self._bne.to(device)
        return g

    def cpu(self):
        return self.to('cpu')

    def clone(self):
        g = DGLGraph(self._src.clone(), self._dst.clone(), self._n)
        g.ndata, g.edata = dict(self.ndata), dict(self.edata)
        g._bnn, g._bne = self._bnn, self._bne
        return g

    @contextmanager
    def local_scope(self):
        nd, ed = self.ndata, self.edata
        self.ndata, self.edata = dict(nd), dict(ed)
        try:
            yield
        finally:
            self.ndata, self.edata = nd, ed

    # ---- structure ---------------------------------------------------------------------------------------------
    def subgraph(self, nodes, **kw):
        return node_subgraph(self, nodes, **kw)

    # ---- message passing ---------------------------------------------------------------------------------------
    def apply_edges(self, func, edges=ALL, etype=None):
        eids = None if edges is None else _as_long(edges, self.device)
        if eids is not None and eids.numel() == self.num_edges() and self.num_edges() > 0 and \
                bool((eids == torch.arange(self.num_edges(), device=self.device)).all()):
            eids = None
        out = func(EdgeBatch(self, eids))
        for k, v in out.items():
            if eids is None:
                self.edata[k] = v
            else:
                base = self.edata.get(k)
                if base is None or base.shape[1:] != v.shape[1:] or base.dtype != v.dtype:
                    base = v.new_zeros((self.num_edges(),) + tuple(v.shape[1:]))
                self.edata[k] = base.index_put((eids,), v)

    def update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        from .function import _Message, _Reduce
        if not isinstance(message_func, _Message) or not isinstance(reduce_func, _Reduce):
            raise NotImplementedError('dgl shim: only builtin message / reduce functions are supported')
        m = message_func.compute(self)
        if reduce_func.msg != message_func.out:
            raise KeyError(f'reduce reads {reduce_func.msg!r} but message writes {message_func.out!r}')
        self.ndata[reduce_func.out] = _segment_reduce_by_index(m, self._dst, self._n, reduce_func.op)
        if apply_node_func is not None:
            raise NotImplementedError('dgl shim: apply_node_func')

    def __repr__(self):
        return (f'ShimGraph(num_nodes={self._n}, num_edges={self.num_edges()}, batch_size={self.batch_size}, '
                f'ndata={list(self.ndata)}, edata={list(self.edata)})')


def _segment_reduce_by_index(m, index, n, op):
    shape = (n,) + tuple(m.shape[1:])
    if op == 'sum':
        return m.new_zeros(shape).index_add_(0, index, m)
    idx = index.view(-1, *([1] * (m.dim() - 1))).expand_as(m)
    if op == 'mean':
        s = m.new_zeros(shape).index_add_(0, index, m)
        cnt = torch.bincount(index, minlength=n).clamp(min=1).to(m.dtype)
        return s / cnt.view(-1, *([1] * (m.dim() - 1)))
    red = {'max': 'amax', 'min': 'amin'}[op]
    return m.new_zeros(shape).scatter_reduce(0, idx, m, red, include_self=False)


DGLHeteroGraph = DGLGraph


def graph(data, num_nodes=None, idtype=None, device=None, **kw):
    src, dst = data
    src = _as_long(src) if not isinstance(src, torch.Tensor) else src.long()
    dst = _as_long(dst) if not isinstance(dst, torch.Tensor) else dst.long()
    if dst.device != src.device:
        dst = dst.to(src.device)
    if num_nodes is None:
        num_nodes = int(max(src.max().item() if src.numel() else -1, dst.max().item() if dst.numel() else -1)) + 1
    g = DGLGraph(src, dst, num_nodes)
    return g.to(device) if device is not None else g


def batch(graphs, ndata=ALL, edata=ALL):
    graphs = list(graphs)
    if len(graphs) == 0:
        raise ValueError('dgl shim: batch of zero graphs')
    dev = graphs[0].device
    offs, srcs, dsts, o = [], [], [], 0
    for g in graphs:
        srcs.append(g._src.to(dev) + o)
        dsts.append(g._dst.to(dev) + o)
        o += g.num_nodes()
    out = DGLGraph(torch.cat(srcs), torch.cat(dsts), o)
    nkeys = list(graphs[0].ndata) if ndata is ALL else list(ndata or [])
    ekeys = list(graphs[0].edata) if edata is ALL else list(edata or [])
    for k in nkeys:
        out.ndata[k] = torch.cat([g.ndata[k].to(dev) for g in graphs], 0)
    for k in ekeys:
        out.edata[k] = torch.cat([g.edata[k].to(dev) for g in graphs], 0)
    out._bnn = torch.cat([g.batch_num_nodes().to(dev) for g in graphs])
    out._bne = torch.cat([g.batch_num_edges().to(dev) for g in graphs])
    return out


def unbatch(g, node_split=None, edge_split=None):
    bnn = g.batch_num_nodes() if node_split is None else _as_long(node_split, g.device)
    bne = g.batch_num_edges() if edge_split is None else _as_long(edge_split, g.device)
    noff = torch.cumsum(bnn, 0) - bnn
    eoff = torch.cumsum(bne, 0) - bne
    out = []
    for i in range(int(bnn.numel())):
        n0, n = int(noff[i]), int(bnn[i])
        e0, e = int(eoff[i]), int(bne[i])
        sg = DGLGraph(g._src[e0:e0 + e] - n0, g._dst[e0:e0 + e] - n0, n)
        sg.ndata = {k: v[n0:n0 + n] for k, v in g.ndata.items()}
        sg.edata = {k: v[e0:e0 + e] for k, v in g.edata.items()}
        out.append(sg)
    return out


def node_subgraph(g, nodes, *, relabel_nodes=True, store_ids=True, output_device=None, **kw):
    if isinstance(nodes, dict):
        nodes = next(iter(nodes.values()))
    nodes = nodes if isinstance(nodes, torch.Tensor) else torch.as_tensor(nodes)
    nodes = nodes.to(g.device)
    if nodes.dtype == torch.bool:
        idx = torch.nonzero(nodes, as_tuple=True)[0]
    else:
        idx = nodes.long()
    n = g.num_nodes()
    newid = torch.full((n,), -1, dtype=torch.long, device=g.device)
    newid[idx] = torch.arange(idx.numel(), device=g.device)
    ns, nd = newid[g._src], newid[g._dst]
    keep = (ns >= 0) & (nd >= 0)
    eids = torch.nonzero(keep, as_tuple=True)[0]
    sg = DGLGraph(ns[eids], nd[eids], idx.numel())
    sg.ndata = {k: v[idx] for k, v in g.ndata.items() if k != NID}
    sg.edata = {k: v[eids] for k, v in g.edata.items() if k != EID}
    if store_ids:
        sg.ndata[NID] = idx
        sg.edata[EID] = eids
    return sg


def reorder_graph(g, node_permute_algo=None, edge_permute_algo='src', store_ids=True, permute_config=None):
    n = g.num_nodes()
    if node_permute_algo == 'custom':
        perm = permute_config['nodes_perm']
        perm = (perm if isinstance(perm, torch.Tensor) else torch.as_tensor(perm)).to(g.device).long()
    elif node_permute_algo is None:
        perm = torch.arange(n, device=g.device)
    else:
        raise NotImplementedError(f'dgl shim: reorder_graph node_permute_algo={node_permute_algo!r}')
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, device=g.device)
    ns, nd = inv[g._src], inv[g._dst]
    if edge_permute_algo == 'src':
        eperm = torch.argsort(ns, stable=True)
    elif edge_permute_algo == 'dst':
        eperm = torch.argsort(nd, stable=True)
    elif edge_permute_algo == 'custom':
        eperm = torch.as_tensor(permute_config['edges_perm'], device=g.device).long()
    else:
        eperm = torch.arange(g.num_edges(), device=g.device)
    rg = DGLGraph(ns[eperm], nd[eperm], n)
    rg.ndata = {k: v[perm] for k, v in g.ndata.items() if k != NID}
    rg.edata = {k: v[eperm] for k, v in g.edata.items() if k != EID}
    if store_ids:
        rg.ndata[NID] = perm
        rg.edata[EID] = eperm
    return rg


# ---- readouts --------------------------------------------------------------------------------------------------
def _segments(g):
    bnn = g.batch_num_nodes()
    return torch.repeat_interleave(torch.arange(bnn.numel(), device=bnn.device), bnn), bnn


def _readout(g, x, op, weight=None):
    seg, bnn = _segments(g)
    if weight is not None:
        w = g.ndata[weight] if isinstance(weight, str) else weight
        x = x * w
    out = x.new_zeros((bnn.numel(),) + tuple(x.shape[1:])).index_add_(0, seg, x)
    if op == 'mean':
        out = out / bnn.clamp(min=1).to(x.dtype).view(-1, *([1] * (x.dim() - 1)))
    return out


def sum_nodes(g, feat, weight=None, ntype=None):
    return _readout(g, g.ndata[feat], 'sum', weight)


def mean_nodes(g, feat, weight=None, ntype=None):
    return _readout(g, g.ndata[feat], 'mean', weight)


def max_nodes(g, feat, weight=None, ntype=None):
    x = g.ndata[feat]
    seg, bnn = _segments(g)
    idx = seg.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
    return x.new_zeros((bnn.numel(),) + tuple(x.shape[1:])).scatter_reduce(0, idx, x, 'amax', include_self=False)


def softmax_nodes(g, feat, ntype=None):
    x = g.ndata[feat] if isinstance(feat, str) else feat
    seg, bnn = _segments(g)
    idx = seg.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
    mx = x.new_zeros((bnn.numel(),) + tuple(x.shape[1:])).scatter_reduce(0, idx, x, 'amax', include_self=False)
    e = torch.exp(x - mx[seg])
    s = e.new_zeros(mx.shape).index_add_(0, seg, e)
    return e / s[seg]


def broadcast_nodes(g, feat):
    _, bnn = _segments(g)
    return torch.repeat_interleave(feat, bnn, dim=0)


from . import function  # noqa: E402,F401
from . import backend  # noqa: E402,F401
from . import nn  # noqa: E402,F401

__version__ = '0.0-shim'
