"""Graph pooling modules for the DGL shim (team homi, MIT). Only what ms-pred inference instantiates."""
import torch
from torch import nn as _nn

import dgl as _dgl


def expand_as_pair(input_, g=None):
    if isinstance(input_, tuple):
        return input_
    return input_, input_


class AvgPooling(_nn.Module):
    def forward(self, graph, feat):
        return _dgl._readout(graph, feat, 'mean')


class SumPooling(_nn.Module):
    def forward(self, graph, feat):
        return _dgl._readout(graph, feat, 'sum')


class GlobalAttentionPooling(_nn.Module):
    def __init__(self, gate_nn, feat_nn=None):
        super().__init__()
        self.gate_nn = gate_nn
        self.feat_nn = feat_nn

    def forward(self, graph, feat, get_attention=False):
        gate = self.gate_nn(feat)
        feat = self.feat_nn(feat) if self.feat_nn is not None else feat
        gate = _dgl.softmax_nodes(graph, gate)
        out = _dgl._readout(graph, feat * gate, 'sum')
        return (out, gate) if get_attention else out


class _Unsupported(_nn.Module):
    def __init__(self, *a, **k):
        raise NotImplementedError(f'dgl shim: {type(self).__name__} is not implemented')


class GraphConv(_Unsupported):
    pass


class GATConv(_Unsupported):
    pass


class SetTransformerEncoder(_Unsupported):
    pass
