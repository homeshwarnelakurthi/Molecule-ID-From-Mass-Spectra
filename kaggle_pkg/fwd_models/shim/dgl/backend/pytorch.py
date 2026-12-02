"""Packed <-> padded tensor helpers for the DGL shim (team homi, MIT)."""
import torch


def _lengths(lengths, device):
    if isinstance(lengths, torch.Tensor):
        return lengths.to(device).long()
    return torch.as_tensor(list(lengths), dtype=torch.long, device=device)


def pad_packed_tensor(input, lengths, value, l_min=None):  # noqa: A002
    """(sum(lengths), *F) -> (B, max_len, *F), padding with `value`."""
    lens = _lengths(lengths, input.device)
    b = int(lens.numel())
    max_len = int(lens.max().item()) if b else 0
    if l_min is not None:
        max_len = max(max_len, int(l_min))
    out = input.new_full((b, max_len) + tuple(input.shape[1:]), value)
    if input.shape[0] == 0:
        return out
    row = torch.repeat_interleave(torch.arange(b, device=input.device), lens)
    start = torch.cumsum(lens, 0) - lens
    col = torch.arange(input.shape[0], device=input.device) - torch.repeat_interleave(start, lens)
    out[row, col] = input
    return out


def pack_padded_tensor(input, lengths):  # noqa: A002
    """(B, max_len, *F) -> (sum(lengths), *F)."""
    lens = _lengths(lengths, input.device)
    max_len = input.shape[1]
    mask = torch.arange(max_len, device=input.device)[None, :] < lens[:, None]
    return input[mask]
