"""render_all ve VAL_FRAC: çizim yardımcıları (çalışmadaki ortak koddan aynen alındı)."""
import charts

VAL_FRAC = 0.12


def render_all(Z, variant, size, batch=256):
    import torch
    kind, _, color = variant.rpartition("_")
    out = []
    for s in range(0, len(Z), batch):
        out.append(torch.from_numpy(charts.render_batch(Z[s:s + batch], kind, color, size)).permute(0, 3, 1, 2).contiguous())
    return torch.cat(out, 0)                                     # uint8 [n,3,S,S]
