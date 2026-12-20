"""Trace segmentation model: U-Net with a timm encoder, written by us.

Input: rectified page crop, RGB + 2 coordinate channels (absolute page y and x, scaled to [-1, 1]),
so the network knows which printed row it looks at. Output: 4 logit channels, one per printed row
(rows 1-3 with four 2.5 s leads each, row 4 the 10 s lead-II strip), at full input resolution.
Full resolution matters: one pixel column is about 5 ms of signal.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_OUT = 4
PAGE_H, PAGE_W = 1700, 2200


def coord_channels(y0, x0, h, w, device=None):
    """(2, h, w) tensor: absolute page row and column of every pixel of a crop at (y0, x0), in [-1, 1]."""
    ys = (torch.arange(h, device=device, dtype=torch.float32) + y0) / PAGE_H * 2 - 1
    xs = (torch.arange(w, device=device, dtype=torch.float32) + x0) / PAGE_W * 2 - 1
    return torch.stack([ys[:, None].expand(h, w), xs[None, :].expand(h, w)])


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TraceUNet(nn.Module):
    def __init__(self, encoder="resnet34", pretrained=True, dec=(256, 128, 64, 32, 16)):
        super().__init__()
        import timm
        self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True, in_chans=5)
        enc = self.encoder.feature_info.channels()           # strides 2, 4, 8, 16, 32
        skips = enc[:-1][::-1] + [5]                         # deepest skip first; the input itself at stride 1
        cin = enc[-1]
        self.blocks = nn.ModuleList()
        for cs, cout in zip(skips, dec):
            self.blocks.append(ConvBlock(cin + cs, cout))
            cin = cout
        self.head = nn.Conv2d(cin, N_OUT, 1)

    def forward(self, x):
        feats = self.encoder(x)
        y = feats[-1]
        skips = feats[:-1][::-1] + [x]
        for blk, s in zip(self.blocks, skips):
            y = F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, s], 1))
        return self.head(y)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def to_input(img_bgr_u8: np.ndarray, y0: int = 0, x0: int = 0) -> torch.Tensor:
    """(5, h, w) float tensor from a BGR uint8 crop located at (y0, x0) on the page."""
    rgb = torch.from_numpy(np.ascontiguousarray(img_bgr_u8[..., ::-1])).permute(2, 0, 1).float() / 255
    h, w = rgb.shape[1:]
    return torch.cat([(rgb - MEAN) / STD, coord_channels(y0, x0, h, w)])


@torch.no_grad()
def predict_page(model: nn.Module, page_bgr: np.ndarray, device="cuda", half=True, logits=False,
                 shift=(0, 0)) -> np.ndarray:
    """(4, H, W) float32 probabilities for a whole rectified page (padded to a multiple of 32).
    logits=True returns the raw logits: thresholds very close to probability 1 need them.
    shift=(dy, dx): run the network on the page moved by (dy, dx) px (white fill; the coordinate
    channels keep the true page positions) and move the result back. Used for test-time augmentation:
    the encoder samples the page on a stride-32 grid, so a shifted copy gives a different prediction."""
    half = half and str(device).startswith("cuda")
    H, W = page_bgr.shape[:2]
    dy, dx = int(shift[0]), int(shift[1])
    ph, pw = (-(H + dy)) % 32, (-(W + dx)) % 32
    padded = np.pad(page_bgr, ((dy, ph), (dx, pw), (0, 0)), constant_values=255)
    x = to_input(padded, y0=-dy, x0=-dx)[None].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half):
        raw = model(x)
    out = raw.float() if logits else torch.sigmoid(raw.float())
    return out[0, :, dy:dy + H, dx:dx + W].cpu().numpy()
