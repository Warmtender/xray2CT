"""Approach 1: feed-forward reconstruction network, radiographs -> CT.

    view k image --2D encoder--> feature map F_k (C, h, w)
    each voxel x of a coarse grid samples F_k at its projection pi_k(x)   ("lifting")
    [F_1(pi_1 x), ..., F_K(pi_K x), coords(x)] --3D U-Net--> mu(x) at full resolution

Lifting uses the exact C-arm geometry (DiffDRR's perspective projection), so the network
only has to learn *where along each ray* the attenuation sits, i.e. the anatomical prior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SCALE = 100.0  # DRR line integrals are O(100) for mu/mu_water densities over ~30 cm


def block(conv, cin, cout):
    norm = nn.GroupNorm(8, cout)
    return nn.Sequential(conv(cin, cout, 3, padding=1), norm, nn.SiLU(), conv(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class Encoder2D(nn.Module):
    def __init__(self, c_out=32, width=32):
        super().__init__()
        self.net = nn.Sequential(
            block(nn.Conv2d, 1, width),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1),  # 128 -> 64
            block(nn.Conv2d, 2 * width, 2 * width),
            block(nn.Conv2d, 2 * width, 2 * width),
            nn.Conv2d(2 * width, c_out, 1),
        )

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    """Coarse grid G^3 in, 2G^3 out."""

    def __init__(self, c_in, w=32):
        super().__init__()
        self.e1 = block(nn.Conv3d, c_in, 2 * w)        # G
        self.e2 = block(nn.Conv3d, 2 * w, 4 * w)       # G/2
        self.e3 = block(nn.Conv3d, 4 * w, 8 * w)       # G/4
        self.u2 = nn.ConvTranspose3d(8 * w, 4 * w, 2, stride=2)
        self.d2 = block(nn.Conv3d, 8 * w, 4 * w)
        self.u1 = nn.ConvTranspose3d(4 * w, 2 * w, 2, stride=2)
        self.d1 = block(nn.Conv3d, 4 * w, 2 * w)
        self.u0 = nn.ConvTranspose3d(2 * w, w, 2, stride=2)  # G -> 2G
        self.d0 = block(nn.Conv3d, w, w)
        self.out = nn.Conv3d(w, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool3d(e1, 2))
        e3 = self.e3(F.max_pool3d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(self.d0(self.u0(d1)))


class XrayToCT(nn.Module):
    def __init__(self, n_views=2, c_feat=32, coarse=48, width=32):
        super().__init__()
        self.n_views, self.coarse = n_views, coarse
        self.encoder = Encoder2D(c_feat, width)
        self.unet = UNet3D(n_views * c_feat + 3, width)

    def forward(self, imgs, grid_uv, coords):
        """imgs (B, K, H, W); grid_uv (B*K, G^3, 2) in [-1, 1]; coords (G^3, 3) in [-1, 1]."""
        b, k, h, w = imgs.shape
        g = self.coarse
        feats = self.encoder((imgs / IMG_SCALE).reshape(b * k, 1, h, w))
        lifted = F.grid_sample(feats, grid_uv.unsqueeze(1).to(feats.dtype), align_corners=False)  # (B*K, C, 1, G^3)
        lifted = lifted.view(b, -1, g, g, g)
        pos = coords.T.reshape(1, 3, g, g, g).expand(b, -1, -1, -1, -1).to(lifted.dtype)
        mu = F.softplus(self.unet(torch.cat([lifted, pos], 1)))
        return mu[:, 0]
