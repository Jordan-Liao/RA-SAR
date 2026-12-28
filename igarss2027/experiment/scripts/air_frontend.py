import torch
import torch.nn.functional as F

LOCAL_IMG_SIZE = 112

def make_bp_mask_sz(sz: int, device: torch.device, low: float = 0.03, high: float = 0.38) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(sz, device=device), torch.arange(sz, device=device), indexing="ij")
    c = sz / 2.0
    r = torch.sqrt((yy - c) ** 2 + (xx - c) ** 2) / c
    return ((r >= low) & (r <= high)).float().unsqueeze(0).unsqueeze(0)

def build_anti_agc_4ch_sz(crops_u8: torch.Tensor, bp_mask: torch.Tensor) -> torch.Tensor:
    raw01 = crops_u8.float().unsqueeze(1) / 255.0
    log_x = torch.log1p(raw01 * 255.0)
    loc_mean = F.avg_pool2d(log_x, kernel_size=11, stride=1, padding=5)
    loc_lc = (log_x - loc_mean) / 1.5
    f = torch.fft.fft2(raw01.float())
    bp = torch.fft.ifft2(torch.fft.ifftshift(torch.fft.fftshift(f, dim=(-2, -1)) * bp_mask, dim=(-2, -1))).real
    bp_sd = bp.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-4).view(-1, 1, 1, 1)
    bp_n = (bp / bp_sd).clamp(-4.0, 4.0) / 2.0
    dy = F.pad(log_x[:, :, 1:, :] - log_x[:, :, :-1, :], (0, 0, 0, 1))
    dx = F.pad(log_x[:, :, :, 1:] - log_x[:, :, :, :-1], (0, 1, 0, 0))
    grad = torch.sqrt(dx * dx + dy * dy + 1e-6) / 1.5
    x4 = torch.cat([raw01, loc_lc, bp_n, grad], dim=1)
    return F.interpolate(x4, size=(LOCAL_IMG_SIZE, LOCAL_IMG_SIZE), mode="bilinear", align_corners=False)
