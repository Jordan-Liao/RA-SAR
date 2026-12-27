"""
EOC_S_djk_r4.py — R4: ASC物理注意力替代FreqAttention
=====================================================
基于 R3v2，变更: FreqAttention → ASC Map 增强 + PIHA 可选

用法:
  CUDA_VISIBLE_DEVICES=3 python -u EOC_S_djk_r4.py 2>&1 | tee train_r4.log
  CUDA_VISIBLE_DEVICES=3 python -u EOC_S_djk_r4.py --use_asc 0  # 回退R3v2
"""

import sys, time, copy, os
sys.path.append('..')

import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
from tqdm import tqdm
import argparse
from torch.utils.tensorboard import SummaryWriter
from utils.DataLoad import load_data
from model.HiVit import HiViT, HiViT_base
from torchvision import transforms
from torchvision.transforms import v2
from sam import SAM

# ===== R12-A: import the AUDITED official LaSt port (read-only, never modified) =====
import json, hashlib
LA_DIR = os.environ.get("SAR_LAST_DIR",
                        "/myfile/mycode/eoc_saratrx/release_sample_last_asc/sar_last_stage1")
if LA_DIR not in sys.path:
    sys.path.insert(0, LA_DIR)
import sar_last_aggregation as LA
_LA_SHA = hashlib.sha256(Path(LA.__file__).read_bytes()).hexdigest() if False else \
          hashlib.sha256(open(LA.__file__, "rb").read()).hexdigest()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
R4_SOURCE_SHA256 = '0562ab31c4e2281afeb96c7e1ceaae6497488eb58ebdd3f0e04596ce896e1d44'
# ===== BRIDGE: unified seeding (all three configs identical) =====
import random as _random
def _bridge_seed(seed):
    _random.seed(seed); np.random.seed(seed % (2**32))
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.Generator().manual_seed(seed)
R4_SOURCE_SHA256 = '0562ab31c4e2281afeb96c7e1ceaae6497488eb58ebdd3f0e04596ce896e1d44'

# ===== 复用 R3v2 的 StabilityPool, CFARMaskHead =====
class StabilityPool(nn.Module):
    def __init__(self, top_k_ratio=0.5, sigma=0.37):
        super().__init__()
        self.top_k_ratio, self.sigma = top_k_ratio, sigma
    def forward(self, x, asc_map=None):
        B, N, C = x.shape; K = max(1, int(N*self.top_k_ratio))
        x_rfft = torch.fft.rfft(x.float(), dim=-1); n_freq = x_rfft.shape[-1]
        freq = torch.linspace(0, 0.5, n_freq, device=x.device)
        g = torch.exp(-0.5*(freq/self.sigma)**2).view(1,1,-1)
        x_hat = torch.fft.irfft(x_rfft*g, n=C, dim=-1)
        diff = (x-x_hat).abs(); stability = (x_hat.abs()+1e-6)/(diff+1e-6)
        _, top_idx = stability.topk(K, dim=1)
        cls = torch.gather(x, 1, top_idx)
        flat = top_idx.reshape(B,-1); vc = torch.zeros(B,N,device=x.device)
        vc.scatter_add_(1,flat,torch.ones_like(flat,dtype=torch.float32))
        sv = vc.unsqueeze(-1).expand(-1,-1,C).gather(1,top_idx)
        vw = sv/(sv.sum(1,keepdim=True)+1e-6); return (cls*vw).sum(1)

class CFARMaskHead(nn.Module):
    def __init__(self, in_channels=512, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_channels,hidden),nn.LayerNorm(hidden),
                                 nn.ReLU(inplace=True),nn.Linear(hidden,1),nn.Sigmoid())
    def forward(self, x): return self.net(x).squeeze(-1)


# ===== R12-A: pluggable inference aggregation (ONLY this module varies across arms) =====
class GapPool(nn.Module):
    """A1: exact GAP (LA.gap_aggregate)."""
    def forward(self, x, asc_map=None): return LA.gap_aggregate(x)


class OfficialLaStPool(nn.Module):
    """A2/A3: the AUDITED official LaSt port, imported (never re-implemented)."""
    def __init__(self, k=7): super().__init__(); self.k = int(k)
    def forward(self, x, asc_map=None): return LA.last_aggregate(x, k=self.k)


class ASCGuidedLaStPool(nn.Module):
    """A4: official LaSt score modulated by a per-token ASC weight, then the frozen gather/mean.

        S  = stability_score(x)                # (B,N,D) signed, official
        a  = adaptive_avg_pool2d(asc, (g,g))   # (B,N)   token-level ASC
        S <- S * (1 + beta * a[..., None])
        idx = topk(S, k, dim=token);  q = mean(gather(x, idx))

    asc_mode in {real, shuffle, random, constant} implements the counterfactuals.
    """
    def __init__(self, k=7, beta=1.0, asc_mode="real"):
        super().__init__(); self.k, self.beta, self.asc_mode = int(k), float(beta), asc_mode
    def forward(self, x, asc_map=None):
        B, N, D = x.shape
        S = LA.stability_score(x)
        if asc_map is not None:
            g = int(round(N ** 0.5))
            a = F.adaptive_avg_pool2d(asc_map.float(), (g, g)).flatten(1)[:, :N]
            if self.asc_mode == "shuffle" and B > 1:
                a = a[torch.randperm(B, device=a.device)]
            elif self.asc_mode == "random":
                a = torch.rand_like(a)
            elif self.asc_mode == "constant":
                a = torch.ones_like(a)
            S = S * (1.0 + self.beta * a.unsqueeze(-1))
        kk = min(self.k, N)
        idx = torch.topk(S, kk, dim=1).indices
        return torch.gather(x, 1, idx).mean(dim=1)


def make_pool(name, top_k_ratio, sigma, pool_k=7, beta=1.0, asc_mode="real"):
    if name == "old98":        return StabilityPool(top_k_ratio, sigma)   # A0 = R4 original
    if name == "gap":          return GapPool()                            # A1
    if name == "last_k1":      return OfficialLaStPool(1)                  # A2
    if name == "last_k7":      return OfficialLaStPool(7)                  # A3
    if name in ("asc_guided_k1", "asc_guided_k7"):
        return ASCGuidedLaStPool(int(name[-1]), beta=beta, asc_mode=asc_mode)  # A4
    raise ValueError("unknown pool %r" % name)

# ===== HiViT wrapper (ASC-enhanced) =====
class HiViT_ASC(nn.Module):
    """R4: 用 ASC mask 增强输入 + 可选 PIHA 通道注意力"""
    def __init__(self, base_model, top_k_ratio=0.5, sigma=0.37,
                 use_asc=True, asc_alpha=1.0, mask_head=None,
                 pool_name='old98', pool_k=7, asc_beta=1.0, asc_mode='real'):
        super().__init__()
        self.encoder = base_model
        self.pool = make_pool(pool_name, top_k_ratio, sigma, pool_k, asc_beta, asc_mode)
        self.use_asc = use_asc
        self.asc_alpha = asc_alpha
        self.mask_head = mask_head

    def forward(self, x, asc_map=None, return_mask=False):
        # R4核心: ASC map → 物理增强输入图像
        if self.use_asc and asc_map is not None:
            asc_up = F.interpolate(asc_map, size=x.shape[-2:],
                                   mode='bilinear', align_corners=False)
            x = x * (1.0 + self.asc_alpha * asc_up)  # 散射中心区域boost

        features = self.encoder.forward_features(x)
        mask = None
        if self.mask_head is not None:
            mask = self.mask_head(features)
            features = features * mask.unsqueeze(-1)
        cls = self.pool(features, asc_map)
        cls = self.encoder.fc_norm(cls)
        cls = self.encoder.head(cls)
        if return_mask: return cls, mask
        return cls

# ===== FreqPrep (保留) =====
class SARFreqPreprocess:
    def __init__(self, low_cut=0.02, high_cut=0.30):
        self.low_cut, self.high_cut = low_cut, high_cut
    def __call__(self, img_tensor):
        enhanced = []
        for c in range(img_tensor.shape[0]):
            channel = img_tensor[c]
            f = torch.fft.fft2(channel.float()); f_s = torch.fft.fftshift(f)
            H, W = f.shape; cr, cc = H//2, W//2
            y,x = torch.meshgrid(torch.arange(H,device=f.device),
                                 torch.arange(W,device=f.device),indexing='ij')
            d = torch.sqrt((y-cr)**2+(x-cc)**2); md = cr
            m = ((d/md>self.low_cut)&(d/md<self.high_cut)).float()
            fr = torch.fft.ifftshift(f_s*m)
            enhanced.append(torch.fft.ifft2(fr).real)
        return torch.stack(enhanced)

# ===== Args =====
def parameter_setting():
    p = argparse.ArgumentParser(description='R4: ASC Physical Attention')
    p.add_argument('--data_path',type=str,default='/home/storageSDA1/hhy/EOC_scene/')
    p.add_argument('--asc_map_dir',type=str,default='./model/asc_maps/')
    p.add_argument('--GPU_ids',type=int,default=0)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--classes',type=int,default=40)
    p.add_argument('--batch_size',type=int,default=64)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--use_stability',type=int,default=1)
    p.add_argument('--top_k',type=float,default=0.5)
    p.add_argument('--sigma',type=float,default=0.37)
    p.add_argument('--drop_path',type=float,default=0.2)
    p.add_argument('--use_freq_prep',type=int,default=1)
    p.add_argument('--low_cut',type=float,default=0.02)
    p.add_argument('--high_cut',type=float,default=0.30)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--min_delta',type=float,default=0.001)
    p.add_argument('--use_sam',type=int,default=1)
    p.add_argument('--sam_rho',type=float,default=0.08)
    p.add_argument('--use_mixup',type=int,default=1)
    p.add_argument('--mixup_alpha',type=float,default=0.6)
    p.add_argument('--pretrain',type=str,default='sar')

    # R4 新参数
    p.add_argument('--use_asc',type=int,default=1,help='[R4] 0=off, 1=ASC物理注意力')
    p.add_argument('--asc_alpha',type=float,default=1.0,help='ASC增强强度')
    p.add_argument('--use_cfar_mask',type=int,default=1)
    p.add_argument('--mask_sparsity_wt',type=float,default=0.005)
    p.add_argument('--mask_var_wt',type=float,default=0.1)
    p.add_argument('--mask_warmup',type=int,default=3)
    p.add_argument('--use_ema',type=int,default=1)
    p.add_argument('--ema_decay',type=float,default=0.999)
    p.add_argument('--grad_clip',type=float,default=5.0)
    # ===== R12-A additions (the ONLY experimental variable is --pool) =====
    p.add_argument('--pool', type=str, default='old98',
                   choices=['old98', 'gap', 'last_k1', 'last_k7', 'asc_guided_k1', 'asc_guided_k7'])
    p.add_argument('--pool_k', type=int, default=7)
    p.add_argument('--asc_beta', type=float, default=1.0)
    p.add_argument('--asc_mode', type=str, default='real',
                   choices=['real', 'shuffle', 'random', 'constant'])
    p.add_argument('--val_fraction', type=float, default=0.15)
    p.add_argument('--select_on', type=str, default='val', choices=['val', 'test', 'none'])
    p.add_argument('--save_last', type=int, default=0)
    p.add_argument('--save_epochs', type=str, default='')
    p.add_argument('--smoke', type=int, default=0, help='limit train steps (0 = full epoch)')
    p.add_argument('--outdir', type=str, default='.')
    # ===== BRIDGE v2 (FIX-3): declared-split gate + per-epoch metric log =====
    p.add_argument('--expect_train_n', type=int, default=-1,
                   help='[FIX-3] expected realized source-train size; mismatch -> FAIL before training')
    p.add_argument('--expect_val_n', type=int, default=-1,
                   help='[FIX-3] expected realized source-val size; mismatch -> FAIL before training')
    p.add_argument('--run_tag', type=str, default='SCIENTIFIC',
                   help='free-text tag recorded in the run config (e.g. NON_SCIENTIFIC_SMOKE_TEST)')


    return p.parse_args()

# ===== Helpers =====
def _fmt_pct(x):
    """[FIX-1] Format a 0..1 accuracy as a percent string. Never raises.

    unit check (no training): _fmt_pct(0.0312) -> '3.12%'
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 'nan%'
    if v != v:                 # nan
        return 'nan%'
    if v == float('inf'):
        return 'inf%'
    if v == float('-inf'):
        return '-inf%'
    return f'{v * 100:.2f}%'

def _forward(model, img, asc_map, use_mask):
    if use_mask: return model(img, asc_map, return_mask=True)
    return model(img, asc_map), None

def _total_loss(loss_fn, output, label, mask, arg, epoch):
    cls_loss = loss_fn(output, label)
    if mask is not None and arg.use_cfar_mask and epoch >= arg.mask_warmup:
        s = mask.mean()*arg.mask_sparsity_wt
        v = (mask*(1-mask)).mean()*arg.mask_var_wt
        return cls_loss+s+v
    return cls_loss

@torch.no_grad()
def _update_ema(ema_model, model, decay):
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1-decay)

@torch.no_grad()
def evaluate(model, loader, loss_fn, device, max_batches=None, use_asc=True):
    model.eval(); tl, tc, tn = 0, 0, 0
    for i, batch in enumerate(loader):
        if max_batches and i>=max_batches: break
        if use_asc and len(batch)==4:
            img,label,asc_map,_ = batch; asc_map=asc_map.to(device)
        else:
            img,label = batch[:2]; asc_map=None
        img,label = img.to(device),label.to(device)
        output = model(img, asc_map)
        tl += loss_fn(output,label).item()
        tc += (output.argmax(1)==label).sum().item(); tn += len(label)
    return tl, tc/tn

# ===== Main =====
if __name__ == '__main__':
    arg = parameter_setting()
    print(f"=== R4: ASC Physical Attention ===")
    print(f"  use_asc: {arg.use_asc} (alpha={arg.asc_alpha})")
    print(f"  use_stability: {arg.use_stability}, use_sam: {arg.use_sam}")
    print(f"  use_freq_prep: {arg.use_freq_prep}, use_cfar_mask: {arg.use_cfar_mask}")
    print(f"  batch={arg.batch_size}, lr={arg.lr}, drp={arg.drop_path}, mixup={arg.mixup_alpha}")

    pretrain_path = os.environ.get('R12A_PRETRAIN',
        '/myfile/pretrain/SARATR-X/weight/186K_notest/checkpoint-600.pth')
    print(f"  pretrain: {pretrain_path}")

    # Data
    t_list = [transforms.Resize(224), transforms.ToTensor()]
    if arg.use_freq_prep:
        t_list.append(SARFreqPreprocess(arg.low_cut, arg.high_cut))
    transform = transforms.Compose(t_list)

    train_data = load_data(arg.data_path+'train', transform)
    test_urban = load_data(arg.data_path+'test_urban', transform)
    test_woodland = load_data(arg.data_path+'test_woodland', transform)

    # ASC maps index
    use_asc = arg.use_asc and os.path.exists(os.path.join(arg.asc_map_dir,'train'))
    print(f"  ASC maps: {'AVAILABLE' if use_asc else 'NOT FOUND (fallback to no ASC)'}")

    import glob as _glob
    def _make_asc_loader(base_data, split, shuffle, indices=None):
        """Wrap base dataset to include ASC maps"""
        asc_dir = os.path.join(arg.asc_map_dir, split)
        if not use_asc or not os.path.exists(asc_dir):
            _b = base_data if indices is None else torch.utils.data.Subset(base_data, list(indices))
            return torch.utils.data.DataLoader(_b, batch_size=arg.batch_size,
                shuffle=shuffle, num_workers=4, pin_memory=True,
                persistent_workers=shuffle)
        asc_files = sorted(_glob.glob(os.path.join(asc_dir,'asc_*.pt')))
        class ASCWrapper(torch.utils.data.Dataset):
            def __init__(s):
                s.base=base_data; s.asc=asc_files
                s.sel = list(indices) if indices is not None else list(range(min(len(base_data),len(asc_files))))
            def __len__(s): return len(s.sel)
            def __getitem__(s,i):
                img,label=s.base[i]
                j=s.sel[i]
                d=torch.load(s.asc[j],map_location='cpu',weights_only=True)
                return img,label,d['asc'],d['mask']
        ds = ASCWrapper()
        return torch.utils.data.DataLoader(ds, batch_size=arg.batch_size,
            shuffle=shuffle, num_workers=4, pin_memory=True,
            persistent_workers=shuffle)

    # ===== BRIDGE v2 (FIX-3): SINGLE authoritative source split =====
    _lbl = np.array(train_data.label_list)
    if arg.val_fraction and arg.val_fraction > 0:
        _rng = np.random.RandomState(arg.seed)
        _tr, _va = [], []
        for _c in np.unique(_lbl):
            _ii = np.where(_lbl == _c)[0]; _rng.shuffle(_ii)
            _nva = int(len(_ii) * arg.val_fraction)
            _va.extend(_ii[:_nva].tolist()); _tr.extend(_ii[_nva:].tolist())
        _tr = sorted(_tr); _va = sorted(_va)
    else:
        _tr = list(range(len(train_data))); _va = []
    train_loader = _make_asc_loader(train_data, 'train', True, indices=_tr)
    val_loader = _make_asc_loader(train_data, 'train', False, indices=_va) if _va else None
    print(f'  [BRIDGE] source split: train={len(_tr)} val={len(_va)} (val_fraction={arg.val_fraction})')

    # ----- FIX-3 gate: the declared protocol must match the realized split -----
    if arg.expect_train_n >= 0 and len(_tr) != arg.expect_train_n:
        raise SystemExit('[BRIDGE][FATAL] SPLIT_MISMATCH train: realized %d != expected %d'
                         % (len(_tr), arg.expect_train_n))
    if arg.expect_val_n >= 0 and len(_va) != arg.expect_val_n:
        raise SystemExit('[BRIDGE][FATAL] SPLIT_MISMATCH val: realized %d != expected %d'
                         % (len(_va), arg.expect_val_n))
    print('[BRIDGE] SPLIT_OK train=%d val=%d (expected %d/%d)'
          % (len(_tr), len(_va), arg.expect_train_n, arg.expect_val_n))

    os.makedirs(arg.outdir, exist_ok=True)
    _epoch_log_path = os.path.join(arg.outdir, 'per_epoch_metrics.jsonl')
    open(_epoch_log_path, 'w').close()
    _cfg_path = os.path.join(arg.outdir, 'bridge_split_config.json')
    _cfg = {
        'bridge_version': 'v2', 'run_tag': arg.run_tag,
        'pool': arg.pool, 'pool_k': arg.pool_k, 'asc_mode': arg.asc_mode,
        'use_asc': bool(use_asc), 'asc_alpha': arg.asc_alpha, 'asc_beta': arg.asc_beta,
        'select_on': arg.select_on, 'val_fraction': arg.val_fraction,
        'seed': arg.seed, 'epochs': arg.epochs, 'patience': arg.patience,
        'batch_size': arg.batch_size, 'lr': arg.lr, 'drop_path': arg.drop_path,
        'mixup_alpha': arg.mixup_alpha, 'sam_rho': arg.sam_rho, 'use_sam': arg.use_sam,
        'use_ema': arg.use_ema, 'ema_decay': arg.ema_decay,
        'use_cfar_mask': arg.use_cfar_mask, 'use_freq_prep': arg.use_freq_prep,
        'grad_clip': arg.grad_clip, 'top_k': arg.top_k, 'sigma': arg.sigma,
        'pretrain_path': pretrain_path,
        'source_train_n': len(_tr), 'source_val_n': len(_va),
        'expected_train_n': arg.expect_train_n, 'expected_val_n': arg.expect_val_n,
        'frozen_la_sha256': _LA_SHA, 'r4_source_sha256': R4_SOURCE_SHA256,
        'split_block': 'SINGLE_AUTHORITATIVE',
    }
    with open(_cfg_path, 'w') as _fh:
        json.dump(_cfg, _fh, indent=1, sort_keys=True)
    print('[BRIDGE] split config written:', _cfg_path)


    test_urban_loader = _make_asc_loader(test_urban, 'test_urban', False)
    test_woodland_loader = _make_asc_loader(test_woodland, 'test_woodland', False)

    # Model
    base_model = HiViT_base(arg.classes, drop_path_rate=arg.drop_path,
                            pretrain_path=pretrain_path)
    mask_head = CFARMaskHead(512,64).to(device) if arg.use_cfar_mask else None
    model = HiViT_ASC(base_model, top_k_ratio=arg.top_k, sigma=arg.sigma,
                      use_asc=use_asc, asc_alpha=arg.asc_alpha,
                      pool_name=arg.pool, pool_k=arg.pool_k,
                      asc_beta=arg.asc_beta, asc_mode=arg.asc_mode,
                      mask_head=mask_head).to(device)
    ema_model = copy.deepcopy(model).eval() if arg.use_ema else None
    if ema_model:
        for p in ema_model.parameters(): p.requires_grad_(False)
    print(f"  Model ready. ASC={'ON' if use_asc else 'OFF'} CFAR={'ON' if arg.use_cfar_mask else 'OFF'} EMA={'ON' if arg.use_ema else 'OFF'}")

    # Loss & Optimizer
    if arg.use_mixup:
        loss_fn = nn.CrossEntropyLoss().to(device)
        mixup_fn = v2.MixUp(alpha=arg.mixup_alpha, num_classes=arg.classes)
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1).to(device)
        mixup_fn = None
    base_opt = torch.optim.AdamW
    if arg.use_sam:
        optimizer = SAM(model.parameters(), base_opt, lr=arg.lr, weight_decay=1e-3, rho=arg.sam_rho)
    else:
        optimizer = base_opt(model.parameters(), lr=arg.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer.base_optimizer if arg.use_sam else optimizer, T_max=arg.epochs)

    writer = SummaryWriter('logs_r4')
    total_train_step = 0; total_test_step = 0; start = time.time()
    best_acc = 0.0; best_epoch = 0; patience_counter = 0
    os.makedirs(arg.outdir, exist_ok=True)
    best_model_path = os.path.join(arg.outdir, 'best_r12a_%s_%s_s%d.pth' % (arg.pool, arg.asc_mode, arg.seed))
    arg.save_epochs_list = [int(x) for x in arg.save_epochs.split(',') if x.strip()]
    _G = _bridge_seed(arg.seed)
    print('[BRIDGE] seed=%d cudnn.deterministic=True' % arg.seed)

    for epoch in range(arg.epochs):
        print(f"\n{'='*20} Epoch {epoch+1}/{arg.epochs} {'='*20}")
        model.train()
        for batch in tqdm(train_loader, desc='Train'):
            if use_asc and len(batch)==4:
                img,label,asc_map,_ = batch; asc_map=asc_map.to(device)
            else:
                img,label = batch[:2]; asc_map=None
            img,label = img.to(device),label.to(device)
            if mixup_fn: img,label = mixup_fn(img,label)

            if arg.use_sam:
                output, mask = _forward(model, img, asc_map, arg.use_cfar_mask)
                loss = _total_loss(loss_fn, output, label, mask, arg, epoch)
                loss.backward(); optimizer.first_step(zero_grad=True)
                output2, mask2 = _forward(model, img, asc_map, arg.use_cfar_mask)
                loss2 = _total_loss(loss_fn, output2, label, mask2, arg, epoch)
                loss2.backward(); optimizer.second_step(zero_grad=True)
                if arg.grad_clip>0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),arg.grad_clip)
            else:
                output, mask = _forward(model, img, asc_map, arg.use_cfar_mask)
                loss = _total_loss(loss_fn, output, label, mask, arg, epoch)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                if arg.grad_clip>0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),arg.grad_clip)
            if ema_model: _update_ema(ema_model, model, arg.ema_decay)
            total_train_step += 1
            if arg.smoke and total_train_step >= arg.smoke:
                print(f'  [R12-A smoke] stopping after {arg.smoke} steps'); break

        scheduler.step()
        eval_m = ema_model if ema_model else model


        # ===== BRIDGE v2 (FIX-3): SINGLE authoritative selection path =====
        _, acc_train = evaluate(eval_m, train_loader, loss_fn, device, 50, use_asc=use_asc)
        acc_val = float('nan'); acc_urban = float('nan'); acc_woodland = float('nan')
        if arg.select_on == 'test':
            acc_urban = evaluate(eval_m, test_urban_loader, loss_fn, device, None, use_asc=use_asc)[1]
            acc_woodland = evaluate(eval_m, test_woodland_loader, loss_fn, device, None, use_asc=use_asc)[1]
            sel_acc = (acc_urban + acc_woodland) / 2.0
        elif arg.select_on == 'val':
            acc_val = evaluate(eval_m, val_loader, loss_fn, device, None, use_asc=use_asc)[1]
            sel_acc = acc_val
        else:
            sel_acc = float('-inf')
        avg_acc = sel_acc
        if arg.select_on != 'none' and avg_acc > best_acc + arg.min_delta:
            best_acc = avg_acc; best_epoch = epoch + 1; patience_counter = 0
            torch.save(eval_m.state_dict(), best_model_path); improved = ' *'
        else:
            patience_counter += 1; improved = ''
        print(
            f'  Train: {_fmt_pct(acc_train)}  '
            f'sel[{arg.select_on}]: {avg_acc:.4f}  '
            f'SrcVal: {_fmt_pct(acc_val)}  '
            f'T: {_fmt_pct(acc_urban)}/{_fmt_pct(acc_woodland)}{improved}'
        )
        with open(_epoch_log_path, 'a') as _fh:
            _fh.write(json.dumps({
                'epoch': epoch + 1, 'train_acc': acc_train, 'select_on': arg.select_on,
                'sel_acc': avg_acc, 'src_val_acc': acc_val,
                'urban': acc_urban, 'woodland': acc_woodland,
                'best_epoch_so_far': best_epoch,
                'improved': bool(improved.strip()),
                'elapsed_s': time.time() - start,
            }, sort_keys=True) + '\n')
        if arg.save_epochs and (epoch + 1) in arg.save_epochs_list:
            _p = os.path.join(arg.outdir, 'bridge_%s_s%d_ep%d.pth' % (arg.pool, arg.seed, epoch + 1))
            torch.save(eval_m.state_dict(), _p); print('  [BRIDGE] saved', _p)
        if arg.save_last and epoch == arg.epochs - 1:
            _p = os.path.join(arg.outdir, 'bridge_%s_s%d_last.pth' % (arg.pool, arg.seed))
            torch.save(eval_m.state_dict(), _p); print('  [BRIDGE] saved last', _p)
        if patience_counter >= arg.patience:
            print(f'\nEarly stopping! Best: {best_acc:.4f} at epoch {best_epoch}'); break
        if arg.smoke and total_train_step >= arg.smoke:
            print(f'  [BRIDGE smoke] breaking epoch loop after {total_train_step} steps'); break


    writer.close()
    _runtime_s = time.time() - start
    # ===== BRIDGE v2 (FIX-2): end-of-run checkpoint resolution =====
    # select_on='none' (B2) has NO best epoch and NO best checkpoint by construction.
    _last_path = os.path.join(arg.outdir, 'bridge_%s_s%d_last.pth' % (arg.pool, arg.seed))
    if arg.select_on == 'none':
        _primary_path, _primary_tag = _last_path, 'ep%d_last' % arg.epochs
    elif arg.select_on == 'val':
        # B1: the bridge comparison口径 is the fixed final epoch, not the source-val best.
        _primary_path, _primary_tag = _last_path, 'ep%d_last' % arg.epochs
    else:
        _primary_path, _primary_tag = best_model_path, 'best_target_ep%d' % best_epoch

    # ===== ONE-shot final target evaluation, per reported checkpoint, full splits =====
    test_factory = load_data(arg.data_path + 'test_factory', transform)
    fac_loader = _make_asc_loader(test_factory, 'test_factory', False)

    def _eval_target_all():
        _fac = evaluate(eval_m, fac_loader, loss_fn, device, None, use_asc=use_asc)[1]
        _urb = evaluate(eval_m, test_urban_loader, loss_fn, device, None, use_asc=use_asc)[1]
        _woo = evaluate(eval_m, test_woodland_loader, loss_fn, device, None, use_asc=use_asc)[1]
        return {'factory': _fac, 'urban': _urb, 'woodland': _woo,
                'mean_u_w': (_urb + _woo) / 2.0,
                'mean_f_u_w': (_fac + _urb + _woo) / 3.0}

    _ckpts = [(_primary_tag, _primary_path)]
    if arg.select_on == 'val':
        _ckpts.append(('best_src_val_ep%d' % best_epoch, best_model_path))
    _evals = {}
    for _tag, _p in _ckpts:
        if not os.path.exists(_p):
            print('[BRIDGE] WARNING: checkpoint missing, skipped:', _p); continue
        (ema_model if ema_model else model).load_state_dict(torch.load(_p, map_location=device))
        print(f'[BRIDGE] one-shot target evaluation on {_tag}: {_p}')
        _evals[_tag] = _eval_target_all()
        print('  ' + json.dumps(_evals[_tag], sort_keys=True))

    _primary = _evals.get(_primary_tag, {'factory': None, 'urban': None, 'woodland': None,
                                         'mean_u_w': None, 'mean_f_u_w': None})
    result = {
        'round': 'R12-A-bridge-v2', 'pool': arg.pool, 'pool_k': arg.pool_k,
        'asc_beta': arg.asc_beta, 'asc_mode': arg.asc_mode,
        'use_asc': bool(use_asc), 'asc_alpha': arg.asc_alpha,
        'val_fraction': arg.val_fraction, 'select_on': arg.select_on,
        'seed': arg.seed, 'epochs': arg.epochs, 'batch_size': arg.batch_size, 'lr': arg.lr,
        'run_tag': arg.run_tag,
        'best_epoch': best_epoch, 'best_sel_acc': best_acc,
        'primary_report_tag': _primary_tag, 'primary_checkpoint': _primary_path,
        'source_train_n': len(_tr), 'source_val_n': len(_va),
        'accuracy': _primary, 'evals': _evals, 'runtime_s': _runtime_s,
        'epoch_log': _epoch_log_path,
        'frozen_la_sha256': _LA_SHA, 'r4_source_sha256': R4_SOURCE_SHA256,
    }
    with open(os.path.join(arg.outdir, 'r12a_%s_%s_s%d.json'
                           % (arg.pool, arg.asc_mode, arg.seed)), 'w') as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
    print('R12A_RESULT ' + json.dumps(result, sort_keys=True))

    print(f"\nPrimary report口径: {_primary_tag} | best_epoch={best_epoch} "
          f"sel={best_acc:.4f} | {_runtime_s:.0f}s")
    print(f"Config: lr={arg.lr} batch={arg.batch_size} alpha={arg.mixup_alpha} "
          f"dp={arg.drop_path} asc={use_asc}")
