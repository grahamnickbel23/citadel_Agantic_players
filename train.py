"""
train.py

Self-contained Restormer implementation for satellite cloud removal.
Adapted to read directly from RICE1 and RICE2 directories, with an automatic train/val split.
"""

import os
import random
import math
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision  # <--- ADD THIS LINE
import torchvision.transforms.functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

# ==========================================
# Configuration
# ==========================================
class Config:
    # Dataset parsing
    dataset_dirs = ["./RICE1", "./RICE2"]
    val_split = 0.1 # 10% for validation, 90% for training
    
    # Hyperparameters
    batch_size = 4
    epochs = 2000
    crop_size = 256
    lr = 3e-4
    weight_decay = 1e-4
    
    # Model Architecture (Scaled for typical compute)
    inp_channels = 3
    out_channels = 3
    dim = 48
    num_blocks = [4, 6, 6, 8]
    num_refinement_blocks = 4
    heads = [1, 2, 4, 8]
    ffn_expansion_factor = 2.66
    bias = False
    LayerNorm_type = 'WithBias' 
    
    # Hardware & Saving
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_workers = 16
    pin_memory = True
    save_dir = "./checkpoints"
    sample_dir = "./samples"

# ==========================================
# Metrics & Loss (Manual SSIM)
# ==========================================
def create_window(window_size, channel):
    """Creates a 1D Gaussian window for SSIM."""
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([math.exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()
    
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def ssim_core(img1, img2, window, window_size, channel, size_average=True):
    """Core manual SSIM computation."""
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
    
    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def calc_ssim(img1, img2, window_size=11, size_average=True):
    """Wraps the SSIM computation."""
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel).to(img1.device)
    return ssim_core(img1, img2, window, window_size, channel, size_average)

def calculate_psnr(pred, target):
    """Calculates Peak Signal to Noise Ratio."""
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float('inf')
    return 10. * math.log10(1.0 / mse.item())

class RestormerLoss(nn.Module):
    """Loss = L1 + 0.2 * (1 - SSIM)"""
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        
    def forward(self, pred, target):
        l1_loss = self.l1(pred, target)
        ssim_val = calc_ssim(pred, target)
        ssim_loss = 0.2 * (1.0 - ssim_val)
        return l1_loss + ssim_loss

# ==========================================
# Restormer Architecture Components
# ==========================================
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.body(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(-1, x.shape[1], h, w)

class MDTA(nn.Module):
    """Multi-DConv Head Transposed Attention"""
    def __init__(self, dim, num_heads, bias):
        super(MDTA, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = out.reshape(b, c, h, w)
        out = self.project_out(out)
        return out

class GDFN(nn.Module):
    """Gated-Dconv Feed-Forward Network"""
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(GDFN, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1, groups=hidden_features * 2, bias=bias)
        
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = MDTA(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = GDFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownSample, self).__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False)
        )
    def forward(self, x):
        return self.down(x)

class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpSample, self).__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )
    def forward(self, x):
        return self.up(x)

class Restormer(nn.Module):
    """Full Restormer architecture adapted for the RICE dataset."""
    def __init__(self, 
                 inp_channels=3, 
                 out_channels=3, 
                 dim=48, 
                 num_blocks=[4,6,6,8], 
                 num_refinement_blocks=4, 
                 heads=[1,2,4,8], 
                 ffn_expansion_factor=2.66, 
                 bias=False, 
                 LayerNorm_type='WithBias'):
        super(Restormer, self).__init__()

        self.patch_embed = nn.Conv2d(inp_channels, dim, kernel_size=3, stride=1, padding=1, bias=bias)

        # Encoder Levels
        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[0])])
        self.down1_2 = DownSample(dim, int(dim*2))
        
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[1])])
        self.down2_3 = DownSample(int(dim*2), int(dim*4))
        
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*4), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[2])])
        self.down3_4 = DownSample(int(dim*4), int(dim*8))
        
        # Latent Bottleneck
        self.latent = nn.Sequential(*[TransformerBlock(dim=int(dim*8), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[3])])
        
        # Decoder Levels
        self.up4_3 = UpSample(int(dim*8), int(dim*4))
        self.reduce_chan_level3 = nn.Conv2d(int(dim*8), int(dim*4), kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*4), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[2])])

        self.up3_2 = UpSample(int(dim*4), int(dim*2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim*4), int(dim*2), kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[1])])

        self.up2_1 = UpSample(int(dim*2), int(dim))
        self.reduce_chan_level1 = nn.Conv2d(int(dim*2), int(dim), kernel_size=1, bias=bias)
        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks[0])])

        # Refinement
        self.refinement = nn.Sequential(*[TransformerBlock(dim=int(dim), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_refinement_blocks)])
        
        self.output = nn.Conv2d(int(dim), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        
        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)
        
        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)
        
        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)
        
        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        
        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        
        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        inp_dec_level1 = self.reduce_chan_level1(inp_dec_level1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        
        out_dec_level1 = self.refinement(out_dec_level1)
        out_img = self.output(out_dec_level1) + inp_img # Global residual learning
        
        return out_img

# ==========================================
# Dataset Collection & Loading
# ==========================================
def gather_dataset_pairs(directories):
    """Scans directories for matching cloud and label images."""
    pairs = []
    for d in directories:
        cloud_dir = os.path.join(d, 'cloud')
        label_dir = os.path.join(d, 'label')
        
        if not os.path.isdir(cloud_dir) or not os.path.isdir(label_dir):
            continue
            
        for fname in os.listdir(cloud_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                c_path = os.path.join(cloud_dir, fname)
                l_path = os.path.join(label_dir, fname)
                
                # Only add if the corresponding label exists
                if os.path.exists(l_path):
                    pairs.append((c_path, l_path, fname))
                    
    return pairs

class RICEDataset(Dataset):
    def __init__(self, image_pairs, crop_size=256, is_train=True):
        self.image_pairs = image_pairs
        self.is_train = is_train
        self.crop_size = crop_size

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, idx):
        cloudy_path, label_path, filename = self.image_pairs[idx]
        
        # Read and Convert RGB
        cloudy_img = Image.open(cloudy_path).convert('RGB')
        label_img = Image.open(label_path).convert('RGB')
        
        if self.is_train:
            # Random Crop
            i, j, h, w = torchvision.transforms.RandomCrop.get_params(cloudy_img, output_size=(self.crop_size, self.crop_size))
            cloudy_img = TF.crop(cloudy_img, i, j, h, w)
            label_img = TF.crop(label_img, i, j, h, w)
            
            # Random Horizontal Flip
            if random.random() > 0.5:
                cloudy_img = TF.hflip(cloudy_img)
                label_img = TF.hflip(label_img)
                
            # Random Vertical Flip
            if random.random() > 0.5:
                cloudy_img = TF.vflip(cloudy_img)
                label_img = TF.vflip(label_img)
                
            # Random 90-degree Rotation
            angles = [0, 90, 180, 270]
            angle = random.choice(angles)
            cloudy_img = TF.rotate(cloudy_img, angle)
            label_img = TF.rotate(label_img, angle)
        else:
            # Center crop for validation to ensure uniform sizes
            cloudy_img = TF.center_crop(cloudy_img, self.crop_size)
            label_img = TF.center_crop(label_img, self.crop_size)

        # Normalize to [0,1]
        cloudy_tensor = TF.to_tensor(cloudy_img)
        label_tensor = TF.to_tensor(label_img)
        
        return cloudy_tensor, label_tensor, filename

# ==========================================
# Training Routines
# ==========================================
def main():
    os.makedirs(Config.save_dir, exist_ok=True)
    os.makedirs(Config.sample_dir, exist_ok=True)
    
    # Dataset Preparation
    all_pairs = gather_dataset_pairs(Config.dataset_dirs)
    if len(all_pairs) == 0:
        raise ValueError(f"No image pairs found in directories: {Config.dataset_dirs}. Check your paths!")
        
    print(f"Found {len(all_pairs)} total valid image pairs across {Config.dataset_dirs}.")
    
    # Shuffle and Split
    random.seed(42) # For reproducible splits
    random.shuffle(all_pairs)
    
    val_size = int(len(all_pairs) * Config.val_split)
    train_pairs = all_pairs[val_size:]
    val_pairs = all_pairs[:val_size]
    
    print(f"Training set: {len(train_pairs)} pairs")
    print(f"Validation set: {len(val_pairs)} pairs")
    
    # Loaders
    train_dataset = RICEDataset(train_pairs, Config.crop_size, is_train=True)
    val_dataset = RICEDataset(val_pairs, Config.crop_size, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True, 
                              num_workers=Config.num_workers, pin_memory=Config.pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, 
                            num_workers=Config.num_workers, pin_memory=Config.pin_memory)

    # Model, Loss, Optimizer, Scheduler
    model = Restormer(
        inp_channels=Config.inp_channels,
        out_channels=Config.out_channels,
        dim=Config.dim,
        num_blocks=Config.num_blocks,
        num_refinement_blocks=Config.num_refinement_blocks,
        heads=Config.heads,
        ffn_expansion_factor=Config.ffn_expansion_factor,
        bias=Config.bias,
        LayerNorm_type=Config.LayerNorm_type
    ).to(Config.device)

    criterion = RestormerLoss().to(Config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.lr, weight_decay=Config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    start_epoch = 0
    best_psnr = 0.0

    # Resume Training
    latest_ckpt_path = os.path.join(Config.save_dir, "latest.pth")
    if os.path.exists(latest_ckpt_path):
        print(f"Resuming from checkpoint: {latest_ckpt_path}")
        checkpoint = torch.load(latest_ckpt_path, map_location=Config.device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr = checkpoint.get('best_psnr', 0.0)

    # Training Loop
    for epoch in range(start_epoch, Config.epochs):
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.epochs} [Train]")
        for cloudy, clear, _ in pbar:
            cloudy, clear = cloudy.to(Config.device), clear.to(Config.device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                pred = model(cloudy)
                loss = criterion(pred, clear)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            pbar.set_postfix({'Loss': f"{loss.item():.4f}"})
            
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_psnr = 0.0
        val_ssim = 0.0
        
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{Config.epochs} [Val]")
            for i, (cloudy, clear, filename) in enumerate(pbar_val):
                cloudy, clear = cloudy.to(Config.device), clear.to(Config.device)
                
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    pred = model(cloudy)
                    pred = torch.clamp(pred, 0, 1) # Clamp for metrics/saving
                    loss = criterion(pred, clear)
                    
                val_loss += loss.item()
                
                # Metrics
                psnr_val = calculate_psnr(pred, clear)
                ssim_val = calc_ssim(pred, clear).item()
                val_psnr += psnr_val
                val_ssim += ssim_val
                
                # Save visual sample for first batch
                if i == 0:
                    sample_grid = torch.cat((cloudy, pred, clear), dim=3) # Horizontally: Input, Pred, GT
                    save_image(sample_grid, os.path.join(Config.sample_dir, f"epoch_{epoch+1}_sample.png"))

        val_loss /= len(val_loader)
        val_psnr /= len(val_loader)
        val_ssim /= len(val_loader)
        
        scheduler.step()
        
        # Logging
        current_lr = scheduler.get_last_lr()[0]
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | PSNR: {val_psnr:.2f} | SSIM: {val_ssim:.4f} | LR: {current_lr:.2e}\n")
        
        # Checkpointing
        ckpt_state = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'best_psnr': max(best_psnr, val_psnr)
        }
        
        torch.save(ckpt_state, os.path.join(Config.save_dir, "latest.pth"))
        
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(ckpt_state, os.path.join(Config.save_dir, "best.pth"))
            print(f"New best model saved with PSNR: {best_psnr:.2f}")

if __name__ == '__main__':
    main()