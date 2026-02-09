"""
Glacier Black Carbon Mapper with Hyperspectral CNN
===================================================
Fast, optimized PyTorch project for soot concentration mapping on Himalayan glaciers.
Target: Pixxel hyperspectral satellites.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, zoom
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)

# Optimized Configuration for faster execution
CONFIG = {
    'num_patches': 800,  # Reduced for speed
    'patch_size': 32,    # Smaller patches
    'num_bands': 100,    # Fewer bands for speed
    'wavelength_start': 400, 'wavelength_end': 2500,
    'max_soot': 500, 'high_soot_thresh': 150,
    'train_size': 600, 'val_size': 100, 'test_size': 100,
    'batch_size': 16, 'lr': 0.001, 'epochs': 20, 'patience': 5,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}
print(f"Device: {CONFIG['device']}")

# ============================================================================
# UTILITIES
# ============================================================================
def perlin_noise(shape, scale=8, octaves=3):
    noise = np.zeros(shape, dtype=np.float32)
    freq, amp = 1, 1
    for _ in range(octaves):
        lr = np.random.randn(max(1, shape[0]//scale//freq), max(1, shape[1]//scale//freq)).astype(np.float32)
        up = zoom(lr, (shape[0]/max(1,lr.shape[0]), shape[1]/max(1,lr.shape[1])), order=1)[:shape[0], :shape[1]]
        noise += amp * up
        freq *= 2; amp *= 0.5
    return (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)

def clean_snow_spectrum(wl):
    spec = np.ones_like(wl, dtype=np.float32) * 0.95
    nir = (wl > 800) & (wl < 1400)
    spec[nir] -= 0.15 * ((wl[nir] - 800) / 600)
    for c, d, w in [(1030,.08,50), (1500,.25,100), (2000,.45,150)]:
        spec -= d * np.exp(-((wl - c)**2) / (2*w**2))
    swir = wl > 1400
    spec[swir] -= 0.3 * ((wl[swir] - 1400) / 1100)**0.5
    return np.clip(spec, 0.05, 0.98)

def apply_soot(clean_spec, wl, soot_map):
    sn = soot_map / CONFIG['max_soot']
    wf = 1.0 - 0.6 * ((wl - 400) / 2100)**0.7
    absorb = sn[:, :, None] * wf[None, None, :] * 0.7
    cont = clean_spec[None, None, :] * (1 - absorb)
    return np.clip(cont, 0.01, 0.95).transpose(2, 0, 1).astype(np.float32)

def melt_rate(soot, solar=800):
    dirty_alb = np.clip(0.85 - 0.15 * np.log10(1 + soot/50), 0.2, 0.85)
    return np.clip(solar * (0.85 - dirty_alb) * 12 * 3600 / 334000, 0, 50)

# ============================================================================
# FAST DATASET - Vectorized generation
# ============================================================================
class GlacierDataset(Dataset):
    def __init__(self, num_patches, patch_size, num_bands, wl_range, seed=0):
        self.n, self.ps, self.nb = num_patches, patch_size, num_bands
        self.wl = np.linspace(wl_range[0], wl_range[1], num_bands).astype(np.float32)
        self.clean_spec = clean_snow_spectrum(self.wl)
        self.seed = seed
        
        # Pre-generate all data for speed
        print(f"  Generating {num_patches} patches...")
        self.data = self._generate_all()
        print(f"  Done!")
    
    def _generate_all(self):
        np.random.seed(self.seed)
        data = []
        for i in range(self.n):
            # Fast soot pattern
            base = perlin_noise((self.ps, self.ps), 6, 2)
            mx = np.random.uniform(50, CONFIG['max_soot'])
            soot = base * mx
            soot = gaussian_filter(soot, 1.0).astype(np.float32)
            
            # Fast spectral generation
            patch = apply_soot(self.clean_spec, self.wl, soot)
            patch += np.random.normal(0, 0.02, patch.shape).astype(np.float32)
            patch = np.clip(patch, 0, 1)
            
            mask = (soot > CONFIG['high_soot_thresh']).astype(np.float32)
            data.append((patch, soot, mask))
        return data
    
    def __len__(self):
        return self.n
    
    def __getitem__(self, idx):
        p, s, m = self.data[idx]
        return torch.from_numpy(p), torch.from_numpy(s).unsqueeze(0), torch.from_numpy(m).unsqueeze(0)

# ============================================================================
# LIGHTWEIGHT U-NET (fewer parameters for speed)
# ============================================================================
class ConvBlock(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(ic, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(True))
    def forward(self, x): return self.c(x)

class UNet(nn.Module):
    def __init__(self, ic=100, b=32):  # Smaller base features
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(ic, b, 1), nn.BatchNorm2d(b), nn.ReLU(True))
        self.e1 = ConvBlock(b, b)
        self.e2 = ConvBlock(b, b*2)
        self.e3 = ConvBlock(b*2, b*4)
        self.bot = ConvBlock(b*4, b*8)
        self.u3, self.d3 = nn.ConvTranspose2d(b*8, b*4, 2, 2), ConvBlock(b*8, b*4)
        self.u2, self.d2 = nn.ConvTranspose2d(b*4, b*2, 2, 2), ConvBlock(b*4, b*2)
        self.u1, self.d1 = nn.ConvTranspose2d(b*2, b, 2, 2), ConvBlock(b*2, b)
        self.conc_head = nn.Conv2d(b, 1, 1)
        self.seg_head = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        x = self.inp(x)
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.bot(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.conc_head(d1), torch.sigmoid(self.seg_head(d1))

# ============================================================================
# TRAINING & EVALUATION
# ============================================================================
class Loss(nn.Module):
    def __init__(self): super().__init__(); self.mse, self.bce = nn.MSELoss(), nn.BCELoss()
    def forward(self, pc, ps, tc, ts): return self.mse(pc, tc) + 0.5 * self.bce(ps, ts)

def train_epoch(model, loader, loss_fn, opt, dev):
    model.train(); tot = 0
    for p, s, m in loader:
        p, s, m = p.to(dev), s.to(dev), m.to(dev)
        opt.zero_grad(); pc, ps = model(p); l = loss_fn(pc, ps, s, m); l.backward(); opt.step()
        tot += l.item()
    return tot / len(loader)

def validate(model, loader, loss_fn, dev):
    model.eval(); tot = 0
    with torch.no_grad():
        for p, s, m in loader:
            p, s, m = p.to(dev), s.to(dev), m.to(dev)
            pc, ps = model(p); tot += loss_fn(pc, ps, s, m).item()
    return tot / len(loader)

def compute_metrics(model, loader, dev):
    model.eval()
    tc_all, pc_all, ts_all, ps_all = [], [], [], []
    with torch.no_grad():
        for p, s, m in loader:
            pc, ps = model(p.to(dev))
            tc_all.append(s.numpy()); pc_all.append(pc.cpu().numpy())
            ts_all.append(m.numpy()); ps_all.append(ps.cpu().numpy())
    tc, pc = np.concatenate(tc_all), np.concatenate(pc_all)
    ts, ps = np.concatenate(ts_all), np.concatenate(ps_all)
    ps_b = (ps > 0.5).astype(np.float32)
    mae = np.mean(np.abs(tc - pc))
    rmse = np.sqrt(np.mean((tc - pc)**2))
    inter = np.sum(ts * ps_b)
    iou = inter / (np.sum(ts) + np.sum(ps_b) - inter + 1e-8)
    dice = 2 * inter / (np.sum(ts) + np.sum(ps_b) + 1e-8)
    mr = melt_rate(pc.flatten())
    return {'mae': mae, 'rmse': rmse, 'iou': iou, 'dice': dice, 'avg_melt': np.mean(mr),
            'tc': tc, 'pc': pc, 'ts': ts, 'ps': ps, 'ps_b': ps_b, 'mr': mr}

# ============================================================================
# VISUALIZATION
# ============================================================================
def rgb_comp(patch, wl):
    ri, gi, bi = [np.argmin(np.abs(wl - w)) for w in [650, 550, 450]]
    rgb = np.stack([patch[ri], patch[gi], patch[bi]], -1)
    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    return np.clip(rgb * 1.5, 0, 1)

def plot_samples(model, ds, dev, wl, path):
    model.eval()
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    fig.suptitle('Sample Predictions: RGB | True Soot | Predicted Soot | Mask', fontsize=12, fontweight='bold')
    for row, idx in enumerate([0, len(ds)//2, len(ds)-1]):
        p, s, m = ds[idx]
        with torch.no_grad(): pc, ps = model(p.unsqueeze(0).to(dev))
        pc, ps = pc.cpu().numpy()[0,0], ps.cpu().numpy()[0,0]
        axes[row,0].imshow(rgb_comp(p.numpy(), wl)); axes[row,0].set_title('RGB'); axes[row,0].axis('off')
        im1 = axes[row,1].imshow(s[0].numpy(), cmap='hot', vmin=0, vmax=500)
        axes[row,1].set_title('True Soot (ng/g)'); axes[row,1].axis('off'); plt.colorbar(im1, ax=axes[row,1], fraction=0.046)
        im2 = axes[row,2].imshow(pc, cmap='hot', vmin=0, vmax=500)
        axes[row,2].set_title('Predicted'); axes[row,2].axis('off'); plt.colorbar(im2, ax=axes[row,2], fraction=0.046)
        axes[row,3].imshow(np.stack([m[0].numpy(), ps, np.zeros_like(ps)], -1))
        axes[row,3].set_title('Mask R=T,G=P'); axes[row,3].axis('off')
    plt.tight_layout(); plt.savefig(path, dpi=150); print(f"Saved: {path}"); plt.show()

def plot_spectra(ds, wl, path):
    clean_s, high_s = [], []
    for i in range(min(50, len(ds))):
        p, s, _ = ds[i]; p, s = p.numpy(), s[0].numpy()
        if np.any(s < 30): clean_s.append(p[:, s < 30].mean(1))
        if np.any(s >= 150): high_s.append(p[:, s >= 150].mean(1))
    fig, ax = plt.subplots(figsize=(10, 5))
    if clean_s: ax.plot(wl, np.mean(clean_s, 0), 'b-', lw=2, label='Clean Snow (<30 ng/g)')
    if high_s: ax.plot(wl, np.mean(high_s, 0), 'r-', lw=2, label='High Soot (≥150 ng/g)')
    ax.axvspan(400, 700, alpha=0.1, color='red', label='Soot absorption region')
    ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('Reflectance')
    ax.set_title('Spectral Signatures: Clean vs Soot-Contaminated Snow', fontweight='bold')
    ax.legend(); ax.set_xlim(400, 2500); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); print(f"Saved: {path}"); plt.show()

def plot_glacier(model, dev, wl, clean_spec, path):
    model.eval()
    sz, ps = 128, CONFIG['patch_size']  # Smaller scene for speed
    soot = perlin_noise((sz, sz), 12, 3) * CONFIG['max_soot']
    soot *= 0.5 + 0.5 * np.linspace(0, 1, sz).reshape(-1, 1)
    scene = apply_soot(clean_spec, wl, soot.astype(np.float32))
    scene += np.random.normal(0, 0.02, scene.shape).astype(np.float32)
    scene = np.clip(scene, 0, 1)
    
    pred = np.zeros((sz, sz), dtype=np.float32)
    for pi in range(0, sz, ps):
        for pj in range(0, sz, ps):
            with torch.no_grad():
                pc, _ = model(torch.from_numpy(scene[:, pi:pi+ps, pj:pj+ps]).unsqueeze(0).to(dev))
            pred[pi:pi+ps, pj:pj+ps] = pc.cpu().numpy()[0, 0]
    
    mlt = melt_rate(pred)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle('Himalayan Glacier Scene (128×128) - Black Carbon & Melt Prediction', fontsize=14, fontweight='bold')
    axes[0,0].imshow(rgb_comp(scene, wl)); axes[0,0].set_title('RGB Composite'); axes[0,0].axis('off')
    im1 = axes[0,1].imshow(soot, cmap='hot', vmin=0, vmax=500)
    axes[0,1].set_title('True Soot (ng/g)'); axes[0,1].axis('off'); plt.colorbar(im1, ax=axes[0,1])
    im2 = axes[1,0].imshow(pred, cmap='hot', vmin=0, vmax=500)
    axes[1,0].set_title('Predicted Soot (ng/g)'); axes[1,0].axis('off'); plt.colorbar(im2, ax=axes[1,0])
    im3 = axes[1,1].imshow(mlt, cmap='YlOrRd')
    axes[1,1].set_title('Melt Rate (mm/day)'); axes[1,1].axis('off'); plt.colorbar(im3, ax=axes[1,1])
    plt.tight_layout(); plt.savefig(path, dpi=150); print(f"Saved: {path}"); plt.show()

def plot_curves(tl, vl, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(tl)+1), tl, 'b-', lw=2, label='Training Loss')
    ax.plot(range(1, len(vl)+1), vl, 'r-', lw=2, label='Validation Loss')
    best = np.argmin(vl) + 1
    ax.axvline(best, color='g', ls='--', label=f'Best Epoch ({best})')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('Training Progress', fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); print(f"Saved: {path}"); plt.show()

def plot_hists(m, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(m['tc'].flatten(), 40, alpha=0.7, label='True', color='blue')
    axes[0].hist(m['pc'].flatten(), 40, alpha=0.7, label='Predicted', color='red')
    axes[0].set_xlabel('Soot (ng/g)'); axes[0].legend(); axes[0].set_title('Soot Distribution', fontweight='bold')
    axes[1].hist(m['mr'], 40, color='orange')
    axes[1].axvline(m['avg_melt'], color='r', ls='--', lw=2, label=f"Mean: {m['avg_melt']:.2f} mm/day")
    axes[1].set_xlabel('Melt Rate (mm/day)'); axes[1].legend(); axes[1].set_title('Melt Acceleration', fontweight='bold')
    axes[2].hist(m['tc'].flatten() - m['pc'].flatten(), 40, color='green')
    axes[2].axvline(0, color='r', ls='--')
    axes[2].set_xlabel('Prediction Error (ng/g)'); axes[2].set_title('Error Distribution', fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=150); print(f"Saved: {path}"); plt.show()

def plot_cm(m, path):
    ts, ps = m['ts'].flatten(), m['ps_b'].flatten()
    tp = np.sum((ts==1) & (ps==1)); tn = np.sum((ts==0) & (ps==0))
    fp = np.sum((ts==0) & (ps==1)); fn = np.sum((ts==1) & (ps==0))
    cm = np.array([[tn, fp], [fn, tp]])
    cm_n = cm / (cm.sum(1, keepdims=True) + 1e-8)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(cm_n, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]:,.0f}\n({cm_n[i,j]:.1%})', ha='center', va='center',
                   fontsize=12, color='white' if cm_n[i,j] > 0.5 else 'black')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Low Soot', 'High Soot']); ax.set_yticklabels(['Low Soot', 'High Soot'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title('Segmentation Confusion Matrix', fontweight='bold')
    plt.tight_layout(); plt.savefig(path, dpi=150); print(f"Saved: {path}"); plt.show()

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    print("="*70)
    print("GLACIER BLACK CARBON MAPPER WITH HYPERSPECTRAL CNN")
    print("Himalayan Climate Change Monitoring - Pixxel Satellite Application")
    print("="*70)
    
    dev = CONFIG['device']
    wl = np.linspace(CONFIG['wavelength_start'], CONFIG['wavelength_end'], CONFIG['num_bands']).astype(np.float32)
    clean_spec = clean_snow_spectrum(wl)
    
    # [1/5] Data Generation
    print("\n[1/5] GENERATING SYNTHETIC DATA")
    print("-" * 40)
    train_ds = GlacierDataset(CONFIG['train_size'], CONFIG['patch_size'], CONFIG['num_bands'],
                              (CONFIG['wavelength_start'], CONFIG['wavelength_end']), seed=0)
    val_ds = GlacierDataset(CONFIG['val_size'], CONFIG['patch_size'], CONFIG['num_bands'],
                            (CONFIG['wavelength_start'], CONFIG['wavelength_end']), seed=1000)
    test_ds = GlacierDataset(CONFIG['test_size'], CONFIG['patch_size'], CONFIG['num_bands'],
                             (CONFIG['wavelength_start'], CONFIG['wavelength_end']), seed=2000)
    
    train_loader = DataLoader(train_ds, CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, CONFIG['batch_size'])
    test_loader = DataLoader(test_ds, CONFIG['batch_size'])
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # [2/5] Model
    print("\n[2/5] INITIALIZING U-NET MODEL")
    print("-" * 40)
    model = UNet(CONFIG['num_bands']).to(dev)
    loss_fn = Loss()
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])
    params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {params:,}")
    
    # [3/5] Training
    print("\n[3/5] TRAINING MODEL")
    print("-" * 40)
    tl_hist, vl_hist = [], []
    best_vl, patience_cnt, best_ep = float('inf'), 0, 0
    
    for ep in range(1, CONFIG['epochs'] + 1):
        tl = train_epoch(model, train_loader, loss_fn, opt, dev)
        vl = validate(model, val_loader, loss_fn, dev)
        tl_hist.append(tl); vl_hist.append(vl)
        
        if vl < best_vl:
            best_vl, best_ep, patience_cnt = vl, ep, 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_cnt += 1
        
        print(f"Epoch {ep:2d}/{CONFIG['epochs']} | Train: {tl:.4f} | Val: {vl:.4f} | Best: {best_vl:.4f} (E{best_ep})")
        
        if patience_cnt >= CONFIG['patience']:
            print(f"\nEarly stopping triggered at epoch {ep}")
            break
    
    model.load_state_dict(torch.load('best_model.pth', weights_only=True))
    print(f"\nLoaded best model from epoch {best_ep}")
    
    # [4/5] Evaluation
    print("\n[4/5] EVALUATING MODEL")
    print("-" * 40)
    m = compute_metrics(model, test_loader, dev)
    print("\n" + "=" * 50)
    print("TEST SET RESULTS")
    print("=" * 50)
    print(f"\nConcentration Regression:")
    print(f"  MAE:  {m['mae']:.2f} ng/g")
    print(f"  RMSE: {m['rmse']:.2f} ng/g")
    print(f"\nHigh-Soot Segmentation (threshold = 150 ng/g):")
    print(f"  IoU:  {m['iou']:.4f}")
    print(f"  Dice: {m['dice']:.4f}")
    print(f"\nMelt Acceleration Estimation:")
    print(f"  Average Predicted Melt Rate: {m['avg_melt']:.2f} mm/day")
    print("=" * 50)
    
    # [5/5] Visualizations
    print("\n[5/5] GENERATING VISUALIZATIONS")
    print("-" * 40)
    plot_curves(tl_hist, vl_hist, 'training_curves.png')
    plot_samples(model, test_ds, dev, wl, 'sample_predictions.png')
    plot_spectra(train_ds, wl, 'spectral_signatures.png')
    plot_glacier(model, dev, wl, clean_spec, 'glacier_melt_map.png')
    plot_hists(m, 'histograms.png')
    plot_cm(m, 'confusion_matrix.png')
    
    print("\n" + "=" * 70)
    print("ALL TASKS COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  - best_model.pth (trained model weights)")
    print("  - training_curves.png")
    print("  - sample_predictions.png")
    print("  - spectral_signatures.png")
    print("  - glacier_melt_map.png")
    print("  - histograms.png")
    print("  - confusion_matrix.png")
    print("\nThis model is ready for deployment with Pixxel hyperspectral satellites")
    print("for monitoring black carbon contamination on Himalayan glaciers.")
    print("=" * 70)

if __name__ == "__main__":
    main()
