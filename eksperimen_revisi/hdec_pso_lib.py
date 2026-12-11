"""
hdec_pso_lib.py
Pustaka eksperimen revisi: Hybrid Deep Embedded Clustering + Particle Swarm Optimization (HDEC-PSO)
untuk segmentasi wilayah berdasarkan dampak bencana hidrometeorologi Jawa Barat 2020-2025.

Metode yang dibandingkan (semua memakai data dan pra-pemrosesan yang sama):
  KM        : K-Means (k-means++, n_init=10) pada ruang fitur
  PSO-KM    : centroid dicari PSO pada ruang fitur (tanpa autoencoder)
  AE-KM     : K-Means pada ruang laten autoencoder (tanpa fine-tuning)
  DEC       : DEC standar (Xie dkk., 2016): inisialisasi K-Means, loss KL saja
  IDEC      : inisialisasi K-Means, loss hybrid MSE + gamma*KL (tanpa PSO)
  HDEC-PSO  : inisialisasi PSO, loss hybrid MSE + gamma*KL (usulan)
"""
import json, math, os, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

IMPACT_COLS = ['RUSAK BERAT', 'RUSAK SEDANG', 'RUSAK RINGAN', 'JIWA TERDAMPAK',
               'MENINGGAL DUNIA', 'ORANG HILANG / DALAM PENCARIAN', 'MENGUNGSI',
               'RUMAH IBADAH', 'FASILITAS PENDIDIKAN', 'LAHAN', 'TERENDAM',
               'FASILITAS KESEHATAN']
GEO_COLS = ['KELILING_KM', 'LUAS_KM2']
HAZARDS = {'banjir': 'Banjir', 'tanah_longsor': 'Tanah Longsor', 'cuaca_ekstrem': 'Cuaca Ekstrem'}

# Hyperparameter (dilaporkan di artikel)
CFG = dict(latent_dim=4, hidden=(16, 8), pre_epochs=200, pre_batch=8, lr=1e-3,
           ft_iters=200, update_interval=10, alpha=1.0, gamma=0.1,
           pso_particles=30, pso_iters=50, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5,
           pso_lambda=0.5)


# ----------------------------------------------------------------------------- data
def _kab_to_geo(name):
    return name.replace('KABUPATEN ', '').strip()


def _ring_metrics(ring, lat0):
    """Luas (km2) & keliling (km) cincin poligon lon/lat via proyeksi ekuirektangular lokal."""
    R = 6371.0088
    lon = np.radians(np.asarray([p[0] for p in ring]))
    lat = np.radians(np.asarray([p[1] for p in ring]))
    x = R * lon * math.cos(math.radians(lat0)); y = R * lat
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    per = np.sum(np.hypot(np.diff(x), np.diff(y)))
    return area, per


def geometry_table(geojson_path):
    g = json.load(open(geojson_path, encoding='utf-8'))
    rows = []
    for ft in g['features']:
        polys = ft['geometry']['coordinates'] if ft['geometry']['type'] == 'MultiPolygon' else [ft['geometry']['coordinates']]
        lats = [p[1] for poly in polys for p in poly[0]]
        lat0 = float(np.mean(lats))
        A = P = 0.0
        for poly in polys:
            a, p = _ring_metrics(poly[0], lat0); A += a; P += p
            for hole in poly[1:]:
                a, p = _ring_metrics(hole, lat0); A -= a; P += p
        rows.append(dict(KABKOT=ft['properties']['KABKOT'], LUAS_KM2=A, KELILING_KM=P))
    return pd.DataFrame(rows), g


def load_long(folder):
    """Semua rekaman tahunan per jenis bencana (27 x 6 x 3 = 486 baris)."""
    out = []
    for prefix, label in HAZARDS.items():
        for f in sorted(glob.glob(os.path.join(folder, f'{prefix}_20*.xlsx'))):
            year = int(f[-9:-5])
            d = pd.read_excel(f)  # satu sheet per file; nama sheet tidak dipakai
            for c in IMPACT_COLS:
                if c not in d.columns:
                    d[c] = 0
            d = d[['kabupaten_kota'] + IMPACT_COLS].copy()
            d['tahun'] = year; d['jenis_bencana'] = label
            out.append(d)
    df = pd.concat(out, ignore_index=True)
    df[IMPACT_COLS] = df[IMPACT_COLS].fillna(0)
    return df


def build_dataset(folder, geojson_path):
    long = load_long(folder)
    kab = long.groupby('kabupaten_kota')[IMPACT_COLS].sum().reset_index()
    geo, gj = geometry_table(geojson_path)
    kab['KABKOT'] = kab['kabupaten_kota'].map(_kab_to_geo)
    kab = kab.merge(geo, on='KABKOT', how='left')
    assert kab[GEO_COLS].notna().all().all(), 'Ada wilayah yang tidak cocok dengan GeoJSON'
    return long, kab, gj


def preprocess(df, cols, log=True):
    X = df[cols].to_numpy(dtype=float)
    if log:
        X = np.log1p(X)
    mn, mx = X.min(0), X.max(0)
    rng = np.where(mx - mn == 0, 1, mx - mn)
    return (X - mn) / rng


# ----------------------------------------------------------------------------- metrik
def internal_metrics(X, labels):
    k = len(np.unique(labels))
    if k < 2 or k >= len(X):
        return dict(sil=np.nan, dbi=np.nan, ch=np.nan)
    return dict(sil=silhouette_score(X, labels), dbi=davies_bouldin_score(X, labels),
                ch=calinski_harabasz_score(X, labels))


def mean_pairwise_ari(label_runs):
    n = len(label_runs); s = []
    for i in range(n):
        for j in range(i + 1, n):
            s.append(adjusted_rand_score(label_runs[i], label_runs[j]))
    return float(np.mean(s)), float(np.std(s))


# ----------------------------------------------------------------------------- PSO
def pso_centroids(Z, k, seed, cfg=CFG, return_curve=False):
    """Cari k centroid di ruang Z. Fitness F = DBI + lambda * SSE/SST (diminimalkan)."""
    rs = np.random.RandomState(seed)
    n, d = Z.shape
    lo, hi = Z.min(0), Z.max(0); span = np.where(hi - lo == 0, 1, hi - lo)
    vmax = 0.2 * span
    sst = ((Z - Z.mean(0)) ** 2).sum()

    def fitness(C):
        dist = ((Z[:, None, :] - C[None]) ** 2).sum(-1)
        lab = dist.argmin(1)
        if len(np.unique(lab)) < k:
            return 1e6, lab
        sse = dist[np.arange(n), lab].sum()
        return davies_bouldin_score(Z, lab) + cfg['pso_lambda'] * sse / sst, lab

    P = np.stack([Z[rs.choice(n, k, replace=False)] + rs.normal(0, 0.01, (k, d)) * span
                  for _ in range(cfg['pso_particles'])])
    V = np.zeros_like(P)
    pb = P.copy(); pbf = np.array([fitness(p)[0] for p in P])
    gi = pbf.argmin(); gb = pb[gi].copy(); gbf = pbf[gi]
    curve = [gbf]
    T = cfg['pso_iters']
    for t in range(T):
        w = cfg['w_max'] - (cfg['w_max'] - cfg['w_min']) * t / max(T - 1, 1)
        r1 = rs.rand(*P.shape); r2 = rs.rand(*P.shape)
        V = w * V + cfg['c1'] * r1 * (pb - P) + cfg['c2'] * r2 * (gb[None] - P)
        V = np.clip(V, -vmax, vmax)
        P = np.clip(P + V, lo, hi)
        for i in range(len(P)):
            f, _ = fitness(P[i])
            if f < pbf[i]:
                pbf[i] = f; pb[i] = P[i].copy()
                if f < gbf:
                    gbf = f; gb = P[i].copy()
        curve.append(gbf)
    lab = fitness(gb)[1]
    return (gb, lab, curve) if return_curve else (gb, lab)


# ----------------------------------------------------------------------------- AE & DEC
class AE(nn.Module):
    def __init__(self, d_in, cfg=CFG):
        super().__init__()
        h1, h2 = cfg['hidden']; z = cfg['latent_dim']
        self.enc = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, z))
        self.dec = nn.Sequential(nn.Linear(z, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d_in), nn.Sigmoid())

    def forward(self, x):
        z = self.enc(x); return z, self.dec(z)


def pretrain_ae(X, seed, cfg=CFG):
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    ae = AE(X.shape[1], cfg)
    opt = torch.optim.Adam(ae.parameters(), lr=cfg['lr'])
    g = torch.Generator().manual_seed(seed)
    for ep in range(cfg['pre_epochs']):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), cfg['pre_batch']):
            xb = Xt[perm[i:i + cfg['pre_batch']]]
            _, xr = ae(xb)
            loss = ((xr - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z, xr = ae(Xt)
        rec = float(((xr - Xt) ** 2).mean())
    return ae, z.numpy(), rec


def _soft_assign(z, mu, alpha):
    q = (1.0 + ((z.unsqueeze(1) - mu.unsqueeze(0)) ** 2).sum(2) / alpha) ** (-(alpha + 1) / 2)
    return q / q.sum(1, keepdim=True)


def _target(q):
    w = q ** 2 / q.sum(0)
    return (w.t() / w.sum(1)).t()


def finetune(ae_state, X, mu0, seed, hybrid=True, cfg=CFG):
    """DEC (hybrid=False, KL saja, hanya encoder) atau IDEC/HDEC (hybrid=True, MSE + gamma*KL)."""
    torch.manual_seed(seed)
    ae = AE(X.shape[1], cfg); ae.load_state_dict(ae_state)
    Xt = torch.tensor(X, dtype=torch.float32)
    mu = nn.Parameter(torch.tensor(mu0, dtype=torch.float32))
    params = list(ae.enc.parameters()) + [mu] + (list(ae.dec.parameters()) if hybrid else [])
    opt = torch.optim.Adam(params, lr=cfg['lr'])
    prev = None; P = None; iters = 0
    for it in range(cfg['ft_iters']):
        if it % cfg['update_interval'] == 0:
            with torch.no_grad():
                q = _soft_assign(ae.enc(Xt), mu, cfg['alpha'])
                P = _target(q); lab = q.argmax(1).numpy()
            if prev is not None and np.mean(lab != prev) == 0:
                break
            prev = lab
        z, xr = ae(Xt)
        q = _soft_assign(z, mu, cfg['alpha'])
        kl = (P * torch.log(P / q)).sum(1).mean()
        loss = ((xr - Xt) ** 2).mean() + cfg['gamma'] * kl if hybrid else kl
        opt.zero_grad(); loss.backward(); opt.step(); iters = it + 1
    with torch.no_grad():
        z = ae.enc(Xt); q = _soft_assign(z, mu, cfg['alpha'])
    return q.argmax(1).numpy(), z.numpy(), iters


# ----------------------------------------------------------------------------- satu run
def run_seed(X, k, seed, cfg=CFG, ae_cache=None):
    """Satu seed: AE dilatih ulang (kecuali di-cache) lalu semua metode dijalankan pada K yang sama."""
    torch.set_num_threads(1)
    out = {}
    km = KMeans(k, n_init=10, random_state=seed).fit(X)
    out['KM'] = dict(labels=km.labels_, Z=X)
    _, lab = pso_centroids(X, k, seed, cfg)
    out['PSO-KM'] = dict(labels=lab, Z=X)
    if ae_cache is None:
        ae, Z, rec = pretrain_ae(X, seed, cfg)
        state = {kk: v.clone() for kk, v in ae.state_dict().items()}
    else:
        state, Z, rec = ae_cache
    km_z = KMeans(k, n_init=20, random_state=seed).fit(Z)
    out['AE-KM'] = dict(labels=km_z.labels_, Z=Z)
    lab, Zf, it = finetune(state, X, km_z.cluster_centers_, seed, hybrid=False, cfg=cfg)
    out['DEC'] = dict(labels=lab, Z=Zf, iters=it)
    lab, Zf, it = finetune(state, X, km_z.cluster_centers_, seed, hybrid=True, cfg=cfg)
    out['IDEC'] = dict(labels=lab, Z=Zf, iters=it)
    mu_pso, _ = pso_centroids(Z, k, seed, cfg)
    lab, Zf, it = finetune(state, X, mu_pso, seed, hybrid=True, cfg=cfg)
    out['HDEC-PSO'] = dict(labels=lab, Z=Zf, iters=it)
    rows = []
    for m, r in out.items():
        common = internal_metrics(X, r['labels'])
        own = internal_metrics(r['Z'], r['labels'])
        rows.append(dict(seed=seed, k=k, method=m, n_clusters=len(np.unique(r['labels'])),
                         sil=common['sil'], dbi=common['dbi'], ch=common['ch'],
                         sil_own=own['sil'], dbi_own=own['dbi'], ae_rec=rec,
                         iters=r.get('iters', np.nan), labels=list(map(int, r['labels']))))
    return rows, (state, Z, rec)
