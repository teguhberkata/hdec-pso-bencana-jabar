"""analisis_revisi_R1.py
Analisis tambahan untuk revisi naskah (tanggapan reviewer), dihitung dari keluaran eksperimen
yang sudah ada di folder hasil/ tanpa melatih ulang model. Hasil disimpan ke hasil_revisi_R1/.

  1. Uji Wilcoxon berpasangan (per seed) HDEC-PSO vs IDEC/KM/DEC, koreksi Holm & Bonferroni
     per keluarga K = 2-6, ukuran efek korelasi rank-biserial.
  2. Pengaruh fitur: korelasi Spearman indikator absolut dengan luas, rasio F per fitur
     terhadap label konsensus, ablasi satu fitur (K-Means), dan K-Means pada dampak per km2.
  3. Stabilitas: ARI rata-rata antar 435 pasangan run, ARI ke konsensus, % pasangan pasti.

Pemakaian: python3 analisis_revisi_R1.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'hasil')
OUT = os.path.join(HERE, 'hasil_revisi_R1')
os.makedirs(OUT, exist_ok=True)
CFGS = ['F14_log', 'F14_raw', 'F12_log', 'F12_raw', 'P486_log']

# ------------------------------------------------------------------ 1. Wilcoxon + koreksi
met = pd.concat([pd.read_csv(os.path.join(SRC, f'metrik_{c}.csv')) for c in CFGS], ignore_index=True)

def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

rows = []
for c in CFGS:
    for vs in ['IDEC', 'KM', 'DEC']:
        for metric in ['sil', 'dbi', 'ch', 'sil_own', 'dbi_own']:
            if vs == 'KM' and metric in ('sil_own', 'dbi_own'):
                continue
            for k in range(2, 7):
                d = met[(met.config == c) & (met.k == k)].pivot(index='seed', columns='method', values=metric)
                a, b = d['HDEC-PSO'], d[vs]
                diff = (a - b).dropna()
                nz = diff[diff != 0]; rk = nz.abs().rank()
                wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
                rows.append(dict(config=c, vs=vs, metric=metric, k=k, n=len(diff),
                                 mean_hdec=a.mean(), mean_base=b.mean(), median_diff=diff.median(),
                                 p_raw=wilcoxon(a, b).pvalue,
                                 r_rb=(wp - wm) / (wp + wm) if (wp + wm) > 0 else 0.0))
W = pd.DataFrame(rows)
g = W.groupby(['config', 'vs', 'metric']).p_raw
W['p_holm'] = g.transform(holm)
W['p_bonf'] = (W.p_raw * g.transform('size')).clip(upper=1)
W.to_csv(os.path.join(OUT, 'wilcoxon_koreksi.csv'), index=False)

w = W[(W.config == 'F14_log') & (W.vs == 'IDEC')]
tw = w[w.metric == 'dbi'][['k', 'mean_hdec', 'mean_base', 'p_raw', 'p_holm', 'p_bonf', 'r_rb']].merge(
    w[w.metric == 'sil'][['k', 'mean_hdec', 'mean_base', 'p_raw', 'p_holm', 'r_rb']], on='k', suffixes=('_dbi', '_sil'))
tw.to_csv(os.path.join(OUT, 'T_wilcoxon_per_K.csv'), index=False)

R = pd.read_csv(os.path.join(SRC, 'ringkasan_metrik.csv'))
rows = []
for c in CFGS:
    r3 = R[(R.config == c) & (R.k == 3)].set_index('method')
    ws = W[(W.config == c) & (W.vs == 'IDEC') & (W.k == 3)].set_index('metric')
    rows.append(dict(config=c, n_seed=int(r3.loc['KM', 'n']), sil_KM=r3.loc['KM', 'sil'], sil_IDEC=r3.loc['IDEC', 'sil'],
                     sil_HDEC=r3.loc['HDEC-PSO', 'sil'], p_sil=ws.loc['sil', 'p_raw'], pH_sil=ws.loc['sil', 'p_holm'],
                     dbi_IDEC=r3.loc['IDEC', 'dbi'], dbi_HDEC=r3.loc['HDEC-PSO', 'dbi'], p_dbi=ws.loc['dbi', 'p_raw'],
                     pH_dbi=ws.loc['dbi', 'p_holm'], ari_KM=r3.loc['KM', 'ari'], ari_IDEC=r3.loc['IDEC', 'ari'],
                     ari_HDEC=r3.loc['HDEC-PSO', 'ari']))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'T_ketahanan.csv'), index=False)

# ------------------------------------------------------------------ 2. Pengaruh fitur
D = pd.read_csv(os.path.join(SRC, 'data_kabkota_dan_klaster.csv'))
IMP = ['RUSAK BERAT', 'RUSAK SEDANG', 'RUSAK RINGAN', 'JIWA TERDAMPAK', 'MENINGGAL DUNIA',
       'ORANG HILANG / DALAM PENCARIAN', 'MENGUNGSI', 'RUMAH IBADAH', 'FASILITAS PENDIDIKAN', 'LAHAN',
       'TERENDAM', 'FASILITAS KESEHATAN']
GEO = ['KELILING_KM', 'LUAS_KM2']
code = {c: f'X{i + 1}' for i, c in enumerate(IMP)}; code.update({'KELILING_KM': 'X13', 'LUAS_KM2': 'X14'})

def prep(M):
    M = np.log1p(M); mn, mx = M.min(0), M.max(0)
    return (M - mn) / np.where(mx - mn == 0, 1, mx - mn)

X14 = prep(D[IMP + GEO].to_numpy(float))
lab = D['klaster_HDEC'].to_numpy()          # partisi konsensus HDEC-PSO (= K-Means)
names = {0: 'Rendah', 1: 'Sedang', 2: 'Tinggi'}

cor = pd.DataFrame([dict(fitur=code[c], nama=c, rho_luas=spearmanr(D[c], D.LUAS_KM2)[0],
                         p_luas=spearmanr(D[c], D.LUAS_KM2)[1], rho_keliling=spearmanr(D[c], D.KELILING_KM)[0])
                    for c in IMP])
cor.to_csv(os.path.join(OUT, 'korelasi_luas_indikator.csv'), index=False)

def fratio(x, y):
    grp = [x[y == k] for k in np.unique(y)]; gm = x.mean()
    bss = sum(len(v) * (v.mean() - gm) ** 2 for v in grp); wss = sum(((v - v.mean()) ** 2).sum() for v in grp)
    K, n = len(grp), len(x)
    return (bss / (K - 1)) / (wss / (n - K)), bss / (bss + wss)

fr = pd.DataFrame([dict(fitur=code[c], nama=c, F=fratio(X14[:, j], lab)[0], eta2=fratio(X14[:, j], lab)[1])
                   for j, c in enumerate(IMP + GEO)]).sort_values('F', ascending=False)
fr.to_csv(os.path.join(OUT, 'rasio_F_fitur.csv'), index=False)

def km(X, seed=0, n_init=50):
    return KMeans(3, n_init=n_init, random_state=seed).fit_predict(X)

loo = [dict(fitur_dihapus=code[c], ARI=ARI(km(np.delete(X14, j, axis=1)), lab)) for j, c in enumerate(IMP + GEO)]
loo.append(dict(fitur_dihapus='X13+X14', ARI=ARI(km(X14[:, :12]), lab)))
loo = pd.DataFrame(loo); loo.to_csv(os.path.join(OUT, 'ablasi_satu_fitur.csv'), index=False)

Xd = prep(D[IMP].to_numpy(float) / D[['LUAS_KM2']].to_numpy(float))   # dampak per km2
lab_d = km(Xd)
order = pd.Series(Xd.mean(1)).groupby(lab_d).mean().sort_values().index
mapd = {k: ['Rendah', 'Sedang', 'Tinggi'][i] for i, k in enumerate(order)}
D['klaster_utama'] = [names[v] for v in lab]
D['klaster_densitas'] = [mapd[v] for v in lab_d]
D[['kabupaten_kota', 'LUAS_KM2', 'klaster_utama', 'klaster_densitas']].to_csv(
    os.path.join(OUT, 'klaster_densitas_per_km2.csv'), index=False)
print('ARI dampak per km2 vs partisi utama:', round(ARI(lab_d, lab), 3),
      '| Silhouette:', round(silhouette_score(Xd, lab_d), 3))

D.groupby('klaster_utama')[IMP + GEO].mean().round(2).to_csv(os.path.join(OUT, 'profil_klaster_lengkap.csv'))
P = D.groupby('klaster_utama')[IMP + GEO].agg(['mean', 'median'])
P.columns = [f'{a}|{b}' for a, b in P.columns]; P.to_csv(os.path.join(OUT, 'T_profil_mean_median.csv'))
FI = cor[['fitur', 'nama', 'rho_luas', 'p_luas']].merge(fr[['fitur', 'F', 'eta2']], on='fitur', how='outer') \
    .merge(loo.rename(columns={'fitur_dihapus': 'fitur'}), on='fitur', how='outer')
FI.to_csv(os.path.join(OUT, 'T_pengaruh_fitur.csv'), index=False)

# ------------------------------------------------------------------ 3. Stabilitas & konsensus
L = pd.read_json(os.path.join(SRC, 'label_F14_log.json'))

def consensus(runs, k):
    co = np.mean([(r[:, None] == r[None, :]) for r in np.array(runs)], axis=0)
    Z = linkage(squareform(1 - co, checks=False), 'average')
    return fcluster(Z, k, 'maxclust') - 1, co

rows = []
iu = np.triu_indices(27, 1)
for k in range(2, 7):
    for m in ['KM', 'PSO-KM', 'AE-KM', 'DEC', 'IDEC', 'HDEC-PSO']:
        runs = L[(L.k == k) & (L.method == m)].sort_values('seed').labels.tolist()
        pa = [ARI(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
        cons, co = consensus(runs, k)
        rows.append(dict(k=k, method=m, n_runs=len(runs), n_pairs=len(pa), ari_mean=np.mean(pa), ari_sd=np.std(pa),
                         ari_ke_konsensus=np.mean([ARI(r, cons) for r in runs]),
                         pct_run_sama_konsensus=100 * np.mean([ARI(r, cons) == 1 for r in runs]),
                         pct_pasangan_pasti=100 * np.mean((co[iu] == 0) | (co[iu] == 1))))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'stabilitas_konsensus.csv'), index=False)
print('Selesai. Keluaran di', OUT)
