"""Merangkum hasil eksperimen menjadi tabel & gambar untuk artikel (folder hasil/)."""
import sys, os, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Patch, FancyBboxPatch
from scipy.stats import wilcoxon
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdec_pso_lib as L

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'hasil')
ORDER = ['KM', 'PSO-KM', 'AE-KM', 'DEC', 'IDEC', 'HDEC-PSO']
MAIN = 'F14_log'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9})

met = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'metrik_*.csv'))])
lab = pd.concat([pd.read_json(f) for f in glob.glob(os.path.join(OUT, 'label_*.json'))])
long, kab, gj = L.build_dataset(BASE, os.path.join(BASE, 'Jabar_GeoJSON_Files', 'Jabar_By_Kab.geojson'))
R = {}

# ---- Tabel ringkasan dampak per jenis bencana
t1 = long.groupby('jenis_bencana')[['JIWA TERDAMPAK', 'MENINGGAL DUNIA', 'RUSAK BERAT', 'RUSAK SEDANG', 'RUSAK RINGAN', 'TERENDAM']].sum()
t1.loc['Total'] = t1.sum(); t1.to_csv(os.path.join(OUT, 'tabel_dampak.csv'))
R['n_long'] = len(long); R['skew'] = {c: float(pd.Series(kab[c]).skew()) for c in L.IMPACT_COLS}

# ---- Ringkasan metrik (mean, std) per config, k, method
agg = met.groupby(['config', 'k', 'method']).agg(sil=('sil', 'mean'), sil_sd=('sil', 'std'), dbi=('dbi', 'mean'), dbi_sd=('dbi', 'std'),
                                                 ch=('ch', 'mean'), sil_own=('sil_own', 'mean'), dbi_own=('dbi_own', 'mean'),
                                                 iters=('iters', 'mean'), n=('seed', 'count')).reset_index()
ari = []
for (c, k, m), g in lab.groupby(['config', 'k', 'method']):
    a, s = L.mean_pairwise_ari([np.array(x) for x in g['labels']])
    ari.append(dict(config=c, k=k, method=m, ari=a, ari_sd=s))
agg = agg.merge(pd.DataFrame(ari), on=['config', 'k', 'method'])
agg.to_csv(os.path.join(OUT, 'ringkasan_metrik.csv'), index=False)

# ---- Pemilihan K yang netral-metode: K-Means pada ruang fitur (konfigurasi utama)
X = L.preprocess(kab, L.IMPACT_COLS + L.GEO_COLS, True)
ksel = []
for k in range(2, 7):
    km = KMeans(k, n_init=50, random_state=0).fit(X)
    m_ = L.internal_metrics(X, km.labels_); m_.update(k=k, inertia=km.inertia_); ksel.append(m_)
ksel = pd.DataFrame(ksel); ksel.to_csv(os.path.join(OUT, 'pemilihan_k.csv'), index=False)

# ---- Uji Wilcoxon HDEC-PSO vs pembanding (konfigurasi utama & N=486)
wil = []
for c in [MAIN, 'P486_log', 'F14_raw', 'F12_log']:
    for k in sorted(met.k.unique()):
        p = met[(met.config == c) & (met.k == k)].pivot(index='seed', columns='method')
        for b in ['KM', 'DEC', 'IDEC']:
            for mt in ['sil', 'dbi', 'sil_own', 'dbi_own']:
                a_, b_ = p[mt]['HDEC-PSO'], p[mt][b]
                pv = wilcoxon(a_, b_).pvalue if (a_ - b_).abs().sum() > 0 else 1.0
                wil.append(dict(config=c, k=k, vs=b, metric=mt, hdec=a_.mean(), base=b_.mean(), p=pv))
pd.DataFrame(wil).to_csv(os.path.join(OUT, 'uji_wilcoxon.csv'), index=False)


# ---- Label konsensus (matriks ko-asosiasi 30 run -> average linkage)
def consensus(runs, k):
    runs = [np.array(r) for r in runs]; n = len(runs[0])
    C = np.zeros((n, n))
    for r in runs:
        C += (r[:, None] == r[None, :])
    C /= len(runs)
    D = 1 - C; np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), 'average'), k, 'maxclust') - 1, C


K_FINAL = 3
cons = {}
for m in ['KM', 'HDEC-PSO', 'IDEC']:
    runs = lab[(lab.config == MAIN) & (lab.k == K_FINAL) & (lab.method == m)]['labels'].tolist()
    cons[m], Cm = consensus(runs, K_FINAL)
    # urutkan klaster menurut tingkat dampak (rata-rata skor fitur dampak ternormalisasi)
    sev = pd.Series(X[:, :12].mean(1)).groupby(cons[m]).mean().sort_values()
    remap = {old: new for new, old in enumerate(sev.index)}
    cons[m] = np.array([remap[v] for v in cons[m]])
    # proporsi pasangan wilayah yang selalu bersama/terpisah (keteguhan konsensus)
    R[f'coassoc_certain_{m}'] = float(((Cm == 1) | (Cm == 0))[np.triu_indices(len(Cm), 1)].mean())
R['ari_cons_KM_HDEC'] = adjusted_rand_score(cons['KM'], cons['HDEC-PSO'])
R['ari_cons_IDEC_HDEC'] = adjusted_rand_score(cons['IDEC'], cons['HDEC-PSO'])
# ablasi fitur geometri: konsensus HDEC-PSO F14 vs F12
runs12 = lab[(lab.config == 'F12_log') & (lab.k == K_FINAL) & (lab.method == 'HDEC-PSO')]['labels'].tolist()
c12, _ = consensus(runs12, K_FINAL)
R['ari_HDEC_F14_vs_F12'] = adjusted_rand_score(cons['HDEC-PSO'], c12)
runs12k = lab[(lab.config == 'F12_log') & (lab.k == K_FINAL) & (lab.method == 'KM')]['labels'].tolist()
c12k, _ = consensus(runs12k, K_FINAL)
R['ari_KM_F14_vs_F12'] = adjusted_rand_score(cons['KM'], c12k)
kab['klaster_HDEC'] = cons['HDEC-PSO']; kab['klaster_KM'] = cons['KM']; kab['klaster_HDEC_F12'] = c12
names = {0: 'Dampak Rendah', 1: 'Dampak Sedang', 2: 'Dampak Tinggi'}
prof = kab.groupby('klaster_HDEC').agg(n=('kabupaten_kota', 'count'), jiwa=('JIWA TERDAMPAK', 'mean'), md=('MENINGGAL DUNIA', 'mean'),
                                     rb=('RUSAK BERAT', 'mean'), terendam=('TERENDAM', 'mean'), luas=('LUAS_KM2', 'mean'),
                                     anggota=('kabupaten_kota', lambda s: ', '.join(sorted(s))))
prof.to_csv(os.path.join(OUT, 'profil_klaster_HDEC.csv'))
profk = kab.groupby('klaster_KM').agg(n=('kabupaten_kota', 'count'), jiwa=('JIWA TERDAMPAK', 'mean'), md=('MENINGGAL DUNIA', 'mean'),
                                    rb=('RUSAK BERAT', 'mean'), anggota=('kabupaten_kota', lambda s: ', '.join(sorted(s))))
profk.to_csv(os.path.join(OUT, 'profil_klaster_KM.csv'))
kab.drop(columns=[]).to_csv(os.path.join(OUT, 'data_kabkota_dan_klaster.csv'), index=False)
diff = kab[kab.klaster_HDEC != kab.klaster_KM][['kabupaten_kota', 'klaster_KM', 'klaster_HDEC']]
diff.to_csv(os.path.join(OUT, 'beda_KM_vs_HDEC.csv'), index=False)

# ---- Kurva konvergensi PSO (satu seed, ruang laten)
ae, Z, rec = L.pretrain_ae(X, 1000)
_, _, curve = L.pso_centroids(Z, K_FINAL, 1000, return_curve=True)
R['pso_curve_first_last'] = [float(curve[0]), float(curve[-1])]

json.dump(R, open(os.path.join(OUT, 'ringkasan_angka.json'), 'w'), indent=2, default=float)

# ============================ GAMBAR ============================
# Gambar 1: diagram alir
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.axis('off'); ax.set_xlim(0, 3); ax.set_ylim(0, 2)
boxes = [("1. Konsolidasi data\n18 berkas (3 bencana x 6 tahun)\n+ GeoJSON 27 kab/kota", 0.5, 1.5),
         ("2. Pra-pemrosesan\n12 indikator dampak + 2 fitur\ngeometri, log(1+x), Min-Max", 1.5, 1.5),
         ("3. Pre-training Autoencoder\n14-16-8-4-8-16-14\nloss MSE, 200 epoch", 2.5, 1.5),
         ("4. Inisialisasi centroid PSO\n30 partikel, 50 iterasi\nF = DBI + lambda*SSE/SST", 2.5, 0.5),
         ("5. Fine-tuning hybrid\nL = MSE + gamma*KL(P||Q)\nStudent-t, alpha = 1", 1.5, 0.5),
         ("6. Evaluasi & pemetaan\n6 metode, K = 2-6, 30 seed\nSil, DBI, CH, ARI, Wilcoxon, GIS", 0.5, 0.5)]
for t, x, y in boxes:
    ax.add_patch(FancyBboxPatch((x - 0.44, y - 0.32), 0.88, 0.64, boxstyle='round,pad=0.02', fc='#EEF2F7', ec='#33475B', lw=0.9))
    ax.text(x, y, t, ha='center', va='center', fontsize=7.6)
for (x0, y0), (x1, y1) in [((0.94, 1.5), (1.06, 1.5)), ((1.94, 1.5), (2.06, 1.5)), ((2.5, 1.18), (2.5, 0.82)),
                           ((2.06, 0.5), (1.94, 0.5)), ((1.06, 0.5), (0.94, 0.5))]:
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='#33475B', lw=1.1))
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'gambar1_diagram_alir.png'), dpi=300); plt.close(fig)

# Gambar 2: Silhouette & DBI per K, ruang bersama vs ruang sendiri (konfigurasi utama)
a = agg[agg.config == MAIN]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
mk = {'KM': 'o-', 'PSO-KM': 's--', 'AE-KM': '^:', 'DEC': 'v-', 'IDEC': 'D-', 'HDEC-PSO': '*-'}
col = {'KM': '#1f4e79', 'PSO-KM': '#6baed6', 'AE-KM': '#bdbdbd', 'DEC': '#fd8d3c', 'IDEC': '#a63603', 'HDEC-PSO': '#d62728'}
for m in ORDER:
    s = a[a.method == m].sort_values('k')
    axs[0].plot(s.k, s.sil, mk[m], color=col[m], label=m, ms=4, lw=1)
    axs[1].plot(s.k, s.dbi, mk[m], color=col[m], ms=4, lw=1)
    axs[2].plot(s.k, s.sil_own, mk[m], color=col[m], ms=4, lw=1)
for ax_, t in zip(axs, ['(a) Silhouette, ruang fitur bersama', '(b) DBI, ruang fitur bersama', '(c) Silhouette, ruang masing-masing']):
    ax_.set_title(t, fontsize=8); ax_.set_xlabel('K'); ax_.set_xticks(range(2, 7)); ax_.grid(alpha=.3)
axs[0].legend(fontsize=6.5, ncol=2, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'gambar2_metrik_per_k.png'), dpi=300); plt.close(fig)

# Gambar 3: peta konsensus HDEC-PSO vs K-Means
pal = {0: '#ffffb2', 1: '#fd8d3c', 2: '#bd0026'}
geomap = dict(zip(kab['KABKOT'], kab.index))
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
for ax_, colname, title in [(axs[0], 'klaster_HDEC', '(a) HDEC-PSO (konsensus 30 run)'), (axs[1], 'klaster_KM', '(b) K-Means (konsensus 30 run)')]:
    for ft in gj['features']:
        i = geomap[ft['properties']['KABKOT']]; c = pal[int(kab.loc[i, colname])]
        polys = ft['geometry']['coordinates'] if ft['geometry']['type'] == 'MultiPolygon' else [ft['geometry']['coordinates']]
        for poly in polys:
            ax_.add_patch(Polygon(np.array(poly[0])[:, :2], closed=True, fc=c, ec='#444444', lw=0.3))
    ax_.autoscale(); ax_.set_aspect('equal'); ax_.set_title(title, fontsize=8.5)
    ax_.tick_params(labelsize=6); ax_.set_xlabel('Bujur', fontsize=7); ax_.set_ylabel('Lintang', fontsize=7)
axs[1].legend(handles=[Patch(fc=pal[i], ec='#444444', label=names[i]) for i in range(3)], fontsize=6.5, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'gambar3_peta_segmentasi.png'), dpi=300); plt.close(fig)

print(json.dumps(R, indent=1, default=float))
print(ksel.round(3).to_string())
print(prof.to_string()); print(profk.to_string()); print(diff.to_string())
