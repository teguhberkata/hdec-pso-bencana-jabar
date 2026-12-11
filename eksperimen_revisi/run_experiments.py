"""Menjalankan seluruh eksperimen revisi dan menyimpan hasil ke folder hasil/.
Pemakaian: python3 run_experiments.py [n_seeds] [konfigurasi,...]
"""
import sys, os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdec_pso_lib as L

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hasil'); os.makedirs(OUT, exist_ok=True)
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
KS = [2, 3, 4, 5, 6]
CONFIGS = {  # nama: (kolom fitur, transformasi log1p, satuan data)
    'F14_log': (L.IMPACT_COLS + L.GEO_COLS, True, 'kab'),   # konfigurasi utama (N=27)
    'F12_log': (L.IMPACT_COLS, True, 'kab'),                # ablasi tanpa fitur geometri
    'F14_raw': (L.IMPACT_COLS + L.GEO_COLS, False, 'kab'),  # sensitivitas: Min-Max tanpa log (setara draft)
    'F12_raw': (L.IMPACT_COLS, False, 'kab'),
    'P486_log': (L.IMPACT_COLS + L.GEO_COLS, True, 'long'), # robustness: kab x tahun x jenis (N=486)
}
if len(sys.argv) > 2:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in sys.argv[2].split(',')}

long, kab, gj = L.build_dataset(BASE, os.path.join(BASE, 'Jabar_GeoJSON_Files', 'Jabar_By_Kab.geojson'))
long = long.merge(kab[['kabupaten_kota'] + L.GEO_COLS], on='kabupaten_kota', how='left')
DATA = {'kab': kab, 'long': long}


def job(args):
    cname, seed = args
    cols, log, unit = CONFIGS[cname]
    X = L.preprocess(DATA[unit], cols, log)
    rows, cache = [], None
    for k in KS:
        r, cache = L.run_seed(X, k, seed, ae_cache=cache)   # AE yang sama dipakai lintas K dalam satu seed
        for x in r:
            x['config'] = cname
        rows += r
    return rows


if __name__ == '__main__':
    t0 = time.time()
    tasks = [(c, 1000 + s) for c in CONFIGS for s in range(N_SEEDS)]
    with Pool(4) as p:
        res = []
        for i, r in enumerate(p.imap_unordered(job, tasks)):
            res += r
            if i % 10 == 0:
                print(f'{i+1}/{len(tasks)} selesai, {time.time()-t0:.0f} dtk', flush=True)
    df = pd.DataFrame(res)
    tag = '_'.join(CONFIGS)
    df.drop(columns='labels').to_csv(os.path.join(OUT, f'metrik_{tag}.csv'), index=False)
    df[['config', 'k', 'method', 'seed', 'labels']].to_json(os.path.join(OUT, f'label_{tag}.json'), orient='records')
    print('SELESAI', len(df), 'baris', f'{time.time()-t0:.0f} dtk', flush=True)
