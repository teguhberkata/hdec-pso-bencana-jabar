# Analisis tambahan untuk revisi artikel Sistemasi (HDEC-PSO)

Semua angka dihitung ulang dari keluaran eksperimen yang tersimpan (`eksperimen_revisi/hasil/`), tanpa menjalankan ulang model.

## 1. Uji Wilcoxon berpasangan dengan koreksi uji berganda
- Berkas: `tabel/wilcoxon_koreksi.csv` (semua konfigurasi, pembanding IDEC/KM/DEC, metrik sil/dbi/ch/laten) dan `tabel/T_wilcoxon_per_K.csv`.
- Keluarga koreksi = 5 nilai K (2–6) per konfigurasi × pembanding × metrik; Holm (utama) dan Bonferroni.
- Ukuran efek: korelasi rank-biserial berpasangan.
- Temuan: DBI HDEC-PSO < IDEC pada semua K, p Holm ≤ 0,024; dengan Bonferroni K = 4 menjadi 0,121. Silhouette tidak berbeda (p Holm ≥ 0,39).

## 2. Pengaruh fitur geometri dan nilai absolut
- `tabel/korelasi_luas_indikator.csv`: Spearman indikator absolut vs luas (ρ 0,37–0,72; 11/12 signifikan).
- `tabel/rasio_F_fitur.csv`: rasio F per fitur terhadap label konsensus (luas F = 36,5 tertinggi).
- `tabel/ablasi_satu_fitur.csv`: ARI K-Means (n_init = 50) tanpa satu fitur vs konsensus (geometri: 0,55).
- `tabel/klaster_densitas_per_km2.csv`: K-Means pada dampak per km² (log + Min-Max); ARI vs partisi utama 0,006.

## 3. Stabilitas dan konsensus
- `tabel/stabilitas_konsensus.csv`: ARI rata-rata 435 pasangan run, ARI ke konsensus, % pasangan wilayah pasti, per metode dan K.

## 4. Tabel naskah
- `tabel/T_ketahanan.csv`, `tabel/T_profil_mean_median.csv`, `tabel/T_pengaruh_fitur.csv`.

## Batasan
- Tidak ada model deep learning yang dilatih ulang; analisis per km² hanya memakai K-Means.
- Konfigurasi N = 486 memiliki 12 seed, sehingga daya ujinya lebih rendah.
