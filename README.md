# HDEC-PSO: Evaluasi Inisialisasi PSO pada Deep Embedded Clustering untuk Segmentasi Wilayah Berdasarkan Dampak Historis Bencana di Jawa Barat

Repositori ini memuat kode, konfigurasi, dan seluruh keluaran eksperimen untuk naskah *Evaluasi Inisialisasi Particle Swarm Optimization pada Deep Embedded Clustering untuk Segmentasi Wilayah Berdasarkan Dampak Historis Bencana di Jawa Barat*.

Penelitian ini membandingkan enam metode klasterisasi pada data dampak banjir, tanah longsor, dan cuaca ekstrem tahun 2020–2025 di 27 kabupaten/kota Jawa Barat:

| Metode | Ruang klasterisasi | Inisialisasi centroid | Pelatihan lanjut |
| --- | --- | --- | --- |
| KM | Fitur | k-means++ (10 kali) | Iterasi Lloyd |
| PSO-KM | Fitur | PSO | — |
| AE-KM | Laten autoencoder | K-Means (20 kali) | — |
| DEC | Laten | K-Means | KL; encoder + centroid |
| IDEC | Laten | K-Means | MSE + γ·KL; encoder, decoder, centroid |
| HDEC-PSO | Laten | PSO | MSE + γ·KL; encoder, decoder, centroid |

HDEC-PSO hanya berbeda dari IDEC pada inisialisasi centroid, sehingga perbandingan keduanya mengisolasi pengaruh PSO.

## Struktur repositori

```
eksperimen_revisi/
  hdec_pso_lib.py               pustaka: pemuatan data, geometri, PSO, autoencoder, DEC/IDEC/HDEC-PSO, metrik
  run_experiments.py            menjalankan semua konfigurasi (K = 2–6, banyak seed) -> hasil/metrik_*.csv, label_*.json
  analyze_results.py            tabel, uji Wilcoxon, partisi konsensus, dan gambar naskah -> hasil/
  analisis_revisi_R1.py         analisis tambahan revisi (koreksi Holm/Bonferroni, pengaruh fitur, stabilitas) -> hasil_revisi_R1/
  analisis_HDEC_PSO_revisi.ipynb notebook yang menjalankan seluruh alur dengan keluaran tersimpan
  hasil/                        keluaran eksperimen utama (metrik per seed, label per run, ringkasan, gambar)
  hasil_revisi_R1/              keluaran analisis tambahan untuk revisi naskah
```

Berkas penting di `hasil/`:

- `metrik_<konfigurasi>.csv`: Silhouette, DBI, dan CH di ruang fitur (`sil`, `dbi`, `ch`) dan di ruang laten (`sil_own`, `dbi_own`) untuk setiap seed, K, dan metode.
- `label_<konfigurasi>.json`: label klaster setiap run, dipakai untuk ARI dan partisi konsensus.
- `data_kabkota_dan_klaster.csv`: data agregat 27 kabupaten/kota (12 indikator dampak, luas, keliling) beserta label klaster konsensus. Berkas ini cukup untuk memeriksa ulang analisis tanpa data mentah.
- `ringkasan_metrik.csv`, `uji_wilcoxon.csv`, `pemilihan_k.csv`, `profil_klaster_*.csv`, `tabel_dampak.csv`, dan `gambar1–3_*.png`.

## Data

Data mentah **tidak disertakan** di repositori ini.

1. **Dampak bencana.** Data direkap secara manual dari menu Infografis Bencana aplikasi BARATA milik BPBD Provinsi Jawa Barat (https://barata.jabarprov.go.id/front/info_grafis), dengan filter rentang tanggal 1 Januari–31 Desember setiap tahun, jenis bencana, dan kabupaten/kota. Hasil rekap berupa 18 berkas Excel (`banjir_2020.xlsx` … `tanah_longsor_2025.xlsx`), satu baris per kabupaten/kota, dengan kolom `kabupaten_kota`, `RUSAK BERAT`, `RUSAK SEDANG`, `RUSAK RINGAN`, `JIWA TERDAMPAK`, `MENINGGAL DUNIA`, `ORANG HILANG / DALAM PENCARIAN`, `MENGUNGSI`, `RUMAH IBADAH`, `FASILITAS PENDIDIKAN`, `LAHAN` (ha), `TERENDAM` (rumah), dan `FASILITAS KESEHATAN`. Kolom yang tidak tersedia pada suatu berkas diisi nol.
2. **Batas wilayah.** `Jabar_By_Kab.geojson` dari https://github.com/hitamcoklat/Jawa-Barat-Geo-JSON. Berkas ini tidak disertakan karena repositori sumbernya tidak mencantumkan lisensi. Nilai luas dan keliling hasil perhitungan sudah ada di `hasil/data_kabkota_dan_klaster.csv`.

Untuk menjalankan ulang dari awal, letakkan ke-18 berkas Excel di **root** repositori dan berkas GeoJSON di `Jabar_GeoJSON_Files/Jabar_By_Kab.geojson`.

## Lingkungan

Eksperimen dijalankan dengan Python 3.10 pada CPU.

```
pip install -r requirements.txt
```

## Menjalankan

```bash
cd eksperimen_revisi

# 1. Eksperimen utama: 30 seed (1000–1029) untuk konfigurasi N = 27
python3 run_experiments.py 30 F14_log,F12_log,F14_raw,F12_raw

# 2. Uji ketahanan N = 486 (kabupaten/kota × tahun × jenis bencana): 12 seed (1000–1011)
python3 run_experiments.py 12 P486_log

# 3. Tabel, uji statistik, partisi konsensus, dan gambar naskah
python3 analyze_results.py

# 4. Analisis tambahan revisi (hanya membutuhkan folder hasil/, tanpa data mentah)
python3 analisis_revisi_R1.py
```

Langkah 4 dapat dijalankan langsung dari keluaran yang disertakan.

## Konfigurasi utama

| Komponen | Nilai |
| --- | --- |
| Pra-pemrosesan | log(1 + x), lalu Min-Max ke [0, 1] |
| Autoencoder | 14–16–8–4–8–16–14, ReLU, laten linear, keluaran Sigmoid; Adam lr 0,001, batch 8, 200 epoch, MSE |
| PSO | 30 partikel, 50 iterasi, w 0,9 → 0,4, c1 = c2 = 1,5, v_max 20% rentang; fitness DBI + 0,5·SSE/SST |
| Fine-tuning | Adam lr 0,001, full batch, maks. 200 iterasi, target diperbarui tiap 10 iterasi, α = 1, γ = 0,1 |
| Evaluasi | Silhouette, DBI, CH di ruang fitur bersama; Wilcoxon berpasangan per seed dengan koreksi Holm; ARI antar-run; konsensus ko-asosiasi + average linkage |

Catatan: DBI merupakan bagian dari fungsi fitness PSO, sehingga penurunan DBI pada HDEC-PSO sebagian merupakan konsekuensi optimasi.

## Lisensi

Kode dirilis dengan lisensi MIT (lihat `LICENSE`). Data mengikuti ketentuan sumber aslinya.
