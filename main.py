import pandas as pd
from utils import muat_data, periksa_missing_values, hitung_statistik, latih_dan_evaluasi, buat_grafik, tulis_ke_file

print("=== PROGRAM UTAMA SAINS DATA: PREDIKSI HARGA RUMAH ===")

# 1. Memuat Data dari Folder dataset/
csv_path = "archive/USA_Housing.csv"
df = muat_data(csv_path)
print(f"-> Sukses memuat dataset dari {csv_path}")

# 2. Memeriksa Missing Values
missing = periksa_missing_values(df)
print("\n-> Pemeriksaan Missing Values:")
print(missing[missing > 0] if missing.sum() > 0 else "   Aman! Tidak ada data kosong.")

# 3. Analisis Statistik Deskriptif
mean_stats = hitung_statistik(df)

# 4. Melatih & Mengevaluasi Model Regresi Linear
model, r2, y_test, y_pred = latih_dan_evaluasi(df)
print(f"\n-> Model Sukses Dilatih! Akurasi Model (R2 Score): {r2 * 100:.2f}%")

# 5. Visualisasi (Membuat 2 Grafik)
buat_grafik(y_test, y_pred, df)
print("-> Sukses membuat 2 jenis grafik visualisasi ('grafik_prediksi.png' & 'grafik_distribusi.png')")

# 6. Simulasi Prediksi Data Baru
rumah_baru = pd.DataFrame([[70000, 6, 7, 4, 35000]], 
                          columns=['Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 
                                   'Avg. Area Number of Bedrooms', 'Area Population'])
prediksi_harga = model.predict(rumah_baru)[0]
print(f"-> Simulasi Rumah Baru: Estimasi Prediksi Harga AI = ${prediksi_harga:,.2f}")

# 7. Penerapan File I/O (Menulis Otomatis ke txt)
tulis_ke_file("hasil_analisis.txt", mean_stats, r2, prediksi_harga)
print("\n[SUKSES] Seluruh ringkasan statistik berhasil disimpan ke 'hasil_analisis.txt'!")