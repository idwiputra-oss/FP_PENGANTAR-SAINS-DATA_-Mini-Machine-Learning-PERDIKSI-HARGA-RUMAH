# File: main.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

print("=== MINI MACHINE LEARNING: PREDIKSI HARGA RUMAH (USA HOUSING) ===\n")

# 1. MEMBACA DATASET DARI FOLDER LOKAL (Jauh lebih cepat & aman)
csv_path = "archive/USA_Housing.csv"
print(f"-> Sedang memuat dataset dari {csv_path}...")
df = pd.read_csv(csv_path)

print("\n--- Tampilan 5 Data Pertama (df.head()) ---")
print(df.head())
print("\n" + "="*50 + "\n")

# 2. MEMISAHKAN FITUR (X) DAN TARGET (Y)
X = df[['Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 'Avg. Area Number of Bedrooms', 'Area Population']]
y = df['Price']

# 3. MEMBAGI DATA MENJADI DATA TRAIN (80%) & DATA TEST (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. TRAINING MODEL (MENGGUNAKAN LINEAR REGRESSION)
model = LinearRegression()
model.fit(X_train, y_train)
print("-> Model Machine Learning berhasil dilatih menggunakan Linear Regression!")

# 5. EVALUASI MODEL
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
print(f"-> Akurasi Model (R2 Score): {r2 * 100:.2f}%")

# 6. MEMBUAT GRAFIK EVALUASI & MENYIMPAN KE FOLDER OUTPUT
if not os.path.exists('output'):
    os.makedirs('output')

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color='teal', edgecolors='k', alpha=0.5)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', lw=2)
plt.xlabel('Harga Rumah Sebenarnya (Actual Price)')
plt.ylabel('Harga Rumah Hasil Prediksi AI (Predicted Price)')
plt.title('Grafik Evaluasi Performa Model Prediksi Harga Rumah')
plt.grid(True)

# Simpan grafik ke folder output sesuai ketentuan UAS
plt.savefig('output/grafik_evaluasi.png')
print("-> Grafik evaluasi berhasil disimpan di folder 'output/grafik_evaluasi.png'")
plt.close()

print("\n" + "="*50 + "\n")

# 7. SIMULASI PREDIKSI DATA BARU (RUMAH BARU)
print("--- Simulasi Prediksi Rumah Baru ---")
# Masukkan data ke dalam DataFrame lengkap dengan nama kolomnya agar tidak memicu warning
rumah_baru_df = pd.DataFrame([[70000, 6, 7, 4, 35000]], columns=[
    'Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 
    'Avg. Area Number of Bedrooms', 'Area Population'
])

prediksi_harga = model.predict(rumah_baru_df)
print(f"Karakteristik Rumah Baru:")
print(f"- Rata-rata Pendapatan Wilayah: $70,000\n- Umur Rumah: 6 Tahun\n- Jumlah Kamar: 7\n- Jumlah Kamar Tidur: 4\n- Populasi Wilayah: 35,000")
print(f"-> Estimasi Prediksi Harga AI: ${prediksi_harga[0]:,.2f}")