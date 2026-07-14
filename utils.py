import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def muat_data(path):
    """Memuat dataset dari file CSV"""
    return pd.read_csv(path)

def periksa_missing_values(df):
    """Memeriksa apakah ada data yang kosong"""
    return df.isnull().sum()

def hitung_statistik(df):
    """Menghitung rata-rata dari kolom numerik utama"""
    kolom_kunci = ['Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 'Price']
    return df[kolom_kunci].mean()

def latih_dan_evaluasi(df):
    """Memisahkan fitur, melatih model regresi, dan mengembalikan hasil performa"""
    X = df[['Avg. Area Income', 'Avg. Area House Age', 'Avg. Area Number of Rooms', 
            'Avg. Area Number of Bedrooms', 'Area Population']]
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    
    return model, r2, y_test, y_pred

def buat_grafik(y_test, y_pred, df):
    """Membuat 2 jenis visualisasi sesuai panduan: Scatter Plot & Bar Plot Distribusi"""
    # 1. Grafik Pertama: Scatter Plot (Aktual vs Prediksi)
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, y_pred, color='teal', alpha=0.5, label='Data Rumah')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--', lw=2)
    plt.xlabel('Harga Rumah Sebenarnya (Actual Price)')
    plt.ylabel('Harga Rumah Hasil Prediksi AI (Predicted Price)')
    plt.title('Visualisasi 1: Scatter Plot Evaluasi Performa Model')
    plt.grid(True)
    plt.savefig('grafik_prediksi.png')
    plt.close()
    
    # 2. Grafik Kedua: Bar Plot (Rata-rata Fitur Properti)
    plt.figure(figsize=(8, 5))
    fitur_rata = [df['Avg. Area House Age'].mean(), df['Avg. Area Number of Rooms'].mean(), df['Avg. Area Number of Bedrooms'].mean()]
    nama_fitur = ['Umur Rumah', 'Total Kamar', 'Kamar Tidur']
    plt.bar(nama_fitur, fitur_rata, color=['royalblue', 'orange', 'green'], edgecolor='black')
    plt.ylabel('Nilai Rata-rata')
    plt.title('Visualisasi 2: Bar Plot Karakteristik Fisik Rumah')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('grafik_distribusi.png')
    plt.close()

def tulis_ke_file(filename, mean_stats, r2, harga_prediksi):
    """Menuliskan hasil ringkasan statistik otomatis ke file .txt lokal (I/O)"""
    with open(filename, 'w') as f:
        f.write("=== HASIL RINGKASAN STATISTIK & EVALUASI MACHINE LEARNING ===\n\n")
        f.write("1. Rata-rata Nilai Kolom Utama:\n")
        for kolom, nilai in mean_stats.items():
            f.write(f"   - {kolom}: {nilai:,.2f}\n")
        
        f.write(f"\n2. Performa Model:\n")
        f.write(f"   - Akurasi Model (R2 Score): {r2 * 100:.2f}%\n")
        
        f.write(f"\n3. Hasil Simulasi Prediksi Rumah Baru:\n")
        f.write(f"   - Estimasi Prediksi Harga AI: ${harga_prediksi:,.2f}\n")