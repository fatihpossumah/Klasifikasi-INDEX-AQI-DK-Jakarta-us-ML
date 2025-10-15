# Import Library

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Data Collection
df = pd.read_csv('ispu_dki1.csv')

# Lihat 5 Data Pertama
df.head()

# 2. Data Preparation

print("Shape Dataset:", df.shape)
print("\nInfo Dataset:")
print(df.info())
print("\nStatistik Deskriptif:")
print(df.describe())

# Cek Missing Value
df.isnull().sum()

# Drop Kolom Yang Tidak Relevan
df.drop(['tanggal', 'stasiun', 'critical'], axis=1, inplace=True)

# Bersihkan Nilai Kosong Tersembunyi
df.replace(['', ' ', 'NaN', 'nan', None], np.nan, inplace=True)

# Pisahkan Kolom Numerik dan Kategorikal
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Isi Missing Value Numerik dengan Median
for col in num_cols:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)

# Isi Missing Value Kategorikal dengan Modus
for col in cat_cols:
    if df[col].isnull().sum() > 0:
        mode_value = df[col].mode()[0]
        df[col] = df[col].fillna(mode_value)

# Cek Ulang Missing Value
df.isnull().sum()

# Korelasi Heatmap
plt.figure(figsize=(10, 8))
corr = df.select_dtypes(include=['float64', 'int64']).corr()

sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Korelasi Antar Fitur Numerik')
plt.show()

# Cek Korelasi Spesifik terhadap Kolom 'max'
print("Korelasi setiap kolom numerik terhadap kolom 'max':")
print(df.corr(numeric_only=True)['max'])

# 3. Data Cleaning

# Memastikan Kolom Numerik
num_cols = ['pm25', 'pm10', 'so2', 'co', 'o3', 'no2','max']

# Fungsi Deteksi Outlier (pakai IQR)
def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers

# Hitung Jumlah Outlier Sebelum Penanganan
outlier_counts = {col: len(detect_outliers_iqr(df, col)) for col in num_cols}
print("=== Jumlah Outlier Sebelum Penanganan ===")
print(outlier_counts)

# Winsorizing Otomatis: Mengganti Nilai di Luar Batas dengan Batas Bawah/Atas
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Ganti Nilai di Bawah lower_bound dengan lower_bound
    df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
    # Ganti Nilai di Atas upper_bound dengan upper_bound
    df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])

# Deteksi Ulang setelah Winsorizing
outlier_counts_after = {col: len(detect_outliers_iqr(df, col)) for col in num_cols}
print("\n=== Jumlah Outlier Setelah Penanganan ===")
print(outlier_counts_after)

# Visualisasi Boxplot Setelah Penanganan Outlier
plt.figure(figsize=(12, 6))
for i, col in enumerate(num_cols, 1):
    plt.subplot(2, 4, i)
    sns.boxplot(x=df[col])

# Encode Label Target (categori)
label_encoder = LabelEncoder()
df['categori'] = label_encoder.fit_transform(df['categori'])

# Pisahkan Fitur dan Target
X = df.drop(['categori', 'max'], axis=1)  # hapus 'max' karena bocor
y = df['categori']

# Bagi Dataset Menjadi Data Latih (80%) dan Data Uji (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Model Training

# Model Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=4,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluasi Data Latih dan Data Uji
print("Training accuracy:", model.score(X_train, y_train))
print("Testing accuracy:", model.score(X_test, y_test))

# 5. Model Evaluation

# Prediksi & Evaluasi
y_pred = model.predict(X_test)
print("Training accuracy:", model.score(X_train, y_train))
print("Testing accuracy:", model.score(X_test, y_test))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Model Deployment

#  Membuat Kembali Kolom 'max' Sebagai Total Dari Parameter Polusi
df['max'] = df[['pm25', 'pm10', 'so2', 'co', 'o3', 'no2']].max(axis=1)

# Fungsi kategori ISPU versi 3 kategori
def kategori_ispu(nilai):
    if nilai <= 50:
        return 'Baik'
    elif nilai <= 100:
        return 'Sedang'
    else:
        return 'Tidak Sehat'

# Terapkan fungsi ke kolom 'max'
df['kategori_ispu'] = df['max'].apply(kategori_ispu)

# Tampilkan 10 baris pertama untuk memastikan hasilnya
print(df[['max', 'kategori_ispu']].head(10))

# Tampilkan jumlah data tiap kategori
print("\nJumlah data tiap kategori:")
print(df['kategori_ispu'].value_counts())