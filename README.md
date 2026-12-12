# SGK Sektör Verileriyle Sıfırdan Backpropagation (NumPy MLP)

2022–2025 SGK yıllık istatistikleri (Bölüm 1 ve Bölüm 3-1) kullanılarak NACE Rev.2 sektörlerinin **iş kazası riskini** (yıllık medyanın üzerinde/altında) ikili sınıflandırma ile tahmin eden, hazır makine öğrenmesi kütüphanesi kullanılmadan yalnızca **NumPy** ile sıfırdan geliştirilmiş yapay sinir ağı (MLP) projesi.

## Özellikler
- **Sıfırdan Backpropagation:** Tek gizli katmanlı (`tanh` -> `sigmoid`) MLP ve karşılaştırma için Lojistik Regresyon modelleri yalnızca `NumPy` ile yazılmıştır.
- **Veri Sızıntısız Ön İşleme:** Z-score normalizasyonu her koşumda yalnızca eğitim seti üzerinden hesaplanır; özellikler enflasyon etkisinden arındırılmış oran ve logaritma tabanlıdır.
- **Kapsamlı Deneyler:**
  - XOR problemi ile geri yayılım doğrulaması
  - 30 bağımsız koşumlu MLP vs. Lojistik Regresyon karşılaştırması ve Box Plot analizi
  - Permütasyon tabanlı özellik önemi (Permutation Importance)
  - Gizli nöron sayısı (`4, 12, 24`) ve yıl bazlı (3 yıl eğitim, 1 yıl test) genelleme testleri

## Kurulum ve Çalıştırma
1. Gerekli paketleri kurun:
   ```bash
   pip install -r requirements.txt
