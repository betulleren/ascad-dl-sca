# ASCAD Derin Öğrenme SCA Projesi

Bu proje, ASCAD yan kanal analizi (side-channel analysis) veri kümeleriyle AES-128 üçüncü byte'ına (byte indeksi 2) odaklanan derin öğrenme tabanlı profilli saldırıları denemektedir.

Profiling izleri üzerinde bir model eğitilir; ardından saldırı izleriyle model tahminleri, AES S-Box girdileri ve gerçek anahtar baytı kullanılarak aday anahtarların sıralaması olan **Key Rank** hesaplanır. Key Rank 0 olduğunda doğru anahtar baytı sıralamada birinci; daha büyük değerler daha kötü bir sıralamaya işaret eder.

## Ne işe yarar?

- ASCAD HDF5 dosyalarını okuyup 700 örnekli güç izlerini, plaintext/key metadata ve AES S-Box sınıflarını hazırlar.
- Kimlik (`id`, 256 sınıf) veya Hamming ağırlığı (`hw`, 9 sınıf) sızıntı modellerini destekler.
- MLP ve 1D-CNN mimarilerini eğitir.
- Standard, Min-Max, Robust veya ölçekleme yapılmadan deneyler çalıştırır.
- Mean Key Rank eğrisini, standart sapmasını ve eğitim/geçerleme kayıtlarını üretir.
- EDA için örnek izleri ve sınıf dağılımlarını görselleştirir.

## Depodaki ana bileşenler

- `run_mlp_baseline.py`: Varsayılan olarak `MLP_best` çalıştıran, salt MLP odaklı deney betiği.
- `src/train.py`: MLP/CNN seçimi, veri bölme, ölçekleme, augmentation ve model checkpoint/Key Rank akışı.
- `src/data_loader.py`: ASCAD HDF5 okuma ve AES S-Box sınıf etiketlerini üretme.
- `src/preprocessing.py`: ölçekleme, MLP/CNN giriş şekillendirme ve rastgele zaman kaydırma.
- `src/models.py`: `MLP_best` ve `CNN_best` mimarileri.
- `src/metrics.py`: anahtar rank hesaplaması.
- `eda.py` / `notebooks/01_eda.ipynb`: keşifçi veri analizi.
- `data/`: ASCAD, desync50 ve desync100 HDF5 dosyaları.
- `models/`: kaydedilmiş örnek `.keras` modelleri.
- `results/`: eğitim kayıtları, rank CSV'leri ve grafikler.

## Veri

Her dosyada 50.000 profiling ve 10.000 attack izi bulunur; izlerin her biri 700 örnekten oluşur. Dosyalar:

- `data/ASCAD.h5`
- `data/ASCAD_desync50.h5`
- `data/ASCAD_desync100.h5`

Metadata içinde plaintext, ciphertext, key ve desync bilgileri vardır.

## Kurulum

Windows PowerShell'de proje kökünden:

```powershell
py -m venv venv
.\\venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Bağımlılıklar NumPy, h5py, scikit-learn, Matplotlib ve TensorFlow'u içerir.

## Çalıştırma

### MLP deney koşucusu

Varsayılan ASCAD dosyası, byte 2, kimlik sızıntı modeli ve 100 epoch ile:

```powershell
python run_mlp_baseline.py --epochs 100
```

Desenkronize saldırı verisini ayrı bir dosyadan test etmek için:

```powershell
python run_mlp_baseline.py --data-path data/ASCAD.h5 --attack-data-path data/ASCAD_desync50.h5 --epochs 100
```

Önemli seçenekler:

- `--leakage-model id|hw`
- `--scaler-type standard|minmax|robust|none`
- `--activation relu|selu|elu|tanh`
- `--epochs`, `--batch-size`, `--lr`
- `--max-traces`, `--n-attacks`
- `--save-model`, `--load-model`
- `--output-name`

Önceden eğitilmiş bir modeli yükleyip yeniden eğitmeden değerlendirmek için:

```powershell
python run_mlp_baseline.py --load-model models/mlp_best_id_desync0.keras
```

### Genel MLP/CNN eğitimi

```powershell
python src/train.py --h5-path data/ASCAD.h5 --model mlp_best --leakage-model id --epochs 100
```

CNN için:

```powershell
python src/train.py --h5-path data/ASCAD.h5 --model cnn_best --leakage-model id --epochs 50
```

`src/train.py` eğitim setini yalnızca profiling verisinden ayırır, scaler'ı eğitim izlerinde fit eder ve en iyi validation-loss modelini `models/` altına kaydeder. Eğitim ve rank çıktıları `results/` altına yazılır.

### EDA

```powershell
python eda.py
```

Notebook'u çalıştırmak için Jupyter ortamı ayrıca kurulmalıdır.

## Mevcut kayıtların bulguları

Bulgular, depoda bulunan sonuç dosyalarındaki mevcut deney kayıtlarına aittir ve yeniden üretim yapılmadan mutlak proje performansı olarak yorumlanmamalıdır.

### Mevcut MLP_best / desync0 rank kaydı

`results/mlp_best_desync0_rank.csv` kaydı 50 rastgele saldırı tekrarı üzerinden 2.000 trace'e kadar ortalama rank içerir:

| Trace sayısı | Ortalama Key Rank |
|---|---:|
| 1 | 113.27 |
| 100 | 74.09 |
| 250 | 44.62 |
| 500 | 26.62 |
| 1.000 | 12.96 |
| 1.500 | 8.23 |
| 2.000 | 3.32 |

Kaydın minimum ortalama rank değeri 3.20 ve 1998. izde gözükmektedir; 2.000 izlik kayıtta Rank=0'a ulaşılmamıştır. Eğri, doğru anahtar adayının artan iz sayısıyla genel olarak sıralamada yukarı çıktığını (rankının düşerek iyileştiğini) gösterir.

İlgili `results/mlp_best_desync0_rank_history.csv` 100 epoch kaydında son satırlarda training accuracy yaklaşık 0.0138 ve validation accuracy yaklaşık 0.0062'dir. Validation loss yaklaşık 5.558'e yükselir; bu, sınıflandırma doğruluklarının düşük kaldığını gösterir. Rank eğrisinin sınıf tahminlerinin yapısal olarak doğru anahtar lehine ayrışmasıyla iyileşmesiyle birlikte düşük accuracy'nin beklenmesi normaldir; ancak iki metriği ayrı kaydedip mevcut kaydın koşullarını belgelemek gerekir.

### Mevcut duman testi kaydı

`results/smoke_mlp_id_key_rank.csv`, yalnızca sınırlı bir duman testi için 1.000 izlik kayıttır ve 1.000. izde ortalama rank 243'tür. `smoke_mlp_id_history.csv` ise beş epochluk bir kayıt içerir ve nihai validation accuracy yaklaşık 0.0060'dır. Bu kayıt iyi bir genel performans kanıtı değildir; kısa/az örnekli eğitim ve olası temel hataların hızlı kontrolünü temsil eder.

## Çıktılar

Tipik koşul şu dosyaları üretebilir:

- `models/*.keras`: eğitilen veya en iyi checkpoint modeli.
- `results/*history.csv`: epoch bazlı eğitim kayıtları.
- `results/*key_rank.csv` veya `*rank.csv`: iz sayısına göre mean/std rank.
- `results/*.png`: Key Rank eğrileri.
- `results/eda*.png`: EDA grafikleri.

## Dikkat edilmesi gerekenler

- Bölünmüş profiling/attack verilerinde, preprocessing scaler'ı profiling eğitim verisinde fit edilmelidir.
- Tekrar çalıştırmalarda seed, epoch, trace sayısı, leakage modeli ve scaler gibi parametreleri raporlamak önemlidir.
- Key Rank ortalamaları rastgele saldırı izi sıralamalarıyla hesaplanır; mevcut CSV kayıtlarının n_attacks ve seed ayarları yeniden üretimde ayrıca doğrulanmalıdır.
- Depodaki küçük sonuç kayıtları, tüm veri seti veya mimari performansı için yeterli kanıt olmayabilir.
- ASCAD dosyaları büyük ve lisans/veri dağıtım koşullarına tabi olabilir; depoya ekleme veya dağıtım politikalarını veri sağlayıcısının şartlarına göre kontrol edin.
