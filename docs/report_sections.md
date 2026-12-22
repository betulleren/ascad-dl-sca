# ASCAD Üzerinde Derin Öğrenme Tabanlı Yan Kanal Analizi (DL-SCA) — Proje Raporu (Bölüm 1–5)

---

## 1. Giriş

Modern kriptografik algoritmalar (ör. AES-128), matematiksel ve kriptanalitik saldırılara karşı yüksek güvenlik sunar. Ancak bu algoritmaların fiziksel donanımlar (mikrodenetleyiciler, FPGA'ler, akıllı kartlar) üzerinde çalıştırılması sırasında ortaya çıkan güç tüketimi, elektromanyetik yayılım ve zamanlama gibi fiziksel sızıntılar, gizli anahtarın kurtarılmasına olanak tanıyabilir. **Yan Kanal Analizi (Side-Channel Analysis - SCA)** olarak adlandırılan bu yaklaşım, algoritmanın matematiksel zayıflıklarını değil, fiziksel gerçeklenmesinin istatistiksel izlerini hedefler.

Son yıllarda klasik istatistiksel saldırıların (DPA, CPA, Template Attacks) yerini veya tamamlayıcısını **Derin Öğrenme Tabanlı Yan Kanal Analizi (Deep Learning-based SCA - DL-SCA)** yöntemleri almıştır. Derin sinir ağları (MLP ve 1D-CNN), özellikle gürültülü, maskelenmiş (masked) ve zamansal olarak kaydırılmış (desynchronized) güç izlerinde ön-işleme ve İlgi Noktası (Point of Interest - PoI) seçimi gereksinimini azaltarak doğrudan ham izlerden anahtar bağımlı örüntüleri öğrenebilmektedir.

Bu çalışmanın temel amaçları şunlardır:

1. **ASCAD** veri seti üzerinde uçtan uca, tekrarlanabilir ve veri sızıntısından (data leakage) arındırılmış bir DL-SCA eğitim/değerlendirme hattı kurmak,
2. Referans literatürdeki (Benadjila et al., 2018) `MLP_best` mimarisi ile `Identity (ID)` ve `Hamming Weight (HW)` sızıntı modellerini karşılaştırmak,
3. Zaman kaymasının (`desync=50`, `desync=100`) tam bağlantılı MLP başarımı üzerindeki bozucu etkisini sayısal ve görsel olarak ortaya koymak,
4. Tek değişkenli deneylerle (aktivasyon fonksiyonu, ölçekleme yöntemi, öğrenme hızı) `MLP_best` performansını analiz etmek ve iyileştirmektir.

---

## 2. Yan Kanal Analizi (SCA) Teorisi

### 2.1 Fiziksel Sızıntı ve Profilleme (Profiling) Saldırısı

CMOS tabanlı dijital devrelerde dinamik güç tüketimi, lojik kapıların durum değiştirmesi (0→1 veya 1→0 geçişleri) sırasında akım çekilmesiyle oluşur. Bu tüketim, işlenen ara değerlerin **Hamming Weight (HW)** (ikili gösterimdeki 1 bitlerinin sayısı) veya **Hamming Distance (HD)** değerleriyle güçlü bir korelasyon gösterir.

Profilleme tabanlı DL-SCA iki aşamadan oluşur:

1. **Profilleme Aşaması (Profiling Phase):** Saldırganın, kontrol edebildiği bir test cihazından elde ettiği bilinen düz metin (plaintext) ve bilinen anahtar (key) çiftlerine ait $N_{\text{prof}}$ adet iz üzerinde gözetimli bir sınıflandırıcı eğitmesi.
2. **Saldırı Aşaması (Attack Phase):** Hedef cihazdan bilinmeyen sabit anahtarla toplanan $N_{\text{attack}}$ adet iz üzerinde eğitilmiş modelden sınıf olasılıklarının tahmin edilmesi ve doğru anahtar baytının istatistiksel olarak biriktirilmesi.

### 2.2 Sızıntı Modelleri ve Etiketleme

AES-128'in ilk turundaki SubBytes (S-Box) çıkışı, doğrusal olmayan yapısı sayesinde yüksek ayırt ediciliğe sahip en yaygın hedef ara değerdir. Hedef bayt $j$ (bu çalışmada 3. bayt, `index = 2`) için düz metin baytı $p_j$ ve anahtar baytı $k_j$ olmak üzere ara değer:

$$z = \text{Sbox}(p_j \oplus k_j)$$

olarak tanımlanır. Bu çalışma kapsamında iki temel etiketleme stratejisi incelenmiştir:

- **Identity (ID) Modeli (256 sınıf):** Model doğrudan S-Box çıkışının tam bayt değerini ($y = z \in \{0, \dots, 255\}$) tahmin eder. Sınıflar arası dağılım tekdüzedir (uniform).
- **Hamming Weight (HW) Modeli (9 sınıf):** Model S-Box çıkışındaki 1 bitlerinin sayısını ($y = \text{HW}(z) \in \{0, \dots, 8\}$) tahmin eder. Sınıf sayısı azaldığı için eğitim sinyali yoğunlaşır; ancak etiket dağılımı $B(8, 0.5)$ binom dağılımına uyar ve sınıflar arası bilgi taşıma kapasitesi düşer.

### 2.3 Key Rank (Guessing Entropy) Değerlendirmesi

Çok sınıflı sınıflandırma doğruluğu (accuracy), maskelenmiş veya gürültülü SCA problemlerinde tek başına anlamlı değildir (%1'in altında accuracy değerlerinde bile doğru anahtar kurtarılabilir). Saldırı başarımı, her anahtar adayı $k \in [0, 255]$ için $M$ saldırı izi boyunca biriktirilen log-olasılık skoru ile ölçülür:

$$\text{Score}(k) = \sum_{i=1}^{M} \log\Big(P\big(y = f(p_{i, 2} \oplus k) \mid \text{trace}_i\big) + 10^{-40}\Big)$$

Burada $f(\cdot)$, ID modeli için $\text{Sbox}(\cdot)$, HW modeli için $\text{HW}(\text{Sbox}(\cdot))$ dönüşümüdür; $10^{-40}$ sabiti ise $\log(0)$ kaynaklı $-\infty$ sayısal taşmasını önler. Aday anahtarlar skora göre azalan sırada dizildiğinde gerçek anahtar $k^*$ değerinin bulunduğu indeks **Key Rank** değerini verir (`0` = en iyi / anahtar bulundu). Tek bir iz sırasına bağlı rastlantısallığı gidermek için saldırı izleri $100$ kez rastgele karıştırılarak **Mean Key Rank** (Guessing Entropy) eğrisi hesaplanmıştır.

Rastgele (`1/256` tekdüze) tahminlerle yapılan doğrulama testinde (`notebooks/01_eda.ipynb`, 100 tekrar), beklenen teorik rastgele ortalama olan `127.5` değerine uyumlu olarak `130.68` sonucu elde edilmiştir (`results/eda_random_key_rank_check.png`).

---

## 3. ASCAD Veri Seti

ANSSI tarafından yayınlanan **ASCAD** (ANSSI SCA Database), yazılım tabanlı maskeli AES-128 gerçeklemesine ait elektromanyetik (EM) yan kanal izlerini içerir. Bu projede kırpılmış (700 zaman örnekli) üç standart sürüm kullanılmıştır:

| Veri Seti Dosyası         | Desenkronizasyon (`desync`) | Profilleme İz Sayısı | Saldırı İz Sayısı | Özellik Boyutu  | Hedef Bayt (`index`) | Gerçek Anahtar Baytı |
| :------------------------ | :-------------------------: | :------------------: | :---------------: | :-------------: | :------------------: | :------------------: |
| `data/ASCAD.h5`           |         0 (hizalı)          |        50.000        |      10.000       | 700 (`float32`) |          2           |    `0xe0` (`224`)    |
| `data/ASCAD_desync50.h5`  |       ±50 örnek kayma       |        50.000        |      10.000       | 700 (`float32`) |          2           |    `0xe0` (`224`)    |
| `data/ASCAD_desync100.h5` |      ±100 örnek kayma       |        50.000        |      10.000       | 700 (`float32`) |          2           |    `0xe0` (`224`)    |

Keşifçi veri analizinde (`notebooks/01_eda.ipynb`):

- `ASCAD.h5` profilleme izlerinin genlik aralığının `[-66.00, 47.00]`, ortalamasının `-11.59` ve standart sapmasının `25.75` olduğu gözlenmiştir.
- ID modelinde 256 sınıfın her biri beklenen `50000 / 256 ≈ 195.3` iz etrafında dengeli dağılırken, HW modelinde sınıfların `HW = 4` merkezli simetrik binom dağılımı izlediği doğrulanmıştır (`results/eda_traces_and_labels.png`).

---

## 4. MLP Mimarisi (`MLP_best`), Ön İşleme ve İyileştirme Deneyleri

### 4.1 Mimari ve Veri Sızıntısı Önlemi

Referans çalışmadaki (Benadjila et al., 2018) **`MLP_best`** mimarisi `src/models.py` içinde kurulmuştur:

- **Giriş:** 700 boyutlu ölçeklenmiş güç izi vektörü
- **Gizli Katmanlar:** 6 adet tam bağlantılı (`Dense`) katman, her biri 200 nöron (varsayılan `ReLU`)
- **Çıkış Katmanı:** 256 nöronlu (ID) veya 9 nöronlu (HW) `Softmax`
- **Eğitim:** `RMSprop(lr=1e-5)`, `sparse_categorical_crossentropy`, `batch_size=200`, `100` epoch, `%10` doğrulama ayrımı, **erken durdurma yok** (`run_mlp_baseline.py`).

Ön işleme aşamasında veri sızıntısını (data leakage) önlemek için `src/preprocessing.py` içindeki `scale_traces` fonksiyonu kullanılarak `StandardScaler` yalnızca profilleme kümesi (`X_prof`) üzerinde `.fit_transform()` ile eğitilmiş, saldırı kümesine (`X_attack`) yalnızca `.transform()` uygulanmıştır.

### 4.2 Baz Model ve Tek Değişkenli İyileştirme Deneyleri (`ASCAD.h5`, ID, 100 Saldırı Tekrarı)

| Deney                      | Değiştirilen Tek Parametre          | Eğitim Sonu Val Acc | Eğitim Sonu Val Loss |   100 İz Rank    |   500 İz Rank   |  1000 İz Rank   |  2000 İz Rank   | En İyi Rank (İz) |
| :------------------------- | :---------------------------------- | :-----------------: | :------------------: | :--------------: | :-------------: | :-------------: | :-------------: | :--------------: |
| **Baz `MLP_best`**         | `ReLU`, `StandardScaler`, `lr=1e-5` |       0.0062        |        5.5584        |  74.09 ± 73.15   |  26.62 ± 33.93  |  12.96 ± 21.94  | **3.32 ± 7.39** |   3.20 (1998)    |
| **Deney 1 (Aktivasyon)**   | `ReLU` → `SELU` (`lecun_normal`)    |       0.0042        |        5.6469        |  106.02 ± 70.32  |  96.11 ± 72.13  |  91.68 ± 71.56  |  66.02 ± 62.07  |   65.74 (1957)   |
| **Deney 2 (Ölçekleme)**    | `StandardScaler` → `MinMaxScaler`   |       0.0030        |        5.5506        |  126.48 ± 75.92  | 138.67 ± 74.20  | 136.07 ± 76.99  | 137.07 ± 69.89  |   121.13 (91)    |
| **Deney 3 (Öğrenme Hızı)** | `lr=1e-5` → `lr=5e-5`               |       0.0088        |        5.8240        | **7.98 ± 11.59** | **0.34 ± 1.38** | **0.00 ± 0.00** | **0.00 ± 0.00** |  **0.00 (736)**  |

**Bulgular (`results/mlp_improvement_comparison.png`):**

- Baz `MLP_best` modeli doğrulama doğruluğu `%0.62` düzeyinde kalmasına rağmen saldırı izleri biriktikçe Mean Key Rank değerini `113.27`'den `3.32`'ye düşürmüştür. Bu durum, DL-SCA'da sınıf tahmin doğruluğu yerine kalibre edilmiş log-olasılık birikiminin belirleyici olduğunu doğrulamaktadır.
- `MinMaxScaler` izlerin ortalamasını sıfıra sabitlemeden `[0, 1]` aralığına sıkıştırdığı için `lr=1e-5` ile 100 epoch içinde anlamlı özellik çıkarımı yapılamamış ve Key Rank rastgele seviye olan `~137` civarında kalmıştır.
- `SELU` aktivasyonu `lr=1e-5` hızında profilleme verisine daha hızlı aşırı uyum (`val_loss = 5.6469`) göstererek Key Rank'ı ancak `66.02` seviyesine indirebilmiştir.
- Öğrenme hızının `1e-5`'ten `5e-5`'e çıkarılması (diğer tüm parametreler sabit tutularak) yakınsamayı dramatik biçimde hızlandırmış; model **yalnızca 736 saldırı izinde** tüm 100 rastgele saldırı tekrarında **`Mean Key Rank = 0.00` (±0.00)** başarısına ulaşmıştır.

---

## 5. Sızıntı Modeli Kıyaslaması (ID vs. Hamming Weight)

Aynı `MLP_best` mimarisi ve hiperparametreleri (`ReLU`, `StandardScaler`, `lr=1e-5`, 100 epoch) kullanılarak `ASCAD.h5` (`desync=0`) üzerinde 256 sınıflı **Identity (ID)** modeli ile 9 sınıflı **Hamming Weight (HW)** modeli karşılaştırılmıştır (`results/mlp_id_vs_hw_comparison.png`):

| Sızıntı Modeli          | Sınıf Sayısı | Val Accuracy | Val Loss |  100 İz Rank  |  500 İz Rank  |   1000 İz Rank   |  1500 İz Rank   |  2000 İz Rank   |
| :---------------------- | :----------: | :----------: | :------: | :-----------: | :-----------: | :--------------: | :-------------: | :-------------: |
| **Identity (ID)**       |     256      |    0.0062    |  5.5584  | 74.09 ± 73.15 | 26.62 ± 33.93 |  12.96 ± 21.94   |  8.23 ± 18.68   |   3.32 ± 7.39   |
| **Hamming Weight (HW)** |      9       |    0.2668    |  1.7565  | 72.72 ± 64.02 | 26.17 ± 36.86 | **7.86 ± 17.52** | **3.23 ± 9.09** | **1.53 ± 6.78** |

**Yorum:** HW modeli çıkış uzayını 256 sınıftan 9 sınıfa indirgediği için sınıf başına örnek sayısını yaklaşık 28 kat artırmakta ve sabit eğitim bütçesinde (100 epoch, `lr=1e-5`) daha düşük varyanslı olasılık tahminleri üreterek 1000–2000 iz aralığında ID modeline kıyasla daha düşük Mean Key Rank (`1.53` vs. `3.32`) elde etmektedir.

---

## 6. MLP'nin Desenkronizasyon (Zaman Kayması) Analizi

Senkronize veri (`ASCAD.h5`, `desync=0`) üzerinde eğitilmiş baz `MLP_best` modeli (`models/mlp_best_id_desync0.keras`), hiçbir ek hizalama yapılmadan zamansal kayma içeren saldırı setleri üzerinde test edilmiştir (`results/mlp_desync_comparison.png`):

| Test Veri Seti                      | 1. İz Rank |  100 İz Rank   |  500 İz Rank   |  1000 İz Rank  |    2000 İz Rank    | Yorum                                          |
| :---------------------------------- | :--------: | :------------: | :------------: | :------------: | :----------------: | :--------------------------------------------- |
| `ASCAD.h5` (`desync=0`)             |   113.27   | 74.09 ± 73.15  | 26.62 ± 33.93  | 12.96 ± 21.94  |  **3.32 ± 7.39**   | Anahtar neredeyse tamamen kurtarıldı           |
| `ASCAD_desync50.h5` (`desync=50`)   |   122.72   | 112.60 ± 70.62 | 104.76 ± 66.19 | 107.40 ± 69.08 | **100.95 ± 68.88** | Kayma yüzünden öğrenilen konum bilgisi bozuldu |
| `ASCAD_desync100.h5` (`desync=100`) |   130.86   | 127.63 ± 74.08 | 132.94 ± 68.12 | 143.17 ± 70.08 | **145.85 ± 68.72** | Tamamen rastgele tahmin seviyesine çöktü       |

**Teknik Neden:** Tam bağlantılı (`Dense`) MLP katmanları, her zaman örneği indeksini ($t \in [0, 699]$) bağımsız bir özellik olarak ağırlıklandırır ve **öteleme değişmezliğine (translation invariance)** sahip değildir. Saldırı izleri $\pm 50$ veya $\pm 100$ örnek kaydırıldığında PoI pencereleri farklı giriş nöronlarına taşınır; bu nedenle sabit konuma göre eğitilmiş MLP anahtarı kurtaramaz.

> **[Birleştirme Notu — Zehra'nın Bölümü (`CNN_best` — Adım 2)]:** Bu dosya `[Zehra tarafından eklenecek: ...]` etiketlerini veya `Özetçe` / `Abstract` / `II. METOT` başlıklarını içermediğinden, aşağıdaki açıkça ayrılmış `CNN_best` blokları mevcut MLP metnine dokunulmadan eklenmiştir; `docs/proje_formati.pdf` şablonundaki ilgili yer tutucu alanlara doğrudan aktarılabilir. `key_rank_csv_exists: false` olan eksik koşular (`cnn_best_ascad_desync50_shift50`, `cnn_best_desync0_bs64_reg`, `cnn_best_desync0_d512_bn`) bu adımda tamamlanmış olarak sunulmamıştır.

<!-- CNN_BEST_STEP2:BEGIN -->

### Özetçe (Eklenecek `CNN_best` Cümleleri)

Tamamlanan dört `CNN_best` (`ID`) deneyinde (`ASCAD.h5`, `ASCAD_desync50.h5` ve `ASCAD_desync100.h5`), doğrulama kaybı (`val_loss`) tüm koşularda rastgele tahmin taban çizgisi olan $\ln(256) \approx 5.545$ düzeyinde (`5.54494`–`5.54519`) kalmış ve `2000` saldırı izi sonunda ortalama anahtar sıralaması `162.54`–`193.20` aralığında gerçekleşerek `Rank = 0` hedefine ulaşılamamıştır. Bunun temel nedeni, `val_loss` izleyen erken epoch kontrol noktalarının (`epoch 1` veya `epoch 4`) saldırı değerlendirmesine seçilmesidir.

### Abstract (Addendum for `CNN_best`)

In the four completed `CNN_best` (`ID`) runs across `ASCAD.h5`, `ASCAD_desync50.h5`, and `ASCAD_desync100.h5`, the best validation loss remained near the uniform random baseline of $\ln(256) \approx 5.545$ (`5.54494`–`5.54519`), and the mean key rank at `2000` attack traces ranged between `162.54` and `193.20`, failing to reach `Rank = 0` because early-epoch checkpoints (`epoch 1` or `epoch 4`) were selected for attack evaluation.

### I. GİRİŞ (Eklenecek 1D-CNN Katkı Paragrafı)

Tam bağlantılı (`Dense`) MLP katmanları zaman örneği indekslerini bağımsız özellikler olarak işlediğinden zaman kaymasına (desenkronizasyon) karşı duyarlıdır. Literatürde tek boyutlu evrişimli sinir ağları (1D-CNN), paylaşılan ağırlıklı evrişim çekirdekleri ve havuzlama katmanları sayesinde yerel örüntülere yönelik **öteleme değişmezliği (translation invariance)** sağlayarak zaman kaymalı güç izlerinde bilgi çıkarmayı hedeflemektedir. Bu çalışma kapsamında, Benadjila et al. (2018) referansındaki `CNN_best` mimarisi modüler ve yeniden üretilebilir bir eğitim/değerlendirme hattı (`src/models.py`, `src/train.py`) içine entegre edilmiştir. Altyapı; sabit rastgelelik tohumları (`PYTHONHASHSEED`, `random`, `numpy`, `tensorflow`), yalnızca eğitim kümesi üzerinde ölçekleme ve veri artırma uygulayarak veri sızıntısını önleyen ön işleme akışı, isteğe bağlı `mixed_float16` karma duyarlıklı eğitim desteği ve otomatik Key Rank raporlaması sunmaktadır.

### II. METOT (`CNN_best` Katman Yapısı ve Eğitim Hattı)

`src/models.py` içindeki `build_cnn_best` fonksiyonu ile oluşturulan **`CNN_best`** mimarisi aşağıdaki katman dizisine sahiptir:

- **Giriş:** `(700, 1)` boyutunda yeniden şekillendirilmiş (`reshape_for_cnn`) 1D güç izi tensörü.
- **Evrişim Blokları (5 blok):** Sırasıyla `[64, 128, 256, 512, 512]` filtre sayılı `Conv1D` katmanları (`kernel_size=11`, `padding="same"`, `activation="relu"`). Her `Conv1D` katmanından sonra isteğe bağlı `BatchNormalization` (`use_batchnorm=False` varsayılan, CLI bayrağı `--cnn-batchnorm`) ve ardından `AveragePooling1D(pool_size=2, strides=2, padding="valid")` katmanı uygulanır.
- **Tam Bağlantılı Katmanlar:** `Flatten()` sonrasında iki adet `Dense(dense_units, activation="relu")` katmanı (varsayılan `dense_units=4096`). `dropout_rate > 0` verildiğinde her `Dense` katmanının ardından `Dropout(dropout_rate)` uygulanır.
- **Çıkış Katmanı:** Karma duyarlıklı eğitimde sayısal kararlılık amacıyla açıkça `dtype="float32"` tanımlı `Dense(num_classes, activation="softmax")` katmanı (`ID` için `256`, `HW` için `9` sınıf).
- **Eniyileme ve Kayıp Fonksiyonu:** `RMSprop(learning_rate=1e-5)` (CLI `--lr`), `sparse_categorical_crossentropy` kayıp fonksiyonu ve `accuracy` metriği.

`src/train.py` üzerindeki eğitim ve değerlendirme akışı:

- **Veri Bölme ve Sızıntı Önleme:** Profilleme kümesi (`val_split=0.1`, `seed=42`) rastgele permütasyonla eğitim ve doğrulama alt kümelerine ayrılır. `scale_traces` yalnızca eğitim kümesi (`X_tr`) üzerinde fit edilerek `X_val` ve `X_attack` kümelerine yalnızca dönüşüm uygulanır.
- **Veri Artırma (Rastgele Zaman Kaydırma):** `--max-shift > 0` ayarlandığında `random_shift_traces(X_tr_s, max_shift=args.max_shift, seed=args.seed, pad_mode="edge")` yalnızca eğitim izlerine (`X_tr_s`) uygulanır; doğrulama ve saldırı izlerine kaydırma uygulanmaz.
- **Karma Duyarlılık:** `--mixed-precision` bayrağı etkinleştirildiğinde `tf.keras.mixed_precision.set_global_policy("mixed_float16")` kullanılır.
- **Kontrol Noktası ve Değerlendirme:** Eğitim sırasında `ModelCheckpoint(monitor="val_loss", save_best_only=True)` ve `CSVLogger` çalıştırılır. Saldırı aşamasında son epoch modeli yerine en düşük `val_loss` değerine sahip kaydedilmiş kontrol noktası yüklenerek `compute_mean_key_rank` ile `max_traces` (varsayılan `2000`) iz ve `n_attacks` (varsayılan `50`) rastgele tekrar üzerinden Ortalama Key Rank hesaplanır.

> **Koşu Durum Notu (`docs/run_manifest.json`):** `cnn_best_ascad_desync50_shift50` (17 epoch), `cnn_best_desync0_bs64_reg` (1 epoch) ve `cnn_best_desync0_d512_bn` (2 epoch) koşularında `key_rank_csv_exists: false` olduğundan Key Rank değerlendirmesi tamamlanmamıştır ve bu koşular tamamlanmış sonuç olarak raporlanmamaktadır. `smoke_cnn_fp16` yalnızca `2` epoch ve `500` izlik bir duman testidir (`dataset: unknown`).

<!-- CNN_BEST_STEP2:END -->

<!-- CNN_BEST_STEP3:BEGIN -->

### III. VERİ SETİ (CNN Ön İşleme ve EDA Notu)

`src/preprocessing.py` ve `src/train.py` üzerinden yürütülen `CNN_best` ön işleme adımları aşağıdadır:

- **Eğitim / Doğrulama Bölmesi ve Ölçekleme (`scale_traces`):** Profilleme kümesi (`val_split=0.1`, `seed=42`) rastgele permütasyonla eğitim (`X_tr`) ve doğrulama (`X_val`) alt kümelerine ayrılır. Bilgi sızıntısını (data leakage) önlemek amacıyla `StandardScaler` (`float32`) **yalnızca `X_tr` üzerinde** `.fit_transform()` ile öğrenilir; `X_val` ve `X_attack` kümelerine yalnızca `.transform()` uygulanır. Sayısal taşma / `NaN` / `Inf` değerleri `np.nan_to_num(..., nan=0.0, posinf=0.0, neginf=0.0)` ile sıfırlanır.
- **Yeniden Boyutlandırma (`reshape_for_cnn`):** 2 boyutlu güç izleri `(N, 700)`, `np.expand_dims(..., axis=-1)` ile 1D-CNN giriş biçimi olan `(N, 700, 1)` (`float32`) tensörüne dönüştürülür.
- **Rastgele Zaman Kaydırma (`random_shift_traces`):** `--max-shift > 0` verildiğinde, `[-max_shift, +max_shift]` aralığından `np.random.default_rng(seed)` ile çekilen tam sayı kaydırmalar **yalnızca eğitim izlerine (`X_tr_s`)** uygulanır. `pad_mode="edge"` seçeneğinde sağa kaydırmada baştaki boşluklar ilk örnek değeriyle (`arr[i, 0]`), sola kaydırmada sondaki boşluklar son örnek değeriyle (`arr[i, -1]`) doldurulur; doğrulama ve saldırı izlerine kaydırma uygulanmaz.
- **EDA İstatistikleri:** `[EDA çıktısı eklenecek]` (`notebooks/01_eda.ipynb` hücre çıktıları boş olduğundan ve `results/` altında `eda_traces_and_labels.png` / `eda_random_key_rank_check.png` dosyaları yer almadığından, genlik aralığı, ortalama, standart sapma ve sınıf dengesi bulguları bu adımda yeniden doğrulanmamıştır; mevcut Bölüm 3'teki değerlere ek yeni sayı eklenmemiştir.)

### IV. DENEYSEL SONUÇLAR (`CNN_best` — Tablo II ve Durum Ayrımı)

Aşağıdaki Tablo II, yalnızca `docs/run_manifest.json` içinde `key_rank_csv_exists: true` ve `final_trace: 2000` şartını sağlayan **4 tamamlanmış ana `CNN_best` (`ID`) koşusunu** içerir. `ID` sızıntı modeli etiketi ve eğri davranışları yerel `results/*_key_rank.png` grafikleriyle görsel olarak doğrulanmıştır; ham `*_history.csv` ve `*_key_rank.csv` dosyaları ise `results_is_symlink: true` nedeniyle bu yerel dizinde bulunmamaktadır.

**TABLO II. Tamamlanmış Ana `CNN_best` (`ID`) Koşularının Sonuçları (`final_trace = 2000`)**

| Koşu                           | Veri Seti            |   Hassasiyet    | Epoch | En İyi Val Loss (Epoch) | Son Train/Val Loss  | Min/Son Mean Rank (2000. iz) | Rank=0 |
| :----------------------------- | :------------------- | :-------------: | :---: | :---------------------: | :-----------------: | :--------------------------: | :----: |
| `cnn_best_ascad_desync0`       | `ASCAD.h5`           |    `float32`    |  50   |     `5.54498` (`4`)     | `4.61858 / 6.31085` |       `125.3 / 185.22`       | Hayır  |
| `cnn_best_desync0_fp16_bs32`   | `ASCAD.h5`           | `mixed_float16` |  30   |     `5.54519` (`1`)     | `1.53475 / 12.6852` |      `126.66 / 162.54`       | Hayır  |
| `cnn_best_desync50_fp16_bs32`  | `ASCAD_desync50.h5`  | `mixed_float16` |  30   |     `5.54507` (`1`)     | `5.44161 / 5.66473` |      `127.92 / 166.34`       | Hayır  |
| `cnn_best_desync100_fp16_bs32` | `ASCAD_desync100.h5` | `mixed_float16` |  30   |     `5.54494` (`1`)     | `5.43882 / 5.65254` |       `133.82 / 193.2`       | Hayır  |

**Key Rank Grafikleri:**

- `results/cnn_best_ascad_desync0_key_rank.png`
- `results/cnn_best_desync0_fp16_bs32_key_rank.png`
- `results/cnn_best_desync50_fp16_bs32_key_rank.png`
- `results/cnn_best_desync100_fp16_bs32_key_rank.png`

**Bulguların Yorumlanması:**

- **Rastgele Taban Çizgisi ($\ln(256) \approx 5.54518$):** 256 sınıflı `ID` sınıflandırmasında tekdüze rastgele tahminin teorik çapraz entropi kaybı $\ln(256) \approx 5.54518$ düzeyindedir. Tablo II'deki 4 ana koşunun tamamında `best_val_loss` bu eşikte (`5.54494`–`5.54519`) kalmış ve **1. veya 4. epochta** yakalanmıştır.
- **Aşırı Öğrenme (Overfitting) Gözlemi:** Özellikle `cnn_best_desync0_fp16_bs32` koşusunda 30 epoch sonunda eğitim kaybı `1.53475` düzeyine inerken doğrulama kaybı `12.6852` değerine yükselerek belirgin aşırı öğrenme sergilemiştir. `cnn_best_ascad_desync0` koşusunda da benzer fakat daha sınırlı bir ayrışma (`4.61858 / 6.31085`) gözlenmiştir.
- **Erken Kontrol Noktası Etkisi:** `src/train.py` içindeki `ModelCheckpoint(monitor="val_loss", save_best_only=True)` mekanizması nedeniyle saldırı aşamasında en düşük `val_loss` değerine sahip erken epoch ağırlıkları (`epoch 1` veya `epoch 4`) değerlendirilmiş; bu nedenle dört koşunun tamamında `Mean Key Rank` eğrileri `2000` iz sonunda `162.54`–`193.2` aralığında kalmış ve `Rank = 0` hedefine ulaşılamamıştır.

#### Duman Testi (`smoke_cnn_fp16`)

`smoke_cnn_fp16` koşusu yalnızca boru hattı doğrulaması amaçlı kısa bir duman testidir ve Tablo II'ye dahil edilmemiştir:

- `dataset: unknown` | `precision: mixed_float16` | `epochs_logged: 2` | `best_val_loss: 5.54589` (`epoch 1`) | `final_train_loss / final_val_loss: 5.54383 / 5.5467` | `final_trace: 500` | `min_mean_rank / final_mean_rank: 127.65 / 249.0` | `reached_zero: false` | `checkpoint_size_mb: 762.85`. Manifestte `key_rank_csv_exists: true` ve `key_rank_png_exists: true` olarak kayıtlıdır; ancak bu yerel `results/` klasöründe PNG/CSV dosyası bulunmamaktadır.

#### Eksik / Yarım Kalan Koşular (`key_rank_csv_exists: false — tamamlanmadı`)

Aşağıdaki 3 koşuda Key Rank değerlendirmesi üretilmediği (`key_rank_csv_exists: false`, `key_rank_png_exists: false`) için herhangi bir saldırı metriği raporlanmamış ve bu koşular **tamamlanmadı** olarak ayrılmıştır:

| Koşu                              | Veri Seti           | Hassasiyet | Kayıtlı Epoch | En İyi Val Loss (Epoch) | Son Train/Val Loss  | Checkpoint (MB) | Durum                                       |
| :-------------------------------- | :------------------ | :--------: | :-----------: | :---------------------: | :-----------------: | :-------------: | :------------------------------------------ |
| `cnn_best_ascad_desync50_shift50` | `ASCAD_desync50.h5` | `float32`  |      17       |     `5.54505` (`4`)     | `5.54243 / 5.54625` |    `508.58`     | `key_rank_csv_exists: false — tamamlanmadı` |
| `cnn_best_desync0_bs64_reg`       | `ASCAD.h5`          | `float32`  |       1       |     `5.54507` (`1`)     | `5.54514 / 5.54507` |    `508.58`     | `key_rank_csv_exists: false — tamamlanmadı` |
| `cnn_best_desync0_d512_bn`        | `ASCAD.h5`          | `float32`  |       2       |     `5.5514` (`2`)      | `5.55227 / 5.5514`  |     `58.59`     | `key_rank_csv_exists: false — tamamlanmadı` |

<!-- CNN_BEST_STEP3:END -->
