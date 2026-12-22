# C11 — Bağımsız rastgele topolojiler ve kontrollü öğrenme hızı karşılaştırması

## Amaç

C9/C10'daki Random sonuçları sadece **bir** yeniden bağlanmış grafa (`graph_seed=42`) ait. Bu graf tesadüfen kolay veya zor öğreniliyor olabilir. C11'de graf seed'ini **eğitim seed'inden ayrı bir deney faktörü** yapıyoruz.

## Önceden dondurulacak protokol (öneri)

- FlyWire: `output/flywire_graph.json` (aynı gerçek alt graf).
- Random: **3 farklı grafik seed'i** `101`, `102`, `103`. Her graf aynı nöron/kenar sayısını, nöron başına in/out derecelerini ve önceden belgelendiği şekilde sinaps işaret/güç özelliklerini korur.
- RL eğitim seed'leri **51, 52, 53**; her Random graf için üç RL seed. FlyWire için de aynı üç RL seed. Toplam **12** yeni 300k eğitim (3 FlyWire + 9 Random).
- PPO, motor readout, reward, S1/L0, 22→2 gözlem/aksiyon, `n_steps=512`, `batch_size=64`, `n_epochs=5`, `lr=3e-4`, `graph_steps=3` tüm FlyWire ve Random koşularında aynı. Ortam/ödül sürümü `env_version=v3-kunye10`, `reward_version=v1`; ayrıca ortam kaynak kodu SHA-256, Git SHA ve graf SHA-256 kaydedilir.
- Checkpoint: 100k, 200k, 300k; aynı çağrı/kaydetme biçimi.
- **C11 doğrulama:** `300000–300099` (100 bölüm). Checkpoint seçimi bu kümede yapılacak.
- **C11 bağımsız nihai test (öneri, ekip onayı gerekli):** `400000–400199` (200 bölüm). Seçim tamamlanmadan açılmayacak.
- **Yasak aralıklar:** `100000–100199` eski C10 testi ve ortak YAML testi; `200000–200199` B doğrulaması; `20000–20049` eski C9 doğrulaması. Yeni doğrulama veya bağımsız C11 testine tekrar atanmaz.
- Ortak `ortak_ayarlar.yaml` dosyasını tek başımıza değiştirmiyoruz. A/B/C nihai kıyas testi tüm yöntemlerde aynı bölüm seed'leri ve aynı senaryolarla önceden ortaklaşa onaylanmalı.

## Önce üret ve doğrula

`C Konektom RL` klasöründen:

```bash
for GSEED in 101 102 103; do
  python src/make_random_control.py \
    --graph output/flywire_graph.json \
    --out "output/random_controls/graph_s${GSEED}.json" \
    --seed "$GSEED"
done
```

Her Random graf için şu özellikleri orijinalle sayısal olarak karşılaştır: nöron/kenar sayısı, in/out derece vektörleri, self-loop/duplicate olmaması, artı/eksi işaret ve sinaps sayısı dağılımı. Başlangıç grafiklerinin **birbirinden farklı** olduğunu da doğrula. Değerlendirme ve veri toplama için graf seed'i ile RL seed'i ayrı kolonlarda saklanmalı.

## Eğitim örneği

```bash
python c8_train_checkpoints.py \
  --graph output/random_controls/graph_s101.json \
  --seed 51 --timesteps 300000 --n-steps 512 \
  --run-name c11_random_g101_s51_300k
```

FlyWire karşılığı:

```bash
python c8_train_checkpoints.py \
  --graph output/flywire_graph.json \
  --seed 51 --timesteps 300000 --n-steps 512 \
  --run-name c11_flywire_s51_300k
```

İsim çakışması olmasın; dolu run klasörleri üzerine yazılmasın.

## Beklenen çıktı/analiz

1. Her graf×RL seed×checkpoint için `success_rate`, `collision_rate`, `timeout_rate`, `mean_final_dist_m`, `mean_final_angle_deg`, `mean_return` kaydı; ayrıca her bölümün `episode_seed`, `success`, `collision`, `timeout`, `steps`, `dist_err_m`, `angle_err_deg`, `n_maneuvers` alanlarını ayrı CSV'de sakla.
2. **Sabit bütçede** 100k/200k/300k başarı eğrisi, ortalama ve seed'ler arası varyasyon; erken öğrenme hipotezi.
3. **Doğrulamayla seçilmiş** checkpoint'in sabitlenmiş bağımsız test başarısı. Testte yeniden seçim YOK.
4. Graf seed'i ve RL seed'i ayrılarak varyans/kısıtların yorumlanması; aynı bölümlerde 200 değerlendirme, 200 bağımsız model olarak sayılmaz.
5. B'nin standart MLP PPO modeli aynı sürüm ortam, **aynı PPO hiperparametreleri, paralel ortam sayısı, eğitim müfredatı, bütçe ve test aralığı** ile ayrıca koşturulmalı. Şimdiki B PPO bu şartları sağlamıyor; eski B sonuçları mimari etkisini izole etmez.
6. S1/S2/S3 (seviye 0/1/4) ile S5 (S2 ve S3 üzerinde önceden ilan edilen gürültü) ayrı raporlanmalı; sadece S1'de eğitilmiş bir modelin diğer senaryolarda genelleme testi, ayrı senaryo eğitimiyle karıştırılmamalı.
7. İstatistik: eşleştirilmiş aynı senaryo için McNemar bölüm sonuçlarından hesaplanabilir; genellenebilirlik iddiasında bağımsız **eğitim seed'i** ve **graf seed'i** birimleri de analiz edilmelidir. Bölüm sayısı bağımsız eğitim sayısı değildir.

## Olası sonuçlar

- FlyWire çoğu Random graf karşısında **erken** avantajlıysa, topolojiye bağlı örnek verimliliği hipotezi güçlenir.
- Random graf sonuçları birbirinden çok farklıysa, tek grafa dayalı C9/C10 karşılaştırması temsilî değildir.
- Son başarı benzerse, topolojinin erken öğrenmeye etkisi ve nihai başarı ayrı raporlanır.

Bu bir **plan**dır; C11 deneylerinin sonuçları henüz mevcut değildir.

## Karşılaştırma önkoşulları ve sürüm bilgisi

- **Ön koşul:** `evaluate_c_ppo.py --episodes-csv ...` ile bölüm bazlı kayıt ve `c8_train_checkpoints.py` ile ortam/graf parmak izi kaydı çalıştığı doğrulanmadan 12 koşuya başlanmaz.
- **C9/C10:** `R_TIME=-0.02` geçmişte kullanıldı; ortak v1'e geçmeden alınan başarı/return değerleri A/B'nin güncel return değerleriyle eşdeğer değildir. Eski raporlar tarihsel kayıt olarak korunur.
- **Künye durumu:** C yalnızca PPO içerir; SAC+HER C tarafında uygulanmış değildir. 3 graf yayılımı zaman ekseninde RNN değildir. Nöron susturma, S5, TensorBoard ve arayüz ayrı geliştirme kalemleridir.


## Otomatik koşu yöneticisi (C11 Research V2)

Komutları **repo kökünden**, C sanal ortamı etkin halde çalıştırın:

```bash
python "C Konektom RL/c11_experiment_runner.py" plan
python "C Konektom RL/c11_experiment_runner.py" prepare
python "C Konektom RL/c11_experiment_runner.py" smoke
```

- `plan` yalnızca 12 eğitim kombinasyonunu listeler, dosya yazmaz.
- `prepare` 101/102/103 Random grafları doğrular/oluşturur ve
  `output/c11_v1/manifest.json` içine ortam, kaynak kod, graf hash'leri ve
  deney parametreleriyle **kilitli protokol** yazar.
- `smoke` FlyWire ve Random için **512 adımlık** iki kısa koşu yapar;
  performans kanıtı değildir.
- Ortam veya kullanılan eğitim kodu değişirse manifest hash'i uyuşmaz;
  uzun eğitime devam edilmez. Böylece farklı koşullar aynı deneyde
  yanlışlıkla birleştirilmez.
- Tamamlanan ve doğru protokolle eşleşen koşular tekrar çalıştırılmaz;
  yarım kalan koşular **silinmez ve otomatik devam ettirilmez**.
- Loglar `output/c11_v1/logs` altında; `output` Git dışında kalır.
- Uzun eğitim kendiliğinden başlamaz. Açık komut gerekir:

```bash
python "C Konektom RL/c11_experiment_runner.py" train --only flywire_s51
# 12 koşunun tümünü başlatmak için, protokol onayı ve smoke kontrolünden SONRA:
# python "C Konektom RL/c11_experiment_runner.py" train --all
```

**Henüz otomatik model seçimi/test yoktur.** Ortak ekip nihai test
seed aralığını onaylayana ve doğrulama-only seçim betiği
hazırlanana kadar bağımsız final test açılmamalıdır.


## Checkpoint doğrulama / öğrenme eğrileri

**Final test aralığına dokunmadan** C11 doğrulama protokolü:
- S1 (seviye 0), 100 bölüm, `300000–300099`.
- Checkpoint bütçeleri `100000`, `200000`, `300000` çevre adımı.
- 300k modeli için `checkpoints/model_300000_steps.zip` kullanılır;
  `model.zip` son PPO rollout'unda birkaç ek adıma ulaşabilir.
- Her checkpoint için 100 satırlık episode CSV + metrik summary JSON;
  model SHA-256, protokol SHA-256 ve değerlendirme kodu SHA-256 kaydedilir.
- Önceden ilan edilmiş seçim kuralı: en yüksek başarı; eşitlikte
  en düşük çarpışma, sonra en düşük mesafe hatası, sonra daha erken checkpoint.
- `freeze` yalnızca **12 x 3 = 36** doğrulama tamamlanmışsa
  `frozen_selection.json` üretir. Mevcut selection üzerine yazmaz.
- **Final test otomasyonu bu araçta yoktur** ve `400000–400199`
  ekip onayı gelene kadar açılmayacaktır.

Repo kökünden, sanal ortam etkin halde:

```bash
python "C Konektom RL/c11_validate.py" status
python "C Konektom RL/c11_validate.py" smoke-eval
# Uzun eğitimler bittikten sonra:
python "C Konektom RL/c11_validate.py" validate --only flywire_s51
python "C Konektom RL/c11_validate.py" validate --all
python "C Konektom RL/c11_plot_validation.py"
# Bütün doğrulamalar tamamlanıp kontroller yapıldıktan sonra:
python "C Konektom RL/c11_validate.py" freeze
```

Öğrenme eğrileri, her topoloji için **3 bağımsız PPO eğitim seed'inin**
ortalama başarı ve standart sapmasını gösterir. Random g101/g102/g103
üç ayrı grup olarak raporlanır; bunların 9 koşusu, 9 bağımsız
biyolojik topoloji veya 900 bağımsız eğitim gibi yorumlanmaz.
