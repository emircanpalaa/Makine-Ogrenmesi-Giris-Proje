# C14 bulguları → C15 kademeli FlyWire/Random SAC+HER eğitim planı

## C14 zero-shot genelleme (100k SAC checkpoint, eğitim seed 61)

Bu rakamlar eğitimde kullanılmamış ancak **diagnostic** amaçla ayrılmış
20'şer başlangıçta alınmıştır; resmi doğrulama veya final test değildir.

| Senaryo | FlyWire başarı | Random g101 başarı | FlyWire çarpışma | Random çarpışma | FlyWire zaman aşımı | Random zaman aşımı |
|---|---:|---:|---:|---:|---:|---:|
| S1 | %95 | %100 | — | — | — | — |
| S2 | %5 (1/20) | %20 (4/20) | %40 | %65 | %55 | %15 |
| S3 | %0 (0/20) | %5 (1/20) | %50 | %60 | %50 | %35 |

S1 100k değerlendirmenin 20 seed'i (901200..901219), S2 901300..901319,
S3 901400..901419; ayrı test setleri. S1'deki başarı düşüşü genellemeyi
tek başına açıklamaz. Random'ın S2 başarısı daha yüksek, fakat çarpışması
da daha yüksek. Bir eğitim seed'i ve bir Random graf sonuçları,
biyolojik topoloji üstünlüğü/üstünsüzlüğü kanıtı değildir.

## C15 deneyinin amacı

S1'deki temel park öğrenmesini S2 rastgele başlangıç ve S3 engelli otoparka
**kademeli eğitimle taşımak**. FlyWire ile derece-koruyan Random g101
aynı aşama takvimi, ortam, model bileşenleri, adım bütçesi ve seed'lerde
değerlendirilir. S1 modeli üstüne transfer başlatılmıyor; bu yeni eğitim
**sıfırdan başlar**, çünkü C13 sadece model.zip kaydetti; HER replay
buffer'ını kaydetmedi. C13 modeli üstüne tam ve güvenilir kaldığı yerden
devam iddiasında bulunmuyoruz.

## Teknoloji

Yeni dosya: `C Konektom RL/c15_train_curriculum.py`.

- B'nin kullandığı stage-mixing arayüzü: `set_level_mix`,
  current level %60; geri kalanı **0..(current level - 1)** arasında
  eşit dağıtılır. Level 4 için bu dağılım 0,1,2,3'ü içerir.
- S1/S2/S3 resmi gösterim seviyeleri 0,1,4; eğitim stage'leri de bu
  seviyelerde gerçekleşir; alt seviyeler karma eğitim yoluyla görülür.
- SAC+HER: B'nin `GoalRelExtractor` kodu, 256 nöron/4043 yönlü
  kenar, Gaussian aktör, standart twin-Q critic;
  goal_env=True, sparse, goal_speed=False.
- B ile aynı temel hiperparametreler: lr=3e-4, gamma=.98, tau=.02,
  batch=256, learning_starts=2000, future HER n_sampled_goal=4.
- Düzenli kaynak hash'leri ve ortam v1 kaydı `protocol.json`.
- Doğrulama: S1/S2/S3, deterministik; her biri 10 bölüm,
  **600000–600009** C15'e ayrılmış doğrulama seed'leri.
  C10, C11, B test/tohumları ve önceki diagnostikler değildir.
- En iyi model seçimi: S1/S2/S3 başarı ortalaması; eşitlikte düşük
  çarpışma, düşük mesafe, erken checkpoint. Bu, B ile aynı genel
  başarı hedefine bakar fakat B'nin eşitlik kuralından farklıdır.
- Test seed'lerine hiç dokunulmaz. Eğitimin son `model.zip`,
  doğrulamayla seçilen `best_model.zip`, ara modeller
  `checkpoints/` içinde tutulur.

## 1 — Kısa teknik smoke, eğitim ölçütü DEĞİL

Repo kökünde, C .venv etkin:

```bash
python "C Konektom RL/c15_train_curriculum.py" \
  --smoke \
  --graph "C Konektom RL/output/flywire_graph.json" \
  --run-name c15_flywire_smoke_s61
```

352 adımda aşama geçişini, 2 doğrulama turunu ve SAC güncellemelerini
test eder. 32 SAC güncellemesi beklenir. Aynı isimle çalıştırma
tekrarlanamaz; eski run silinmez veya üzerine yazılmaz.

## 2 — Bilgisayar bütçesi kısıtlıysa pilot

**Başlangıç için önerilen** adım bütçesi: 300.000/model;
0–60k S1, 60–180k S2, 180–300k S3-karma eğitim.
Bu, B'nin tam 1.5M/0-150k-500k deneyinin **aynısı değildir**.

```bash
python "C Konektom RL/c15_train_curriculum.py" \
  --graph "C Konektom RL/output/flywire_graph.json" \
  --run-name c15_flywire_s61_pilot --seed 61 \
  --timesteps 300000 --stages "0:0,60000:1,180000:4" \
  --checkpoint-freq 50000 --eval-freq 50000 --eval-episodes 10
```

Aynı koşulda Random:

```bash
python "C Konektom RL/c15_train_curriculum.py" \
  --graph "C Konektom RL/output/random_controls/graph_s101.json" \
  --run-name c15_random_g101_s61_pilot --seed 61 \
  --timesteps 300000 --stages "0:0,60000:1,180000:4" \
  --checkpoint-freq 50000 --eval-freq 50000 --eval-episodes 10
```

Önce **yalnızca smoke**, ardından iki pilotu ayrı ayrı çalıştır;
aynı Mac üzerinde iki eğitim eş zamanlı başlatma.

## 3 — Ekip/B ile tam ölçekli karşılaştırma

B'nin 1.5M adımlık takvimi: `--timesteps 1500000 --stages
"0:0,150000:1,500000:4"`. Uzun eğitimden önce pilot başarı, compute
maliyeti, kod sürümleri ve kalıcı checkpoint alanları değerlendirilmeli.
3 eğitim seed'i ve 3 Random graf seed'iyle tekrarlanmalı.

## Bilinmesi gerekenler

- Model.zip ve best_model.zip, HER replay buffer'ını varsayılan olarak
  içermez. Bu yüzden model dosyasıyla tam kesintisiz eğitim devam
  ettirme iddiası yoktur. `--save-replay-buffer` seçeneği
  checkpoint'lerle birlikte buffer'ı saklayabilir fakat büyük disk alanı
  kullanır; Stable-Baselines3 sürümünde teknik testi gereklidir.
- C15 protokolü deneyin başında dosyaya yazılır; eğitim yarıda kesilirse
  aynı adla yeniden başlamaya izin verilmez. Bu koruma veri kaybını
  önlemek içindir.
- Doğrulama seçimi ve 300k pilot, S2/S3 için araştırma geliştirme
  ölçümleridir. Nihai test ve sunuma konacak genel üstünlük iddiası
  için bağımsız, ekipçe onaylanan test protokolü gereklidir.
- C11 dondurulmuş seçimlere, C13 eğitilmiş modellerine,
  ortak ortam ve reward kodlarına DOKUNULMAZ.
