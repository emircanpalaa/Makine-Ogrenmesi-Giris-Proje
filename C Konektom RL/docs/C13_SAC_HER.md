# C13 — FlyWire / Random SAC+HER (başlangıç entegrasyonu)

## Amaç

C11'deki PPO modellerini **değiştirmeden** ikinci bir öğrenme algoritması eklemek:
SAC + HER. Araştırmanın deney faktörleri:
1. Aynı SAC+HER altında `FlyWire` gerçek konektom ↔ bağımsız rewired graf ↔ MLP aktör.
2. Aynı FlyWire topolojisinde PPO ↔ SAC+HER (algoritma karşılaştırması; gözlem/ödül farkları belgelenir).

Şimdilik **S1/L0** entegrasyonu yazılmıştır. S2/S3 curriculum, S5, final
değerlendirme ve istatistiksel testler tamamlanmış değildir.

## B ile ortak SAC ayarları

B kaynağı: `B SAC HER PPO/train_sac_her.py` ve `B SAC HER PPO/her_features.py`.
C, B'nin `GoalRelExtractor` sınıfını **doğrudan içe aktarır**; ayrıca
standart SAC MLP critic için `net_arch=[256, 256]` kullanır.

| Ayar | B / C13 |
|---|---|
| Hedef gözlemi | `goal_env=True`, `goal_speed=False` |
| Gözlem | `observation(19)`, `achieved_goal(5)`, `desired_goal(5)` |
| Özellikler | B `GoalRelExtractor` → 33 özellik |
| Replay buffer | `HerReplayBuffer`, future, `n_sampled_goal=4` |
| SAC | gamma=0.98, tau=0.02, lr=3e-4 |
| Eğitim | 1 env, 1 gradient/step, learning_starts=2000, batch=256 |
| Buffer | 1.000.000 |
| Critic | 2 adet 256×256 Q ağı, B ile aynı |
| Ödül | Ortak v1, goal_reward=sparse, jerk=0.01 |

**Kontrol edilen fark:** C graph aktörü, B/MLP aktörü yerine geçer.
SAC'in Gaussian motor ortalama (`mu`) çıkışı 256 nöronlu/4043 kenarlı
motor devresinden gelir. Log standart sapma (`log_std`) özellikler üstünde
ayrı doğrusal başlık olarak öğrenilir. SAC'in dağılımı `tanh` uygular;
graf çıktısında ikinci kez `tanh` uygulanmaz. Bu farklılık bilimsel raporda
açıkça belirtilir; aktör parametre sayısı MLP ile birebir aynı değildir.

## Dosyalar

- `src/sac_her_policy.py`: SAC için biyolojik aktör.
- `train_c_sac_her.py`: Graph/MLP seçenekleri, eğitim ve otomatik metadata.
- `demo/check_c13_sac.py`: dictionary gözlem, grafik çıkış, gradyanlar,
  model kaydetme/yeniden yükleme için yapısal kontrol.

## İlk çalıştırma: yapısal test

Repo ana dizininden, C'nin sanal ortamı etkin hâlde:

```bash
python -m py_compile \
  "C Konektom RL/src/sac_her_policy.py" \
  "C Konektom RL/train_c_sac_her.py" \
  "C Konektom RL/demo/check_c13_sac.py"

python "C Konektom RL/demo/check_c13_sac.py"
```

Bu test gerçek park eğitimi yapmaz, yalnızca SAC aktörünün teknik
yapısını denetler.

## Kısa eğitim smoke testi (ayrı modeller)

`--smoke` seçeneği 352 adımlık eğitim, HER'in ilk tamamlanmış bölümü
örnekleyebilmesi için 320 `learning_starts`, batch 32 ve en az 1 gradient
güncellemesi gerektirir. Bu ayarlar B'nin asıl eğitim ayarları **değildir**.
Kısa test sonucu performans olarak raporlanmaz.

```bash
python "C Konektom RL/train_c_sac_her.py" \
  --actor graph --graph "C Konektom RL/output/flywire_graph.json" \
  --smoke --seed 61 --run-name c13_flywire_smoke_s61

python "C Konektom RL/train_c_sac_her.py" \
  --actor graph --graph "C Konektom RL/output/flywire_random_control.json" \
  --smoke --seed 61 --run-name c13_random_smoke_s61

python "C Konektom RL/train_c_sac_her.py" \
  --actor mlp --smoke --seed 61 --run-name c13_mlp_smoke_s61
```

`output/sac_her_runs/<run-name>/model.zip` ve `config.json`
oluşur. Mevcut koşuların üzerine yazılmaz.

## Uzun koşulara geçmeden önce

- Yapısal test + 3 smoke eğitim + model yükleme doğrulansın.
- B ve C kod/env/critic/feature/hyperparametre farkları belgelenip
  ekipçe sabitlensin; B başka repository'de çalıştığı için *aynı kod*
  iddiasını sürüm/hash olmadan kullanmayın.
- C13 doğrulama ve checkpoint seçimi için bağımsız aralık önceden
  kararlaştırılsın; C11'in dondurulmuş sonuçlarını açmayın.
- B ile eşit bütçeli SAC+HER, ardından 3 eğitim seed'i ve bağımsız
  Random graf seed'leri planlansın.
- C11 final test için önerilen `400000–400199` aralığı **onay bekler**.
  C13'e de otomatik uygulanmamalı.
- B'nin kademeli curriculum denemeleri C13'ün ilk S1 koşularıyla
  doğrudan adil karşılaştırma değildir.

## Koruma

`C Konektom RL/results/c11/` ve kilitli
`output/c11_v1/manifest.json` değiştirilmez. C13 yalnızca yeni
dosyalarda geliştirilir. `Ortak/ortam_v3/` ve B'nin kodları değiştirilmez.


## İlk smoke testler tamamlandı (21 Aralık 2026)

Aynı 61 eğitim seed'i ve 352 ortam adımıyla **FlyWire, Random, MLP**
modellerinin tamamı 32 SAC gradyan güncellemesi yaptı; ayrı `model.zip`
ve `config.json` dosyaları üretildi. Bu **öğrenilmiş park başarısı değildir**.

İlk bölüm-bazlı davranış tanılaması için ayrı bir komut eklendi:
`evaluate_c_sac_her.py`. Ortam `goal_env=True`, `goal_reward="sparse"`
olarak yeniden açılır; SAC+HER modelleri HER replay buffer nedeniyle
**env argümanı verilerek** yüklenir. Değerlendirme, ortama/algoritmaya
ait kaynak kodunun SHA-256 kayıtlarını kontrol eder.

Repo kökünden:

```bash
for RUN in c13_flywire_smoke_s61 c13_random_smoke_s61 c13_mlp_smoke_s61; do
  python "C Konektom RL/evaluate_c_sac_her.py" \
    --run-name "$RUN" --scenario S1 --seed-start 901000 --episodes 3
done
```

Her modelin sonucu `output/c13_diagnostics/` içine 3 satırlık episode CSV
ve JSON summary olarak yazılır; mevcut bir dosyanın üzerine yazılmaz.
Bu **901000+** seed aralığı yalnızca teknik/diagnostic kullanım içindir;
C11 doğrulaması (`300000–300099`), C11 önerilen final testi
(`400000–400199`), B doğrulama veya ortak test aralığı değildir.
SAC'in `goal_env=True, goal_reward=sparse` ödülleri C11 PPO'nun
`shaped` return metrikleriyle karşılaştırılmaz.

**Uzun eğitim önkoşulu:** Bu değerlendirmeler başarılı çalışmalı,
ardından C13 için sabit ayrı doğrulama/model seçimi protokolü oluşturulmalı
ve aynı eğitim bütçesiyle FlyWire/Random/MLP karşılaştırması dondurulmalıdır.
