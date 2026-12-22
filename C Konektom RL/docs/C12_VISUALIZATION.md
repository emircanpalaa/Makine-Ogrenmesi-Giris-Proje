# C12 — C yöntemi için PyBullet video gösterimi

**Amaç:** C11'de eğitilmiş FlyWire ve Random PPO modellerini, A/B'nin de kullandığı `Ortak/ortam_v3/ParkingEnv` sahnesinde MP4 olarak oynatmak. Yeni otopark veya araç fizik modeli tanımlanmaz.

Bu, **yalnızca sunum ve davranış inceleme aracıdır**. Model parametreleri, reward, C11 protokolü, bağımsız test kümesi veya checkpoint seçimi değiştirilmez.

## Kurulum

C'nin sanal ortamında:

```bash
python -m pip install 'imageio[ffmpeg]'
```

Çıktılar Git tarafından yok sayılan `C Konektom RL/output/c12_videos/` klasörüne yazılır. Her video için ayrıca JSON metadatası üretilir.

## FlyWire demosu

Repo ana dizininden:

```bash
python "C Konektom RL/c12_visualize.py" \
  --job flywire_s53 --steps 200000 --scenario S1 --seed 900500
```

## Random demosu — aynı senaryo ve aynı başlangıç

```bash
python "C Konektom RL/c12_visualize.py" \
  --job random_g103_s53 --steps 300000 --scenario S1 --seed 900500
```

İki videonun checkpoint bütçeleri farklıdır; bunlar **gösterim** içindir, eşit bütçe karşılaştırması değildir. Adil bütçe karşılaştırması için `--steps` her iki modelde de aynı seçilmelidir.

`--scenario` seçenekleri: `S1` (L0), `S2` (L1), `S3` (L4), `S5-S2` (L1+gürültü), `S5-S3` (L4+gürültü).

S5 için gürültü değerleri açıkça verilir:

```bash
python "C Konektom RL/c12_visualize.py" \
  --job flywire_s53 --steps 200000 --scenario S5-S2 --seed 900500 \
  --obs-noise-std 0.02 --pos-noise-std 0.1
```

Bu gürültü değerleri **gösterim örneğidir**; grupça onaylanan resmi S5 protokolü yerine kullanılamaz.

## Güvenli deney ayrımı

- Demo seed'leri: **900500–999999**, yalnızca görselleştirme.
- C11 doğrulaması: **300000–300099**, bu araçta kullanılamaz.
- Önerilen C11 bağımsız test: **400000–400199**, bu araçta kullanılamaz.
- B doğrulaması ve eski C10 testleri de bu aralıkların dışındadır.
- Demo için belirli bir başarı seed'inin bulunması, modelin genel test başarısı olarak raporlanamaz.
- Video `model_sha256`, ortam SHA-256, sürüm, senaryo, seed ve sonucu JSON'da kaydeder.

## Sonraki aşama

A ve B'nin model ağırlıkları ve politika yükleme arayüzleri erişilebilir olduğunda, üç yöntemin aynı başlangıç seed'lerinde gerçek metrik ve sahne karşılaştırmasını ayrı bir modüle ekle. Sadece video benzerliği eşit eğitim koşulları anlamına gelmez.
