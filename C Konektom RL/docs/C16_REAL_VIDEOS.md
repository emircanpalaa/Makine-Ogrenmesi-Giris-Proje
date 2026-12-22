# C16 — Gerçek PPO ve SAC+HER checkpoint videoları

## Hedef
Yeniden eğitim yok. Mevcut C11 PPO, C13 SAC+HER ve C15 SAC+HER
checkpointleri ile PyBullet ortamında deterministik gerçek park
bölümleri oynatılır. Aynı seed aynı başlangıç senaryosu demektir.

Çalıştırma, **repo kökünde** C sanal ortamı açıkken:

```bash
git pull --ff-only fork feature/c-research-v2
python -m pip install "imageio[ffmpeg]" pillow

python "C Konektom RL/c16_training_videos.py" --preset ppo
python "C Konektom RL/c16_training_videos.py" --preset sac
python "C Konektom RL/c16_training_videos.py" --preset curriculum
python "C Konektom RL/c16_training_videos.py" --preset errors
python "C Konektom RL/c16_training_videos.py" --preset ppo_random
```

Hepsini tek seferde üretmek için (alternatif): `--preset all`.
Önce `ppo` ve `curriculum` ile başlamak önerilir. Gerekirse uygun
örnek bulma denemesi `--scan-limit 60` ile artırılabilir. Yeni taramada
önce üretilmiş dosyaların üzerine yazılmaz; farklı `--output-dir` kullanın.

## Beklenen 6 video ve sunum mesajı

| Video | Model(ler) | Gösterilecek şey |
|---|---|---|
| 01 | C11 FlyWire PPO 100k, 200k, 300k | Aynı S1 başlangıcında erken, orta, son checkpoint davranışı. PPO'da geç öğrenme düşüşü de görülebilir. |
| 02 | C13 FlyWire SAC+HER 50k, 100k | S1'de iki eğitilmiş checkpoint, mesafe/adım davranışı. |
| 03 | C15 FlyWire SAC+HER 50k, 150k, 300k | Aynı **S3** başlangıcında kademeli eğitim öncesi ve sonrası davranış. 50k zaten S1 eğitimi almıştır; S3'e zero-shot denemedir. |
| 04 | C15 300k S2 | Gerçek zaman aşımı, hedefe ulaşamama örneği. |
| 05 | C15 300k S3 | Gerçek çarpışma örneği. |
| 06 | C11 FlyWire/Random PPO, 200k | Aynı eğitim adımı ve başlangıçta farklı topoloji davranışı. |

01 ve 03 için örnek seed taraması `erken başarısız / son başarılı`
durumunu bulmayı **dener**. Bulamazsa ilk taranan gerçek bölüm kullanılır ve
`desired_pattern_found=false` kaydedilir. 02 için iki checkpoint de
başarılıysa sonraki checkpointin daha düşük konum hatalı veya daha az
adımlı örneği aranır; tersi bulunduğunda gelişme iddiası kurulmaz.
04 ve 05 hata kategorisini arar.

## Gerçeklik ve bilimsel doğruluk

- Tüm görüntüler `Ortak/ortam_v3/parking_env.py` render çıktısı.
- Demo seed'leri `930000..939999`; eğitim doğrulaması ve final testinden ayrı.
- Videolar **tekil örneklerdir**, başarı oranını temsil etmez.
- C11 PPO shaped ödül, C13/C15 SAC+HER sparse hedef ödülünü kullanır;
  videolarda farklı reward return değerleri yan yana karşılaştırılmamalı.
- C13 S1 50k'da zaten yüksek başarı gösterdi; bu nedenle '50k hiç
  öğrenmemişti' veya '50k'dan 100k'ya başarı kesin arttı' gibi
  gerçek dışı açıklama kullanılmamalı.
- C15 S3 final %24 ve S2 final %24 başarı, 200'er bağımsız bölümden
  ölçülmüştür. Seçilmiş video bu oranın **yerine geçmez**.
- PPO 300k'ya kadar aynı örnekte performans mutlaka artmaz. Geç düşüş
  de araştırma açısından anlamlıdır.
- 50k/100k gibi etiketler **eğitim adım sayısıdır**; video kaydı eğitim
  esnasında değil, saklanmış checkpoint sonradan çalıştırılarak üretilir.
- Kaydedilen `.json` dosyasında her videonun seed'i, model SHA256, sonuç
  türü, bitiş mesafesi/açı hatası ve adım sayısı bulunur.
- `manifest_<preset>.csv` bütün klipleri bir arada gösterir.
- Model/ortam ve eski deney dosyalarına yazma yapılmaz.

## Sunumda kullanım
Bir tane 01 PPO videosu, bir tane 03 C15 S3 gelişim videosu,
ardından 04/05 hatalarından birinin kısa kesiti gösterilmesi yeterli.
Sunum süresi kısıtlıysa her tam videoyu izletmek yerine başarılı/
başarısız sonucu görünür hâle gelen kısa kesitler seçilir.
Her görselde yöntem (PPO veya SAC+HER), checkpoint, S1/S2/S3, seed
ve sonuç türü yazılıdır.

## Dosyaların yeri
`C Konektom RL/output/c16_videos/`:
MP4 videolar, aynı adlı JSON sonuçları ve preset CSV manifesti.

Hedef C'nin mevcut kanıtlarını açıklamak; yeni deney bütçesi açmak değil.
