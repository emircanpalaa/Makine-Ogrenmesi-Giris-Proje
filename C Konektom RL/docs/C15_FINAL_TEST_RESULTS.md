# C15: FlyWire SAC+HER kademeli eğitimin bağımsız final sonuçları

## Protokol
- Aktör: FlyWire konektomu, 256 nöron ve 4043 yönlü bağlantı; algoritma SAC+HER, seyrek hedef ödülü.
- Eğitim: seed 61, 300.000 adım, 118,35 dakika; aşamalar 0–60k S1, 60–180k S2, 180–300k S3.
- En iyi checkpoint: **300k**, yalnızca C15 doğrulama seed'leri 600000–600009 kullanılarak seçildi. Bu doğrulamanın S1/S2/S3 başarısı %100/%40/%40; her senaryoda 10 bölüm.
- Bağımsız **final test**: S1=0, S2=1, S3=4; her senaryoda **200** bölüm; sabit tohum aralığı **100000–100199**. Toplam 600 deterministik bölüm; aynı checkpoint bütün senaryolarda kullanıldı.
- Ortam sürümü v3-kunye10, reward sürümü v1; SAC+HER hedefe dayalı sparse reward kullanıyor. PPO shaped return'leriyle numerik getiriler karşılaştırılmamalı.
- Model SHA256: 1be3882a0851941e4b04fc2843c3d9fa7d3bd72b586913ee8764160f95d3bb8f.
- Ortam SHA256: dd5c62e572d0ab7aac0a3c86e27ffda940905a1aabf9f2c6f970feeca35bddaa.
- Kaynaklar: yerel C15 final_summary.json ve episode_results.csv; değerlendirme kodu C Konektom RL/c15_final_test.py.

## Kesin final test tablosu

| Metrik | S1 | S2 | S3 |
|---|---:|---:|---:|
| Toplam bölüm | 200 | 200 | 200 |
| Başarı | **200 / %100** | **48 / %24** | **48 / %24** |
| Çarpışma | 0 / %0 | 44 / %22 | 96 / %48 |
| Zaman aşımı | 0 / %0 | 108 / %54 | 56 / %28 |
| Ortalama adım | 34,72 | 186,75 | 119,22 |
| Ortalama süre | 3,47 sn | 18,68 sn | 11,92 sn |
| Ortalama konum hatası | 10,91 cm | 296,36 cm | 407,36 cm |
| Ortalama açı hatası | 1,31° | 19,63° | 23,92° |
| Ortalama manevra | 0,225 | 7,64 | 8,685 |

Not: Mesafe ve açı hatası, başarı ve başarısızlık dahil *tüm* bölümleri kapsar.
CSV incelendi: 600 satır, her senaryoda 200 farklı seed, eksik değer yok, her bölümün sonucu başarı/çarpışma/zaman aşımı kategorilerinden tam olarak biri.

## A/B/C sonuçlarının yan yana görünümü

A ve B sayıları ekibin son paylaşılan sunumundaki sonuçlar; C yukarıdaki final testtir.

| Yöntem | S1 | S2 | S3 | Bütçe | Açıklama |
|---|---:|---:|---:|---|---|
| A Reeds–Shepp + Stanley/PID | %100 | %100 | %100 | Eğitim yok | Tam çevre bilgisi |
| B PPO | %100 | %80,2 | %3,3 | 5 M adım | 3 eğitim tohumu |
| B SAC+HER | %100 | %65,2 | %59,8 | 1,5 M adım | 3 eğitim tohumu |
| **C FlyWire SAC+HER** | **%100** | **%24** | **%24** | **300k adım** | **1 eğitim tohumu** |

- B SAC+HER, C'ye göre S2'de 41,2 yüzde puan, S3'te 35,8 yüzde puan daha yüksek.
- C, B PPO'ya göre S3'te 20,7 yüzde puan yüksek; S2'de 56,2 yüzde puan düşük.
- Aynı senaryo ve test seed'leri kullanılsa da **eğitim bütçeleri, eğitim tekrarı ve yer yer gözlem/ödül yapıları farklı**. Bu tablo eşit koşullarda yöntem ya da biyolojik topoloji üstünlüğünün kanıtı değildir.
- C15'te Random ağ eğitilmedi; biyolojik topolojiye özgü bir kazanç iddia edilemez. C11 PPO ve C13 S1 pilot FlyWire/Random sonuçları farklı deneyler olarak sunulmalıdır.

## Temel çıkarım
S1'de 200/200 park başarısı, FlyWire tabanlı SAC+HER aktörünün temel görevi öğrenebildiğini gösteriyor. Kademeli eğitim sonunda zor senaryolarda başarısı yalnızca %24: S2'de zaman aşımı (%54), S3'te çarpışma (%48) temel sorun. C13 S1-only zero-shot S2/S3 %5/%0 tanılamalarıyla farklı başlangıç aralıkları kullanıldığı için doğrudan sayısal/istatistiksel iyileşme iddiası kurulmaz.

## Sunum için önerilen kısa metin
> Konektom tabanlı FlyWire SAC+HER aktörü, 300 bin adımlık kademeli eğitimden sonra bağımsız testte S1'de %100, S2 ve S3'te %24 başarıya ulaştı. S2'de zaman aşımı, S3'te çarpışmalar öne çıktı. B'nin SAC+HER yaklaşımı zor senaryolarda daha yüksek başarı gösterse de B 1,5 milyon adımla ve üç eğitim tohumuyla, C yalnızca 300 bin adımla ve tek tohumla eğitildi. Bu, biyolojik topolojinin üstünlüğü veya genel başarısızlığı hakkında kesin çıkarım vermez.

**Deney kapatma kararı:** C15 için yeni eğitim veya model seçimi yapılmayacak. Sonuçlar sunum ve rapora aktarılacak.
