# A Yöntemi: Değişiklik Notları

## 22.12.2026: Boş tune.py kaldırıldı

`sinek_surucu/classic/tune.py` ilk commit'te boş iskelet olarak açılmıştı, hiç doldurulmadı. Ayar `test_tracker.py` ve `run_a.py --seed-start 100 --tag ayar` ile ayar kümesinde (seed 100–199) yapıldı, ayrı bir betiğe gerek kalmadı. Dosya silindi, `KARSILASTIRMA_NOTLARI.md`'deki iki atıf buna göre düzeltildi. Kod ve sonuçlar değişmedi.

## 21.12.2026: Final test sonuçları ve video

Emircan ortama açık arayüz ekledi (`env.est_pose()`, `reset` ve `step` bilgisinde `est_pose`; RL gözlemi de aynı tahminden).
`State.measured` artık bunu kullanıyor (eski iç fonksiyon `_est_pose` kaldırıldı).

`run_a.py --video`: ilk 3 bölümün PyBullet videosu (mp4), `evaluate.py` ile aynı biçim (üstte bilgi bandı, sonda sonuç).
`requirements.txt`: imageio, imageio-ffmpeg, pillow eklendi.

Final test: `ortak_ayarlar.yaml` (ödül v1, ortam v3-kunye10), seed 100000–100199, deterministik, tek sefer.

| Senaryo | Başarı | Çarpışma | Süre aşımı | Park süresi [s] | Konum hatası [cm] | Açı hatası [°] | Manevra | Bölüm ödülü |
|---|---|---|---|---|---|---|---|---|
| S1 (seviye 0) | 200/200 | 0 | 0 | 7.0 | 6.5 | 1.3 | 0.00 | 33.7 ± 0.2 |
| S2 (seviye 1) | 200/200 | 0 | 0 | 10.4 | 7.4 | 1.3 | 0.37 | 33.6 ± 2.2 |
| S3 (seviye 4) | 200/200 | 0 | 0 | 11.5 | 7.3 | 1.3 | 0.37 | 34.0 ± 2.8 |
| Seviye 8 (gösterim) | 200/200 | 0 | 0 | 21.5 | 6.9 | 1.3 | 0.13 | 42.6 ± 4.5 |

Hesaplama: adım başına 0.06–0.08 ms; bölüm başında planlama S1–S2'de ~80 ms, S3'te ~220 ms, seviye 8'de ~1.4 s.

S5 (`gurultu_a.py`, her nokta 200 bölüm, köşeli parantez %95 güven aralığı):

| Konum gürültüsü (gözlem) | S2 başarı | S3 başarı | S3 çarpışma | S2 / S3 konum hatası [cm] |
|---|---|---|---|---|
| 0 m (0) | %100 [98–100] | %100 [98–100] | %0 | 7.4 / 7.3 |
| 0.1 m (0.02) | %100 [97–100] | %100 [98–100] | %0 | 9.2 / 9.2 |
| 0.25 m (0.05) | %98 [96–99] | %98 [94–99] | %1 | 16.8 / 20.2 |
| 0.5 m (0.1) | %65 [58–71] | %68 [61–74] | %4 | 35.8 / 48.6 |

Çıktılar `sonuclar/` altında: `A_S1_test.*`, `A_S2_test.*`, `A_S3_test.*`, `A_extra_demo_test.*` (csv, json, png, mp4), `A_S2_g*_test.*`,
`A_S3_g*_test.*` ve `A_gurultu_test.csv/png`. `.gitignore` değişti: `sonuclar/` içinde sadece `*_test.*` dosyaları git'e giriyor, ayar koşuları girmiyor.

Gürültü seviyeleri yaml'da öneri olarak duruyor. Değişirse sadece `python gurultu_a.py` yeniden çalıştırılır.

## 21.12.2026: Gürültü dayanıklılığı grafiği (künye 6.3)

`gurultu_a.py`: A'yı yaml'daki S5 senaryolarında (S2, S3) ve her gürültü seviyesinde çalıştırıp grafik çiziyor.

```
python gurultu_a.py                                        # test seed'leri (100000'den 200 bölüm)
python gurultu_a.py --seed-start 100 --episodes 100 --tag ayar
```

- Her nokta için `run_a.py` ile aynı CSV/JSON yazılıyor (`A_S2_g2_test.json` gibi); özet tablo `A_gurultu_<etiket>.csv`.
- Grafik `A_gurultu_<etiket>.png`: solda başarı oranı ve %95 güven aralığı (Wilson), sağda ortalama bitiş konum hatası ve 50 cm başarı toleransı.
- x ekseni konum gürültüsü (A'yı etkileyen); gözlem gürültüsü parantez içinde, A'yı etkilemiyor.

Ayar kümesi (100 bölüm/nokta): en yüksek seviyede (0.5 m) S2 %64 [%54–%73], S3 %57 [%47–%66]. 0.25 m'ye kadar %97 ve üstü.
Final grafik gürültü seviyeleri kesinleşince test seed'leriyle alınacak.

## 21.12.2026: S5 konum belirsizliği A'ya bağlandı

- `vehicle.State.measured(env)`: A'nın algıladığı durum. `pos_noise_std > 0` ise konum ve yön, ortamın `info["est_pose"]` için kullandığı
  gürültülü tahminden (`_est_pose()`) geliyor; gürültü yoksa gerçek pozla aynı. Hız gürültüsüz (ortam hıza gürültü eklemiyor).
- `ClassicAgent` hem bölüm başındaki planlamada hem her adımdaki takipte artık `State.measured` kullanıyor.
  `State.from_env` (gerçek poz) sadece testlerde ve `run_a.py`'nin ölçümlerinde (yol uzunluğu, iz çizimi) kalıyor.
- `obs_noise_std` A'yı etkilemiyor, çünkü A gözlemi kullanmıyor. Raporda belirtilmeli.
- A'da filtre veya yeniden planlama yok (künyede yok). Gürültüde takip biraz yanlış yerde bitince araç durup bekliyor; bu bölümler süre aşımıyla bitiyor.

Ayar kümesi (seed 100–199, 100 bölüm), yaml'daki gürültü seviyeleri:

| Gürültü (obs / konum) | S2 başarı | S2 bitiş konum hatası | S3 başarı | S3 çarpışma | S3 bitiş konum hatası |
|---|---|---|---|---|---|
| 0 / 0 m | 100 | 0.07 m | 100 | 0 | 0.07 m |
| 0.02 / 0.1 m | 100 | 0.09 m | 100 | 0 | 0.10 m |
| 0.05 / 0.25 m | 99 | 0.18 m | 97 | 1 | 0.17 m |
| 0.1 / 0.5 m | 64 | 0.29 m | 57 | 2 | 0.40 m |

Başarısızlıkların çoğu süre aşımı (araç hedefin yakınında ama tolerans dışında duruyor). Gürültü seviyeleri yaml'da hâlâ öneri; final sayılar kesinleşince test seed'leriyle alınacak.

Not: `_est_pose()` ortamda alt çizgili (iç) bir fonksiyon. Emircan'dan bunu `reset` bilgisine de koymasını ya da açık bir isimle vermesini istemek iyi olur; ad değişirse `State.measured` gürültüsüz poza düşer.

## 21.12.2026: run_a.py ortak ayarlara (Ortak/ortak_ayarlar.yaml) bağlandı

Emircan'ın ortak ayar dosyası tek kaynak oldu; `run_a.py` artık senaryo eşlemesini, test seed'lerini, bölüm sayısını ve gürültü seviyelerini oradan okuyor.

```
python run_a.py --scenario S1                     # test: 100000'den 200 bölüm
python run_a.py --scenario S3 --noise-level 2     # S5: S3 + yaml'daki 3. gürültü seviyesi
python run_a.py --scenario S2 --seed-start 100 --episodes 100 --tag ayar
python run_a.py --scenario extra_demo             # seviye 8, karşılaştırmaya girmiyor
```

- Senaryolar yaml'dan: S1 = seviye 0, S2 = 1, S3 = 4, `extra_demo` = 8. Yaml'da olmayan seviye için `--level` hâlâ var.
- Varsayılan test: `first_seed` 100000, `episodes` 200 (eskiden 100).
- `--noise-level k`: yaml'daki `obs_noise_std[k]` ve `pos_noise_std_m[k]` ortama veriliyor. A henüz gürültülü pozu (`info["est_pose"]`) okumadığı için
  şimdilik sonucu değiştirmiyor; betik bunu uyarı olarak yazıyor.
- JSON'a eklenenler: `scenario`, `reward_version`, `env_version`, `jerk_penalty`, gürültü değerleri, `mean_n_maneuvers` (ortamın sayacı).
  CSV'ye `scenario` ve `n_maneuvers` sütunları eklendi.
- Dosya adları `A_<senaryo>[_g<gürültü>]_<etiket>` oldu (ör. `A_S3_test.json`, `A_S2_g2_test.json`).
- `requirements.txt`: pyyaml eklendi.

Ortak ödül v1 (R_TIME −0.06, ani hareket cezası 0.01) ile ayar kümesinde S1–S3 yine %100 başarı; ortalama bölüm ödülü 38–39'dan 33–35'e indi (yeni cezalar yüzünden).

## 19.12.2026: Seviye 8 için ara poz (yol haritası Adım 6.2)

Seviye 8'de (dışarıdan geliş) bölümlerin %37'sinde kapıdan park yerine tek bir Reeds-Shepp eğrisi çarpışmasız geçemiyordu.
Doğrudan yol bulunamazsa artık koridorda bir ara pozdan geçiliyor: başlangıç → ara poz → park yeri.

- `vehicle.aisle_waypoints()`: koridorun ortasında (y = 0), x = 12 … −12 arası 1.5 m aralıkla, iki yöne bakan ara pozlar.
- `rs_planner.plan_via()`: her ara poz için iki parçayı ayrı ayrı planlıyor (ikisi de çarpışma kontrollü),
  toplam maliyeti en küçük olanı seçiyor. `rs_planner.concat()` iki yolu uç uca ekliyor.
- `ClassicAgent`: önce doğrudan plan, olmazsa ara pozlu plan. Ara pozlu yollarda vites değişimi başına 5 m ek maliyet var;
  yoksa planlayıcı ara pozda gereksiz küçük ileri-geri manevralar seçiyordu.

Sonuç (ayar kümesi, seed 100–199): seviye 8'de başarı 63 → 100. Vites değişimi ortalaması 0.14, park süresi ortalama 21.6 s.
Diğer seviyeler (0, 3, 6, 7) yine 100/100.

Planlama süresi seviye 8'de ortalama ~400 ms'ye çıktı (ara pozların hepsi çarpışma kontrolüyle deneniyor). Sadece bölüm başında bir kez.

## 19.12.2026: Değerlendirme betiği (yol haritası Adım 5, 2. kısım)

`run_a.py`: `ClassicAgent`'ı Emircan'ın `evaluate.py` döngüsüyle çalıştırıyor. Argümanlar da aynı (`--level`, `--episodes 100`, `--seed-start 100000`, `--reward shaped`).

```
python run_a.py --level 6                                  # değerlendirme (seed 100000–100099)
python run_a.py --level 6 --seed-start 100 --tag ayar      # ayar kümesi
```

Çıktılar `sonuclar/` altında (git'e girmiyor):
- `A_L<seviye>_<etiket>.json`: özet. Adlar `evaluate.py` ile aynı (`success_rate`, `collision_rate`, `timeout_rate`, `mean_park_time_s`,
  `mean_final_dist_m`, `mean_final_angle_deg`, `mean_return`, `std_return`). Ek olarak: `no_path_rate`, `mean_path_length_m`,
  `mean_gear_changes`, `mean_plan_ms`, `mean_step_time_ms`.
- `A_L<seviye>_<etiket>.csv`: bölüm başına bir satır (başarı, çarpışma, süre aşımı, park süresi, yol uzunluğu, vites değişimi,
  bitiş konum/açı hatası, bölüm ödülü, planlama ve adım süresi).
- `A_L<seviye>_<etiket>.png`: ilk 6 bölümün kuşbakışı çizimi. Park etmiş araçlar, hedef park yeri, plan (ileri/geri), aracın izi,
  başlangıç ve bitişte aracın gövdesi görünüyor. Seviye 8'de giriş yolu da çiziliyor.

Not: Ortamdaki seviye numarası ile seviye adı farklı (ör. seviye 6 = `L3_many_cars`). JSON'da ikisi de yazıyor.

Ayar kümesinde deneme: seviye 6, 30 bölüm, %100 başarı, ortalama 11.3 s, adım başına hesaplama 0.02 ms, planlama ~17 ms.

## 19.12.2026: Ajan (yol haritası Adım 5, 1. kısım)

`sinek_surucu/classic/agent.py`: `ClassicAgent`, planlama ve takibi tek sınıfta topluyor. Arayüzü SB3 modelleriyle aynı:
`action, _ = agent.predict(obs, deterministic=True)`. Emircan'ın `evaluate.py` döngüsüne (`env.reset` → `predict` → `env.step`) model yerine konabiliyor.

- Ajan ortamı kurarken alıyor (`ClassicAgent(env)`), çünkü pozu, hedefi ve engelleri ortamdan okuyor.
- Yeni bölüm, ortamın adım sayacı 0'a dönünce anlaşılıyor ve yeniden planlanıyor. Ayrıca `reset()` çağırmak gerekmiyor.
- Yol bulunamazsa araç duruyor (bölüm süre aşımıyla bitiyor).
- `plan_time_ms`: bölüm başındaki planlama süresi. `n_gear_changes`: vites değişimi sayısı.

Değerlendirme seed'leri Emircan'ın `evaluate.py`'sine uyduruldu: 100000'den başlıyor (varsayılan 100 bölüm). `KARSILASTIRMA_NOTLARI.md` §2 ve §5 buna göre güncellendi; ortak arayüz artık `predict(obs)`, özet metrik adları `evaluate.py`'deki gibi.

Emircan'ın döngüsüyle deneme (seed 100–199): seviye 3 ve 6'da 100/100 başarı, ortalama bölüm ödülü 38.5 ve 39.0, planlama ~18 ms.

## 19.12.2026: Takipçi (yol haritası Adım 4)

`sinek_surucu/classic/tracker.py` yazıldı: Stanley (direksiyon), PID (hız) ve segment durum makinesi (TAKİP → DUR → sonraki segment / BİTTİ).

- Stanley: referans nokta hareket yönünde merkezin L önü. Geri giderken yön θ+π alınıp δ'nın işareti çevriliyor
  (bu modelde geri sürüş, direksiyonu ters ileri sürüşle aynı denklemler). Planlanan yolun L ilerisindeki "referans yol" takip ediliyor.
- En yakın nokta sadece aktif segmentte ve son indeksten ileri aranıyor.
- Hız: seyir 1.5 m/s, segmentin son 2.5 m'sinde kalan mesafeyle orantılı yavaşlama (en az 0.3 m/s). Vites değiştirmeden önce araç duruyor, PID integrali sıfırlanıyor.
- Segment sonu: indeks sona yakın ve (son noktaya < 0.15 m veya son noktayı geçmiş).
- Parametreler `TrackerParams` içinde (k = 1.0, k_s = 0.5, Kp = 1.5).

`vehicle.collision_checker` (testten taşındı): planlanan yolu ortamın çarpışma kontrolüyle sınıyor. Takip hatası için
yanlara 0.15 m kaydırılmış pozları da deniyor. Bu pay bazı dar girişlerde tüm yolları elediği için önce paylı,
yol yoksa paysız planlanıyor.

`test_tracker.py`: planla + takip et, seviye başına istatistik ve `takip_seviye<N>.png` çizimi.

| Seviye | Başarı (100 bölüm) | Ort. süre [s] | Konum hatası [m] | Açı hatası [°] | Vites değişimi |
|---|---|---|---|---|---|
| 0 | 100 | 7.0 | 0.06 | 1.3 | 0.00 |
| 1 | 100 | 10.9 | 0.07 | 1.4 | 0.40 |
| 2 | 100 | 7.0 | 0.07 | 1.3 | 0.00 |
| 3 | 100 | 10.9 | 0.08 | 1.4 | 0.43 |
| 4 | 100 | 11.1 | 0.08 | 1.4 | 0.32 |
| 5 | 100 | 12.0 | 0.07 | 1.3 | 0.50 |
| 6 | 100 | 12.2 | 0.07 | 1.3 | 0.40 |
| 7 | 100 | 12.1 | 0.07 | 1.3 | 0.39 |
| 8 | 63 | 22.0 | 0.07 | 1.1 | 0.00 |

Seviye 8'deki 37 başarısızlığın hepsi "yol yok" (kapıdan geçen RS yolu yok); takip hatası değil. Bu seed'ler (100–199) ayar kümesi, değerlendirme için değil.

Sıradaki: Adım 5 (`agent.py`, `run_a.py`, metriklerin CSV'ye yazılması) ve seviye 8 için ara poz.

## 19.12.2026: Ortak ortama geçiş

Grup kararıyla tüm yöntemler Emircan'ın ortamını (`Ortak/ortam_v3`) kullanacak. A yöntemi bu ortama uyarlandı,
kendi yazdığımız PyBullet ortamı (`park_ortami`) kaldırıldı.

### Ortak klasörüne eklenenler

- `Ortak/ortam_v3/vehicle.py` ve `rewards.py`: Ortam bu iki dosyayı import ediyor ama repoda yoktu.
  Emircan'ın eğitim reposundan (`emircanpalaa/Autonomous-parking-with-reinforcement-learning`, `env/`) değiştirilmeden kopyalandı.
  O repoda değişirse buraya da taşınmalı.
- `Ortak/ortam_v3/__init__.py`: Ortam her yerden `from Ortak.ortam_v3 import ParkingEnv` ile açılıyor.
- Ortamın mevcut dosyalarına dokunulmadı.

### A yöntemindeki değişiklikler

| Dosya | Değişiklik |
|---|---|
| `sinek_surucu/classic/vehicle.py` | Baştan yazıldı. Ortamın kendi `BicycleModel` sınıfını kullanıyor, referans noktası araç merkezi. Arka aks dönüşümü kalktı. Yeni: `State.from_env`, `goal_candidates` (burun içeride/dışarıda iki hedef poz), `to_action` (sürtünme telafili), `footprint`. |
| `sinek_surucu/classic/rs_planner.py` | Planlama yarıçapı 1.15 × R_min ≈ 4.37 m. Yeni `plan_best`: iki hedef pozun adaylarından en iyisini seçiyor, istenirse çarpışan yolları eliyor. Yorumlar sadeleştirildi, kaynak ve MIT lisans notu duruyor. |
| `test_vehicle.py` | Model ile ortamın aynı aksiyonlarla aynı sonucu verdiğini ve `to_action` ile istenen ivmenin oluştuğunu test ediyor. |
| `test_rs_planner.py` | Sabit park yerine 40 rastgele başlangıçtan yolları `rs_yollar.png` olarak çiziyor; seçilen seviyede uç nokta doğruluğu, vites değişimi ve çarpışma istatistiği veriyor. |
| `deneme.py` | Ortak ortamın bilgilerini yazdırıyor. 3B pencere: `python deneme.py gui [seviye]`. |
| `park_ortami/` | Silindi. |
| Notlar | `ORTAM_NOTLARI.md`, `ARAC_MODELI_NOTLARI.md`, `KARSILASTIRMA_NOTLARI.md` yeni ortama göre güncellendi. |

Repo kökünde ayrıca:
- `pyrefly.toml`: Editördeki Pyrefly denetleyicisi `Ortak` ve `sinek_surucu` import'larını bulsun diye. Kodun çalışmasını etkilemiyor.
- `.gitignore`: `A Yöntemi/*.png` eklendi (testlerin ürettiği resimler commit'e girmesin).

### Ortak ortamın A yöntemi için önemli değerleri

- Aksiyon `[direksiyon, gaz]`. Direksiyon × 0.6 rad, ivme = gaz × 4 − 0.5 × v. Hız +5 / −2 m/s, adım 0.1 s.
- Araç 4.0 × 1.8 m, aks açıklığı 2.6 m, en küçük dönüş yarıçapı ≈ 3.80 m.
- Başarı: merkez < 0.5 m, açı < 10°, hız < 0.3 m/s, çarpışma yok. Burun içeride veya dışarıda park ikisi de geçerli.

### Test sonuçları

- Model ile ortam: 1000 rastgele adımda konum, yön ve hız farkı 0.
- Planlayıcı (seed 100–199, seviye başına 100 bölüm):

| Seviye | En kısa yol çarpışmasız | Çarpışmasız aday var |
|---|---|---|
| 3 (boş) | 99 | 100 |
| 4 (2 araç) | 91 | 100 |
| 6 (7 araç) | 84 | 100 |
| 7 (10 araç) | 86 | 100 |
| 8 (dışarıdan geliş) | 63 | 63 |

Seviye 8'de bölümlerin %37'sinde hiçbir yol kapıdan geçemiyor; kapının içinde bir ara poza planlamak gerekecek.

### Sıradaki iş

- `tracker.py`: Stanley (direksiyon), PID (hız), vites değişimi için durum makinesi.
- Seviye 8 için ara poz.
- Ortamın künyeye göre eksikleri (HER gözlemi, gözlemde direksiyon açısı, S5 gürültüsü, ani hareket cezası, S1–S5 eşlemesi) grupla konuşulacak.
