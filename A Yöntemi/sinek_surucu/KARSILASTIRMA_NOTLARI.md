# Yöntem Karşılaştırması İçin Ortak Kurallar

Tarih: 13.12.2026, güncelleme 19.12.2026 (ortak ortam Ortak/ortam_v3)
İlgili notlar: `ORTAM_NOTLARI.md`, `ARAC_MODELI_NOTLARI.md`

Klasik yöntem (A: Reeds-Shepp + takip) diğer iki yöntemi karşılaştırırken ölçüt olarak kullanılacak.
Sonuçların karşılaştırılabilir olması için ortamın aynı olması yetmiyor. Aşağıdakilerin üç yöntemde de aynı olması lazım.

## 1. Ortam tek yerden gelsin

- Ortak ortam: `Ortak/ortam_v3/` (ayrıntılar `ORTAM_NOTLARI.md` ve `Ortak/ortam_v3/README.md`).
  Üç yöntem de ortamı buradan import edecek: `from Ortak.ortam_v3 import ParkingEnv`. Kimse kendi kopyasında ortam kodunu değiştirmeyecek.
- Ortamda değişiklik gerekirse grup kararıyla `Ortak/` altında yapılacak; değişiklikten sonra eski sonuçlar yeniden alınacak.
- Değerlendirme ayarları: varsayılan ödül (`shaped`), 16 ışın, bölüm 300 adım (seviye 8'de 600), aksiyon 10 Hz (`dt = 0.1 s`).
- Kütüphane sürümlerini rapora yazın (pybullet, gymnasium, stable-baselines3, numpy, Python).
- Rapordaki karşılaştırma sayılarının hepsi bu ortamdan gelecek.

## 2. Seed'ler ayrılsın

`env.reset(seed=...)` seviyeye göre başlangıç pozunu, hedef park yerini ve park etmiş araçları belirliyor. Aynı seviye ve aynı seed her yöntemde aynı senaryoyu verir.
Aynı seed ve aynı aksiyonlar birebir aynı sonucu veriyor (test edildi).

Seed'ler, senaryo eşlemesi ve gürültü seviyeleri için tek kaynak `Ortak/ortak_ayarlar.yaml`:

| Küme | Seed'ler | Kim kullanır |
|---|---|---|
| Eğitim | `train.py --seed k`: ortamlar `k*1000 + sıra` ile başlıyor, sonraki bölümler ortamın kendi rastgele akışından | RL eğitimi |
| Ayar (tuning) | 100 – 199 | Klasik yöntemin parametreleri (`test_tracker.py`, `run_a.py --seed-start 100 --tag ayar`), RL hiperparametreleri |
| Doğrulama (model seçimi) | 200000'den başlayarak (B'nin kademeli koşuları böyle; C de aynısını kullanacak) | RL'de en iyi checkpoint seçimi |
| Değerlendirme | 100000'den başlayarak 200 bölüm: 100000 – 100199 (`Ortak/ortak_ayarlar.yaml`) | Sadece final sonuçlar. Hiçbir yöntem bu seed'lerle eğitilmez veya ayarlanmaz |

Klasik yöntemi değerlendirme seed'leri üzerinde ayarlarsak ölçüt haksız şekilde iyi çıkar. Bu yüzden A'nın parametreleri sadece ayar kümesinde denendi; son değerler `tracker.py` ve `agent.py` içinde.

## 3. Aynı arayüz

- Her yöntem aracı sadece `env.step(action)` ile kontrol eder. Aksiyon `[direksiyon, gaz]`, ikisi de [-1, 1].
- Aksiyon sıklığı herkes için 10 Hz (her adım 0.1 s).
- Aracın pozunu doğrudan değiştirmek (`env.veh.reset`, `scene.set_ego_pose` vb.) değerlendirme sırasında yasak. Okumak serbest.

## 4. Bilgi farkı raporda yazsın

- RL yöntemleri 22 boyutlu gözlemi kullanıyor (16 ışın, hız, yön, hedefin araca göre konumu, açı hatası).
- Klasik yöntem aracın ve hedefin pozunu doğrudan ortamdan okuyor (`State.measured`, `goal_candidates`).
  S5'te araç pozu gürültülü (`pos_noise_std`, ortamın `est_pose`'u); `obs_noise_std` A'yı etkilemiyor çünkü A gözlemi kullanmıyor.
  Ayrıca planlamada duvarların ve park etmiş araçların yerini biliyor (çarpışma kontrolü). RL bunu ışınlardan ve deneyerek öğreniyor.
  Bu fark raporda belirtilmeli.

## 5. Ortak değerlendirme betiği

Emircan'ın `evaluate.py` döngüsü ortak döngü: `env.reset(seed=...)` → her adımda `model.predict(obs, deterministic=True)` → `env.step(action)`.
Her yöntem SB3 modelleriyle aynı arayüzü sağlıyor:

```python
action, _ = agent.predict(obs, deterministic=True)
```

Klasik yöntemde bu `ClassicAgent(env)`; yeni bölümü kendisi fark edip planlıyor.

`evaluate.py`'nin özet JSON'undaki adlar herkes için aynı kalsın: `success_rate`, `collision_rate`, `timeout_rate`,
`mean_park_time_s` (sadece başarılı bölümler), `mean_final_dist_m`, `mean_final_angle_deg`, `mean_return`, `std_return`.

Betik her bölüm için CSV'ye bir satır yazsın:

| Sütun | Açıklama |
|---|---|
| `method`, `seed` | yöntem adı, senaryo |
| `success` | `info["is_success"]` |
| `crashed` | çarpışma oldu mu (`info["collision"]`) |
| `truncated` | süre doldu mu (`info["timeout"]`) |
| `steps` | bölüm kaç adım sürdü |
| `path_length` | kat edilen yol [m] |
| `gear_changes` | ileri/geri değişim sayısı |
| `final_pos_err`, `final_yaw_err` | bitişte `info["dist_err"]` [m] ve `info["angle_err"]` [rad] |
| `step_time_ms` | adım başına ortalama hesaplama süresi |

Raporda başarı oranı, çarpışma oranı, süre aşımı oranı verilsin. Adım sayısı ve yol uzunluğu sadece başarılı bölümler üzerinden ortalansın.

RL için ayrıca:
- Eğitim süresi ve kullanılan örnek (adım) sayısı.
- En az 3 farklı eğitim seed'i; sonuçlar ortalama ± standart sapma.
- Değerlendirmede deterministik politika (`deterministic=True`); ana tablo deterministik. Eski 50 bölümlük ara değerlendirmeler tabloya girmez.
- Örnek verimliliği: başarı %80'e ulaşmazsa raporda "ulaşılamadı" yazılır.

İstatistik testi ve A: A deterministik ve eğitimsiz, tek bir sonucu var. Eğitim tohumları üzerinden Mann–Whitney (B ve C için önerilen) A ile
RL arasında kullanılamaz (A tarafında tek değer olur). A ile RL karşılaştırması bölüm bazında yapılmalı: aynı test seed'lerinde başarı için
eşleşik McNemar testi, park süresi ve hatalar için Mann–Whitney U. A'nın bölüm bazlı sonuçları `sonuclar/A_*_test.csv` içinde.

## 6. Başarı ölçütü

Kaynak: `Ortak/ortam_v3/parking_env.py`.

- Başarı: araç merkezi park yeri merkezine < 0.5 m, park yeri eksenine açı < 10°, hız < 0.3 m/s ve çarpışma yok. Bölüm biter.
- Araç park yerine burun içeride veya burun dışarıda girebilir; ikisi de başarı.
- Çarpışmada (duvar, bariyer, park etmiş araç) bölüm biter.
- Ortam henüz HER için `achieved_goal` / `desired_goal` sözlük gözlemi vermiyor (künye 4.1 istiyor). SAC+HER için eklenmesi gerekiyor.
