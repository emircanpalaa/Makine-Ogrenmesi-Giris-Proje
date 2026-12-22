# C13.4 — SAC+HER kontrollü S1 pilotu (taslak protokol)

## Kanıt durumu

- Yapısal test: FlyWire, Random, MLP üçü PASS.
- Eğitim smoke: her model 352 ortam adımı, 32 gerçek SAC güncellemesi; model kaydı PASS.
- S1 tanılama: aynı 901000–901002 seed'lerinde 3'er bölüm; üç modelin
  başarı oranı %0. Bu performans bulgusu değildir.
- C11 PPO karşılaştırması tamamlandı ve **ayrı** tutulur. C11'in frozen seçim
  dosyası, eski modelleri veya kilitli kodları değiştirilmeyecek.

## Pilot tasarım

**Bu aşama 1 eğitim seed'li teknik ve öğrenme davranışı pilotudur;
istatistiksel üstünlük iddiası için kullanılamaz.**

| Faktör | Değer |
|---|---|
| Ortam | Ortak `Ortak/ortam_v3/ParkingEnv`, L0/S1 |
| Ortam sürümü / ödül | `v3-kunye10` / `v1` |
| SAC+HER hedefi | `goal_env=True`, `goal_reward=sparse`, `goal_speed=False` |
| Aktörler | FlyWire, derece-koruyan Random g101, standart MLP |
| Eğitim seed | 61 (üç modelde ortak) |
| Eğitim bütçesi | **100.000 ortam adımı/model** |
| Checkpoint | 50k ve 100k |
| SAC | B ile eşleştirilmiş 3e-4; batch 256; buffer 1M; learning_starts 2000; gamma 0.98; tau 0.02; 1 env; 1 gradient/step |
| HER | future, `n_sampled_goal=4` |
| Özellik/critic | B'nin `GoalRelExtractor` sınıfı, iki 256×256 Q ağı |
| Yalnızca tanılama | Seed 901100–901109; 10 bölüm, aynı set |
| Asıl checkpoint seçimi | Ayrı C13 doğrulama protokolü hazırlanıp kilitlenince |
| Bağımsız final test | **Yapılmayacak**; grup onayı ve ön kayıt bekleniyor |

**Random grafı:** Pilot için C11'de üretilmiş
`C Konektom RL/output/random_controls/graph_s101.json` kullan.
Önceki `flywire_random_control.json` sadece smoke testindeydi; C11'in
g101/g102/g103 tekrarlı kontrollerinin yerine raporlanmamalıdır.

## Pilotu çalıştırma

Repo ana dizininde, C'nin `.venv` etkin durumdayken:

```bash
python "C Konektom RL/train_c_sac_her.py" \
  --actor graph \
  --graph "C Konektom RL/output/flywire_graph.json" \
  --seed 61 --timesteps 100000 --checkpoint-freq 50000 \
  --run-name c13_pilot_flywire_s61_100k

python "C Konektom RL/train_c_sac_her.py" \
  --actor graph \
  --graph "C Konektom RL/output/random_controls/graph_s101.json" \
  --seed 61 --timesteps 100000 --checkpoint-freq 50000 \
  --run-name c13_pilot_random_g101_s61_100k

python "C Konektom RL/train_c_sac_her.py" \
  --actor mlp \
  --seed 61 --timesteps 100000 --checkpoint-freq 50000 \
  --run-name c13_pilot_mlp_s61_100k
```

Her çalıştırmada `model.zip` ve `config.json`; ayrıca
`checkpoints/model_50000_steps.zip` ve
`checkpoints/model_100000_steps.zip` beklenir.

## Teknik tanılama (pilot bittikten sonra)

```bash
for RUN in c13_pilot_flywire_s61_100k c13_pilot_random_g101_s61_100k c13_pilot_mlp_s61_100k; do
  python "C Konektom RL/evaluate_c_sac_her.py" \
    --run-name "$RUN" --scenario S1 --seed-start 901100 --episodes 10
done
```

Bu araç şu an **son `model.zip`** dosyasını değerlendirir; 50k/100k
checkpoint seçim sistemi henüz hazırlanmadı. Bu pilot raporu bir model seçimi,
hiperparametre taraması veya resmi doğrulama sayılmaz.

## Pilot sonrası yapılması gerekenler

1. Kontrol: süreç sonu, model/metadata SHA, gradyan güncelleme sayısı,
   kayıtlı checkpointler; başarısız koşu varsa **üzerine yazma**.
2. C13 resmi doğrulama aralığını C11/B ve testten ayrı seçip kilitle;
   checkpoint karşılaştırması/selection/freeze kodlarını ekle.
3. Pilot önceden belirlenmiş öğrenme davranışı ve maliyet hakkında fikir
   verdikten sonra asıl eşit-bütçeli 1M S1 deneylerini planla.
4. En az 3 bağımsız eğitim seed'i ve 3 farklı Random graf seed'i
   (g101–g103) kullan; çapraz graf/eğitim etkilerini ayrı raporla.
5. S2/S3 curriculum ve S5 dayanıklılık testini ayrı protokol olarak kur.
6. PPO'nun `goal_env=False` shaped ödülü ile SAC'in
   `goal_env=True` sparse ödülü **farklıdır**. Aynı park başarı
   ölçümleri karşılaştırılabilir fakat öğrenme algoritması etkisini
   izole etmek için gözlem/ödül koşulları ayrıca kontrol edilmelidir.

**Not:** `train_c_sac_her.py`, `src/sac_her_policy.py`,
B `her_features.py` veya ortak ortam dosyaları değişirse yeni modelleri
eski modellerle aynı koşuya dahil etmeden önce kaynak hash ve sürüm farkları
kontrol edilir. Pilot koşuları sürdürülürken bu dosyaları değiştirme.
