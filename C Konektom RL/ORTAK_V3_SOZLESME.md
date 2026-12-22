# Ortak v3 — C yöntemi arayüz sözleşmesi (21.12.2026)

Bu belge ilk C entegrasyonundaki eski snapshot'ın yerini alır.
**Gerçek referans:** `Ortak/ortam_v3/` ve `Ortak/ortak_ayarlar.yaml`.
Bir deneyde kullanılan kaynak dosyaları için Git SHA ve `environment_sha256` de kaydedilir.

## Environment / PPO varsayılanları
- `ParkingEnv(level=0, reward_variant="shaped", n_rays=16)`
- Gözlem: `Box(-1, 1, (22,), float32)`. 16 ray, hız, sin/cos yönelim,
  hedefe bağıl konum (2), hedefe yönelim hatası.
- Eylem: `Box(-1, 1, (2,), float32)`, `[steer, throttle]`.
- `reset(seed=...)`: `(obs, info)`; `step(action)`:
  `(obs, reward, terminated, truncated, info)`.
- `info`: `is_success`, `collision`, `timeout`, `dist_err` (metre),
  `angle_err` (radyan), `steps`, `speed`, `n_maneuvers`.
- `obs_steer=True` gözlemi **23** boyuta çıkarır; eski C checkpoint'leriyle
  uyumlu değildir. `goal_env=True` HER amaçlı **Dict** gözlem üretir,
  düz PPO modeline doğrudan verilemez.
- Gürültü: `obs_noise_std`, `pos_noise_std`; sıfır varsayılan,
  S5 için açıkça yapılandırılır.

## Ortak ödül v1
`Ortak/ortam_v3/rewards.py`, `Ortak/ortak_ayarlar.yaml`:
- `R_SUCCESS=+30`
- `R_COLLISION=-20`
- `R_TIME=-0.06`
- `W_JERK=0.01` (varsayılan açık)
- `reward_version=v1`, `env_version=v3-kunye10`

Eski C9/C10 deneyleri `R_TIME=-0.02` döneminde, jerk cezası
eklenmeden yapılmıştır. Bunların return metriği güncel A/B ile
karşılaştırılmaz. Geçmiş sonuçlar silinmez veya yeniden etiketlenmez.

## Senaryolar (ortak YAML)
| Senaryo | Ortam seviyesi | Açıklama |
|---|---:|---|
| S1 | 0 | Boş, sabit slot yakınında |
| S2 | 1 | Rastgele başlangıç, sabit slot |
| S3 | 4 | İki park aracı, değişken başlangıç |
| S5 | 1 ve 4 | S2/S3 üzerinde sensör/konum gürültüsü |

S4 opsiyoneldir ve şu an `ParkingEnv` içinde karşılığı yoktur.
B'nin sonuçlarını birebir kullanmadan önce aynı ortam, PPO, seed,
müfredat, n_envs ve bütçe şartlarını kontrol edin.

## Bilimsel konum
- C aktörü: sabit yönlü biyolojik konektom, öğrenilen sinaptik
  magnitüdler, motor readout; critic ayrı MLP.
- Graf içi 3 yayılım **zamansal RNN değildir**.
- C'de sadece PPO uygulanmıştır; SAC+HER C aktöründe uygulanmamıştır.
- C9/C10'da bağımsız RL eğitimi 5 seed, Random graf yalnızca 1 seed.
- C11: yeni Random graf örnekleri ve eşleştirilmiş RL eğitimleri;
  bölüm-bazlı kayıt ve bağımsız test zorunlu.

İlgili kaynaklar: `README.md`, `docs/METHOD.md`,
`docs/C11_PLAN.md`, `ENTEGRASYON_NOTLARI.md`.
