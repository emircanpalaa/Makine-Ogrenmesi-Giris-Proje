# Videolar

| Dosya | İçerik |
|---|---|
| `karsilastirma_A_B_C_eski_model.mp4` | A, B (SAC+HER, 1,5 M adım, k_sac_s1) ve C yan yana. C **eski** PPO modeli (yalnızca seviye 0'da eğitildi). |
| `karsilastirma_A_B.mp4` | A ve B (SAC+HER) yan yana. |
| `B_sac_her_final.mp4` | B: SAC+HER nihai en iyi model (1,5 M adım, k_sac_s1). 9 bölümde 6 başarı, 2 çarpışma, 1 zaman aşımı. |
| `B_ppo_final.mp4` | B: PPO en iyi model (5 M adım, k_ppo_s0). 9 bölümde 5 başarı, 3 çarpışma, 1 zaman aşımı. |
| `B_sac_her_s0.mp4` | B: SAC+HER, eğitim sürerken alınan en iyi model (k_sac_s0). |

Seviye 0, 1, 4; seed 100000-100002. Az sayıda örnek bölümdür, başarı oranını temsil etmez.
Yeniden üretmek için: `Ortak/yanyana_video.py`.
