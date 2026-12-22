# C yöntemi — Güncel entegrasyon durumu (21.12.2026)

> Bu belge önceki "gerçek FlyWire verisi/eğitim henüz yok" ifadesinin yerini alır.
> Geçmiş C1–C10 bulguları: `README.md`, `docs/METHOD.md`, `docs/EXPERIMENTS.md`.

## Uygulanan
- FlyWire Codex FAFB v783 verilerinden seçilen **256 nöronlu, 4043 yönlü bağlantılı** alt graf hazır.
- Aynı nöron sayısı ve her nöronun giriş/çıkış derecesini koruyan Random rewiring kontrolü hazır.
- Ortak `ParkingEnv` üzerinde **PPO**, biyolojik graf aktörü ve ayrı MLP critic eğitildi.
- C9/C10: 5 eğitim seed'i, seçili checkpoint bağımsız testinde FlyWire %28,4; tek Random topoloji %32,0.
- Sonuçlardan biyolojik topolojinin genel üstünlüğü çıkarılamaz.
- 21 Aralık 2026'da güncel `main` ile ayrı test branch'inde 22→2 arayüzü,
  gerçek graf, gradyanlar, motor gain/bias, 512 adımlık PPO eğitimi, model yükleme
  ve 5 bölümlük değerlendirme çalıştı. Bu kısa smoke testin park başarısı %0
  (5/5 çarpışma); **performans kanıtı değildir**.

## Ortak ortam sözleşmesi
- `Ortak/ortam_v3/ParkingEnv(level=..., reward_variant="shaped")`
- Standart PPO modu: `Box(shape=(22,))` gözlem, `Box(shape=(2,))` eylem.
- S1=0, S2=1, S3=4, S5=S2/S3'ün gürültülü sürümleri;
  `Ortak/ortak_ayarlar.yaml` ortak kaynaktır.
- Güncel ödül `reward_version=v1`: başarı +30, çarpışma -20, adım -0.06,
  jerk katsayısı 0.01; `env_version=v3-kunye10`.
- Eğitim ve değerlendirmenin kesin sürümünü belirlemek için `environment_sha256`,
  `git_commit`, `reward_version`, `env_version` kaydedilir.

## Bilimsel sınırlar
- Eski C9/C10 modelleri `R_TIME=-0.02` döneminde eğitilmiştir. Güncel
  ödül/jerk sürümüne ait return metrikleri ve model başarılarıyla doğrudan
  adil yöntem kıyası yapılamaz.
- Graf içindeki 3 mesajlaşma adımı **zamansal RNN** değildir: bölüm adımları
  arasında bir recurrent durum saklanmaz.
- C aktörü şimdilik **yalnızca PPO** ile eğitiliyor; C için SAC+HER uygulanmış değildir.
- B'nin PPO ayarları, çevre sayısı, curriculum ve bütçe C ile farklı olduğundan
  "tek fark ağ yapısı" iddiası **henüz geçerli değildir**.
- C için raporlanmış sonuçlar S1'dir; S2/S3/S5 ölçümleri ve nöron susturma
  deneyleri planlanmaktadır. Streamlit, TensorBoard ve istatistik raporları
  tamamlanmış olarak sunulamaz.

## Sonraki işler
1. Bölüm bazlı `evaluate_c_ppo.py --episodes-csv ...` doğrulaması.
2. `c8_train_checkpoints.py` ile sürüm/graf hash kayıtlarını doğrulama.
3. `docs/C11_PLAN.md` protokolünü ortak ekiple onaylama; test verisini
   model seçimi sırasında açmama.
4. FlyWire/Random topoloji karşılaştırması ve ayrı kontrollü MLP PPO baseline.
5. S1/S2/S3/S5 ve istatistiksel değerlendirme.

**Kaynak:** `C Konektom RL/README.md`, `Ortak/ortak_ayarlar.yaml`.
