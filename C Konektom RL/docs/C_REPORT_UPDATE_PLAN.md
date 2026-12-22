# C yönteminin rapor/sunum güncelleme planı — 21 Aralık 2026

Bu belge mevcut sunum ve raporu doğrudan değiştirmez; yeni bilimsel kanıtların nasıl aktarılacağını açıklar.

## Bitmiş çalışmalar ve doğru etiketler

- C10 (tarihsel bağımsız test): Eski ödül ile tek Random graf üzerinde FlyWire %28,4, Random %32,0; A/B ile doğrudan eşdeğer değil.
- C11 (ortak ödül v1, S1 PPO): 12 eğitim, 36 checkpoint x 100 doğrulama bölümü; Random graf tohumları 101/102/103, eğitim tohumları 51/52/53. Checkpoint seçimleri donduruldu. 300k doğrulama ortalamaları: FlyWire %8,7, Random g101 %27,0, g102 %27,3, g103 %36,3. Henüz C11 bağımsız final testi yok.
- C13 (SAC+HER, S1 tek-seed pilot): FlyWire s61 ve Random g101 s61, 100k adım, 10 diagnostik başlangıçta ikisi de 10/10 park. FlyWire ortalama 34,5 adım ve 0,181 m hata; Random 41,4 adım ve 0,371 m hata. Bunlar final test ve kanıtlanmış topoloji üstünlüğü değil.
- C12: Mevcut ortak sahnede PPO video görselleştirmesi mevcut.
- Eksikler: C13 bağımsız eğitim seed tekrarları, Random g102/g103, sıfır-atış S2/S3/S5, resmi model seçimi, biyolojik nöron susturma.

## Şimdi başlanacak iş: 50k/100k öğrenme hızını ölçmek

Mevcut evaluate_c_sac_her.py, checkpoint seçimi için --checkpoint 50000 veya 100000 kabul ediyor. Eğitim kodu ve model ağırlıkları değişmez.

    for RUN in c13_pilot_flywire_s61_100k c13_pilot_random_g101_s61_100k; do
      for STEPS in 50000 100000; do
        python "C Konektom RL/evaluate_c_sac_her.py" \
          --run-name "$RUN" --checkpoint "$STEPS" \
          --scenario S1 --seed-start 901200 --episodes 20
      done
    done

    python "C Konektom RL/c13_plot_pilot.py" --seed-start 901200 --episodes 20

Üretilen CSV ve PNG'ler C Konektom RL/output/c13_diagnostics/pilot_S1_seed901200_n20 dizininde olur. 901200–901219 yalnızca diagnostik seed'lerdir; doğrulama/final test olarak sunulmaz.

## Sunum güncellemeleri

- Slayt 3, 6: Yöntem C artık FlyWire/Random aktör + PPO/SAC+HER.
- Slayt 10: PPO 22 özellikli gözlem; SAC+HER hedef-koşullu sözlük gözleminden GoalRelExtractor ile 33 özellik; aktörün biyolojik topolojisi, SAC Gaussian mean/log_std ve iki critic. HER, replay buffer yöntemidir.
- Slayt 18: C10 tarihsel test ayrı, C11 doğrulama öğrenme eğrisi ayrı.
- Yeni slayt: C13 100k S1 pilot ve 50k/100k öğrenme hızları.
- Slayt 19: B SAC+HER sonuçları raporda mevcut; sunumdaki bekleniyor ifadesi güncellenmeli.
- Slayt 20–21: C'nin ortak ödül v1, çoklu Random graf ve SAC+HER çalışmaları tamamlananlar arasına taşınmalı.

## Rapor güncellemeleri

- Bölüm 1.2–1.3: Biyolojik topoloji iki RL algoritması altında inceleniyor.
- Bölüm 3.6: PPO ve SAC+HER mimarileri ayrı alt başlıkta; 3 grafik yayılımı zamansal RNN değildir.
- Bölüm 4.7: C11 deney protokolü/manifest/checkpoint freeze, C12 video, C13 SAC+HER.
- Bölüm 5.4–5.5: C10 bağımsız test, C11 doğrulama, C13 tanılama ayrı tablolarda verilmeli.
- Bölüm 6.2–6.3: Tek Random graf ve sadece eski ödül sınırlaması güncel değil; çoklu SAC seed ve S2/S3/S5 henüz eksik.

## Karşılaştırma ve iddia sınırları

PPO shaped ödül ile SAC+HER goal-conditioned sparse ödül aynı eğitim sinyali değildir. Ortak başarı ölçütleri üzerinden betimsel kıyas mümkün; algoritma etkisi izole değildir. B'nin standart MLP'si C tarafından tekrar geliştirilmek zorunda değildir, fakat eşit bütçe/seed karşılaştırması için B ekibinden eş koşulu sağlayan çıktı istenmelidir.

C11 henüz onaylanmamış bağımsız test aralığı 400000–400199'dur. A/B'nin 100000–100199 nihai testi ve C13 diagnostikleriyle karıştırılmamalı. Grup onayı olmadan ortak final testi açılmamalı.
