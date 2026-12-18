# Prizma-MemCore — hesaplama yerine bellek

> Durum: 2026-11-13 gecesi yazıldı. Ön-kayıt: [`preregistry/2026-11-13-memcore-equal-compute.md`](preregistry/2026-11-13-memcore-equal-compute.md)
> (PR-2026-11-13-01). Kod: [`memcore/`](../memcore). Ham sonuçlar: `results/memcore_PR-2026-11-13-01/`.
> §6–§8'deki her sayı adı geçen JSON dosyasından okunmuştur. §2–§3'teki sayılar alıntıdır: deponun
> kendi belgelerinden ya da bağlantısı verilen dış kaynaklardan; bu deneyde yeniden ölçülmediler.

## 1. Tek paragrafta

Soru: aynı küçük Transformer çekirdeğine, eğitim metnini **tek geçişte sayarak** kurulan bir bellek
(RAM'de tablolar, gradyansız) verilirse, belli bir kaliteye ulaşmak için gereken gradyan hesabı ne
kadar azalır? Ön-kayıtlı deneyin (text8, karakter düzeyi, 3'er tohum, test kümesi) yanıtı:
**üç eşiğin üçü de geçti.** Düz (gömmesiz) Transformer'a karşı, eşit gradyan tokeninde bellekli sistem
2M'de 0,64, 8M'de 0,34 bit/karakter daha iyi; 2M tokenle eğitilen bellekli sistem 8M tokenle eğitilen
Transformer'dan iyi (alt sınır: Transformer'ın ona yetişmesi için 4 kattan fazla gradyan tokeni
gerekiyor; 32M'de — 16 kat, tek tohum — hâlâ yetişmemişti; yetişme noktası ölçülmedi); 8M tokende bellek +
çekirdek, yalnızca-bellekten 0,040 BPC daha iyi. En çıplak hali şu: **hiç sinir
ağı çekirdeği olmayan sayım belleği** (40 öğrenilen skaler, 50 s kurulum, 921 MiB RAM) testte
1,678 BPC verirken, 8M gradyan tokeniyle eğitilen 795 bin parametreli Transformer 1,977'de kalıyor.

Aynı cümlenin dürüst devamı: bu bütçelerde kazancın neredeyse tamamı bellekten geliyor, çekirdeğin
katkısı küçük; fark bütçe büyüdükçe daralıyor; karşılaştırma eşit gradyan tokeninde, eşit RAM'de
değil; bu eşikler bit/karakter üzerine; ve ölçek ~0,8M parametre.

**Üretilen metin de ayrı bir ön-kayıtla sınandı (§12): beş eşiğin beşi geçti** (durum ANALYZED;
CLAIMED kararı yine depo sahibinde). Kör yargıçlar MemCore@8M'in devamlarını eşit tokenli
Transformer'ınkilere 71–2, 4 kat tokenli Transformer'ınkilere 57–11 tercih etti; MemCore eğitim
metninden insan yazarlardan daha az kopyalıyor ve insan metninden daha az tekrara düşüyor. Ancak
tercihin ne kadarının "daha az uydurma ya da nadir kelime"den geldiği ayrılamadı: ön-kayıt dışı bir
kontrolde, Transformer@32M'in de MemCore kadar gerçek kelime kullandığı 13 istemde sonuç 6–6 çıktı
(geniş aralık; ikinci panelde 2–2). Ve insan metni bütün modelleri neredeyse her istemde yeniyor:
hiçbiri bu boyutta tutarlı metin yazmıyor. Bu bir garanti değil, bu istemlerle sınırlı bir ölçümdür.
"Bugünkü büyük modelleri az donanımla geçmek" gösterilmiş değil — gösterilen, küçük hesaplama
bütçesinde bellek-merkezli tasarımın yoğun Transformer'ı açık farkla geçtiği ve bunun bedelinin RAM
olduğu.

**Enerji de ayrı bir ön-kayıtla ölçüldü (§13) ve iddia kurulamadı: üç eşikten ikisi kaldı (E3 de yalnızca sonradan değiştirilmiş kapsamla geçti).** CPU'nun
RAPL sayaçlarıyla, 20 W ek güç sınırı altında: sayım belleği ~0,5 kJ ile (20 W'lık bir beynin ~24
saniyesi) 1,678 BPC'ye ulaşıyor ve buradaki her eğitim koşusu pakete 20 W'tan az ek güç bindiriyor.
Ama "MemCore@2M, Transformer@8M'in yarı enerjisinden azına mal olur" (E1, oran 0,655) ve "bellek onda
birine" (E2, 0,143) eşikleri kaldı: Transformer 8 iş parçacığında beklenmedik derecede verimli çalıştı
(üç ayrı ölçümde tekrarlandı; önce ölçüm hatası sandım, sonradan bir probla sınadım, desteklenmedi),
MemCore ise bellek okuması tek iş parçacıklı olduğu için o çalışma noktasından yararlanamadı. Kollar
aynı iş parçacığı sayısında ölçülünce (1, 2, 4) iki eşik de geçiyor — ön-kayıt dışı bir analiz, iddia
değil, ve daha adil bir kural olduğu da söylenemez. Gerçek koşular (E3) eğitim evresinde enerji
tahminine %1,3 ve %3,1 farkla yaklaştı; ancak bu kapsam E1/E2 görüldükten sonra yazılan bir ekle
belirlendi — donmuş kapsamla (değerlendirme dahil) E3 de kalıyor (+%64 / +%63). **İkinci deneme
(§14, kaynaşık bellek portu, PR-2026-11-14-03) de iki iddiada KALDI** (E1 0,702, E2 0,203); canlı
ölçümle E1 0,332 çıktı (tek tohum, Transformer'ın 2M koşusunun 8M'ye doğrusal uzatılmasıyla); token
başına enerji iki modelde ~aynı ölçüldü; ve bu makinedeki ölçüm gürültüsü (yüksek iş parçacığında
turlar arası 2–4 kat) iki katlık bir iddiayı karara bağlamaya yetmiyor. Kaynaşık port kaliteyi korudu
(1,6532).

**Ölçek testi (§15, PR-2026-11-29-01) KALDI — yalnızca S1 tuttu.** Çekirdek 13 kat büyütüldü (0,8M →
10,6M parametre; depo sahibinin Colab koşusu, kayıtta yazan G4 yerine A100'de). 2M tokenle MemCore,
8M tokenle eğitilen Transformer'ı hâlâ açık farkla geçiyor (1,658'e karşı 1,850). 8M'e karşı 32M'de
fark saptanmadı (1,6425 / 1,6426; %95 GA ±0,05). 32M'e karşı 128M'de ise Transformer 0,17 BPC önde. Token çarpanı 2M'den
128M'e 14× → 4× → 1,2× → 0,5× düşüyor; 128M'de Transformer eşit tokende bile daha iyi. Ön-kayıt dışı
en önemli bulgu şu: büyük çekirdek MemCore'a 2M–32M arasında **hiçbir şey kazandırmadı** (+0,003 ile
+0,004 BPC, hatta biraz kötü; küçük çekirdeğin öğrenme hızında da, 8M'de denetlendi), aynı büyütme
Transformer'ı 0,13–0,17 BPC iyileştirdi. Bu tarifle MemCore "bellek + küçük bir düzeltme"; 32M tokene
kadar o düzeltmeyi 0,8M'lik çekirdek zaten veriyor. Üstünlük, bu haliyle,
az veriye özgü bir etki.

*(Durum, 2026-11-14 02:16: 28 hücrenin hepsi tamam; karar, tablolar, grafik, zamanlama ölçümü,
çevrimiçi öğrenme ölçümü ve örnek metinler üretildi. Ön-kaydın §4 kuralına göre üç eşik geçince
sonuç CLAIMED olur; ancak belge koşudan önce commit edilmediği için (kayıt kapısı karşılanmadı, ek A3)
kayıt satırında statü ANALYZED bırakıldı ve CLAIMED kararı depo sahibine bırakıldı. Hiçbir şey commit
edilmedi.)*

## 2. Neden yön değiştirdik

Prizma'nın önceki iki kolu donanım denklemini küçültmedi; bunu deponun kendi kayıtları söylüyor:

| Kol | Ne yaptı | Donanım açısından bilanço |
|---|---|---|
| Prizma (geri-yayılımsız sürekli öğrenme) | Sentetik sınıflandırmada sıfır unutma | Ölçek iddiası yok; dil modeli değil |
| Prizma-Seq (dikkatin yerine delta-durum karıştırıcı) | Küçük ölçekte Transformer'a yakın kalite | Token başına **2,1–2,7× daha fazla FLOP**, adım başına ~5× yavaş eğitim, text8'de biraz daha kötü BPC (1,7496'ya karşı 1,7254). Tek kazanç: çok uzun bağlamda sabit bellek |

Kaynak: [`README.md`](../README.md) ("Honest scope" paragrafı ve B4 satırı) ve `results/flop_ledger_v2.txt`.

Ders (tek bir mimariye dayanır, genelleme değildir): **Prizma-Seq'te dikkatin yerine başka bir
karıştırıcı koymak çarpanı düşürmedi.** Bu çalışma çarpanı başka bir yerde arıyor.

## 3. Tez: Transformer'ın pahalı kısmı düşünmek değil, ezberlemek

Yoğun bir Transformer bildiği her şeyi — "th"den sonra "e" gelir gibi yüzeysel istatistikleri de —
gradyan inişiyle ağırlıklarına yazar. Bu, bir tabloya **tek geçişte, gradyansız** yazılabilecek bilgiyi
milyarlarca kayan-nokta işlemiyle öğrenmek demektir. Transformer bu yüzden GPU ekonomisine göre
biçimlenmiştir: matris çarpımı ucuz, bellek az ve pahalı. Sıradan bir bilgisayarda durum terstir:
**FLOP pahalı, RAM görece bol ve ucuz.** Tablo okumanın bu makinedeki gerçek maliyeti varsayılmaz,
ölçülür: sonuç §6.2'de.

MemCore bu ekonomiye göre tasarlandı:

1. **Bellek (sayım, geri-yayılımsız).** Eğitim metni bir kez okunur; her bağlam (son 1…8 karakter)
   için "ardından hangi karakter kaç kez geldi" sayılır. Öğrenme = sayma. Unutma yok, gradyan yok,
   yeni veri geldiğinde yalnızca sayaç artar.
2. **Küçük çekirdek (geri-yayılımlı).** Aynı Transformer blokları; ama belleğin tahminini hem girdi
   özelliği hem de çıktı önseli (logit prior) olarak alır. Çekirdek yalnızca belleğin açıklayamadığı
   **artığı** öğrenir.

Fikrin parçaları yeni değil; ilgili çalışmalar aşağıda. **Hiçbiri bu deneyin aynısını yapmıyor**
(karakter düzeyi, eşit gradyan tokeni, sayım belleği + küçük çekirdek); buraya "yön makul" demek için
alındılar, sonuçlarımızın kanıtı olarak değil. Sayılar bu oturumda kaynak sayfalarının özetinden
okundu; makalelerin tam metni satır satır denetlenmedi.

* Mikolov ve ark. 2011, "Strategies for Training Large Scale Neural Network Language Models" (RNNME):
  hash'lenmiş n-gram doğrudan bağlantılarıyla birlikte eğitilen RNN'de gizli katmanın çok daha küçük
  tutulabildiği bildiriliyor.
  [PDF](https://www.fit.vut.cz/person/imikolov/public/rnnlm/asru_large_v4.pdf)
* Infini-gram (Liu ve ark. 2024, [arXiv:2401.17377](https://arxiv.org/abs/2401.17377)): sayım tabanlı
  ∞-gram ile enterpolasyonun sinir ağı dil modellerinin perplexity'sini düşürdüğü bildiriliyor;
  kazanç model büyüdükçe küçülüyor ama 70B parametrede sıfırlanmıyor (Llama-2 70B: 4,65 → 4,20).
  Eşit hesaplamalı bir kıyas değil, eğitilmiş modelin üstüne sonradan enterpolasyon.
* Memory Layers at Scale (Berges ve ark., ICML 2025, [arXiv:2412.09764](https://arxiv.org/abs/2412.09764)):
  özete göre seyrek erişimli bellek katmanı eklenen modeller, iki kattan fazla hesaplama bütçesi
  verilen yoğun modelleri geçiyor; kazanç özellikle olgusal görevlerde. Yazarların kendi ölçümü;
  bağımsız bir tekrar bulamadık.
* Metin sıkıştırıcıları ([Large Text Compression Benchmark](https://mattmahoney.net/dc/text.html),
  **enwik8** — text8 değil): cmix v21 1,170 bit/karakter ama bayt başına ~623 µs (100 MB için ~17 saat)
  ve ~31 GB RAM; paq8hp12 1,298 bit/karakter, ~1 saat, ~1,85 GB. Yani CPU'da, çevrimiçi öğrenerek
  bu düzeye inmek mümkün — ama bedeli saatler ve onlarca GB; "bedava" değil.
* Karşı kanıt: kNN-LM tarzı belleğin perplexity kazancı açık uçlu üretim kalitesine kendiliğinden
  taşınmıyor (Wang ve ark. 2023, [arXiv:2305.14625](https://arxiv.org/abs/2305.14625)). Bkz. §9.

## 4. Mimari

```
karakter akışı ──► bağlam hash'leri (1..8) ──► sayım tabloları (RAM, 921 MiB)
                                                   │  K=8 satır / karakter (O(1) okuma)
                                                   ▼
                                        düzleştirici (32 öğrenilen skaler):
                                        iç içe mutlak indirimli enterpolasyon → log p_1 … log p_8
                                                   │
        karakter gömmesi ─────────(+)◄── doğrusal ─┤ (girdi özelliği)
                                   │               │
                             Transformer çekirdeği │
                             (RMSNorm, SwiGLU, RoPE)
                                   │               │
                         logit = W·h  +  Σ_k w_k(h) · log p_k      (çıktı önseli; w_k ≥ 0, h'ye bağlı)
```

* **Birini-dışarıda-bırak (LOO).** Çekirdek, belleğe zaten sayılmış eğitim konumlarında eğitilirken
  her konumun kendi katkısı sayımdan çıkarılır; böylece eğitimde gördüğü bellek, testte göreceği
  bellekle aynı dağılımdadır. Doğrulama/test konumları belleğe hiç girmez (kod bunu `assert` eder).
* **Çarpışmalar.** 5–8. dereceler 2²² kovaya hash'lenir; çarpışma yalnızca sayım ekler (hibritin
  aleyhine, yani ihtiyatlı yönde).
* **Baseline birebir aynı çekirdek.** `MemCoreLM(K=0)`, deponun yerleşik `seq.transformer.Transformer`
  sınıfıyla bit düzeyinde özdeş (test: `test_baseline_arm_is_exactly_the_repo_transformer`).

## 5. Protokol (çalıştırmadan önce donduruldu)

Deponun kuralı gereği iddia sınıfı her koşu, koşudan **önce** yazılıp dondurulan bir ön-kayda dayanır.
Bu çalışmanın akışı:

1. **Keşif (tohum 0; seçimler yalnızca doğrulama kümesinde).** lr ve batch her iki kol için ayrı ayrı
   tarandı (`results/exploratory/memcore_2026-11-13/pilots/`). Baseline'ı güçlendiren en önemli bulgu:
   küçük batch (B=8) Transformer'ı 2M tokende 2,51'den 2,28'e indiriyor — baseline bu ayarla koşuldu.
2. **Otomatik denetimler.** Beş denetim kaydı var (22:22, 23:07, 23:28, 01:05, 02:25); hepsi oturumun
   yönettiği küçük-model ajanlardı, insan hakem değil. Kayıtları: `results/memcore_PR-2026-11-13-01/audits/`.
   Son ikisi karar sonrası metni (sayılar ↔ kaynak dosyalar, aşırı ifade) denetledi: bütün sonuç
   sayıları kaynaklarıyla eşleşti; ifade düzeltmeleri uygulandı.
   (a) Dondurmadan önce kod denetimi (sızıntı, baseline adaleti, matematik/indeksleme, ölçüm): sızıntı
   yolu ya da baseline'ı zayıflatan bir şey bulunmadı; tek önemli bulgu muhasebeydi (belleğin sayım
   geçişi hibritin hesabına yazılmalı, iddia "gradyan tokeni" diye ifade edilmeli).
   (b) Keşif kodunun denetimi: bulgu yok.
   (c) Koşu sürerken ön-kayıt ↔ kod tutarlılığı ve bu raporun denetimi: **karar betiğinde gerçek bir
   kusur bulundu** (aşağıda) ve bu belgede bir dizi eksik açıklama/aşırı ifade — düzeltildi.
3. **Dondurma.** Protokol belgesi ve hücrelerin çalıştırdığı tüm kod dosyalarının SHA-256 özetleri
   ilk hücreden önce `REGISTRATION.json`'a yazıldı (22:55). Koşudan sonra `memcore.register --verify`
   ile yeniden hesaplandı (01:55); sonucu §6.1'de.
4. **Doğrulayıcı koşu (taze tohumlar 1–3, test kümesi).** Aynı çekirdek, aynı optimizasyon, aynı
   veri örnekleme tohumu, aynı değerlendirme; tek fark bellek portu.

**Açıklamalar (ön-kaydın §7'si ve 23:35 tarihli eki ile aynı):**

* **Dondurmadan önce test kümesine temas oldu.** Bir yalnızca-bellek pilotu (`pilot_memory_o8_b22`,
  tohum 0) testin ilk 1M karakterinde 1,6852 BPC yazdırdı; dört kısa hız sondası da 20 bin test
  karakterinde BPC yazdırdı. Hiçbir seçimde kullanılmadılar; ama kayıtlı bellek yapılandırması
  (1–8. derece, 2²² kova) o pilottakiyle aynı ve denenen tek yapılandırma. Yani yalnızca-bellek
  kolunun mutlak test düzeyi dondurma anında **kör değildi**. B1 ve B2 bu kolu içermez.
* **Karar betiği düzeltildi (hiçbir karar hesaplanmadan önce).** Kayıtlı `verdict.py`, 8M hücreleri
  eksik ya da az tohumluyken B1'i yalnızca 2M bütçesiyle "geçti" sayabiliyordu; ön-kayıt iki bütçeyi
  de şart koşuyor. Betik ön-kayda uyduruldu, hiçbir eşik/test/hücre değişmedi; kayıtlı sürüm
  `audits/verdict_as_registered_22-55.py` olarak saklı, gerileme testleri
  `tests/test_memcore_verdict.py`. Koşu-sonrası özet denetimi de tam olarak bu üç dosyayı "değişti"
  buldu (`verdict.py`, ön-kayıt belgesinin ekleri, `INDEX.md`); hücrelerin çalıştırdığı kod
  dosyaları değişmemiş çıktı.
* **Baseline'ın lr'sinde beraberlik.** 2M doğrulama pilotunda lr 2e-3 ile 4e-3 berabere kaldı
  (2,2795 / 2,2789); kayıtlı baseline 2e-3. Yanlış seçimi yakalamak için 8M'de lr 4e-3 ile tek
  tohumlu bir duyarlılık hücresi koşuldu: 1,9900 — kayıtlı baseline'ı (1,9766) geçmedi (§6.1).
* **Ayarlanmayanlar.** Bellek skalerlerinin lr'si (0,03) önceden sabitlendi, taranmadı. Küçük
  çekirdekli hibrit ve hash-gömmeli kollar ana kolun lr/batch'ini kullandı. Hibritin lr ızgarası
  batch'ler arasında simetrik değildi. lr/batch yalnızca 2M bütçesinde ayarlandı.
* **Yarıda kesilen pilotlar.** Karara etkisi kalmayınca durdurulanlar: `p1_hyb_lr2e-3`,
  `p1_hyb_lr4e-3`, `p2_hyb_b32_lr2e-3_m`, `p3_hyb_b8_emb26_elr3e-3` ve `p2_tf_b8_lr4e-3`'ün
  yanlışlıkla ikinci kez başlayan kopyası (günlükleri duruyor). `p2_tf_b16_lr2e-3`,
  `p2_hybS_b32_lr2e-3_m`, `p1_memory_o10_b22`, `p1_memory_o8_b24` ve `p1_memory_o12_b22` hiç
  başlamadı (yalnızca iş listelerinde adları var).
* **Kayıt kapısından sapma.** Deponun kuralı ön-kayıt belgesinin koşudan önce commit edilmesini
  ister; bu oturumda commit sahibin kararına bırakıldığı için yerine SHA-256 kaydı kondu.
* **Ön-kayıt dışı iki analiz kayıtlı test dilimine dokunuyor:** çevrimiçi öğrenme ölçümü (§7) ve
  5M karakterlik tam test yeniden değerlendirmesi. İkisi de keşif/sağlamlık niteliğindedir.
* **Koşu bir kez kesildi.** 23:38'de arka plan süreçlerinin bağlı olduğu oturum yeniden başladı;
  bitmiş 7 hücre duruyor, yarıda kalan 4 hücre (hibrit 2M tohum 2–3, iki 32M hücresi) sonuç
  yazmadan öldü. Kalan 21 hücre 23:40'ta aynı argümanlarla, sıfırdan, farklı bir sırayla (eşikli
  hücreler önce) yeniden başlatıldı. Yarım durumdan devam edilen hücre yok.

| | |
|---|---|
| Veri | text8, standart bölme: eğitim [0, 90M), doğrulama [90M, 95M), test [95M, 100M) |
| Ölçüt | Test bit/karakter, testin ilk 999.936 karakteri; her puanlanan karakterin ≥128 karakter bağlamı var (iki kolda da) |
| Çekirdek | d=128, 4 katman, 4 kafa (795.136 parametre; hibritte port ile 805.160); RMSNorm, SwiGLU, RoPE; T=256 |
| Bütçe | Gradyan tokeni: 0,5M (yalnız hibrit), 2M, 8M (3'er tohum), 32M (tek tohum, betimsel). Yalnızca-bellek kolunda çekirdek yok; 40 skaleri 3M tokenle uydurulur (bu, yukarıdaki bütçelerden biri değildir) |
| Eşikler | **B1:** TF − hibrit ≥ 0,20 BPC, hem 2M hem 8M'de (Welch tek yönlü, iki bütçe üzerinde Holm, %95 GA alt sınırı > 0,20). **B2:** hibrit@2M, TF@8M'den iyi (çarpan > 4×, alt sınır). **B3:** yalnızca-bellek − hibrit@8M ≥ 0,02 (çekirdek katkı veriyor mu?) |
| Eşiklerin kapsamı | B1 ve B2 **düz Transformer'a** karşıdır. Hash-gömmeli Transformer (bu merdivendeki en güçlü baseline) eşiklerin dışındadır; sonucu yanlarında raporlanır |
| Raporlanan (eşiksiz) | 7× küçük çekirdekli hibrit; TF+hash-gömme ve hibrit+hash-gömme; baseline lr duyarlılığı; adım-süresi ek yükü; bellek kurulumu; RAM |

## 6. Sonuçlar

### 6.1 Ön-kayıtlı sonuçlar (test kümesi)

Karar 2026-11-14 00:47'de, eşikler için gereken 15 hücrenin tamamı yazıldıktan sonra, ham JSON'lardan
hesaplandı (`python -m memcore.verdict` → `verdict.json`). **Üç eşiğin üçü de geçti.**

| Kol | Gradyan tokeni | n | Test BPC (ort. ± ss) | Tohumlar (1 / 2 / 3) |
|---|---|---|---|---|
| Transformer (baseline) | 2M | 3 | **2,2903** ± 0,0167 | 2,3081 / 2,2878 / 2,2749 |
| Transformer (baseline) | 8M | 3 | **1,9766** ± 0,0134 | 1,9891 / 1,9782 / 1,9624 |
| Transformer, lr 4e-3 (duyarlılık, eşik dışı) | 8M | 1 | 1,9900 | — |
| Yalnızca sayım belleği (çekirdek yok) | 0 | 3 | **1,6783** ± 0,0004 | 1,6782 / 1,6788 / 1,6780 |
| MemCore (bellek + aynı çekirdek) | 0,5M | 3 | **1,6765** ± 0,0008 | 1,6762 / 1,6775 / 1,6759 |
| MemCore | 2M | 3 | **1,6548** ± 0,0034 | 1,6588 / 1,6531 / 1,6526 |
| MemCore | 8M | 3 | **1,6385** ± 0,0026 | 1,6415 / 1,6368 / 1,6371 |

| Eşik | Karşılaştırma | Fark (BPC) | %95 GA | p | Sonuç |
|---|---|---|---|---|---|
| **B1** (≥ 0,20) | Transformer − MemCore, 2M token | 0,6354 | [0,596; 0,675] | 0,0003 (Holm) | **GEÇTİ** |
| **B1** (≥ 0,20) | Transformer − MemCore, 8M token | 0,3381 | [0,306; 0,370] | 0,0012 (Holm) | **GEÇTİ** |
| **B2** (> 0) | Transformer@8M − MemCore@2M | 0,3217 | [0,291; 0,353] | 0,00014 | **GEÇTİ** |
| **B3** (≥ 0,02) | Yalnızca bellek − MemCore@8M | 0,0399 | [0,034; 0,046] | 0,0025 | **GEÇTİ** |

Bu tablonun söylediği, söylemediğiyle birlikte:

* **B1 — eşit gradyan tokeninde fark büyük ve bütçe arttıkça daralıyor.** Aynı çekirdek, aynı token: bellek portu
  2M'de 0,64, 8M'de 0,34 BPC kazandırıyor. Bütçe dört katına çıkınca Transformer 0,31 BPC iyileşirken
  MemCore 0,016 iyileşiyor; yani fark **daralıyor**. Kayıtlı iddia ≤ 8M token içindir.
* **B2 — çarpan en az 4×.** 2M tokenle eğitilen MemCore (1,655), 8M tokenle eğitilen Transformer'dan
  (1,977) iyi. Bu bir alt sınırdır. Eşik dışı ama üçer tohumlu bir ek: yalnızca **0,5M** tokenle
  eğitilen MemCore (1,677) de 8M tokenli Transformer'dan iyi — yani en az 16× (kayıtlı eşik değil,
  betimsel).
* **B3 — çekirdek katkı veriyor, ama az.** 8M tokende Transformer çekirdeği yalnızca-belleğin üstüne
  0,040 BPC ekliyor. Ölçülebilir ve kararlı (üç tohum 0,005 içinde), fakat sistemin Transformer'a
  üstünlüğünün neredeyse tamamı bellekten geliyor: çekirdeksiz bellek tek başına 8M tokenli
  Transformer'ın 0,30 BPC altında.
* **Baseline'ın lr seçimi için tek bir karşı-denetim var.** lr 4e-3 ile koşulan tek tohumlu
  duyarlılık hücresi (1,990) kayıtlı lr 2e-3 ortalamasını (1,977) geçmedi. Baseline'ın lr ve batch'i
  yalnızca 2M bütçesinde ayarlandı; 8M'de yeniden ayarlanmadı (hibritinki de).
* **Kapsam.** B1 ve B2 düz Transformer'a karşıdır. Hash-gömmeli Transformer, 32M hücreleri ve küçük
  çekirdekli hibrit eşik dışıdır (aşağıda).
* **Bütünlük.** Kararda yalnızca dondurulmuş `jobs.json`'daki adlar kullanıldı; fazladan ya da
  yinelenen dosya yok. 28 hücrenin hepsi bittikten sonra karar 01:55'te yeniden üretildi; son
  `verdict.json` 02:16:18'de sonlandırma adımında yazıldı: eşikler ve sayılar aynı, tablo tam
  (`verdict.json`, `tables.md`). Koşu-sonrası özet denetimi beklendiği gibi yalnızca
  üç dosyayı "değişti" buldu — ön-kayıt belgesi (ekler), `verdict.py` (düzeltme) ve `INDEX.md` —
  hücrelerin çalıştırdığı kod dosyalarının hepsi değişmemiş (`REGISTRATION_VERIFY.json`).

**Eşik dışı hücreler (betimsel; tek tohumlu olanlarda güven aralığı yok):**

| Kol | Gradyan tokeni | n | Test BPC |
|---|---|---|---|
| Transformer (baseline) | 32M | 1 | 1,8242 |
| MemCore | 32M | 1 | 1,6079 |
| MemCore-S (d=64, 2 katman; 104.360 parametre) | 8M | 3 | 1,6431 ± 0,0017 |
| Transformer + öğrenilen seyrek bellek (hash'li 2–6-gram gömmeleri) | 2M / 8M | 1 | 1,9338 / 1,7914 |
| MemCore + öğrenilen seyrek bellek | 2M / 8M | 1 | 1,6608 / 1,6340 |

* **32M'de fark sürüyor ama daralıyor.** Transformer − MemCore: 2M'de 0,635, 8M'de 0,338, 32M'de
  0,216 (32M: tek tohum). Transformer'ın dört kat tokenle kazancı 2M→8M'de 0,314, 8M→32M'de 0,152
  (ikincisi tek tohum): iki aralıkta yaklaşık yarılanma.
* **Ön-kayıtta adı geçen betimsel uzantılar:** 2M tokenli MemCore, 32M tokenli Transformer'dan 0,169
  iyi (16 kat az token); 0,5M tokenli MemCore de 0,148 iyi (64 kat az token). Transformer tarafı tek
  tohum.
* **Çekirdeğin katkısı bütçeyle büyüyor.** MemCore'un yalnızca-belleğe üstünlüğü 0,5M'de 0,002,
  2M'de 0,024, 8M'de 0,040, 32M'de 0,070 (32M: tek tohum). Yani çekirdek "işe yaramıyor" değil; yavaş
  devreye giriyor.
* **En güçlü baseline bile geride.** Öğrenilen seyrek bellek düz Transformer'ı çok hızlandırıyor
  (2M'de 2,290 → 1,934; 8M'de 1,977 → 1,791), ama 8M tokende hâlâ çekirdeksiz sayım belleğinin
  0,11, 0,5M tokenli MemCore'un 0,11 gerisinde (tek tohum).
* **Küçük çekirdek neredeyse yetiyor.** Parametresi 7,7 kat az olan çekirdekle MemCore-S 1,6431;
  büyük çekirdek 1,6385. Çekirdeğin yalnızca-belleğe kattığı kazancın %88'i korunuyor. (MemCore-S,
  büyük çekirdeğin lr ve batch'iyle, yeniden ayarlanmadan koşuldu — ön-kayıtta açıklanmış bir handikap;
  7,7 kat oranı toplam parametreye göredir, yalnızca çekirdek gövdesine göre 7,6.)
* **Sayım belleği varken öğrenilen gömmeler belirgin bir şey katmıyor:** üç tohumlu gömmesiz MemCore
  ortalamasına göre 2M'de 0,006 kötü, 8M'de 0,004 iyi (gömmeli hücreler tek tohum; tohumlar arası
  oynama düzeyinde).

**Sağlamlık — testin tamamı.** Kayıtlı ölçüt testin ilk 999.936 karakteridir. Aynı kontrol noktaları
(tohum 1) testin tamamında, 4.999.936 karakterde yeniden değerlendirildi (ön-kayıt dışı; kaynak:
`fulltest/*.json`):

| Model | İlk 999.936 karakter (kayıtlı ölçüt) | Testin tamamı |
|---|---|---|
| Yalnızca bellek | 1,6782 | 1,6666 |
| Transformer, 8M | 1,9891 | 1,9785 |
| MemCore, 8M | 1,6415 | 1,6287 |
| Transformer, 32M | 1,8242 | 1,8087 |
| MemCore, 32M | 1,6079 | **1,5950** |

Beş modelin hepsi testin tamamında 0,011–0,015 daha düşük; sıralama ve aralarındaki farklar aynı.
Kayıtlı dilim sonuçları lehimize çarpıtmıyor.

![Aynı hesaplamayla ulaşılan kalite](../results/memcore_PR-2026-11-13-01/frontier.png)

*Sol: test BPC, gradyan tokenine göre. Sağ: aynı hücreler, boş CPU'da ölçülen ortanca adım süresinden
hesaplanan eğitim süresine göre (MemCore'da 49,7 s bellek kurulumu dahil — bu kurulum CPU meşgulken
ölçüldü, temiz ölçüm 29,8 s; yüksek değer kullanıldığı için çarpanlar ihtiyatlı yöndedir. Hash-gömmeli
Transformer'ın adım süresi ölçülmediği için sağ panelde yok). Sayılar `tables.md`'de.*

### 6.2 Hesaplama muhasebesi

Eşikler gradyan tokeniyle tanımlı; saniye cinsinden ne anlama geldiği ayrıca ölçüldü. Hücreler
koşarken CPU başka işlerle doluydu, o yüzden hücrelerin kendi süreleri güvenilir değil. Son hücre
bittikten sonra, CPU boşken, iki kol kısa bloklar halinde **sırayla** çalıştırılıp ortanca adım
süresi alındı (`memcore/bench.py`, B=8, 8 iş parçacığı, 6 tur × 20 adım; kaynak:
`bench/bench_d128L4_b8_thr8.json`).

| | Transformer | MemCore | Oran |
|---|---|---|---|
| Eğitim adımı (ortanca) | 101,4 ms | 131,0 ms | **1,29×** |
| Eğitim hızı | 20.195 karakter/s | 15.639 karakter/s | |
| Çıkarım (ileri geçiş) hızı | 61.978 karakter/s | 47.865 karakter/s | 1,29× |
| Adım içinde tablo okuması | — | 4,6 ms (adımın %3,5'i) | |

Yani bellek portu adımı %29 yavaşlatıyor. Tablo okuması bunun yalnızca küçük bir parçası (4,6 ms,
adımın %3,5'i); kalan ~25 ms'nin kaynağı (düzleştirici, karıştırma ya da başka bellek trafiği)
ayrıştırılmadı. Analitik FLOP sayımı yalnızca +%1,24 öngörüyordu — gerçek maliyet bundan belirgin
biçimde büyük.

Belleğin tek seferlik maliyeti: 90M karakteri saymak **49,7 s** (hücrelerin kullandığı kurulum;
başka işler çalışırken) — CPU boşken alınan daha önceki bir kurulum 29,8 s sürmüştü (o kurulumda
düşük dereceli tablolar 16 bitti). Tablolar 921 MiB.

Bu adım sürelerini token bütçeleriyle çarpınca (bellek kurulumu 49,7 s olarak eklenerek):

| Sistem | Gradyan tokeni | Süre (s) | Test BPC |
|---|---|---|---|
| MemCore | 0,5M | 82 | 1,677 |
| MemCore | 2M | 178 | 1,655 |
| Transformer | 2M | 99 | 2,290 |
| Transformer | 8M | 396 | 1,977 |
| MemCore | 8M | 561 | 1,638 |
| Transformer | 32M | 1.584 | 1,824 (tek tohum) |
| MemCore | 32M | 2.096 | 1,608 (tek tohum) |

Okuma: 82 saniyelik MemCore, 396 saniyelik Transformer'dan 0,30 BPC iyi (üçer tohum) — **süre
olarak en az ~4,8 kat**; 1.584 saniyelik (tek tohumlu) Transformer'dan da 0,15 iyi — en az ~19 kat.
Kayıtlı B2 çifti (MemCore@2M, Transformer@8M) süre olarak 2,2 kat ediyor. Bunlar alt sınırdır: daha
uzun eğitilen Transformer'ın MemCore'a yetiştiği nokta ölçülmedi. Süreler hesapla türetilmiştir
(adım sayısı × ortanca adım süresi), tek tek koşulardan okunmamıştır.

### 6.3 Keşif bulguları (yalnızca doğrulama kümesi — iddia DEĞİL, sıradaki ön-kayıtların gerekçesi)

Aşağıdaki sayılar keşif şeridindendir (tek tohum, doğrulama kümesinin ilk 500.000 karakteri, 2–3M
token). Deponun kuralı gereği kanıt olarak değil, **nereye bakılacağını gösteren işaret** olarak okunmalı.
Kaynak: `results/exploratory/memcore_2026-11-13/`.

| Sistem | Sinir ağı | Doğrulama BPC | Not |
|---|---|---|---|
| Transformer 128×4, 2M token (kayıtlı ayar: B=8, lr 2e-3) | 795 bin parametre | 2,2795 | lr 4e-3 ile 2,2789 (beraberlik); B=32 ile en iyi 2,5115 |
| Transformer + öğrenilen seyrek bellek (hash'li 2–6-gram gömmeleri), 2M token | aynı çekirdek + 5 tablo | 1,9120 | −0,37; token başına 5 tablo okuması (matris çarpımı eklenmez) |
| Yalnızca sayım belleği (40 skaler) | yok | 1,6500 | |
| + sayım profili karıştırıcısı (minik MLP, dikkat yok) | 848 parametre | 1,6312 | |
| + 1./2. derece bağlamla anahtarlı ağırlık tabloları | 6.896 parametre | 1,6301 | karıştırıcıya ek katkı küçük |
| + 2. derece bağlamla anahtarlı logit yanlılığı | 26.579 parametre | 1,6301 | katkı yok |
| Sayım belleği + **kelime-bağlamlı tablolar** (W1, W2) | yok (50 skaler: 10 tablo × 4 düzleştirici + 10 karışım ağırlığı, `MemoryOnlyLM`) | 1,6275 | +432 MiB RAM (921 → 1.353 MiB), kelime kovaları +34 s |
| **MemCore v2 sondası:** kelime-bağlamlı bellek + profil karıştırıcısı | 1.052 parametre, **dikkat yok** | **1,5997** | sayım 88 s + uydurma 150 s (`v2/v2_profile_*.json`) + kelime kovalarının ilk hesabı 34 s (`wordctx/*.json`) ≈ 4,5 dk; CPU başka işlerle doluyken |
| aynı sonda + 1./2. derece bağlamla anahtarlı ağırlık tabloları | 8.612 parametre, dikkat yok | 1,5982 | karıştırıcıya ek katkı yine küçük |
| MemCore (sayım belleği + Transformer çekirdeği), 2M token | 805 bin parametre | 1,6220 | |
| MemCore + öğrenilen seyrek bellek, 2M token | aynı + tablolar | 1,6229 | sayım belleği varken ek katkı yok |
| Transformer + n-gram gömmeleri + **hash'li kelime gömmeleri** (önek, önceki kelime, ondan önceki), 2M token | aynı çekirdek + 8 tablo | 1,8842 | n-gram gömmelerinin üstüne −0,028 |
| MemCore + n-gram ve kelime gömmeleri, 2M token | aynı + 8 tablo | 1,6194 | −0,004: sayım belleği varken yine anlamlı katkı yok |
| **Kelime-bağlamlı (v2) bellek + aynı Transformer çekirdeği**, 2M token | 806 bin parametre | **1,5860** | bu belgede ölçülen en iyi doğrulama değeri; bellek tek başına 1,6275 → çekirdekle −0,042 (kaldıraçlar üst üste biniyor) |

### 6.4 Bu sonuçlar ne söylüyor

*(Madde 1 ön-kayıtlı test hücrelerine dayanır; 2–4. maddeler keşif gözlemidir — tek tohum, doğrulama
kümesi, sonradan bakılmış; iddia değil, sıradaki ön-kayıtların gerekçesi.)*

1. **Ön-kayıtlı hücreler (§6.1):** bu hesaplama ölçeğinde işi bellek yapıyor. Çekirdeksiz sayım
   belleği testte 1,678; aynı çekirdekle 8M gradyan tokeni harcayan Transformer 1,977. Belleğin üstüne
   Transformer çekirdeği eklemek 8M tokende 0,040 kazandırıyor.
2. **Keşif gözlemi — çekirdeğin kendine özgü katkısı bu bütçede küçük görünüyor.** 2M tokende
   hibritin yalnızca-belleğe göre kazancı 0,028 BPC idi; dikkat içermeyen 848 parametrelik bir
   karıştırıcı tek başına 0,019 kazandırdı (kabaca üçte ikisi). Bu, çekirdeğin o bütçede yaptığı
   işin büyük kısmının "hangi dereceye ne kadar güvenileceğini seçmek" olduğunu düşündürüyor;
   kanıtlamıyor.
3. **Keşif gözlemi — belleği zenginleştirmek ucuz bir kazanç veriyor.** İki kelime-hizalı sayım
   tablosu (+432 MiB, kelime kovaları için 34 s) 0,023 BPC kazandırdı; karıştırıcıyla birlikte 1,600.
   Çekirdeği büyütmenin maliyeti ölçülmediği için "hangisi daha ucuz" kıyası yapılmadı.
4. **Keşif gözlemi — öğrenilen seyrek bellek düz Transformer'ı hızlandırdı.** Girişe eklenen hash'li
   n-gram gömmeleri (token başına beş tablo okuması; kodun analitik FLOP sayımında bu toplamalar
   sayılmıyor) düz Transformer'ı aynı token bütçesinde 2,28'den 1,91'e indirdi. Sayım belleği
   zaten varken aynı gömmeler ek kazanç vermedi (1,6220 → 1,6229).

## 7. Gradyansız çevrimiçi öğrenme

Sayım belleğinin Prizma'nın ilk koluyla ortak bir özelliği var: **geri-yayılımsız öğrenir ve unutmaz.**
Yeni metin geldiğinde yapılan tek şey sayaçları artırmaktır. Bunu ölçmek için test akışını sırayla
işledik (`memcore/online.py`): her 2.048 karakterlik dilim önce belleğin o anki haliyle **tahmin
edilir**, sonra o dilim belleğe **sayılır**. Böylece her tahmin yalnızca eğitim kümesini ve kendisinden
önceki test karakterlerini kullanır (standart "prequential" düzen); bir Transformer'da bunun karşılığı
test sırasında gradyan adımı atmaktır.

**Bu ölçüm ön-kayıtlı değildir:** kayıtlı test dilimini tek tohumda, sonradan eklenen bir analizle
kullanır; keşif niteliğinde okunmalıdır.

| Model (tohum 1) | Statik test BPC | Çevrimiçi test BPC | Kazanç | Uyarlama için gradyan adımı | Sayım süresi (999.936 karakter, 489 güncelleme) |
|---|---|---|---|---|---|
| Yalnızca bellek | 1,6782 | 1,6621 | 0,0161 | **0** | 0,65 s |
| MemCore, 8M token | 1,6415 | 1,6262 | 0,0153 | **0** | 0,72 s |
| MemCore, 32M token | 1,6079 | **1,5934** | 0,0144 | **0** | 0,78 s |

Kazanç küçük ve üç modelde de aynı büyüklükte: bellekte 90M karakter varken üstüne 1M yeni karakter
sayıldı; çekirdek dondurulmuşken de işe yarıyor. Sayım süresi yalnızca tablo güncellemelerini kapsar
(tahmin adımı ayrıdır; ölçüm CPU boşken alındı — aynı ölçümün CPU doluyken alınan ilk hali 1,2 s
sürmüştü) ve toplu kurulumun süresiyle doğrudan karşılaştırılamaz. Bir Transformer'da aynı işin
karşılığı olan gradyanlı uyarlama burada ölçülmedi; dolayısıyla "kaç kat ucuz" denemez —
söylenebilen, uyarlamanın geri-yayılım gerektirmediğidir. (Kaynak:
`results/memcore_PR-2026-11-13-01/online/*.json`; yalnızca-bellek satırı `…_test1000000.r1.json`
dosyasındandır — ilk dosya aynı BPC değerlerini verir ama sayılan olay sayısını kaydetmemişti.)

## 8. Örnek üretim

*Bu bölüm ön-kayıt dışıdır ve tek örneklere dayanır; ölçülü üretim kalitesi değerlendirmesi §12'de.*
Aynı istem ("the history of "), aynı sıcaklık (0,7) ve aynı rastgele tohum (0) — ayarlar
`memcore/finalize.py` içinde; her model kendi tohum-1 hücresinin son ağırlıklarıyla. `samples.md`
ikinci bir istem ("in mathematics a ") de içerir; her model ve istem için tek örnek var.

| Model | İlk ~120 karakter |
|---|---|
| Transformer, 2M token | the history of the point as the **wrottel** which reposit was the role it occurs the example **colleged** the **follectrad** person contentation softs |
| MemCore, 2M token | the history of the term has changes before ever proved the first the topic of calendar comment the battle of revelation control over |
| Transformer, 32M token | the history of the term has the writing system would follow the larger countries of the recent record of question explosions and the south the **euchyor** |
| MemCore, 32M token | the history of the term has been considered a reported that they will occur the lead while the rebels of questions and her death the south the eucharistic |

Okuma: 2M tokende Transformer hâlâ sözcük uyduruyor (kalın yazılanlar İngilizce sözcük değil);
MemCore aynı bütçede gerçek sözcükler ve yerel olarak düzgün öbekler üretiyor. 32M'de Transformer
da çoğunlukla gerçek sözcük yazıyor. **Hiçbirinde anlam bütünlüğü yok** — bunlar ~1,6–1,8 bit/karakter
düzeyinde karakter modelleri. Örnekler bit/karakter farkının neye benzediğini gösterir; üretim kalitesi
ölçümü değildir (§9).

## 9. Sınırlar — bunları İDDİA ETMİYORUZ

* **Büyük ölçek iddiası yok.** Tek külliyat (text8), karakter düzeyi, ~0,8M parametreli çekirdek,
  8 çekirdekli bir CPU'da ≤32M gradyan tokeni. Fark, çekirdek 100× büyüdüğünde ne kadar kalır —
  ölçmedik. §3'teki çalışmalar başka kurulumlarda kazancın küçülerek sürdüğünü bildiriyor; bu, bizim
  kurulumumuz için bir kanıt değil.
* **Eşit gradyan tokeni; eşit veri, eşit RAM ya da birebir eşit işlem değil.** Bellek 90M eğitim
  karakterinin tamamını bir kez okur ve tabloları 921 MiB tutar (yalnızca tablolar); Transformer kolu
  yalnızca N karakter görür ve ağırlıkları ~3 MB tutar (yalnızca ağırlıklar; optimizasyon durumu ve
  aktivasyonlar iki kolda da ayrıca vardır, ölçülmedi). Portun analitik ek maliyeti token başına
  +%1,24 FLOP ve 8 tablo okumasıdır; ölçülen adım-süresi ek yükü §6.2'de. İddia darboğaz olan
  gradyan hesabı hakkındadır; bedeli RAM'dir.
* **Baseline, deponun yerleşik AdamW reçetesidir**; lr ve batch 2M bütçesinde doğrulama kümesinde
  ayarlandı. Hız-koşusu sınıfı bir reçete (Muon vb.) değildir.
* **Eşikler yalnızca bit/karakter üzerinedir.** Alt görev ya da akıl yürütme iddiası yok. Wang ve ark.
  2023'te kNN-LM için bildirildiği gibi, bellek kaynaklı perplexity kazançları açık uçlu üretime
  kendiliğinden taşınmayabilir; üretim kalitesi bu yüzden ayrı bir ön-kayıtla sınandı (§12).
* **Alt sınır, kesişim değil.** Çok daha büyük bir Transformer'ın hibriti hangi bütçede geçtiği
  ölçülmedi.
* **Zaman ölçümleri ikincildir.** Bu makine paylaşımlı (~2× gürültü); birincil kanıt token
  bütçesidir, saniyeler araya girmeli ölçümle desteklenmiştir.

## 10. Yol haritası: çarpanı büyüten sıradaki kaldıraçlar

Donanım denklemini tek bir numara değil, **birkaç ayrı kaldıraç** küçültebilir. Bunların birbirini
çarpıp çarpmadığı ayrıca ölçülmeli: ilk işaret karışık — öğrenilen seyrek bellek (K2) düz
Transformer'a büyük kazanç verdi ama sayım belleği (K1) zaten varken ek kazanç vermedi (§6.3).
Her kaldıracın bir "geç/kal" kapısı var:

| # | Kaldıraç | Mekanizma | Kanıt durumu | Sıradaki kapı |
|---|---|---|---|---|
| K1 | **Sayım belleği** (bu çalışma) | Yüzeysel istatistik gradyanla değil sayarak öğrenilir | Ön-kayıtlı, üç eşik de geçti (§6.1) | Çekirdek 10× büyüdüğünde fark ne kadar kalıyor? Transformer hangi bütçede yetişiyor? |
| K2 | **Öğrenilen seyrek bellek** (hash'lenmiş bağlam gömmeleri) | Token başına birkaç tablo satırı; matris çarpımı eklenmez | Ön-kayıtlı koşuda eşiksiz, tek tohumlu hücreler (§6.1): düz Transformer'a büyük kazanç, sayım belleği varken belirgin kazanç yok | Çok tohumlu ön-kayıt; neden K1 ile üst üste binmediğinin tanısı |
| K3 | **Daha zengin bellek** (kelime-hizalı bağlamlar, eşleşme modeli, daha çok kova) | Belleğin tek başına ulaştığı BPC'yi aşağı çeker | Keşif (§6.3): doğrulamada 1,650 → 1,628; çekirdekle 1,586 | Ön-kayıtlı: kelime-bağlamlı bellek + çekirdek, testte kayıtlı hibriti geçiyor mu? |
| K4 | **Gradyansız çevrimiçi öğrenme** | Yeni metin yalnızca sayılır; unutma yok | Ön-kayıt dışı ölçüm (§7): üç modelde 0,014–0,016 BPC | Alan kayması testi (text8 → başka külliyat) ve Transformer'ın gradyanlı uyarlamasıyla eşit-maliyet kıyası |
| K5b | **Kaynaşık bellek portu** | Portun ~150 küçük işlemini tek seferde, elle yazılmış geri geçişle hesaplamak | §14: aynı fonksiyon (12 test), aynı kalite (canlı 1,6532); 8 iş parçacığında süre −%16 (n = 3, sağlam değil). Enerji ön-kaydı KALDI (E1 0,702, E2 0,203; canlı E1 0,332 tek tohum); token başına enerji Transformer'la ~aynı | Sessiz makinede enerji ölçümü |
| K5 | **Seyrek çalışan çekirdek** | Bellek eminken çekirdeği hiç çalıştırma (kelime/yama hızında çekirdek) | Keşif (§13, doğrulama): kayıpsız atlanabilen konum payı ~%20; %40 atlamada +0,005 BPC — üst sınır, gerçek atlama kurulmadı | Çekirdek çağrısını ≥3× azaltıp BPC'yi korumak — ilk ölçüm bunun bu kuralla mümkün olmadığını gösteriyor |
| K6 | **Üçlü (1,58-bit) çekirdek ağırlıkları** | CPU çıkarımında çarpma yerine toplama/tablo | Yalnızca literatür (BitNet); burada denenmedi | Küçük çekirdekte kalite kaybı ölçümü |

İki dürüst uyarı:

1. **Bu çarpanlar küçük ölçekte ölçüldü.** Bellek, kolay kısmı (yerel istatistik) 921 MiB RAM, ~50 s
   tek seferlik kurulum ve adım süresinde ~%29 ek yük karşılığında getiriyor; zor kısım (uzun menzilli anlam) hâlâ çekirdeğin işi ve çekirdeğin onu öğrenme hızını
   bu çalışma tek başına çözmüyor. K2 ve K5 tam olarak o kısmı hedefliyor.
2. **"Bugünkü büyük modelleri az donanımla geçmek" henüz gösterilmiş değil.** Gösterilen şey: aynı
   küçük hesaplama bütçesinde, bellek-merkezli tasarım yoğun Transformer'ı büyük farkla geçiyor ve
   bunun bedeli RAM. Yol, bu farkı ölçek büyürken koruyup korumadığımızı adım adım ölçmekten geçiyor.

**Sıradaki deneyler (öncelik sırasıyla; her biri kendi ön-kaydıyla):**

1. **Kaldıraçlar üst üste biniyor mu?** Kelime-bağlamlı bellek + aynı çekirdek, test kümesi, 3 tohum,
   2M ve 8M token; eşik: kayıtlı MemCore'u geçmek. Keşifteki 1,586 (doğrulama) bunun gerekçesi.
2. **Transformer nerede yetişiyor?** Aynı çekirdekle Transformer'ı 128M–512M tokene kadar eğitip
   MemCore eğrisiyle kesişimi ölçmek. 2M→8M ve 8M→32M (ikincisi tek tohum) arasındaki yarılanmadan
   geometrik olarak türetilen kaba bir tahmin, düz Transformer'ın ~1,67 dolayında doyacağını
   düşündürüyor; ölçülmedi.
3. **Çekirdek büyüyünce fark kalıyor mu?** d=256–384 çekirdeklerle aynı merdiven. Asıl "ölçek"
   sorusu bu; süre ve donanım ihtiyacı tahmin edilmedi.
4. **İkinci külliyat (enwik8).** Tek külliyat sınırını kaldırmak ve yayımlanmış sıkıştırıcı
   sayılarıyla aynı zeminde durmak için.
5. **Ek yükü düşürmek.** Adımın %29 yavaşlamasının kaynağı ayrıştırılmadı; tablo okuması değil
   (%3,5). Düzleştirici hipotezi bir profil koşusuyla sınanmalı; doğruysa düzleştirilmiş tahminleri
   önceden hesaplamak ek yükü küçültür.

## 11. Yeniden üretim

```bash
python -m pytest tests/test_memcore.py -q                      # değişmezler: sızıntı, LOO, nedensellik
python -m memcore.train --arm memory --tokens 3000000 --lr 0.03 --wd 0 --warmup 20   # yalnızca bellek
python -m memcore.make_ladder --tf_lr … --tf_batch … --hy_lr … --hy_batch … > jobs.json
python -m memcore.jobs jobs.json --workers 4                    # ön-kayıtlı hücreler
python -m memcore.verdict --runs results/memcore_PR-2026-11-13-01/runs --out results/memcore_PR-2026-11-13-01
python -m memcore.bench                                         # araya girmeli adım-süresi ölçümü
python -m memcore.online --ckpt <hibrit.pt>                     # gradyansız çevrimiçi öğrenme
python -m memcore.sample --ckpt <model.pt> --prompt "the history of "
```

## 12. Üretim kalitesi — ayrı bir ön-kayıtla (PR-2026-11-14-01)

**Neden ayrı bir deney:** bit/karakter, bir modelin gerçek metni ne kadar iyi *puanladığını* ölçer;
metni ne kadar iyi *yazdığını* değil. Bellek tabanlı modellerde ikisinin ayrışabildiği bildirilmiştir
(kNN-LM için Wang ve ark. 2023, [arXiv:2305.14625](https://arxiv.org/abs/2305.14625) — özetinden
okundu): model kendi ürettiği metni sürdürürken kayabilir, kendini tekrar edebilir ya da eğitim metnini
kopyalayabilir. Bu yüzden üretim kalitesi, eşikleri metin üretilmeden **önce**
dondurulan ayrı bir ön-kayıtla sınandı
([`preregistry/2026-11-14-memcore-generation-quality.md`](preregistry/2026-11-14-memcore-generation-quality.md);
dondurma 12:16:34, SHA-256 kaydı; belge, yargıç betiği ve yedi kontrol noktası özetlendi; koşudan
sonraki özet denetiminde yalnızca belgenin sonuç eki değişmiş çıktı). Dondurmadan önce test dışı iki
istemin ("the history of ", "in mathematics a ") 8 devamı dört kontrol noktasından görülmüştü (§8);
hiçbir test istemi sürdürülmemişti.

**"Garanti" hakkında açık söz:** hiçbir deney üretim kalitesini genel olarak garanti edemez. Burada
verilen, MemCore'un **kaybedebileceği** önceden sabitlenmiş, kör bir sınavdır; sonuç ne çıkarsa
öyle raporlanır.

**Düzen.** Test bölümünden 160 istem (her biri 128 karakter, kelime başında); her model her istemi
320 karakter sürdürür (sıcaklık 0,8; istem başına aynı rastgele sayılar). Karşılaştırma için o istemi
gerçekte izleyen insan metni de var. Ölçümler:
* **Kör ikili yargı:** 80 istemde, her çift **iki sırayla** (A/B yer değiştirerek) farklı yargıçlara
  gösterildi; sistem adları yok; 10 Haiku yargıcı (sahibin izin verdiği tek alt-ajan modeli), 800 yargı.
  İki sıranın oyları toplanır: hep "A" diyen bir yargıç beraberliğe düşer. Yargıçların iki sırada
  da aynı sistemi seçme oranı (ikisi de berabere değilken): G1 43/50, G2 40/52, R1 30/46, V 79/80,
  R2 80/80 — insan metnine karşı neredeyse kusursuz, modeller arasında belirgin tutarsızlık var.
* **Nesnel ölçüler (160 istem):** gerçek kelime oranı, eğitim metninden birebir kopyalanan kelime
  8-gramları, metin içi tekrar (kelime 3-gramları).

**Sonuç: beş eşiğin beşi de geçti.** Ön-kaydın kuralına göre bu CLAIMED demektir; belge koşudan
önce commit edilmediği için kayıt satırında durum ANALYZED bırakıldı, karar depo sahibinde.

| Eşik | Karşılaştırma | Sonuç | Kazanma (kesin istemler) | %95 GA |
|---|---|---|---|---|
| V (yargıç geçerli mi?) | gerçek metin − Transformer@32M | GEÇTİ | 79–0 (1 berabere) | [0,954; 1,000] |
| G1 (eşit gradyan tokeni) | MemCore@8M − Transformer@8M | **GEÇTİ** | **71–2** (7 berabere) | [0,905; 0,997] |
| G2 (Transformer'da 4× token) | MemCore@8M − Transformer@32M | **GEÇTİ** | **57–11** (12 berabere) | [0,729; 0,916] |
| G3 (kopyalama ≤ insan + 0,05) | kopyalanan 8-gram payı, MemCore − insan | GEÇTİ | −0,019 (MemCore %0,1, insan metni %2,0) | [−0,039; −0,005] |
| G4 (döngü ≤ insan + 0,05) | tekrarlanan 3-gram oranı, MemCore − insan | GEÇTİ | −0,011 | [−0,016; −0,006] |

Raporlanan (eşik dışı): MemCore@8M, yalnızca-belleği 50–13 yendi (çekirdek metni de iyileştiriyor);
**gerçek insan metni MemCore@8M'i 79–1 yendi.**

| Sistem (sıcaklık 0,8) | Gerçek kelime oranı | Kopyalanan 8-gram | En uzun kopya (kelime) | Tekrar (3-gram) |
|---|---|---|---|---|
| Gerçek insan metni | 0,986 | %2,0 | 56 | 0,015 |
| MemCore, 2M / 8M / 32M | 0,992 / 0,994 / 0,997 | %0,1 / %0,1 / %0,2 | 9 / 9 / 9 | 0,003–0,004 |
| Yalnızca bellek | 0,990 | %0,1 | 10 | 0,002 |
| Transformer, 2M / 8M / 32M | 0,773 / 0,913 / 0,956 | %0,1 / %0,2 / %0,5 | 11 / 10 / 31 | 0,005 / 0,004 / 0,008 |

(Tablo 160 istemin tamamını kapsar. Gerçek kelime: eğitim bölümünde en az iki kez geçen kelime —
uydurma ve yazım hatalı kelimeler kadar nadir gerçek kelimeleri de dışarıda bırakır; insan metninin
oranı nadir özel adlar yüzünden düşük. Uzun metin boyunca kayma yok: MemCore'un oranı metnin ilk ve ikinci yarısında
0,992 / 0,996.)

**Bu sonucu zayıflatan bulgu — dürüstçe:** yargıçlara verilen ilk ölçüt "gerçek kelime mi?" idi ve
MemCore tam da bunda önde (0,994; Transformer@8M 0,913, @32M 0,956). Tercihin ne kadarının **daha az
uydurma ya da nadir kelime**den, ne kadarının daha iyi kurulmuş cümleden geldiği bu sınavla
ayrılamıyor. Ön-kayıt dışı iki kontrol yaptım (eşit tokenli kıyasta eşleştirme yalnızca 2 istemde
mümkün oldu, o yüzden aşağıdakiler 4 kat tokenli kıyasa dairdir):
* Transformer@32M'in metninin en az MemCore'unki kadar gerçek kelimeden oluştuğu 13 istemde kazanma
  **6–6**: o istemlerde üstünlük kalmıyor (az örnek; GA [0,21; 0,79]).
* Aynı körleştirilmiş çiftleri, **"yazımı yok say, yalnızca dilbilgisi ve anlamı yargıla"** talimatıyla
  ikinci bir yargıç paneline verdim: G1 50–0, G2 35–8, yalnızca-belleğe karşı 34–5 — aynı yön. Ama aynı
  13 istemde yine 2–2. (Küçük modellerin yazımı gerçekten yok sayıp sayamadığı bilinmiyor.)
* Buna karşılık yargıçlar kelime dağarcığının ötesine de bakıyor: gerçek kelime oranı MemCore'dan düşük
  olsa bile insan metnini 62–1 / 63–0 seçiyorlar; MemCore'u yalnızca-belleğe, eşleştirilmiş istemlerde
  de 29–8 tercih ediyorlar.

**Okuma:** kör yargıçlar MemCore'un metnini eşit tokenli Transformer'ınkine 71–2, 4 kat fazla tokenle
eğitilmiş Transformer'ınkine 57–11 tercih etti; iki panel de aynı yönde. Bu tercihin bir kısmı kesinlikle
MemCore'un daha az uydurma/nadir kelime yazmasından geliyor; Transformer@32M'in kelime dağarcığının
MemCore'a eşit olduğu (az sayıdaki) istemlerde üstünlük görülmedi (6–6), ama o kontrol küçük ve
belirsiz. Yani "MemCore daha iyi kurulmuş cümle yazıyor" sonucu **kanıtlanmış değil**; kanıtlanan,
okunduğunda tercih edilen ve kopyalama/döngü bakımından insan metninden kötü olmayan metin ürettiği.
**Ve hiçbir model tutarlı metin yazmıyor:** insan metni hepsini neredeyse her istemde yeniyor. Bunlar
~0,8M parametrelik karakter modelleri.

Önceden sabitlenmiş üç istemde (0, 52, 104) ilk ~110 karakter — tamamı `generations/`:

| | İstem 0: "...push the forwar" |
|---|---|
| İnsan | d assist fire the action and close the ejection port cover safety precaution magazine fitted perform |
| MemCore@8M | d in tibet the passing the project between the new review seven six two three five of the imperialism |
| Transformer@8M | d in the father are lequestded all between the line as a former nicknies as many man murday there |
| Transformer@32M | d in the first reserved is only finally be in northern and dropping the passenger he suffered to |

| | İstem 52: "...hail alma mater we sing to thy praise loud in thy" |
|---|---|
| İnsan | honour our voices we raise full to thy fortune our glasses we fill life and prosperity dear old mcgill |
| MemCore@8M | berkeley the headaches irresponsible for the provides the records and about one zero three one eight |
| Transformer@8M | action and considered and other territorical provides the recipient in news in los the guide on the |
| Transformer@32M | also follow nomination in the country coloss requipment the clinton for four five different online |

**Kapsam:** bu bir garanti değil. Yargıçlar küçük dil modelleridir, insan değil, ve gerçek kelimeyi
dilbilgisine yeğleme gibi kendi eğilimleri olabilir; her sistem için tek eğitim tohumu (tohum-1 kontrol
noktaları); 320 karakter, text8 biçimi; yalnızca bu 80 yargılanan / 160 ölçülen istem ve bu örnekleyici.
Körleme, yargıçların başka dosya açmamasına dayanıyordu (anahtar aynı sonuç klasöründe); 10 yargıcın
toplam araç çağrısı 20 idi — yargıç başına parti dosyasını okuma ve yanıt vermeyle uyumlu. Yeniden-yargılama
adımındaki bir kod kusuru (ilk denemenin yanıtlarını birleştirmek yerine atması) tetiklenmedi: hiçbir
parti yeniden yargılanmadı. Kaynaklar:
`results/memcore_gen_PR-2026-11-14-01/` (`gen_verdict.json`, `metrics_per_sample.json`, `judge/`,
`exploratory/`, `RUN_LOG.md`).

```bash
python -m pytest tests/test_memcore_gen.py -q          # üretim değerlendirmesinin değişmezleri
python -m memcore.gen_eval metrics && python -m memcore.gen_verdict
python -m memcore.gen_robustness                      # ön-kayıt dışı: kelime-eşleştirilmiş alt küme
```

## 13. 20 watt sınırı altında eğitim — enerji ölçümü (PR-2026-11-14-02)

**Soru.** Depo sahibinin hedefi: "beyin 20 watta çalışıyorsa bizim mimari de 20 watta eğitilebilsin."
Bu, ölçülebilir bir soruya çevrildi: **eğitim 20 W'tan fazla ek güç çekmeyecekse, her modeli belli
bir kaliteye getirmek kaç joule CPU enerjisi tutuyor?** Ön-kayıt
([`preregistry/2026-11-14-memcore-energy-20w.md`](preregistry/2026-11-14-memcore-energy-20w.md)) enerji
kalibrasyonu çalışırken, sonuçlarına bakılmadan 13:48:32'de donduruldu (SHA-256; commit sahipte).

**Ölçüm.** İşlemcinin RAPL sayaçları, Windows'un Enerji Ölçer arayüzünden okundu (`memcore/energy.py`;
birimler Windows'un kendi güç okumasıyla doğrulandı). Kapsam yalnızca **CPU paketi**: çekirdekler,
önbellekler, bellek denetleyicisi. DRAM yongaları, anakart ve güç kaynağı ölçülmedi. Makine paylaşımlı
(eğitim yokken paket 47–65 W), bu yüzden her sayı bir **artış**: 30 s eğitim penceresinin iki yanında
15'er s boşta pencere, iş parçacıkları fiziksel çekirdeklere sabitlenmiş, 3 tur. "20 W'ta çalışıyor"
= medyan artış ≤ 20 W. Her kolun "20 W konfigürasyonu" = {1, 2, 4, 8} iş parçacığından bu sınırı
aşmayan en hızlısı. Kalite, PR-2026-11-13-01'in kayıtlı test BPC'leridir (kalite token sayısına bağlı,
kaç çekirdekte eğitildiğine değil; bunu E3 gerçek koşularla sınıyor).

**Eşikler.** E1: MemCore 128×4'ü 2M tokenle eğitmek (belleğin sayım geçişi dahil), Transformer 128×4'ü
8M tokenle eğitmenin **en fazla yarısı** kadar enerji ister — MemCore için en kötü, Transformer için en
iyi kalibrasyon turu kullanılarak. E2: yalnızca-bellek modeli (sayım + 40 skaler) **en fazla onda
biri**. E3: iki gerçek, enerjisi kaydedilen 2M tokenlik koşu (yeni tohum 4) ≤ 20 W kalır, enerji
tahmininin ±%30'u içinde ve kayıtlı kalite bandında biter.

**Sonuç: E1 KALDI, E2 KALDI → iddia kurulmadı. E3 yalnızca sonradan düzeltilmiş kapsamla geçti;
donmuş kapsamla o da kaldı (aşağıda).**

| Eşik | Ölçülen | Gereken | Sonuç |
|---|---|---|---|
| E1 | MemCore@2M 2.351 J / Transformer@8M 3.587 J = **0,655** | ≤ 0,5 | **KALDI** |
| E2 | yalnızca-bellek 513 J / 3.587 J = **0,143** | ≤ 0,1 | **KALDI** |
| E3, MemCore (4 iş parçacığı) | eğitim evresi 2.056 J (tahmin 2.029 J), +16,3 W, test 1,6527 | ±%30, ≤ 20 W, 1,6548 ± 0,012 | GEÇTİ (düzeltilmiş kapsam; donmuş kapsamla +%64, KALDI) |
| E3, Transformer (8 iş parçacığı) | 975 J (tahmin 946 J), +9,4 W, test 2,2742 | ±%30, ≤ 20 W, 2,2903 ± 0,05 | GEÇTİ (düzeltilmiş kapsam; donmuş kapsamla +%63, KALDI) |

(E3'ün kapsamı, E3 koşularından önce yazılan tarihli bir ekle "yalnızca eğitim evresi" olarak
düzeltildi: kayıtlı reçetenin ara ve son değerlendirmeleri, eğitimin kendisinin %58–62'si kadar ek
enerji harcıyor (bu koşularda ölçüldü) ve tahmin bunları içermiyordu. Ek, E1/E2'nin kaldığı görüldükten **sonra** yazıldı; onlara
dokunmuyor. **Donmuş kapsamla** — değerlendirme dahil tüm koşu — E3(b) iki koşuda da kalıyor: MemCore
3.328 J'e karşı tahmin 2.029 J (+%64), Transformer 1.544 J'e karşı 946 J (+%63). Yani E3 "düzeltilmiş
kapsamla geçti" diye okunmalı. Geçtiği haliyle de yalnızca gerçek bir koşunun kalibrasyonu aynı
sayaçlar ve aynı iş parçacığı seçimiyle **tekrarladığını** gösteriyor — kol başına tek tohum —
kalibrasyonun sistematik bir yanlılıktan arınmış olduğunu değil. Ortanca turlarla da donmuş kural
kalıyor: E1 0,590, E2 0,129. Dondurulan kod dosyalarının hepsi kayıtlı SHA-256 özetleriyle hâlâ aynı.)

**Kaldıran ne — dürüstçe (prob sonrası düzeltildi).** Kural her kolu "20 W altındaki en hızlı"
konfigürasyonda ölçtü; bu, MemCore'u 4, Transformer'ı 8 iş parçacığına koydu. Transformer 8 iş
parçacığında beklenmedik derecede ucuz ölçüldü: 4 iş parçacığına göre neredeyse aynı hızda (10,1'e
karşı 9,8 adım/s) ek güç 18,0 W'tan 10,0 W'a, adım başına enerji 1,85 J'den 0,97 J'e iniyor. İlk
yorumum bunun bir ölçüm hatası olduğuydu: 8 çekirdek dolunca makinedeki diğer yazılımların CPU'dan
itildiği ve "eğitim − boşta" farkının eğitimi eksik saydığı. **Bunu sonradan bir probla sınadım
(ön-kayıt dışı, `memcore/exp_displacement.py`; 2 kol × 4/8 iş parçacığı × 3 tur) ve desteklenmedi:**

* Diğer yazılımların CPU zamanı eğitim sırasında düşmüyor, **artıyor**: 4 iş parçacığında 4,17 → 4,93,
  8'de 3,98 → 4,80 mantıksal CPU (Transformer, medyan). İtilme olsaydı 8'de düşmesi gerekirdi.
* Paketin **mutlak** gücü (fark değil) Transformer 8 iş parçacığında çalışırken 4'tekinden düşük:
  59–61 W'a karşı 67–68 W; boşta taban ikisinde de ~50–55 W. Yani düşük değer boşta pencerelerinin
  hesaplanma biçiminden gelmiyor.
* Düşük değer üç ayrı ölçümde tekrarlandı: kalibrasyon (0,97 J/adım), E3 koşusu (975 J / 2M token) ve
  prob (0,88 J/adım; aynı probda 4 iş parçacığında 1,50 — oran 0,58, kalibrasyonda 0,52).

Olası ama **ölçülmemiş** açıklama: işlemci bütün çekirdekler meşgulken saat hızını ve voltajı düşürür;
güç voltajın karesiyle azaldığı için "geniş ve yavaş" çalışmak daha az enerji harcayabilir — bilinen bir
etki. Ama bu düşüş paketteki diğer yazılımlara da uygulanır, bu yüzden tasarrufun ne kadarının
Transformer'a ait olduğu bu paylaşımlı makinede ayrılamıyor; frekans kaydedilmedi. Probun 4 iş
parçacıklı farkları da kalibrasyondakinden düşük çıktı (Transformer +13,3 W'a karşı +18,0 W): bu
yöntemle ölçülen artış, makinenin o anki yüküne göre %30 dolayında oynuyor.

**MemCore bu çalışma noktasından yararlanamadı:** 8 iş parçacığında 4'tekinden **yavaş** (kalibrasyonda
7,2'ye karşı 8,3 adım/s; probda 6,6'ya karşı 7,3). Belleğin okunması tek iş parçacıklı NumPy koduyla
yapılıyor (`memcore/memory.py`) — muhtemel darboğaz, ölçülmedi. Probda 8 iş parçacığına geçince
MemCore'un adım başına enerjisi %13 düştü (1,59 → 1,38 J), Transformer'ınki %42 (1,50 → 0,88 J).

Sonuç: 8 iş parçacığındaki düşük değer bir ölçüm hatası gibi görünmüyor; en azından bu makinede
tekrarlanabilir bir etki. Ön-kayıt bunu öngörmemişti; **E1/E2 eşikleri oynatılmadı, kaldılar.**

**Ön-kayıt dışı duyarlılık analizi (karar DEĞİL; sonuç görüldükten sonra yazıldı,
`memcore/energy_posthoc.py`).** Aynı eşikler, aynı en kötü/en iyi turlar; değişen yalnızca kolların
hangi iş parçacığı sayısında ölçüldüğü:

| Varyant | İş parçacığı (MemCore / TF / bellek) | E(TF@8M) | E1 oranı | E2 oranı |
|---|---|---|---|---|
| Donmuş kural | 4 / 8 / 4 | 3,59 kJ | 0,655 (kaldı) | 0,143 (kaldı) |
| Hepsi 1 iş parçacığında | 1 / 1 / 1 | 8,05 kJ | 0,383 | 0,060 |
| Hepsi 2 iş parçacığında | 2 / 2 / 2 | 7,76 kJ | 0,345 | 0,063 |
| Hepsi 4 iş parçacığında (= ≤4 sınırlı kural) | 4 / 4 / 4 | 6,02 kJ | 0,390 | 0,085 |
| Hepsi 8 iş parçacığında | 8 / 8 / 8 | 3,59 kJ | 0,559 | 0,161 (bellek 20,6 W, sınır üstü) |

Yani: kollar **aynı** iş parçacığı sayısında ölçüldüğünde 1, 2 ve 4'te iki eşik de geçiyor; 8'de
ikisi de kalıyor. Bu, "aynı iş parçacığı sayısı" kuralının daha adil olduğu anlamına **gelmiyor**:
Transformer'ın 8 iş parçacığındaki verimliliği probla tekrarlandı, ve her kolu kendi en iyi çalışma
noktasında ölçmek meşru bir kural. Doğru okuma: **bu makinede, bu uygulamayla, MemCore'un eğitim
enerjisinde Transformer'a üstünlüğü kurulamadı** — Transformer verimli bir çalışma noktası buldu,
MemCore'un uygulaması bulamadı. Bunu değiştirebilecek şey mühendislik (bellek okumasını çok iş
parçacıklı yapmak) ve sonucu ancak yeni bir ön-kayıt söyleyebilir; buradaki tablo bir iddia değil.

**Raporlanan (eşiksiz): kalite – eğitim enerjisi.** Donmuş kuralla (Transformer satırları 8 iş
parçacığıyla; parantez içinde 4 iş parçacığıyla). "Beyin saniyesi" = enerji / 20 W.
Enerjiler **ölçülmüş değil, hesaplanmış**: kalibrasyondaki 30 saniyelik pencerelerden gelen token başına
enerji × token sayısı (+ bellekli kollarda sayım geçişi). Yalnızca 2M hücreleri gerçek bir koşuyla
sınandı (E3); 0,5M, 8M ve 32M satırları doğrusal varsayımdır.

| Hücre | Eğitim enerjisi | 20 W'lık beynin … | Test BPC (3 tohum; 32M tek) | 20 W konfig. eğitim süresi (bellekli kollara 26 s sayım eklenir) |
|---|---|---|---|---|
| Yalnızca bellek (sayım 201 J + 3M token) | **0,49 kJ** | ~24 s | **1,678** | 16 s |
| MemCore 128×4 @0,5M | 0,71 kJ | ~35 s | 1,677 | 30 s |
| Transformer 128×4 @2M | 0,95 kJ (1,81 kJ) | ~47 s | 2,290 | 1,6 dk |
| MemCore 128×4 @2M | 2,23 kJ | ~112 s | 1,655 | 2,0 dk |
| MemCore-S 64×2 @8M | 3,28 kJ | ~164 s | 1,643 | 2,9 dk |
| Transformer 128×4 @8M | 3,78 kJ (7,23 kJ) | ~189 s | 1,977 | 6,5 dk |
| MemCore 128×4 @8M | 8,32 kJ | ~416 s | 1,638 | 7,9 dk |
| Transformer 128×4 @32M | 15,1 kJ (28,9 kJ) | ~757 s | 1,824 | 26 dk |
| MemCore 128×4 @32M | 32,7 kJ | ~27 dk | 1,608 | 32 dk |

**Keşif (doğrulama kümesi, `memcore/exp_sparse_core.py`): çekirdek her harfte gerekli mi?** Kural:
belleğin en olası harfe verdiği olasılık ≥ τ ise belleğin tahminini kullan, çekirdeği atla.
MemCore@8M (tohum 1), 500 bin doğrulama karakteri: yalnızca-bellek 1,6501, MemCore 1,6093 BPC. Çekirdek
konumların %79,7'sinde kullanılınca kayıp yok (1,6093); %60,6'sında 1,6138 (çekirdeğin kazancının
%89'u); %38,5'inde 1,6277 (%55'i). τ ızgarası önceden sabitti ama sonuçlar aynı 500 bin karakterde
okundu; "kayıp yok" satırı bu yüzden seçim yanlılığı taşır. Bu yüzden, tahmin önceden RUN_LOG'a
yazılarak, **ayrı bir doğrulama diliminde** (karakter 500.000–1.000.000) tekrarlandı ve tuttu: τ = 0,98'de
çekirdek %76,9 konumda, kayıp 0,0001 BPC (1,4733'e karşı 1,4732); τ = 0,80'de %57,6, kayıp 0,0057
(bu dilim daha kolay: yalnızca-bellek 1,5203). Bu bir **üst sınır**: Transformer çekirdeği atlanan konumların
bağlamına yine ihtiyaç duyar, yani bu mimaride gerçek tasarrufa dönüşmez. Atlamayı gerçekten yapabilen
bir çekirdek (kelime hızında ya da olay güdümlü) kurulmadı. K5 için umut verici ama küçük: kayıpsız
atlanabilen pay ~%20.

**Okuma.**
* Buradaki **her** eğitim koşusu CPU paketine 20 W'tan az ek güç bindiriyor ve dakikalar içinde
  bitiyor. En ucuz model — hiç sinir ağı çekirdeği olmayan sayım belleği — **~0,5 kJ** ile (20 W'lık
  bir beynin ~24 saniyesi) testte **1,678 BPC**'ye ulaşıyor; aynı çekirdekli Transformer 32M tokende,
  15–29 kJ harcayıp 1,824'te kalıyor. Bu sayılar ön-kayıtlı hücrelerin kalitesi ile kalibre edilmiş
  enerjinin çarpımıdır; ön-kayıtlı enerji **oranı** iddiası (E1/E2) ise kurulamadı.
* **Bu bir "20 W'lık bilgisayar" değil.** Ölçülen yalnızca paketteki **ek** güç; bilgisayarın tamamı
  çok daha fazla çekiyor. Beynin 20 W'ı bütün organı kapsıyor; ve bir insanın dili öğrenmesi yıllar ×
  20 W ≈ gigajoule mertebesi — bu modeller ~0,8M parametreli karakter modelleri ve tutarlı metin
  yazmıyor (§12). Benzetme bir hedef, bir sonuç değil.
* **DRAM ölçülmedi — MemCore lehine bir yanlılık olabilir mi?** Belleğin tabloları RAM'de (921 MiB);
  her token 8 dereceden (1–8) birer tablo satırı okuyor, her satır 27 sayaç = 1–2 önbellek satırı, yani
  token başına ~16 rastgele DRAM erişimi. Transformer'ın ~3 MB ağırlığı önbelleğe sığıyor. Kaba hesap
  (ölçülmedi; erişim başına enerji için DDR4'te sık alıntılanan ~15–20 pJ/bit mertebesi varsayıldı,
  64 baytlık satır ≈ 10 nJ — bu çalışmada doğrulanmadı): eğitimde 16 × 10 nJ × 2M ≈ **0,3–0,4 J**
  (ölçülen 2.056 J'ün %0,02'si); sayım geçişinde 90M karakter × 8 derece × oku-yaz ≈ 16 erişim ×
  10 nJ ≈ **~14 J**, yani ölçülen 201 J'ün ~%7'si. Bu, DRAM'in zamanla orantılı bekleme/yenileme gücünü
  içermiyor; o kısım her iki kolda da eğitim süresiyle orantılı. Sonuç: erişim enerjisi büyük ihtimalle
  küçük, ama gerçek üst sınır bilinmiyor.
* Tek bir paylaşımlı masaüstü CPU (Ryzen 7 PRO 5750G); başka donanımda sayılar değişir.

**Sıradaki adım (20 W hedefi için):** (1) MemCore'un bellek okumasını çok iş parçacıklı yapıp onun da
8 iş parçacığının verimli çalışma noktasından yararlanmasını sağlamak, sonra E1/E2'yi **yeni** bir
ön-kayıtla — işlemci frekansı da kaydedilerek, taze kalibrasyonla — yeniden sınamak; (2) asıl kaldıraç: çekirdeksiz belleği zenginleştirmek (K3). Keşifte kelime-bağlamlı bellek doğrulamada
1,650 → 1,628'e indi (§6.3); bu ~0,5 kJ'lük, gradyansız modelin kalitesini MemCore@2M'in (2,2 kJ)
seviyesine taşıyabilir. Kaynaklar: `results/memcore_energy_PR-2026-11-14-02/` (`energy_verdict.json`,
`frontier.json`, `live/`, `RUN_LOG.md`), `results/exploratory/energy_2026-11-14/` (kalibrasyon,
duyarlılık, seyrek çekirdek, yer değiştirme probu).

```bash
python -m memcore.energy_bench --arms tf_128x4,hybrid_128x4,tf_64x2,hybrid_64x2,memory_only --threads 1,2,4,8 --window 30 --rounds 3 --build
python -m memcore.energy_frontier --calibration results/exploratory/energy_2026-11-14/calibration.json
python -m memcore.energy_verdict  --calibration results/exploratory/energy_2026-11-14/calibration.json
python -m memcore.train_energy_v2 --threads 4 --name e3_hybrid_128x4_2M_s4 -- --arm hybrid --lr 1e-3 --lr_mem 0.03 --tokens 2000000 --seed 4 --val_chars 50000 --final_val_chars 200000 --test_chars 1000000 --orders 1-8 --bits 22 --d 128 --layers 4 --batch 8
python -m memcore.train_energy_v2 --threads 8 --name e3_tf_128x4_2M_s4 -- --arm tf --lr 2e-3 --tokens 2000000 --seed 4 --val_chars 50000 --final_val_chars 200000 --test_chars 1000000 --orders 1-8 --bits 22 --d 128 --layers 4 --batch 8
python -m memcore.energy_posthoc  --calibration results/exploratory/energy_2026-11-14/calibration.json   # ön-kayıt dışı
```

## 14. 20 W ikinci deneme: kaynaşık bellek portu (PR-2026-11-14-03)

**Neden.** §13'ün ardından sıradaki kaldıraç "bellek okumasını çok iş parçacıklı yapmak" olarak
seçilmişti. Önce ölçtüm (`memcore/exp_profile_step.py`, yalnızca süre): bellek okuması bir MemCore
adımının yalnızca %2–5'i. Asıl maliyet **bellek portu** (`Smoother`): ileri geçişte ~150 küçük tensör
işlemi ve bunların otomatik türev geri geçişi; iş parçacığı arttıkça pahalılaşıyor (Transformer'a göre
ek yük 4 iş parçacığında ~27 ms, 8'de ~67 ms). Yani planlanan kaldıraç yanlış hedefti; onun yerine
**kaynaşık port** yazıldı (`memcore/fastport.py`): aynı parametreler, aynı formül, tüm dereceler için
tek seferde hesap ve elle yazılmış geri geçiş. 12 test (çıktılar float32 yuvarlamasına kadar, gradyanlar
~1e-5'e kadar aynı; float64 gradcheck) geçti. Araya girmeli süre ölçümünde 8 iş parçacığında MemCore
adımı 145'e karşı 121 ms ölçüldü (3 tur, aralıklar örtüşüyor; sağlam değil); 4 iş parçacığında kazanç yok;
yalnızca-bellek kolunda yavaşlattı, orada kullanılmadı.

**Ön-kayıt.** Yeni bir ön-kayıt, PR-02'nin sonuçları bilinerek yazıldı ve kalibrasyondan önce
16:28:31'de donduruldu (17 dosya, SHA-256; çalıştırıcı özetler değişmişse başlamayı reddediyor). Yalnızca
iki şey değişti: MemCore kaynaşık portu kullanıyor, ve her kol 20 W altında **token başına en az enerji**
harcayan iş parçacığı sayısında çalışıyor (%5 içindekiler eşit sayılır, daha hızlısı seçilir). Bu kural
PR-02 verisine tek başına uygulansa iki eşik de yine kalıyordu (0,559 / 0,136). Eşikler aynı. Buna ek
olarak: **E1-canlı / E2-canlı**, aynı oranlar gerçek koşuların ölçülen enerjisinden; üç kolun hepsi için
canlı koşu (tohum 5); ve "bir eşik kalırsa iddia KALIR" önceliği. İki Haiku denetçisi taslağı dondurmadan
önce inceledi; bulguları işlendi. Tahminim: E1 geçer (0,35–0,45, belirsiz), E2 kalır.

**Sonuç: iki iddia da KALDI.**

| Eşik | Değer | Gereken | Sonuç |
|---|---|---|---|
| E1 (kalibrasyon) | 2.174 J / 3.097 J = **0,702** | ≤ 0,5 | **KALDI** |
| E1-canlı | 1.474 J / 4.439 J = **0,332** | ≤ 0,5 | geçti |
| E2 (kalibrasyon) | 630 J / 3.097 J = **0,203** | ≤ 0,1 | **KALDI** |
| E2-canlı | 629 J / 4.439 J = **0,142** | ≤ 0,1 | **KALDI** |

| Canlı koşu (tohum 5) | İş parçacığı | Eğitim evresi J (tahmin) | Test BPC (bant) | E3 |
|---|---|---|---|---|
| MemCore, kaynaşık port, 2M | 4 | 1.150 (1.768; **−%35**) | 1,6532 (1,6428–1,6668) | kaldı (enerji ±%30 dışı) |
| Transformer, 2M | 8 | 1.109 (1.314; −%16) | 2,3251 (2,2403–2,3403) | geçti |
| Yalnızca bellek, 3M | 2 | 305 (257; +%19) | 1,6783 (1,6733–1,6833) | geçti |

**Tahminler ve sonuç.** E1 için 0,35–0,45 ile geçer demiştim: kalibrasyonda **0,702, tutmadı** (canlıda
0,332). E2 için kalır demiştim: kaldı (0,203; canlı 0,142). Üç canlı koşunun da geçeceğini
söylemiştim: MemCore'unki kaldı. Kaynaşık portun 8 iş parçacığındaki hız avantajı ölçülemedi:
MemCore 8 iş parçacığında token başına PR-02'dekinden (eski port, 865 J/Mtok) çok daha pahalı ölçüldü
(1.481 J/Mtok; pencere başına 63 / 121 / 124 adım) ve kural 4 iş parçacığını seçti.

**Kaldıran ne (olgular; nedenler ölçülmedi).** Kalibrasyon PR-02'dekinden çok daha gürültülüydü. Boşta
pencerelerinde paket gücü 43,1–55,6 W arasında oynadı (PR-02: 43,8–52,8 W) — ölçülen 8–15 W'lık
artışlarla aynı büyüklükte. Turlar arası oynama (en büyük / en küçük J/adım) Transformer'da 4 ve 8 iş
parçacığında 2,4 ve 3,9 kat, 8 iş parçacığında her kolda 2,1–2,6 kat; buna karşılık MemCore ve
yalnızca-bellek için 4 iş parçacığında ≤ 1,3 kat, 1–2 iş parçacığında her kolda ≤ 1,25 kat.
Transformer 8 iş parçacığında: 0,79 / 3,08 / 1,35 J/adım, hızı 8,7 / 4,4 / 6,1 adım/s. 8 iş
parçacığında paketin artışı çekirdeklerin kendi artışından **küçüktü** (Transformer 8,15'e karşı
9,09 W; MemCore 11,42'ye karşı 12,18 W): paketin geri kalanı eğitim sırasında boştakinden az çekmiş —
bu artışların diğer yazılımların yük değişimini de içerdiğine bir işaret daha. Eşikler MemCore için en
kötü, Transformer için en iyi turu kullandığından sonucu tek turlar belirliyor: E(TF@8M)'i
Transformer'ın 0,79 J/adımlık turu belirledi. Ortanca turlarla aynı kural E1 0,398, E2 0,110 verirdi
(eşik dışı). Sayım geçişi 323,2 J ölçüldü (PR-02'de 201,3 J; +%60, tek ölçüm); E2'nin yaklaşık
yarısı o (onsuz E2 0,099, E2-canlı 0,069 olurdu). Bunlar, makinedeki diğer yazılımların çekirdekler
için yarışmasıyla uyumlu; ama süreç başına yük kaydedilmedi, neden kanıtlı değil. Etkin frekans
(paket geneli, saniyede bir): 1–2 iş parçacıklı çalışma pencerelerinde 4.378–4.390 MHz, 4–8'de
4.290–4.294 MHz, ~%2 düşük — §13'te önerdiğim "saat hızı ve voltaj düşüyor" açıklamasını zayıflatıyor.

**MemCore canlı koşusunun −%35 sapması.** Eğitim evresi 160 s sürdü ve +7,2 W çekti; kalibrasyondan
beklenen ~121 s ve +14,9 W idi: daha yavaş, yarı ek güçle. Canlı koşularda arka plan ~58 W'tı. Artışın
neden yarıya indiği bilinmiyor. MemCore'un canlı enerjisi tahmine eşit olsaydı E1-canlı 0,471 çıkardı
— yine 0,5'in altında ama sınıra yakın.

**Gösterdiği — ve göstermediği.**
* **Kaynaşık port aynı kaliteye eğitiyor:** canlı MemCore 1,6532 (kayıtlı ortalama 1,6548; tek tohum).
* Canlı koşularda MemCore (4 iş parçacığı) ile Transformer (8) token başına **neredeyse aynı** enerjiyi
  harcadı (2M token için 1.150 J'e karşı 1.109 J; MemCore ~%4 fazla): **token başına bir enerji
  üstünlüğü ölçülmedi.** E1-canlı'nın 0,332'si, PR-2026-11-13-01'in kalite karşılaştırmasına
  (MemCore@2M 1,6548, TF@8M 1,9766 — dörtte bir tokenle daha iyi kalite), Transformer'ın tek bir 2M
  koşusunun 8M'ye doğrusal uzatılmasına ve kol başına tek tohuma dayanıyor.
* Kalibrasyonda kollar aynı iş parçacığında ölçülünce sonuç işaret değiştiriyor (eşik dışı): E1
  0,392 / 0,325 / 0,628 / 1,856, E2 0,076 / 0,075 / 0,174 / 0,413 (1 / 2 / 4 / 8 iş parçacığı).
* **Bu paylaşımlı masaüstünde ölçüm, iki katlık bir enerji iddiasını en kötü/en iyi tur kuralıyla
  karara bağlayacak kadar hassas değil.** Bu, kararı değiştirmiyor: iki iddia da donmuş öncelik
  kuralıyla KALDI ve hiçbir kural sonradan değiştirilmiyor.

**Sıradaki adım.** Aynı protokolü **sessiz bir makinede** (uygulamalar kapalıyken, örneğin gece) ve
daha çok turla yeniden koşmak. Bu ayrı bir ön-kayıt olur; makineyi boşaltmak depo sahibinin kararı.
Kaynaklar: `results/memcore_energy_PR-2026-11-14-03/` (`energy_verdict.json`, `live/`, `RUN_LOG.md`),
`results/exploratory/energy_2026-11-14/` (`calibration_v3*`, `profile_step*.json`,
`pr02_calibration_under_v3_rules.json`).

```bash
python -m pytest tests/test_memcore_fastport.py -q          # kaynaşık port = kayıtlı port
python -m memcore.exp_profile_step --threads 4,8 --rounds 3  # süre dökümü (keşif)
python -m memcore.run_pr03                                   # dondurma kontrolü → kalibrasyon → canlı koşular → karar
```

## 15. Ölçek testi: çekirdek 13 kat büyüyünce (PR-2026-11-29-01)

> Ön-kayıt: [`preregistry/2026-11-29-memcore-scale-test.md`](preregistry/2026-11-29-memcore-scale-test.md)
> (dondurma 2026-11-29 02:18:24; sonuç eki aynı belgenin sonunda). Ham sonuçlar:
> `results/memcore_scale_PR-2026-11-29-01/colab/` (`scale_verdict.json`, `scale_posthoc.json`, `runs/`,
> `tests.log`). Aşağıdaki her sayı bu dosyalardan okunmuştur.

**Soru.** PR-2026-11-13-01'deki "4 kat az tokenle daha iyi kalite" üstünlüğü, Transformer çekirdeği
13 kat büyüyünce (128×4 → 384×6; 795 bin → 10,6M parametre) kalıyor mu? Kollar 3'er tohumla eğitildi;
aynı tarif kullanıldı, yalnızca öğrenme hızı doğrulama kümesinde ayarlandı (test kümesine bakılmadan).

**Koşu.** Depo sahibi defteri Colab'da 2026-11-29'da 12:15–15:45 UTC arasında çalıştırdı. **Sapma:**
çalışma ortamı kayıtta yazan Colab G4 değil, **NVIDIA A100-SXM4-80GB** idi. Defter RTX PRO 6000
bekliyordu; uyarısını basıp devam etti. GPU türü hiçbir eşiğe girmiyor (fp32, TF32 kapalı; G kapısı sayısal sonucu uçtan uca
sınıyor), ama hız sayıları A100 sayıları. Herhangi bir hücreden önce 45 testin hepsi o GPU'da geçti.
Gömülü 16 dosyanın özetleri dondurulan değerlerle aynı. 61 koşunun hiçbiri başarısız olmadı. Karar,
koşu dosyalarından yerelde yeniden hesaplandı ve Colab çıktısıyla aynı çıktı.

**Ayar.** İki kol için de seçilen öğrenme hızı 2,5e-4 oldu. İkisi de ızgara kenarına düştü; kurala
göre denenen ek nokta (1,25e-4) ikisinde de daha kötüydü. MemCore'un doğrulama BPC'si 32 katlık hız
aralığında yalnızca 1,609–1,622 arasında oynadı. Tam tablo (doğrulama BPC, 500 bin karakter, tohum 0;
1,25e-4 / 2,5e-4 / 5e-4 / 1e-3 / 2e-3 / 4e-3): TF 1,8690 / 1,8258 / 1,8334 / 1,8530 / 1,9699 / 2,1343;
MemCore 1,6142 / 1,6105 / 1,6094 / 1,6128 / 1,6145 / 1,6222. Küçük çekirdek hücreleri, kayıtta yazdığı
gibi PR-01'in hızlarıyla koştu (TF 2e-3, MemCore 1e-3).

**G kapısı GEÇTİ.** GPU'daki küçük çekirdek ortalamaları PR-01'in kayıtlı ortalamalarıyla 0,002 BPC
içinde örtüşüyor: TF@2M 2,2922 (2,2903), TF@8M 1,9782 (1,9766), MemCore@2M 1,6548 (1,6548),
MemCore@8M 1,6384 (1,6385), yalnızca-bellek 1,6783 (1,6783).

**Eşikler (büyük çekirdek, test BPC, 3 tohum ortalaması).**

| Eşik | MemCore | Transformer | TF − MemCore | %95 GA | p (Holm) | Okuma |
|---|---|---|---|---|---|---|
| S1 | 2M: 1,6581 | 8M: 1,8497 | +0,1916 | [+0,178, +0,205] | 8,1e-5 | geçti |
| S2 | 8M: 1,6425 | 32M: 1,6426 | +0,0001 | [−0,051, +0,051] | 0,99 | yön doğru, n = 3'te anlamlı değil |
| S3 | 32M: 1,6114 | 128M: 1,4424 | −0,1691 | [−0,189, −0,150] | 1,00 | ters |

**Karar: KALDI (yalnızca S1 tuttu).** S2'deki geniş aralık çoğunlukla Transformer'ın tek bir tohumundan
geliyor (1,6661; diğer iki tohum 1,6346 ve 1,6271). Ortalama farkı +0,0001: fark saptanmadı (bu,
eşitlik kanıtı değil; aralık ±0,05).

**Eşik dışı raporlananlar.**
* Büyük çekirdek ortalamaları: TF 2,1587 / 1,8497 / 1,6426 / 1,4424; MemCore 1,6581 / 1,6425 /
  1,6114 / 1,5470 (2M / 8M / 32M / 128M). Tohum sd'leri: TF 0,0116 / 0,0064 / 0,0207 / 0,0079,
  MemCore 0,0027 / 0,0007 / 0,0005 / 0,0021. Küçük çekirdek (2M / 8M / 32M): TF 2,2922 / 1,9782 /
  1,8154 (sd 0,0176 / 0,0120 / 0,0072), MemCore 1,6548 / 1,6384 / 1,6077 (sd 0,0034 / 0,0027 /
  0,0001); yalnızca-bellek 1,6783 (sd 0,0004).
* Eşit tokende fark (TF − MemCore): küçük çekirdekte 0,637 / 0,340 / 0,208; büyük çekirdekte 0,501 /
  0,207 / 0,031 / **−0,105**. Fark ~44M tokende sıfırı geçiyor (32M ile 128M arası log-token doğrusal
  ara değer; ön-kayıt dışı).
* Büyük çekirdekte token çarpanı (Transformer'ın MemCore'u yakalamak için gereken token kat sayısı):
  2M'de 14,4× (tohumlara göre 13,3–16,9), 8M'de 4,0× (3,6–4,7), 32M'de 1,24× (1,12–1,41), 128M'de 0,48×
  (0,44–0,53; Transformer MemCore@128M'i ~62M tokenle yakalıyor). Küçük çekirdekte yalnızca alt sınır
  var (≥16×, ≥4×, ≥1×): oradaki Transformer eğrisi 32M'de bitiyor ve MemCore'a hiç ulaşmıyor.
* Duyarlılık hücreleri (yalnızca tohum 1; kayıtlı hücrenin tohum-1 koşusuyla karşılaştırıldı): 32M'de
  batch 32 iki kolu da kötüleştirdi (TF 1,6861'e karşı 1,6346; MemCore 1,6197'ye karşı 1,6109).
  Ayarlanan hızın yarısıyla TF@128M 1,4554 (1,4447'ye karşı), MemCore@32M 1,6118 (1,6109'a karşı). Bu hücrelerden
  hangisi kullanılırsa kullanılsın S3 0,15 BPC'den fazla farkla ters kalıyor. Ön-kayıt §7'de MemCore'un
  lehine olabileceğini yazdığım tarif yanlılığı sonucu değiştirmedi.
* Maliyet: A100'de, GPU'yu paylaşan altı süreçle (hücreler arası yük farklı), tohum ortalaması token/s:
  büyük çekirdekte TF 25,3 / 21,4 / 21,0 / 21,1 bin, MemCore 21,5 / 19,0 / 18,7 / 19,9 bin (2M / 8M /
  32M / 128M); küçük çekirdekte TF 75,6 / 76,1 / 75,3 bin, MemCore 57,6 / 58,3 / 55,2 bin;
  yalnızca-bellek 420 bin. Bütçeler üzerinden: MemCore büyük çekirdekte 0,89×, küçükte 0,75× hızda.
  Analitik ileri geçiş FLOP'u token başına MemCore'da 1,003× (büyük) ve 1,012× (küçük); token başına
  sekiz tablo okuması FLOP'a sayılmıyor. **Token başına FLOP aynı, ölçülen hız biraz düşük: MemCore
  token başına daha ucuz değil.**

**Tahminler ve sonuç.** Üç eşiğin yönünü doğru tahmin ettim (S1 geçer, S2 berabere, S3 kalır). Ama S3
tahminimden çok daha kesin kaldı (−0,17). Transformer 2M–32M'de tahminimden 0,09–0,11 kötü, 128M'de
tam isabet (+0,01). MemCore ise 0,03 / 0,07 / 0,11 / 0,11 kötü. Asıl ıskalama şuydu: büyük çekirdeğin
MemCore'u da iyileştireceğini sanıyordum. **Ön-kayıttaki bir hata:** S2 (~0,02) ve S3 (~−0,01) için
yazdığım farklar, hemen yanında yazdığım BPC tahminlerinden çıkmıyor; o tahminler −0,02 ve −0,07
demek. Bu hiçbir eşiği etkilemiyor.

**Eşiklerin göstermediği (ön-kayıt dışı; `memcore/scale_posthoc.py` → `colab/scale_posthoc.json`).**
* **Büyük çekirdek MemCore'a 2M–32M arasında hiçbir şey kazandırmadı.** Büyük − küçük: +0,0033 /
  +0,0040 / +0,0037 BPC (biraz *kötü*; iki yönlü Welch p 0,27 / 0,11 / 0,005). Aynı büyütme Transformer'ı
  0,134 / 0,129 / 0,173 iyileştirdi. 32M'de küçük ve büyük çekirdekli MemCore'un doğrulama eğrileri her
  ölçüm noktasında birbirinden en fazla 0,008 BPC uzakta. *Karıştırıcı etken:* iki çekirdek farklı
  öğrenme hızıyla koştu (küçük 1e-3, kayıtlı; büyük 2,5e-4, ayarlanmış). Aynı hızda denetim: 8M token
  sonunda, doğrulama kümesinin ilk 50 bin karakterinde küçük çekirdek 1e-3'te 1,6106 (tohum 1–3:
  1,6080–1,6128), büyük çekirdek 1e-3'te 1,6168 (ayar hücresi, tohum 0); büyük çekirdeğin ızgaradaki en
  iyi hızı (5e-4) 1,6148. Yani 8M'de büyük çekirdek, küçüğün hızında da, denenen hiçbir hızda da daha
  iyi değil — tek tohum, 50 bin karakter, yalnızca 8M; küçük çekirdeğin hız duyarlılığı ölçülmedi.
* **Sinir ağı çekirdeğinin bellek üstüne kattığı** (hibrit − yalnızca-bellek 1,6783): küçük çekirdekte
  −0,024 / −0,040 / −0,071; büyük çekirdekte −0,020 / −0,036 / −0,067 / −0,131 (128M). Katkı tokenle
  büyüyor, çekirdek boyutuyla değil (32M'e kadar).
* Demek ki bu tarifle MemCore "bellek + öğrenilmiş küçük bir düzeltme" olarak davranıyor ve 32M tokene
  kadar o düzeltmeyi 0,8M'lik çekirdek de 10,6M'lik kadar veriyor: fazladan 10 milyon parametre ölçülebilir
  bir test-BPC kazancı getirmiyor. Parametrelerin kullanılıp kullanılmadığı ölçülmedi (ara kayıt
  tutulmadı). Tasarım bunu zorlamıyor: çekirdeğin bellek karıştırma ağırlıkları öğreniliyor (softplus;
  sıfıra doğru itilebilir), bellek girdisi de yok sayılabilir. Yani bu, bu tasarımın eğitiminden çıkan
  bir sonuç ve nedeni belirlenmedi. Büyük çekirdek için düz ayar eğrisi, yarım hız hücresi ve yukarıdaki
  aynı-hız denetimi, öğrenme hızının neden olmadığını düşündürüyor.

**Ne anlama geliyor.** Ön-kayıtlı iddia kaldı. MemCore'un token üstünlüğü az veriye özgü bir etki:
10,6M parametrelik çekirdekte 2M tokende ~14 kat, 8M'de 4 kat, 32M'de 1,2 kat; 128M'den önce tersine
dönüyor. Token başına FLOP Transformer'la aynı (1,003×), paylaşımlı A100'de ölçülen hız biraz düşük
(0,89× büyük, 0,75× küçük): token başına daha ucuz değil. Benim değerlendirmem: bu tasarım, bu haliyle,
depo sahibinin "çok daha az donanımla Transformer'ları geçmek" hedefine giden bir yol değil. Küçük bir
modelin çok az eğitimle ~1,65 BPC'ye ulaşmasını sağlıyor (2M'de ~14 kat az token), ama 32M tokene kadar
büyük çekirdekten hiçbir şey kazanmıyor ve eşit tokende Transformer onu ~44M tokende geçiyor. *Sınırlar:* tek derlem, karakter düzeyi, 10,6M parametre, hücre
başına 3 tohum, tek GPU türü (A100; kayıttaki G4 değil), tek tohumlu duyarlılık hücreleri; yukarıdaki
ön-kayıt dışı maddeler kayıtlı değil.

```bash
python -m memcore.scale_verdict --out results/memcore_scale_PR-2026-11-29-01/colab   # karar (yerelde yeniden hesap)
python -m memcore.scale_posthoc --out results/memcore_scale_PR-2026-11-29-01/colab   # ön-kayıt dışı analiz
python -m memcore.register --id PR-2026-11-29-01 --out results/memcore_scale_PR-2026-11-29-01 --verify
```
