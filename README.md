# Evolutionary Knowledge-Based Agent (EKBA)
EFC413 Yapay Zeka ve Uzman Sistemler · Proje 1

## Bir cümlede proje
Bilgi tabanlı bir ajanın kurallarını elle yazmıyoruz. 20 aday kural veriyoruz (bazıları doğru, bazıları tuzak). **Genetik algoritma**, ajana sorulan soruların cevaplarına bakarak hangi kuralların bilgi tabanına girmesi gerektiğini kendisi buluyor. Sonra ajanı **hiç görmediği bir aile** üzerinde test ediyoruz.

## Nasıl çalıştırılır
Python 3.8+ yeterli. Ek kütüphane gerekmez; grafik için isteğe bağlı olarak `pip install matplotlib` kurulabilir.

```
python demo.py        # sunumdaki canlı demo (yaklaşık 3 sn)
python demo.py -i     # demo + sonunda klavyeden soru sorma
python experiments.py # 10 tekrarlı karşılaştırmalı deney (yaklaşık 1,5 dk) -> results.csv, convergence.png, rule_frequency.png
```

İnteraktif modda örnek girdiler:
`Uncle(Arda, Efe)` · `Ancestor(?a, Kaan)` · `tell Parent(Su, Lale)`

## Dosyalar
| Dosya | Ne yapıyor | AIMA |
|---|---|---|
| `logic.py` | KB, **TELL/ASK**, eşleştirme, **ileri zincirleme** | Böl. 7–9 |
| `domain.py` | İki aile ağacı, 20 aday kural, etiketli soru üretimi, çelişki kontrolü | – |
| `ga.py` | Genetik algoritma: turnuva seçimi, uniform çaprazlama, bit-flip mutasyon, elitizm | Böl. 4 |
| `agent.py` | Kromozom → KB → ASK → **fitness** | – |
| `experiments.py` | Baz çizgiler, 10 tekrar, ortalama ± %95 GA, ablasyon, grafik | – |
| `demo.py` | Sunum demosu | – |

## Sistem nasıl çalışıyor
```
Eğitim ailesi olguları + etiketli sorular
        │
        ▼
  GA: kromozom [1,0,1,1,0,...]  (20 bit = 20 aday kural)
        │  bit=1 olan kurallar
        ▼
  KB = olgular (TELL) + seçilen kurallar
        │  ileri zincirleme ile tüm sonuçlar çıkarılır
        ▼
  ASK(eğitim soruları) → doğruluk
        │
        ▼
  Fitness = doğruluk − λ·(kural sayısı) − μ·min(1, çelişki/20)      λ=0.005, μ=0.2
        │
        └──► seçilim → çaprazlama → mutasyon → yeni nesil (40 nesil, 30 birey)
```

**Kromozom:** 20 bitlik 0/1 dizisi. i. bit 1 ise i. kural KB'ye girer. Arama uzayı 2²⁰ ≈ 1 milyon kombinasyon. GA bunlardan ortalama yalnızca **562 tanesine** bakarak çözümü buluyor.

**Fitness'taki üç terimin anlamı:**
- *Doğruluk:* Soruların yüzde kaçı doğru cevaplanıyor.
- *λ · kural sayısı:* Gereksiz kuralları atmak için küçük bir ceza (Occam'ın usturası). Bu ceza sayesinde örneğin R10 (Grandparent ⇒ Ancestor) seçilmiyor, çünkü doğru ama R7 ve R8 zaten aynı işi yapıyor.
- *μ · çelişki:* Saçma sonuçlar için ceza. Örnekler: `Sibling(x,x)` (kimse kendinin kardeşi olamaz) ya da erkek birinin `Mother` olması.

**Kapalı dünya varsayımı (CWA):** KB'den çıkarılamayan her şey False kabul ediliyor. Aile verisi tam olduğu için bu varsayım makul. Açık dünyada bu durumun cevabı "bilinmiyor" olurdu.

## Sonuçlar (10 bağımsız çalıştırma; test = hiç görülmemiş aile)
| Yöntem | Eğitim doğ. | Test doğ. | Kural | Yanlış kural | Çelişki |
|---|---|---|---|---|---|
| Boş KB (kural yok) | 0.500 | 0.500 | 0 | 0 | 0 |
| Tüm kurallar açık | 0.703 | 0.750 | 20 | 9 | 63 |
| Elle yazılmış KB (uzman) | 1.000 | 1.000 | 9 | 0 | 0 |
| Rastgele seçim (aynı bütçe) | 0.868 | 0.862 ± 0.029 | 8.8 | 1.8 | 1.2 |
| **GA (bizim yöntem)** | **0.999** | **0.999 ± 0.003** | **9.0** | **0.1** | **0.0** |
| GA cezasız (ablasyon, λ=μ=0) | 1.000 | 1.000 | 10.5 | 0.7 | 2.8 |

**Yorum:**
1. GA, uzmanın elle yazdığı KB ile **aynı 9 kuralı** kendi başına buluyor: 10 çalıştırmanın 9'unda birebir aynı küme çıkıyor.
2. Aynı sayıda deneme yapan rastgele aramadan çok daha iyi. Demek ki işi şans değil, evrim yapıyor.
3. "Hepsini açalım" yaklaşımı tuzak kurallar yüzünden çöküyor ve 63 çelişki üretiyor.
4. **Ablasyon:** Ceza terimi kaldırılınca doğruluk değişmiyor. Ama KB şişiyor (10.5 kural) ve çelişki üreten tuzak kurallar içeri sızıyor. Yani λ ve μ cezaları kuralların **temiz ve yorumlanabilir** kalmasını sağlıyor.
5. Bir çalıştırmada (seed 4) GA, R19 (doğru kuzen kuralı) yerine R20'yi (tuzak) seçti. Sebebi **yerel optimum**: R20'yi kapatıp R19'u açmak için iki bitin aynı anda değişmesi gerekiyor. Tek bit değişince fitness önce düşüyor, o yüzden GA bu geçişi yapamadı.
