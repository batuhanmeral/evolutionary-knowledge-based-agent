# Evolutionary Knowledge-Based Agent (EKBA)

Bilgi tabanlı bir ajanın kurallarını genetik algoritma ile seçen proje. EFC413 Yapay Zeka ve Uzman Sistemler dersi, Proje 1.

Ajan aile ilişkileri üzerinde çalışır. Ebeveyn ve cinsiyet bilgisi verilir; anne, baba, kardeş, büyük ebeveyn, ata, hala/teyze, amca/dayı ve kuzen ilişkilerini kurallarla çıkarır. Kurallar 20 adaylık bir listeden seçilir: bazıları doğru, bazıları gereksiz, bazıları yanlıştır. Genetik algoritma hangilerinin kullanılacağını etiketli sorulara, kural sayısına ve çelişkilere bakarak belirler. Sonuç, eğitimde hiç görülmeyen ikinci bir ailede ölçülür.

## Kurulum

Python 3 yeterlidir. Yalnızca grafikler için `matplotlib` gerekir, bu sürümü Python 3.11 veya üstünü ister. Sanal ortama kurmak için:

```
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install matplotlib==3.11.2
```

Kurulu değilse demo ve deneyler yine çalışır, yalnızca grafikler atlanır.

## Çalıştırma

```
python demo.py          # canlı demo, birkaç saniye sürer
python demo.py -i       # demo, ardından klavyeden soru sorma
python experiments.py   # 10 tekrarlı karşılaştırma, birkaç dakika sürer
```

`-i` modunda örnek girdiler:

```
Uncle(Arda, Efe)
Ancestor(?a, Kaan)
tell Parent(Su, Lale)
```

İlişki ve kişi adlarında büyük/küçük harf önemlidir.

`experiments.py` şu dosyaları yeniden yazar:

- `results.csv`: yöntemlerin ortalama, standart sapma ve %95 güven aralığı değerleri
- `convergence.png`: nesillere göre en iyi fitness
- `rule_frequency.png`: her kuralın cezalı ve cezasız GA'da seçilme sıklığı

Seed'ler sabittir. Süreler dışındaki sonuçlar her çalıştırmada aynıdır.

## Sonuçlar

| Yöntem | Test doğruluğu | Kural | Yanlış kural | Çelişki |
|---|---|---|---|---|
| Kuralsız | 0.500 | 0 | 0 | 0 |
| Tüm kurallar açık | 0.750 | 20 | 9 | 63 |
| Elle yazılmış | 1.000 | 9 | 0 | 0 |
| Rastgele arama | 0.862 ± 0.029 | 8.8 | 1.8 | 1.2 |
| Genetik algoritma | 0.999 ± 0.003 | 9.0 | 0.1 | 0.0 |
| Genetik algoritma, cezasız | 1.000 | 10.5 | 0.7 | 2.8 |

Son üç satır 10 çalıştırmanın ortalamasıdır, ± %95 güven aralığıdır.

En iyi fitness ilk nesillerde hızla yükselir ve en geç 18. nesilde sabitlenir:

![Nesillere göre en iyi fitness, 10 çalıştırmanın ortalaması ve aralığı](convergence.png)
