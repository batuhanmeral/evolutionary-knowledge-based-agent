"""
demo.py - Sunumda gösterilecek canlı demo
==========================================

Çalıştır:
    python demo.py          -> GA çalışır, öğrenilen kurallar ve örnek TELL/ASK gösterilir
    python demo.py -i       -> sonunda klavyeden kendi sorgunuzu yazabilirsiniz
                               (hoca "şunu sor bakalım" derse bunu kullanın)
"""

import sys

from domain import TRAIN_FAMILY, TEST_FAMILY, RULE_LIBRARY, N_RULES, family_facts, make_queries
from agent import build_kb, evaluate_kb, make_fitness, rules_from_chromosome
from ga import GeneticAlgorithm
from logic import NEQ, is_var, parse_atom


def line(title=""):
    print("\n" + "=" * 70)
    if title:
        print(title)
        print("=" * 70)


def check_atom(kb, atom):
    """
    Yazım hatası sessizce False dönmesin diye ilişkiyi ve isimleri kontrol eder.
    Bilinmeyen ilişki veya yanlış kişi sayısı -> ValueError.
    Dönüş: KB'de kayıtlı olmayan isimlerin listesi.
    """
    arity = {a[0]: len(a) - 1 for r in RULE_LIBRARY for a in (r.head, *r.body) if a[0] != NEQ}
    pred, *args = atom
    if pred not in arity:
        raise ValueError(f"Bilinmeyen ilişki: {pred}  (geçerli: {', '.join(sorted(arity))})")
    if len(args) != arity[pred]:
        raise ValueError(f"{pred} için {arity[pred]} isim gerekli, {len(args)} yazıldı (virgül eksik olabilir)")
    known = {name for f in kb.facts for name in f[1:]}
    return [a for a in args if not is_var(a) and a not in known]


def main():
    interactive = "-i" in sys.argv

    # ---- 1) Eğitim verisi -------------------------------------------------
    train_facts = family_facts(TRAIN_FAMILY)
    train_q = make_queries(TRAIN_FAMILY, seed=1)
    line("1) EĞİTİM VERİSİ")
    print(f"Eğitim ailesinde {len(train_facts)} olgu var, örnek:")
    for f in sorted(train_facts)[:5]:
        print("   ", f"{f[0]}({', '.join(f[1:])})")
    print(f"\n{len(train_q)} etiketli eğitim sorusu var, örnek:")
    for q, ans in train_q[:6]:
        print(f"    ASK {q[0]}({', '.join(q[1:])})  ->  beklenen: {ans}")

    # ---- 2) GA ile kural seçimi ------------------------------------------
    line(f"2) GENETİK ALGORİTMA: {N_RULES} aday kuraldan hangileri KB'ye girsin?")
    ga = GeneticAlgorithm(N_RULES, make_fitness(train_facts, train_q), seed=42)
    best, history = ga.run(verbose=True)
    print(f"\nEn iyi kromozom: {best}")
    print(f"Değerlendirilen farklı KB sayısı: {ga.evaluations} (tüm uzay: {2**N_RULES:,})")

    # ---- 3) Öğrenilen kurallar --------------------------------------------
    line("3) ÖĞRENİLEN KURALLAR")
    learned = rules_from_chromosome(best)
    for r in learned:
        print(f"  {r.name:<4} {r}")
    rejected_wrong = [r for r in RULE_LIBRARY if r not in learned and not r.correct]
    print(f"\nGA'nın REDDETTİĞİ yanlış (tuzak) kurallar: {len(rejected_wrong)} adet, örnek:")
    for r in rejected_wrong[:3]:
        print(f"  {r.name:<4} {r}   <- {r.note}")

    # ---- 4) Hiç görülmemiş aile üzerinde test ------------------------------
    line("4) TEST: HİÇ GÖRÜLMEMİŞ AİLE (genelleme)")
    test_facts = family_facts(TEST_FAMILY)
    test_q = make_queries(TEST_FAMILY, seed=2)
    kb = build_kb(test_facts, learned)
    acc, bad, ms = evaluate_kb(kb, test_q)
    print(f"Test doğruluğu: {acc:.3f}  |  çelişki: {bad}  |  {len(test_q)} soru {ms:.1f} ms")

    # ---- 5) Canlı TELL / ASK ---------------------------------------------
    line("5) CANLI TELL / ASK  (test ailesi + öğrenilen kurallar)")
    demo_queries = [
        ("Grandparent", "Hasan", "Oguz"),      # True  (Hasan -> Kemal -> Oguz)
        ("Grandparent", "Hasan", "Efe"),       # False (büyük dede, büyükbaba değil)
        ("Ancestor", "Hasan", "Efe"),          # True  (özyinelemeli kural lazım)
        ("Aunt", "Selin", "Oguz"),             # True  (babasının kız kardeşi)
        ("Cousin", "Naz", "Irem"),             # True
        ("Sibling", "Oguz", "Oguz"),           # False (kimse kendisinin kardeşi değil)
    ]
    for q in demo_queries:
        print(f"  ASK {q[0]}({', '.join(q[1:])})  ->  {kb.ask(q)}")

    print("\n  ASK Grandparent(Hasan, ?kim)  ->",
          [d["?kim"] for d in kb.ask(("Grandparent", "Hasan", "?kim"))])

    print("\n  Yeni bir bebek doğdu! TELL Parent(Arda, Ada), TELL Female(Ada)")
    kb.tell(("Parent", "Arda", "Ada"))
    kb.tell(("Female", "Ada"))
    for q in [("Cousin", "Ada", "Efe"), ("Aunt", "Irem", "Ada"), ("Ancestor", "Hasan", "Ada")]:
        print(f"  ASK {q[0]}({', '.join(q[1:])})  ->  {kb.ask(q)}")
    print("  (Ada hakkında hiçbir soru eğitimde yoktu; kurallar genel olduğu için çalışıyor.)")

    # ---- 6) İnteraktif mod -------------------------------------------------
    if interactive:
        line("İNTERAKTİF MOD  (çıkmak için boş satır)")
        print("Örnek: Uncle(Arda, Efe)   |   Ancestor(?a, Kaan)   |   tell Parent(Su, Lale)")
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text:
                break
            try:
                if text.lower().startswith("tell "):
                    fact = parse_atom(text[5:])
                    # Olgular değişkensizdir; ?x kişi adı gibi eklenirse sonraki cevaplar bozulur
                    if any(is_var(t) for t in fact[1:]):
                        raise ValueError("TELL değişken kabul etmez, isim yazın  (örnek: tell Parent(Su, Lale))")
                    new = check_atom(kb, fact)
                    kb.tell(fact)
                    print("   eklendi." + (f"  (yeni kişi: {', '.join(new)})" if new else ""))
                else:
                    query = parse_atom(text)
                    unknown = check_atom(kb, query)
                    if unknown:
                        print(f"   uyarı: {', '.join(unknown)} kayıtlı değil "
                              "(büyük/küçük harf ve Türkçe karakter önemli)")
                    print("  ", kb.ask(query))
            except ValueError as e:
                print("  ", e)


if __name__ == "__main__":
    # Windows konsolunda ⇒ ∧ ≠ gibi karakterler bozulmasın diye
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    main()
