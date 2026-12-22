"""
domain.py - Problem alanı: aile ilişkileri
==========================================

Burada üç şey tanımlıyoruz:
  1. İki AYRI aile ağacı:
       - EĞİTİM ailesi (GA sadece bunu görür)
       - TEST ailesi   (hiç görülmemiş kişiler -> genelleme testi)
     Böylece ajan cevapları EZBERLEYEMEZ; genel kural öğrenmek zorunda.
  2. Aday kural kütüphanesi (20 kural): bazıları doğru, bazıları yanlış
     (tuzak / distractor), bazıları doğru ama gereksiz (redundant).
  3. Etiketli eğitim/test soruları (ASK sorgusu + beklenen cevap).
"""

import random
from logic import Rule, NEQ, forward_chain

# ---------------------------------------------------------------------------
# 1) Aile ağaçları:  (ebeveyn, çocuk) çiftleri + cinsiyetler
# ---------------------------------------------------------------------------
TRAIN_FAMILY = {
    "parents": [
        ("Ahmet", "Mehmet"), ("Ayse", "Mehmet"),
        ("Ahmet", "Zeynep"), ("Ayse", "Zeynep"),
        ("Ahmet", "Elif"),   ("Ayse", "Elif"),
        ("Mehmet", "Can"),   ("Fatma", "Can"),
        ("Mehmet", "Deniz"), ("Fatma", "Deniz"),
        ("Zeynep", "Ece"),   ("Ali", "Ece"),
        ("Zeynep", "Burak"), ("Ali", "Burak"),
        ("Can", "Mert"),                       # 4. kuşak: Ancestor için özyineleme şart
    ],
    "male":   ["Ahmet", "Mehmet", "Ali", "Can", "Burak", "Mert"],
    "female": ["Ayse", "Zeynep", "Elif", "Fatma", "Deniz", "Ece"],
}

TEST_FAMILY = {
    "parents": [
        ("Hasan", "Kemal"), ("Emine", "Kemal"),
        ("Hasan", "Selin"), ("Emine", "Selin"),
        ("Kemal", "Oguz"),  ("Derya", "Oguz"),
        ("Kemal", "Irem"),  ("Derya", "Irem"),
        ("Kemal", "Arda"),  ("Derya", "Arda"),
        ("Selin", "Naz"),   ("Tolga", "Naz"),
        ("Oguz", "Efe"),    ("Gul", "Efe"),
        ("Irem", "Su"),
        ("Naz", "Kaan"),
    ],
    "male":   ["Hasan", "Kemal", "Tolga", "Oguz", "Arda", "Efe", "Kaan"],
    "female": ["Emine", "Selin", "Derya", "Irem", "Naz", "Gul", "Su"],
}


def family_facts(family):
    """Aile sözlüğünü KB olgularına çevirir: Parent(x,y), Male(x), Female(x)."""
    facts = {("Parent", p, c) for p, c in family["parents"]}
    facts |= {("Male", m) for m in family["male"]}
    facts |= {("Female", f) for f in family["female"]}
    return facts


def people(family):
    return sorted(set(family["male"]) | set(family["female"]))


# ---------------------------------------------------------------------------
# 2) Aday kural kütüphanesi
#    Kromozomdaki i. bit = 1  ->  RULE_LIBRARY[i] KB'ye dahil edilir.
#    correct alanı sadece raporlama içindir; GA bunu kullanmaz!
# ---------------------------------------------------------------------------
P = "Parent"
RULE_LIBRARY = [
    # --- Grandparent ---
    Rule("R1",  ("Grandparent", "?x", "?z"), [(P, "?x", "?y"), (P, "?y", "?z")], True),
    Rule("R2",  ("Grandparent", "?y", "?z"), [(P, "?x", "?y"), (P, "?x", "?z")], False,
         "tuzak: kardeşleri büyükanne/büyükbaba yapar"),
    # --- Sibling ---
    Rule("R3",  ("Sibling", "?y", "?z"), [(P, "?x", "?y"), (P, "?x", "?z"), (NEQ, "?y", "?z")], True),
    Rule("R4",  ("Sibling", "?y", "?z"), [(P, "?x", "?y"), (P, "?x", "?z")], False,
         "tuzak: ≠ yok, herkes kendisinin kardeşi olur"),
    Rule("R5",  ("Sibling", "?x", "?z"), [(P, "?x", "?y"), (P, "?z", "?y")], False,
         "tuzak: eşleri kardeş yapar"),
    Rule("R6",  ("Sibling", "?y", "?x"), [("Sibling", "?x", "?y")], True,
         "doğru ama gereksiz (R3 zaten simetrik)"),
    # --- Ancestor (özyinelemeli tanım: iki kural birlikte gerekli) ---
    Rule("R7",  ("Ancestor", "?x", "?y"), [(P, "?x", "?y")], True),
    Rule("R8",  ("Ancestor", "?x", "?z"), [("Ancestor", "?x", "?y"), (P, "?y", "?z")], True),
    Rule("R9",  ("Ancestor", "?x", "?y"), [(P, "?y", "?x")], False,
         "tuzak: yön ters (çocuğu ata yapar)"),
    Rule("R10", ("Ancestor", "?x", "?y"), [("Grandparent", "?x", "?y")], True,
         "doğru ama gereksiz (R7+R8 zaten kapsar)"),
    # --- Mother / Father ---
    Rule("R11", ("Mother", "?x", "?y"), [(P, "?x", "?y"), ("Female", "?x")], True),
    Rule("R12", ("Mother", "?x", "?y"), [(P, "?x", "?y")], False,
         "tuzak: babaları da anne yapar"),
    Rule("R13", ("Father", "?x", "?y"), [(P, "?x", "?y"), ("Male", "?x")], True),
    Rule("R14", ("Father", "?x", "?y"), [(P, "?x", "?y"), ("Female", "?y")], False,
         "tuzak: cinsiyeti yanlış kişiye bakıyor"),
    # --- Aunt / Uncle ---
    Rule("R15", ("Aunt", "?x", "?z"), [("Sibling", "?x", "?y"), (P, "?y", "?z"), ("Female", "?x")], True),
    Rule("R16", ("Aunt", "?x", "?z"), [("Sibling", "?x", "?y"), (P, "?y", "?z")], False,
         "tuzak: amcaları da teyze/hala yapar"),
    Rule("R17", ("Uncle", "?x", "?z"), [("Sibling", "?x", "?y"), (P, "?y", "?z"), ("Male", "?x")], True),
    Rule("R18", ("Uncle", "?x", "?z"), [(P, "?x", "?z"), ("Male", "?x")], False,
         "tuzak: babayı amca yapar"),
    # --- Cousin ---
    Rule("R19", ("Cousin", "?x", "?y"), [(P, "?a", "?x"), (P, "?b", "?y"), ("Sibling", "?a", "?b")], True),
    Rule("R20", ("Cousin", "?x", "?y"), [("Grandparent", "?g", "?x"), ("Grandparent", "?g", "?y"),
                                          (NEQ, "?x", "?y")], False,
         "tuzak: kardeşleri de kuzen sayar"),
]

N_RULES = len(RULE_LIBRARY)

# "Gerçek dünya": soruların doğru cevaplarını üreten minimal doğru kurallar.
# (Gerçek bir projede bu etiketler bir öğretmenden / veri setinden gelir.)
ORACLE_RULES = [r for r in RULE_LIBRARY if r.name in
                {"R1", "R3", "R7", "R8", "R11", "R13", "R15", "R17", "R19"}]

# Elle yazılmış "geleneksel" KB = uzman bilgisi (karşılaştırma için baz çizgi)
MANUAL_RULES = ORACLE_RULES

TARGET_PREDICATES = ["Grandparent", "Sibling", "Ancestor", "Mother",
                     "Father", "Aunt", "Uncle", "Cousin"]

# ---------------------------------------------------------------------------
# Tutarlılık kısıtları (integrity constraints)
# Bunları ihlal eden çıkarımlar "çelişki" sayılır ve fitness'tan düşülür.
# ---------------------------------------------------------------------------
IRREFLEXIVE = {"Sibling", "Ancestor", "Grandparent", "Cousin", "Mother", "Father"}


def count_inconsistencies(closure):
    """
    Saçma sonuçları sayar:
      * Kimse kendisinin kardeşi/atası/kuzeni olamaz:  Sibling(x, x)
      * Erkek biri anne, kadın biri baba olamaz
      * Erkek biri teyze/hala, kadın biri amca/dayı olamaz
    """
    male = {f[1] for f in closure if f[0] == "Male"}
    female = {f[1] for f in closure if f[0] == "Female"}
    bad = 0
    for f in closure:
        if f[0] in IRREFLEXIVE and len(f) == 3 and f[1] == f[2]:
            bad += 1
        elif f[0] in ("Mother", "Aunt") and f[1] in male:
            bad += 1
        elif f[0] in ("Father", "Uncle") and f[1] in female:
            bad += 1
    return bad


# ---------------------------------------------------------------------------
# 3) Etiketli soru üretimi
# ---------------------------------------------------------------------------
def make_queries(family, seed=0, neg_ratio=1.0):
    """
    Her hedef yüklem için:
      * Tüm DOĞRU sorgular (pozitif örnekler)
      * Aynı sayıda YANLIŞ sorgu (negatif örnekler). Negatiflerin yarısı
        "zor negatif": yanlış kuralların üreteceği ama aslında yanlış olan
        cevaplar (ör. Mother(Ahmet, Mehmet)). Böylece tuzak kurallar cezalandırılır.
    Dönüş: [(sorgu_atomu, beklenen_cevap), ...]
    """
    rng = random.Random(seed)
    facts = family_facts(family)
    truth = forward_chain(facts, ORACLE_RULES)                 # gerçek cevaplar
    everything = forward_chain(facts, RULE_LIBRARY)            # tüm kurallar açık
    ppl = people(family)

    queries = []
    for pred in TARGET_PREDICATES:
        pos = sorted(f for f in truth if f[0] == pred)
        hard_neg = sorted(f for f in everything if f[0] == pred and f not in truth)
        all_pairs = [(pred, a, b) for a in ppl for b in ppl]
        easy_neg = [q for q in all_pairs if q not in truth]

        n_neg = int(len(pos) * neg_ratio)
        n_hard = min(len(hard_neg), n_neg // 2)
        negs = rng.sample(hard_neg, n_hard)
        negs += rng.sample([q for q in easy_neg if q not in negs], n_neg - n_hard)

        queries += [(q, True) for q in pos] + [(q, False) for q in negs]
    rng.shuffle(queries)
    return queries
