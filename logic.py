"""
logic.py - Bilgi tabanı (Knowledge Base), TELL / ASK ve ileri zincirleme
=========================================================================

Bu dosya projenin "klasik yapay zeka" kısmıdır (AIMA Bölüm 7-9).
Genetik algoritma ile hiçbir ilgisi yoktur; sadece mantık motorudur.

Temel kavramlar:
  * Olgu (fact)  : Değişken içermeyen (ground) bir atom.
                   Örnek: ("Parent", "Ahmet", "Mehmet")  ->  Parent(Ahmet, Mehmet)
  * Değişken     : "?" ile başlayan string.  Örnek: "?x", "?y"
  * Kural (rule) : Horn clause.  Gövde (body) atomlarının hepsi doğruysa,
                   baş (head) atomu da doğrudur.
                   Örnek: Parent(?x,?y) ∧ Parent(?y,?z) ⇒ Grandparent(?x,?z)
  * TELL         : KB'ye yeni bir olgu ekler.
  * ASK          : KB'ye soru sorar. Cevap, olgulardan ve kurallardan
                   ÇIKARILABİLİYORSA (entailment) True olur.

Kapalı dünya varsayımı (Closed-World Assumption, CWA):
  Bir şey KB'den çıkarılamıyorsa onu YANLIŞ kabul ediyoruz.
  (Açık dünya varsayımında bunun cevabı "bilinmiyor" olurdu.)
  Aile veritabanımız tam olduğu için CWA burada makul bir varsayım.
"""

import re

# "Eşit değil" için yerleşik (built-in) yüklem adı.
# Kardeş kuralında bir kişinin kendisiyle kardeş olmasını engellemek için lazım.
NEQ = "≠"


def is_var(term):
    """Bir terim değişken mi? Değişkenler '?' ile başlar (?x, ?y ...)."""
    return isinstance(term, str) and term.startswith("?")


def atom_to_str(atom):
    """('Parent', '?x', '?y')  ->  'Parent(?x, ?y)'"""
    pred, *args = atom
    if pred == NEQ:
        return f"{args[0]} ≠ {args[1]}"
    return f"{pred}({', '.join(args)})"


class Rule:
    """
    Bir Horn clause:  body_1 ∧ body_2 ∧ ... ⇒ head

    name    : Kuralın kısa adı (R1, R2, ...)
    correct : SADECE rapor için. Kuralın gerçekten doğru olup olmadığını
              biz insanlar biliyoruz; genetik algoritma bu bilgiyi GÖRMEZ.
              GA hangi kuralın iyi olduğunu yalnızca soruların cevaplarına
              bakarak keşfetmek zorunda.
    """

    def __init__(self, name, head, body, correct=None, note=""):
        """Kuralın adını, başını, gövdesini ve rapor bilgilerini saklar."""
        self.name = name
        self.head = head
        self.body = body
        self.correct = correct
        self.note = note

    def __str__(self):
        """Kuralı okunur biçimde yazar: gövde ⇒ baş."""
        body = " ∧ ".join(atom_to_str(a) for a in self.body)
        return f"{body} ⇒ {atom_to_str(self.head)}"


# Eşleştirme (unification'ın basit hali)
def match(pattern, fact, theta):
    """
    Değişkenli bir atomu (pattern) değişkensiz bir olguyla (fact) eşleştirir.

    theta: şu ana kadarki değişken atamaları, ör. {"?x": "Ahmet"}
    Dönüş: genişletilmiş yeni atama sözlüğü, eşleşme yoksa None.

    Örnek:
        match(("Parent","?x","?y"), ("Parent","Ahmet","Mehmet"), {})
        -> {"?x": "Ahmet", "?y": "Mehmet"}
    """
    if pattern[0] != fact[0] or len(pattern) != len(fact):
        return None
    theta = dict(theta)  # orijinali bozmamak için kopya
    for p, f in zip(pattern[1:], fact[1:]):
        if is_var(p):
            if p in theta and theta[p] != f:   # değişken zaten başka değere bağlı
                return None
            theta[p] = f
        elif p != f:                           # sabitler farklı
            return None
    return theta


def substitute(atom, theta):
    """Atomdaki değişkenleri theta'daki değerlerle değiştirir."""
    return (atom[0],) + tuple(theta.get(t, t) if is_var(t) else t for t in atom[1:])


def satisfy_body(body, facts_by_pred, theta=None):
    """
    Kural gövdesindeki atomların HEPSİNİ aynı anda doğru yapan tüm
    değişken atamalarını üretir (generator). Atomları soldan sağa,
    özyinelemeli (recursive) olarak eşleştirir.
    """
    theta = theta or {}
    if not body:                    # gövde bitti -> geçerli bir atama bulduk
        yield theta
        return
    first, rest = body[0], body[1:]

    if first[0] == NEQ:             # yerleşik "≠" kontrolü
        a, b = substitute(first, theta)[1:]
        if a != b:
            yield from satisfy_body(rest, facts_by_pred, theta)
        return

    # Sadece aynı yüklemdeki olgulara bak (indeksleme = hız)
    for fact in facts_by_pred.get(first[0], ()):
        new_theta = match(first, fact, theta)
        if new_theta is not None:
            yield from satisfy_body(rest, facts_by_pred, new_theta)


def forward_chain(facts, rules, max_iter=50):
    """
    İLERİ ZİNCİRLEME (AIMA Bölüm 9.3, FOL-FC-ASK'in basit hali).

    Fikir: Bilinen olgulardan başla. Her turda tüm kuralları dene;
    gövdesi sağlanan her kuralın başını yeni olgu olarak ekle.
    Hiç yeni olgu eklenmeyince dur (fixpoint / sabit nokta).

    Horn clause + sonlu sayıda kişi olduğu için bu işlem her zaman biter.
    Dönüş: çıkarılabilen TÜM olguların kümesi (closure).
    """
    known = set(facts)
    for _ in range(max_iter):
        by_pred = {}
        for f in known:
            by_pred.setdefault(f[0], []).append(f)

        # Yeni olgular tur bitince eklenir; bir kural aynı turda çıkan sonucu göremez
        new_facts = set()
        for rule in rules:
            for theta in satisfy_body(rule.body, by_pred):
                derived = substitute(rule.head, theta)
                if derived not in known:
                    new_facts.add(derived)

        if not new_facts:           # sabit nokta: yeni bir şey çıkmadı
            break
        known |= new_facts
    return known


# Bilgi tabanlı ajan arayüzü: TELL ve ASK
class KnowledgeBase:
    """
    AIMA'daki KB-AGENT'ın bilgi tabanı.
        kb.tell(("Parent", "Ahmet", "Mehmet"))
        kb.ask(("Grandparent", "Ahmet", "Can"))        -> True / False
        kb.ask(("Grandparent", "Ahmet", "?kim"))       -> [{'?kim': 'Can'}, ...]
    """

    def __init__(self, facts=(), rules=()):
        """Verilen olgular ve kurallarla bir bilgi tabanı kurar."""
        self.facts = set(facts)
        self.rules = list(rules)
        self._closure = None        # önbellek: çıkarım sonucu

    def tell(self, fact):
        """TELL: KB'ye yeni bir olgu (algı / percept) ekle."""
        self.facts.add(fact)
        self._closure = None        # KB değişti, eski çıkarımlar geçersiz

    def tell_rule(self, rule):
        """KB'ye yeni bir kural ekler."""
        self.rules.append(rule)
        self._closure = None

    def closure(self):
        """Tüm çıkarılabilir olgular (gerekirse yeniden hesaplanır)."""
        if self._closure is None:
            self._closure = forward_chain(self.facts, self.rules)
        return self._closure

    def ask(self, query):
        """
        ASK:
          * Değişkensiz sorgu -> True/False (kapalı dünya varsayımı)
          * Değişkenli sorgu  -> sorguyu doğru yapan atamaların listesi
        """
        closure = self.closure()
        if not any(is_var(t) for t in query[1:]):
            return query in closure     # kapalı dünya: çıkarılamayan her şey False
        answers = []
        for fact in closure:
            theta = match(query, fact, {})
            if theta is not None:
                answers.append(theta)
        return sorted(answers, key=lambda d: sorted(d.items()))


def parse_atom(text):
    """
    'Grandparent(Ahmet, Can)'  ->  ('Grandparent', 'Ahmet', 'Can')
    Demo'da klavyeden sorgu yazabilmek için.
    """
    m = re.fullmatch(r"\s*(\w+)\s*\(\s*(.*?)\s*\)\s*", text)
    if not m:
        raise ValueError(f"Anlaşılamadı: {text!r}  (örnek: Grandparent(Ahmet, Can))")
    args = [a.strip() for a in m.group(2).split(",") if a.strip()]
    return (m.group(1),) + tuple(args)
