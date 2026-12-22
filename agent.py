"""
agent.py - Evrimsel Bilgi Tabanlı Ajan (mantık + GA'nın birleştiği yer)
=======================================================================

Akış (dokümandaki şemanın aynısı):

  Eğitim soruları + olgular → GA → Aday KB → ASK → Fitness → Evrim

  1. Kromozom hangi kuralların açık olduğunu söyler.
  2. Bu kurallar + eğitim ailesinin olguları ile bir KB kurulur (TELL).
  3. KB'ye eğitim soruları sorulur (ASK), cevaplar beklenenle karşılaştırılır.
  4. Fitness = doğruluk − λ·(kural sayısı) − μ·min(1, çelişki/20)
"""

import time
from logic import KnowledgeBase
from domain import RULE_LIBRARY, count_inconsistencies

# Ceza katsayıları
LAMBDA = 0.005   # her aktif kural için küçük ceza -> gereksiz kuralları atar (Occam's razor)
MU = 0.2         # çelişki cezası (en fazla 0.2)


def rules_from_chromosome(chrom):
    """[1,0,1,...] -> seçilen Rule nesnelerinin listesi"""
    return [rule for bit, rule in zip(chrom, RULE_LIBRARY) if bit == 1]


def build_kb(facts, rules):
    """Olguları TELL ile tek tek ekleyerek bir KB oluşturur."""
    kb = KnowledgeBase(rules=rules)
    for f in facts:
        kb.tell(f)
    return kb


def evaluate_kb(kb, queries):
    """
    KB'ye tüm soruları ASK ile sorar.
    Dönüş: (doğruluk, çelişki sayısı, çıkarım süresi ms)
    """
    # Süre çıkarımı da içerir: ilk ASK ileri zincirlemeyi başlatır, kalanlar hazır sonucu kullanır
    t0 = time.perf_counter()
    correct = sum(1 for q, expected in queries if kb.ask(q) == expected)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    accuracy = correct / len(queries)
    inconsistencies = count_inconsistencies(kb.closure())
    return accuracy, inconsistencies, elapsed_ms


def make_fitness(train_facts, train_queries, lam=LAMBDA, mu=MU):
    """
    GA'ya verilecek fitness fonksiyonunu üretir (closure).
    Fitness(KB) = doğruluk − λ·(aktif kural sayısı) − μ·min(1, çelişki/20)
    """
    def fitness(chrom):
        """Kromozomdan KB kurar, eğitim sorularını sorar ve cezalı puanı döndürür."""
        kb = build_kb(train_facts, rules_from_chromosome(chrom))
        acc, bad, _ = evaluate_kb(kb, train_queries)
        return acc - lam * sum(chrom) - mu * min(1.0, bad / 20)
    return fitness
