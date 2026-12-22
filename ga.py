"""
ga.py - Genetik Algoritma (AIMA Bölüm 4.1.4)
=============================================

Bu dosya probleme özgü HİÇBİR şey bilmez. Sadece 0/1 dizileri
(kromozomlar) üzerinde çalışır ve bir fitness fonksiyonunu maksimize eder.

Bizim projemizde:
  kromozom  = [1, 0, 1, 1, 0, ...]   (uzunluk = aday kural sayısı = 20)
  bit i = 1 -> i. kural bilgi tabanına DAHİL
  bit i = 0 -> i. kural bilgi tabanında YOK

GA döngüsü (her nesil / generation):
  1. Seçilim  (selection) : turnuva seçimi - rastgele k birey, en iyisi ebeveyn
  2. Çaprazlama (crossover): iki ebeveynin bitleri karıştırılır (uniform)
  3. Mutasyon (mutation)  : her bit küçük bir olasılıkla tersine çevrilir
  4. Elitizm              : en iyi bireyler değişmeden bir sonraki nesle geçer
"""

import random


class GeneticAlgorithm:
    """0/1 dizileri üzerinde çalışan, verilen fitness fonksiyonunu maksimize eden GA."""

    def __init__(self, n_bits, fitness_fn, pop_size=30, generations=40,
                 crossover_rate=0.9, mutation_rate=None, tournament_k=3,
                 elitism=2, seed=0):
        """GA parametrelerini ve rastgele sayı üretecini hazırlar."""
        self.n_bits = n_bits
        self.fitness_fn = fitness_fn
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        # Varsayılan mutasyon oranı 1/n: kromozom başına ortalama 1 bit değişir
        self.mutation_rate = mutation_rate if mutation_rate is not None else 1.0 / n_bits
        self.tournament_k = tournament_k
        self.elitism = elitism
        self.rng = random.Random(seed)      # tekrarlanabilirlik için sabit seed
        self.cache = {}                      # aynı kromozomu tekrar hesaplamamak için
        self.evaluations = 0                 # kaç farklı KB değerlendirildi

    # fitness (önbellekli)
    def fitness(self, chrom):
        """Kromozomun puanını verir; daha önce hesaplandıysa önbellekten okur."""
        key = tuple(chrom)
        if key not in self.cache:
            self.cache[key] = self.fitness_fn(chrom)
            self.evaluations += 1
        return self.cache[key]

    # GA operatörleri
    def random_chromosome(self):
        """Başlangıç popülasyonu için rastgele bir 0/1 dizisi üretir."""
        return [self.rng.randint(0, 1) for _ in range(self.n_bits)]

    def tournament(self, population):
        """Rastgele k birey seç, en yüksek fitness'lı olanı döndür."""
        contestants = self.rng.sample(population, self.tournament_k)
        return max(contestants, key=self.fitness)

    def crossover(self, a, b):
        """Uniform çaprazlama: her bit için yazı-tura at, hangi ebeveynden geleceğine karar ver."""
        if self.rng.random() > self.crossover_rate:
            return a[:], b[:]
        c1, c2 = [], []
        for x, y in zip(a, b):
            if self.rng.random() < 0.5:
                c1.append(x); c2.append(y)
            else:
                c1.append(y); c2.append(x)
        return c1, c2

    def mutate(self, chrom):
        """Bit-flip mutasyonu: her bit mutation_rate olasılıkla 0<->1."""
        return [1 - g if self.rng.random() < self.mutation_rate else g for g in chrom]

    # ana döngü
    def run(self, verbose=False):
        """GA'yı çalıştırır; en iyi kromozomu ve her nesildeki en iyi fitness'ı döndürür."""
        population = [self.random_chromosome() for _ in range(self.pop_size)]
        history = []                                  # her nesildeki en iyi fitness

        for gen in range(self.generations + 1):
            population.sort(key=self.fitness, reverse=True)
            best = population[0]
            history.append(self.fitness(best))
            # Ekranı doldurmamak için sadece iyileşme olduğunda ve son nesilde yaz
            improved = len(history) == 1 or history[-1] != history[-2]
            if verbose and (improved or gen == self.generations):
                print(f"  nesil {gen:2d}  en iyi fitness = {history[-1]:.4f}  "
                      f"aktif kural = {sum(best)}")
            if gen == self.generations:
                break

            # Elitizm: en iyi bireyler aynen kalır
            next_pop = [c[:] for c in population[:self.elitism]]
            # Geri kalanı seçilim + çaprazlama + mutasyon ile üret
            while len(next_pop) < self.pop_size:
                p1, p2 = self.tournament(population), self.tournament(population)
                c1, c2 = self.crossover(p1, p2)
                next_pop.append(self.mutate(c1))
                if len(next_pop) < self.pop_size:
                    next_pop.append(self.mutate(c2))
            population = next_pop

        return best, history
