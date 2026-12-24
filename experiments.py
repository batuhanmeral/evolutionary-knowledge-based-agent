"""
experiments.py - Karşılaştırmalı deneyler
==========================================

Çalıştır:  python experiments.py

Karşılaştırılan yöntemler (dokümanın istediği baz çizgiler):
  1. Boş KB          : hiç kural yok, sadece olgular (alt sınır)
  2. Tüm kurallar    : kütüphanedeki 20 kuralın hepsi açık ("hepsini koy gitsin")
  3. Elle yazılmış KB: uzmanın yazdığı doğru kurallar (geleneksel ajan)
  4. Rastgele seçim  : GA ile AYNI sayıda KB değerlendir, en iyisini al
  5. GA              : bizim yöntemimiz
  6. GA (cezasız)    : ABLASYON — λ = μ = 0. Ceza terimi ne işe yarıyor?

Her stokastik yöntem 10 farklı seed ile çalıştırılır.
Eğitim: TRAIN_FAMILY  |  Test: TEST_FAMILY (hiç görülmemiş kişiler)
"""

import csv
import sys
import random
import statistics
import time

from domain import (TRAIN_FAMILY, TEST_FAMILY, RULE_LIBRARY, MANUAL_RULES,
                    N_RULES, family_facts, make_queries)
from agent import build_kb, evaluate_kb, make_fitness, rules_from_chromosome
from ga import GeneticAlgorithm

N_RUNS = 10
T_95 = 2.262   # t-dağılımı, serbestlik derecesi 9, %95 güven aralığı için

TRAIN_FACTS = family_facts(TRAIN_FAMILY)
TEST_FACTS = family_facts(TEST_FAMILY)
TRAIN_Q = make_queries(TRAIN_FAMILY, seed=1)
TEST_Q = make_queries(TEST_FAMILY, seed=2)


def test_rules(rules):
    """Bir kural kümesini eğitim ve test ailelerinde değerlendir."""
    acc_tr, _, _ = evaluate_kb(build_kb(TRAIN_FACTS, rules), TRAIN_Q)
    acc_te, bad, ms = evaluate_kb(build_kb(TEST_FACTS, rules), TEST_Q)
    n_wrong = sum(1 for r in rules if not r.correct)
    return {"train_acc": acc_tr, "test_acc": acc_te, "n_rules": len(rules),
            "wrong_rules": n_wrong, "inconsistencies": bad, "infer_ms": ms}


def run_ga(seed, lam=None, mu=None):
    """GA'yı bir seed ile eğitim ailesinde çalıştırır, bulduğu kuralları test ailesinde ölçer."""
    kwargs = {}
    if lam is not None:
        kwargs = {"lam": lam, "mu": mu}
    ga = GeneticAlgorithm(N_RULES, make_fitness(TRAIN_FACTS, TRAIN_Q, **kwargs), seed=seed)
    t0 = time.perf_counter()
    best, history = ga.run()
    train_s = time.perf_counter() - t0
    res = test_rules(rules_from_chromosome(best))
    res.update(train_s=train_s, evals=ga.evaluations)
    return res, history, best, ga.evaluations


def run_random(seed, budget):
    """Rastgele arama: GA ile aynı sayıda kromozom dene, fitness'ı en yüksek olanı seç."""
    rng = random.Random(1000 + seed)
    fit = make_fitness(TRAIN_FACTS, TRAIN_Q)
    t0 = time.perf_counter()
    best, best_f = None, float("-inf")
    for _ in range(budget):
        c = [rng.randint(0, 1) for _ in range(N_RULES)]
        f = fit(c)
        if f > best_f:
            best, best_f = c, f
    train_s = time.perf_counter() - t0
    res = test_rules(rules_from_chromosome(best))
    res.update(train_s=train_s, evals=budget)
    return res


def summarize(name, runs):
    """Ortalama ± std ve %95 güven aralığı."""
    row = {"method": name}
    for key in ["train_acc", "test_acc", "n_rules", "wrong_rules", "inconsistencies",
                "infer_ms", "train_s", "evals"]:
        vals = [r.get(key, 0) for r in runs]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        ci = T_95 * sd / len(vals) ** 0.5 if len(vals) > 1 else 0.0
        row[key] = mean
        row[key + "_sd"] = sd
        row[key + "_ci95"] = ci
    return row


def rule_counts(chromosomes):
    """Her kuralın kaç çalıştırmada seçildiğini sayar."""
    return [sum(c[i] for c in chromosomes) for i in range(N_RULES)]


def report_local_optima(found):
    """Uzman kümesini bulamayan çalıştırmalarda tek bit değişiminin fitness'a etkisini yazar."""
    fit = make_fitness(TRAIN_FACTS, TRAIN_Q)
    expert = [int(r in MANUAL_RULES) for r in RULE_LIBRARY]
    for seed, c in enumerate(found):
        if c == expert:
            continue
        # Komşu: tek biti ters çevrilmiş kromozom. Hiçbiri daha iyi değilse yerel optimumdayız.
        flipped = [fit(c[:i] + [1 - c[i]] + c[i + 1:]) for i in range(N_RULES)]
        print(f"\nSeed {seed} uzman kümesini bulamadı: fitness = {fit(c):.3f}, "
              f"tek bit değişince en iyi = {max(flipped):.3f}, uzman kümesi = {fit(expert):.3f}")
        for i, rule in enumerate(RULE_LIBRARY):
            if c[i] != expert[i]:
                action = "çıkarılırsa" if c[i] else "eklenirse"
                print(f"  yalnızca {rule.name} {action}: {flipped[i]:.3f}")


def plot_rule_frequency(plt, with_penalty, without_penalty):
    """Kuralların seçilme sıklığını cezalı ve cezasız GA için çizer (rule_frequency.png)."""
    needed = {r.name for r in MANUAL_RULES}
    fig, ax = plt.subplots(figsize=(8, 6.25))
    series = [(with_penalty, -0.2, "#2a78d6", "GA (λ = 0.005, μ = 0.2)"),
              (without_penalty, 0.2, "#eb6834", "GA, cezasız (λ = μ = 0)")]
    for counts, offset, color, label in series:
        ax.barh([i + offset for i in range(N_RULES)], counts, height=0.36, color=color, label=label)
        for i, n in enumerate(counts):
            if with_penalty[i] != without_penalty[i]:    # sadece farklı olan kurallara sayı yaz
                ax.text(n + 0.12, i + offset, str(n), va="center", fontsize=9)
    names = [f"{r.name} {r.head[0]}" + (" (tuzak)" if not r.correct else
                                        "" if r.name in needed else " (gereksiz)")
             for r in RULE_LIBRARY]
    ax.set_yticks(range(N_RULES), names)
    for tick, rule in zip(ax.get_yticklabels(), RULE_LIBRARY):
        tick.set_style("normal" if rule.correct else "italic")
    ax.invert_yaxis()
    ax.set_xlim(0, N_RUNS + 0.9)
    ax.set_xlabel(f"Seçildiği çalıştırma sayısı ({N_RUNS} çalıştırma üzerinden)")
    ax.set_title("Kuralların seçilme sıklığı: cezalı ve cezasız GA")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="lower center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig("rule_frequency.png", dpi=150)
    plt.close(fig)


def main():
    """Tüm yöntemleri çalıştırır; tabloyu, results.csv dosyasını ve grafikleri üretir."""
    print(f"Eğitim sorusu: {len(TRAIN_Q)}  |  Test sorusu: {len(TEST_Q)}  |  "
          f"Aday kural: {N_RULES}  |  Arama uzayı: 2^{N_RULES} = {2**N_RULES:,}\n")

    rows = []
    rows.append(summarize("Bos KB (kural yok)", [test_rules([])]))
    rows.append(summarize("Tum kurallar acik", [test_rules(RULE_LIBRARY)]))
    rows.append(summarize("Elle yazilmis KB", [test_rules(MANUAL_RULES)]))

    ga_runs, ga_hist, budgets, found = [], [], [], []
    for s in range(N_RUNS):
        res, hist, best, evals = run_ga(seed=s)
        ga_runs.append(res); ga_hist.append(hist); budgets.append(evals); found.append(best)
        print(f"  GA seed {s}: test doğruluk = {res['test_acc']:.3f}, "
              f"kural = {res['n_rules']}, yanlış kural = {res['wrong_rules']}")

    # Adil karşılaştırma: rastgele arama, aynı numaralı GA çalıştırması kadar KB dener
    rand_runs = [run_random(s, budgets[s]) for s in range(N_RUNS)]
    noreg = [run_ga(seed=s, lam=0.0, mu=0.0) for s in range(N_RUNS)]
    noreg_runs = [r[0] for r in noreg]
    noreg_found = [r[2] for r in noreg]

    rows.append(summarize("Rastgele secim", rand_runs))
    rows.append(summarize("GA (bizim yontem)", ga_runs))
    rows.append(summarize("GA cezasiz (ablasyon)", noreg_runs))

    # Tablo
    print("\n" + "=" * 92)
    print(f"{'Yöntem':<24}{'Eğitim doğ.':>12}{'Test doğ. (±%95 GA)':>22}"
          f"{'Kural':>8}{'Yanlış':>8}{'Çelişki':>9}{'ASK ms':>9}")
    print("-" * 92)
    for r in rows:
        ci = f" ±{r['test_acc_ci95']:.3f}" if r["test_acc_ci95"] else ""
        print(f"{r['method']:<24}{r['train_acc']:>12.3f}{r['test_acc']:>15.3f}{ci:<7}"
              f"{r['n_rules']:>8.1f}{r['wrong_rules']:>8.1f}{r['inconsistencies']:>9.1f}"
              f"{r['infer_ms']:>9.2f}")
    print("=" * 92)
    print(f"GA ortalama değerlendirme sayısı: {statistics.mean(budgets):.0f} "
          f"(tüm uzay {2**N_RULES:,}) | ortalama eğitim süresi: "
          f"{statistics.mean(r['train_s'] for r in ga_runs):.2f} sn")

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("Sonuçlar results.csv dosyasına yazıldı.")

    # Hangi kurallar ne sıklıkla seçildi?
    freq, noreg_freq = rule_counts(found), rule_counts(noreg_found)
    print(f"\nHer kuralın {N_RUNS} çalıştırmada seçilme sıklığı (GA | cezasız GA):")
    for rule, n, n_noreg in zip(RULE_LIBRARY, freq, noreg_freq):
        tag = "doğru" if rule.correct else "YANLIŞ"
        print(f"  {rule.name:<4} {n:>2} | {n_noreg:>2}  [{tag:6}]  {rule}")

    # Elitizm sayesinde fitness düşmez; son değerin ilk görüldüğü nesil yakınsama neslidir
    best_gen = [h.index(h[-1]) for h in ga_hist]
    print(f"\nEn iyi değere ulaşılan nesil: en erken {min(best_gen)}, en geç {max(best_gen)}, "
          f"ortalama {statistics.mean(best_gen):.1f}")
    print(f"Test ailesinde toplam olgu (closure): "
          f"elle yazılmış KB {len(build_kb(TEST_FACTS, MANUAL_RULES).closure())}, "
          f"tüm kurallar açık {len(build_kb(TEST_FACTS, RULE_LIBRARY).closure())}")
    report_local_optima(found)

    # Grafikler (matplotlib varsa)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        gens = range(len(ga_hist[0]))
        mean = [statistics.mean(h[g] for h in ga_hist) for g in gens]
        lo = [min(h[g] for h in ga_hist) for g in gens]
        hi = [max(h[g] for h in ga_hist) for g in gens]
        plt.figure(figsize=(7, 4))
        plt.fill_between(gens, lo, hi, alpha=0.25, label="min–max (10 çalıştırma)")
        plt.plot(gens, mean, linewidth=2, label="ortalama en iyi fitness")
        plt.xlabel("Nesil"); plt.ylabel("Fitness"); plt.title("GA yakınsaması")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig("convergence.png", dpi=150)
        plot_rule_frequency(plt, freq, noreg_freq)
        print("\nGrafikler convergence.png ve rule_frequency.png dosyalarına kaydedildi.")
    except ImportError:
        print("(matplotlib kurulu değil, grafik atlandı: pip install matplotlib)")


if __name__ == "__main__":
    # Windows konsolunda ⇒ ∧ ≠ gibi karakterler bozulmasın diye
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    main()
