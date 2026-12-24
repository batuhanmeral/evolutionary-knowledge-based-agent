# Evolutionary Knowledge-Based Agent (EKBA)

## Overview
We do not write the rules of a knowledge-based agent by hand. We provide 20 candidate rules, some correct and some traps. A **genetic algorithm** works out which rules belong in the knowledge base by looking at the agent's answers to a set of questions. We then test the agent on **a family it has never seen**.

## How to run
Python 3.8+ is enough. No extra libraries are required; for the plots you can optionally run `pip install matplotlib`.

```
python demo.py        # live demo from the presentation (about 3 s)
python demo.py -i     # demo, then ask your own questions from the keyboard
python experiments.py # comparative experiment with 10 runs (about 1.5 min) -> results.csv, convergence.png, rule_frequency.png
```

Example inputs in interactive mode:
`Uncle(Arda, Efe)` · `Ancestor(?a, Kaan)` · `tell Parent(Su, Lale)`

## Files
| File | What it does | AIMA |
|---|---|---|
| `logic.py` | KB, **TELL/ASK**, matching, **forward chaining** | Ch. 7-9 |
| `domain.py` | Two family trees, 20 candidate rules, labeled question generation, contradiction check | |
| `ga.py` | Genetic algorithm: tournament selection, uniform crossover, bit-flip mutation, elitism | Ch. 4 |
| `agent.py` | Chromosome → KB → ASK → **fitness** | |
| `experiments.py` | Baselines, 10 runs, mean ± 95% CI, ablation, plots | |
| `demo.py` | Presentation demo | |

## How the system works
```
Training family facts + labeled questions
        │
        ▼
  GA: chromosome [1,0,1,1,0,...]  (20 bits = 20 candidate rules)
        │  rules whose bit is 1
        ▼
  KB = facts (TELL) + selected rules
        │  forward chaining derives all conclusions
        ▼
  ASK(training questions) → accuracy
        │
        ▼
  Fitness = accuracy − λ·(number of rules) − μ·min(1, contradictions/20)      λ=0.005, μ=0.2
        │
        └──► selection → crossover → mutation → new generation (40 generations, 30 individuals)
```

**Chromosome:** A string of 20 bits. If bit i is 1, rule i goes into the KB. The search space has 2²⁰ ≈ 1 million combinations. The GA finds the solution after looking at only **562** of them on average.

**The three terms in the fitness function:**
- *Accuracy:* The percentage of questions answered correctly.
- *λ · number of rules:* A small penalty that removes unnecessary rules (Occam's razor). For example, it keeps R10 (Grandparent ⇒ Ancestor) from being selected: the rule is correct, but R7 and R8 already do the same job.
- *μ · contradictions:* A penalty for absurd conclusions. Examples: `Sibling(x,x)` (nobody can be their own sibling) or a male person being a `Mother`.

**Closed-world assumption (CWA):** Anything that cannot be derived from the KB is treated as False. This is reasonable because the family data is complete. In an open world, the answer would be "unknown".

## Results (10 independent runs; test = a family never seen before)
| Method | Train acc. | Test acc. | Rules | Wrong rules | Contradictions |
|---|---|---|---|---|---|
| Empty KB (no rules) | 0.500 | 0.500 | 0 | 0 | 0 |
| All rules on | 0.703 | 0.750 | 20 | 9 | 63 |
| Handwritten KB (expert) | 1.000 | 1.000 | 9 | 0 | 0 |
| Random search (same budget) | 0.868 | 0.862 ± 0.029 | 8.8 | 1.8 | 1.2 |
| **GA (our method)** | **0.999** | **0.999 ± 0.003** | **9.0** | **0.1** | **0.0** |
| GA without penalties (ablation, λ=μ=0) | 1.000 | 1.000 | 10.5 | 0.7 | 2.8 |

**Discussion:**
1. The GA finds **the same 9 rules** as the expert's handwritten KB on its own: 9 of the 10 runs produce exactly the same set.
2. It does much better than random search with the same number of trials, so the result comes from evolution, not luck.
3. Turning on every rule fails because of the trap rules and produces 63 contradictions.
4. **Ablation:** Removing the penalty terms does not reduce accuracy, but the KB grows (10.5 rules) and trap rules that cause contradictions slip in. The λ and μ penalties keep the rules **clean and interpretable**.
5. In one run (seed 4), the GA chose R20 (a trap) instead of R19 (the correct cousin rule). The cause is a **local optimum**: turning R20 off and R19 on requires two bits to change at once. Changing a single bit lowers fitness first, so the GA could not make the move.
