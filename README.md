# Evolutionary Knowledge-Based Agent

Instead of following handwritten rules, this agent learns the rules of family relations by itself. It gets 20 candidate rules, some correct and some traps, and a genetic algorithm finds the ones that belong in its knowledge base. The agent is then tested on a family it has never seen.

![Best fitness over 40 generations, average and range of 10 runs](convergence.png)

## Features

- Learns 9 correct rules, such as grandparent, aunt and cousin, from 158 example questions.
- Answers new questions by logical inference, so it also works for people it was not trained on.
- Accepts new facts while it runs and uses them in its answers.
- Compares the genetic algorithm with random search, handwritten rules and a version without penalties.

The program's output and the plots are in Turkish.

## Tech stack

| Category  | Technology                                              |
| --------- | ------------------------------------------------------- |
| Language  | [Python](https://www.python.org), standard library only |
| Reasoning | First-order rules with forward chaining                 |
| Learning  | Genetic algorithm                                       |
| Plots     | [Matplotlib](https://matplotlib.org) (optional)         |

## Getting started

Requires Python 3.8 or newer.

```sh
git clone https://github.com/batuhanmeral/evolutionary-knowledge-based-agent.git
cd evolutionary-knowledge-based-agent
python demo.py         # demo, a few seconds
python demo.py -i      # demo, then ask your own questions
python experiments.py  # compare the methods in 10 runs, about 1.5 minutes
```

In interactive mode you can ask and add facts:

```text
Uncle(Arda, Efe)       is Arda the uncle of Efe?
Ancestor(?a, Kaan)     who are the ancestors of Kaan?
tell Parent(Su, Lale)  add a fact
```

`experiments.py` writes `results.csv`, and the two plots if Matplotlib is installed (`pip install matplotlib`).

## How it works

Each candidate solution is a list of 20 bits, one per rule. The algorithm keeps the solutions that answer the most training questions correctly, and takes points off for unnecessary rules and for contradictions such as a person being their own sibling. It finds a solution after trying about 562 of the roughly one million possible combinations.

## Results

Averages of 10 runs. The test family does not appear in the training questions.

| Method                              | Test accuracy | Rules | Wrong rules | Contradictions |
| ----------------------------------- | ------------- | ----- | ----------- | -------------- |
| No rules                            | 0.500         | 0     | 0           | 0              |
| All 20 rules                        | 0.750         | 20    | 9           | 63             |
| Random search                       | 0.862         | 8.8   | 1.8         | 1.2            |
| Handwritten rules                   | 1.000         | 9     | 0           | 0              |
| Genetic algorithm                   | 0.999         | 9.0   | 0.1         | 0.0            |
| Genetic algorithm without penalties | 1.000         | 10.5  | 0.7         | 2.8            |

Nine of the 10 runs find exactly the 9 handwritten rules. In the other run, one trap rule replaces the correct cousin rule. Without the penalties the accuracy stays the same, but unnecessary and wrong rules slip in.

![How often each rule was chosen, with and without penalties](rule_frequency.png)
