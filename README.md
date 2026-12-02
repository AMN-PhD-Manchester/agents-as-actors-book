# Agents as Actors

[![Run notebook checks](https://github.com/nenuadrian/agents-as-actors-book/actions/workflows/notebooks.yml/badge.svg?branch=main)](https://github.com/nenuadrian/agents-as-actors-book/actions/workflows/notebooks.yml) [![Build and deploy website](https://github.com/nenuadrian/agents-as-actors-book/actions/workflows/deploy-site.yml/badge.svg?branch=main)](https://github.com/nenuadrian/agents-as-actors-book/actions/workflows/deploy-site.yml) [![Test the reference runtime](https://github.com/nenuadrian/agents-as-actors-book/actions/workflows/runtime.yml/badge.svg?branch=main)](https://github.com/nenuadrian/agents-as-actors-book/actions/workflows/runtime.yml)

Building reliable AI agent runtimes with supervision, durable state, and message passing.

<img src="assets/cover.png" alt="Agents as Actors, a book in progress by Adrian Mircea Nenu and Mingfei Sun" width="300">

This repository accompanies *Agents as Actors*, a book in progress by Adrian Mircea Nenu and Mingfei Sun. The chapter notebooks are early drafts that build intuition through small, runnable Python models of the runtime ideas in the book.

## Reference runtime

[`runtime/`](runtime) holds the reference runtime that the book builds chapter by chapter, a working prototype in Python on an actor kernel. An application describes its tools, the services behind them and its agents, and the runtime supervises the parts, journals the decisions, keeps side effects to one per key, asks a person before risky tool calls and reads untrusted input in quarantine, with a terminal console for watching it work and breaking it on purpose and a simulator that runs it on virtual time under seeded faults. It runs a coding agent on a repository you point it at, the book's ticket agent and a customer support agent, and its [README](runtime/README.md) shows how to run them on a scripted model, on Claude or on an OpenAI-compatible model, and how to build an agent of your choosing on it.

```sh
cd runtime
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
agents-as-actors console
```


## Chapter notebooks

Open a notebook in this repository or launch it in Google Colab.

| # | Chapter | Google Colab | Status |
| ---: | --- | --- | --- |
| 1 | [From Agent Loops to Agent Runtimes](notebooks/chapter-01.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-01.ipynb) | WIP |
| 2 | [The Actor Model for Agent Engineers](notebooks/chapter-02.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-02.ipynb) | WIP |
| 3 | [Mapping Agents onto Actors](notebooks/chapter-03.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-03.ipynb) | WIP |
| 4 | [Message Protocols and State Ownership](notebooks/chapter-04.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-04.ipynb) | WIP |
| 5 | [Model Actors and Asynchronous Inference](notebooks/chapter-05.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-05.ipynb) | - |
| 6 | [Tool Actors and Capability Boundaries](notebooks/chapter-06.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-06.ipynb) | - |
| 7 | [Memory and Context as Actor State](notebooks/chapter-07.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-07.ipynb) | - |
| 8 | [Supervision and Failure Recovery](notebooks/chapter-08.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-08.ipynb) | WIP |
| 9 | [The Reliability Mathematics of Supervised Agents](notebooks/chapter-09.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-09.ipynb) | WIP |
| 10 | [Durable Actors and Event Sourcing](notebooks/chapter-10.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-10.ipynb) | - |
| 11 | [Side Effects Under Supervision](notebooks/chapter-11.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-11.ipynb) | WIP |
| 12 | [Mailboxes, Backpressure, and Resource Governance](notebooks/chapter-12.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-12.ipynb) | - |
| 13 | [Clustering, Sharding, and Virtual Actors](notebooks/chapter-13.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-13.ipynb) | - |
| 14 | [Coordination Protocols Inside and Between Agents](notebooks/chapter-14.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-14.ipynb) | - |
| 15 | [Learned Routing](notebooks/chapter-15.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-15.ipynb) | - |
| 16 | [Adaptive Reasoning Effort](notebooks/chapter-16.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-16.ipynb) | - |
| 17 | [Tracing and Diagnosing Message-Driven Agents](notebooks/chapter-17.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-17.ipynb) | - |
| 18 | [Security, Isolation, and Governance](notebooks/chapter-18.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-18.ipynb) | - |
| 19 | [Testing and Benchmarking Agent Runtimes](notebooks/chapter-19.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nenuadrian/agents-as-actors-book/blob/main/notebooks/chapter-19.ipynb) | - |

## Run the notebooks locally

The quickest way in is the Open in Colab badge in the table above, which needs no setup. To run the notebooks on your machine, use Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/
```

## License

The code in this repository is released under the [MIT License](LICENSE).
