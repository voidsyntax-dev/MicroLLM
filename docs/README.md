# MicroLLM

A small chat model, about 61.5 million parameters, that I trained from scratch on free Kaggle GPUs.
It runs on an ordinary PC without a GPU.

I wanted to see how far a model this small gets with a decent data mix and chat examples written by
much bigger models. Short answer: it can hold a simple conversation in readable English, but don't
trust its facts or its maths.

## What to expect

It handles greetings, simple follow-up questions and very common facts (it knows the capital of
France). It struggles with arithmetic, with anything specific, and with staying consistent for more
than a paragraph. When it doesn't know something it usually makes it up and sounds sure about it.

Zero-shot scores, up to 2,000 questions per test (random guessing gets 25%):

| Test      | Base model | Chat model |
|-----------|-----------:|-----------:|
| HellaSwag |      32.3% |      30.7% |
| ARC-Easy  |      43.5% |      40.5% |
| SciQ      |      62.6% |      67.9% |

## The model

- 18 layers, width 512, 8 attention heads sharing 4 key/value heads
- SwiGLU, RoPE, RMSNorm, QK-norm, tied embeddings
- 16,384 token byte-level BPE tokenizer
- context of 1,024 tokens

## How it was trained

**Pretraining:** about 2.3 billion tokens on two T4s (fp16), spread over several sessions. The data is
a mix of FineWeb-Edu, Cosmopedia, Wikipedia, FineMath, Python code and DCLM web text. The last part
of the run switched to a cleaner mix and longer sequences. Validation loss ended around 2.6.

**Chat training:** one pass over 716,927 conversations (333M tokens, 187M of them in replies the model
learns from), taken from:

- [Nemotron-SFT-Instruction-Following-Chat-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Instruction-Following-Chat-v4)
  (answers written by Kimi K2.6, Gemma 4 E4B and Qwen 3.5 397B)
- [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
- [Orca-Math](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k)

It took a little over three hours and finished at a validation loss of 1.665.

Each dataset has its own licence. Check them before reusing the data or the weights.

## Running it

The weights (about 246 MB) are not stored in the repository. They are attached to the
[v1.0 release](https://github.com/voidsyntax-dev/MicroLLM/releases/tag/v1.0). Download
[`chat_model.pt`](https://github.com/voidsyntax-dev/MicroLLM/releases/download/v1.0/chat_model.pt)
and put it in `chat/`, next to `tokenizer.json`. Then, with Python 3.11 installed:

    py -3.11 -m venv .venv
    .venv\Scripts\pip install -r docs\requirements.txt
    .venv\Scripts\python chat\chat.py

On Windows you can also double-click `chat\start_chat.bat`.

Type at the `you>` prompt. `/reset` clears the history and an empty line quits. The main options are
`--temp`, `--top_p`, `--rep`, `--max_new` and `--system`.

## Folders

| Folder      | What's in it                                              |
|-------------|-----------------------------------------------------------|
| `chat/`     | chat script, evaluation script, tokenizer, Windows launcher |
| `training/` | data preparation, pretraining, chat training, tests       |
| `microllm/` | the model and shared code                                 |
| `configs/`  | which datasets to use, and how much of each               |
| `docs/`     | this file and `requirements.txt`                          |

## Training your own

Run everything from the project root. Data preparation only needs a CPU, so on Kaggle it costs no
GPU hours. Outputs go to `$WORK_DIR` (`./out` by default, `/kaggle/working` on Kaggle).

Pretraining. Note that the first command overwrites `chat/tokenizer.json`, so skip it if you want to
keep using my weights.

    python training/prep.py tokenizer
    python training/prep.py tokenize
    torchrun --standalone --nproc_per_node=2 training/pretrain.py --max_hours 8

For the final phase I added
`--anneal_mix fineweb_edu=0.3,cosmopedia=0.4,wikipedia=0.15,math=0.1,code=0.05 --anneal_seq 1024`.
Running the same command again resumes from the last checkpoint.

Chat training:

    python training/sft_prep.py
    torchrun --standalone --nproc_per_node=2 training/sft.py --base base_final.pt --max_hours 8

A second pass on chats that weren't used the first time:

    python training/sft_prep_more.py --used data/sft.npz --cfg configs/sft_sources2.yaml --out data/sft2.npz
    torchrun --standalone --nproc_per_node=2 training/sft.py --base out/chat_model.pt --data data/sft2.npz --lr 1e-4 --name chat2

Evaluation:

    python chat/eval.py --model out/chat_model.pt --bench hellaswag,arc_easy,sciq --limit 2000

## Tests

    python training/smoke.py

This runs the whole pipeline on tiny made-up data on a CPU, with no downloads. I run it after changing
code and before spending GPU time. `training/ddp_smoke.py` checks two-process pretraining and is meant
for Linux or macOS.
