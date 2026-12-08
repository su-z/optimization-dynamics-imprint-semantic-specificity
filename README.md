# Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms

Code for the [NeurIPS 2026 paper](https://neurips.cc/virtual/2026/poster/150875) · [arXiv](https://arxiv.org/abs/2606.30625)

## Reproduce a result

From the repository root, this command installs the dependencies and reproduces the BEIR retrieval experiment (Figure 3).

```sh
uv run reproduce.py beir --run
```

For setup alone, `uv sync` installs the dependencies declared in [pyproject.toml](pyproject.toml). Omit `--run` to preview an experiment’s commands, or use `uv run reproduce.py --help` to list experiments. Results go to `outputs/`.

`uv run reproduce.py temporal --run` downloads WordNet 3.0 and selects each model’s top 32 concepts from its pretrained embeddings before measuring drift.

The paper’s **“General and specific answers”** experiment (Tables 2 and 5) testing whether more specific answers have smaller embedding norms requires a dataset of questions with general and specific answers. Such a dataset can be generated using the following commands after setting `QA_API_KEY`

```sh
uv run experiments/generate_qa.py
uv run reproduce.py qa --run
```

## License

The project code in this repository is licensed under the [GNU General Public License, version 3 or later](LICENSE).

## Models and Datasets

The experiments need to download the following model weights and datasets.

### Pretrained models

- DistilBERT — [base uncased](https://huggingface.co/distilbert/distilbert-base-uncased)
- OpenAI CLIP — [B/32](https://huggingface.co/openai/clip-vit-base-patch32), [B/16](https://huggingface.co/openai/clip-vit-base-patch16), [L/14](https://huggingface.co/openai/clip-vit-large-patch14), [L/14 at 336 px](https://huggingface.co/openai/clip-vit-large-patch14-336)
- LAION OpenCLIP — [B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), [L/14](https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K), [H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K)
- MetaCLIP fullcc2.5b — [B/32](https://huggingface.co/facebook/metaclip-b32-fullcc2.5b), [B/16](https://huggingface.co/facebook/metaclip-b16-fullcc2.5b), [L/14](https://huggingface.co/facebook/metaclip-l14-fullcc2.5b), [H/14](https://huggingface.co/facebook/metaclip-h14-fullcc2.5b)
- Google SigLIP — [Base/16 at 384 px](https://huggingface.co/google/siglip-base-patch16-384), [Large/16 at 384 px](https://huggingface.co/google/siglip-large-patch16-384), [SO400M/14 at 384 px](https://huggingface.co/google/siglip-so400m-patch14-384)
- Sentence Transformers — [paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2), [all-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2), [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
- E5 — [E5-Large-v2](https://huggingface.co/intfloat/e5-large-v2), [E5-Mistral-7B-Instruct](https://huggingface.co/intfloat/e5-mistral-7b-instruct)
- [BGE-M3](https://huggingface.co/BAAI/bge-m3), [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [GTE-Qwen2-1.5B-Instruct](https://huggingface.co/Alibaba-NLP/gte-Qwen2-1.5B-instruct), [Jina Embeddings v3](https://huggingface.co/jinaai/jina-embeddings-v3), [SFR-Embedding-Mistral](https://huggingface.co/Salesforce/SFR-Embedding-Mistral)

### Datasets

- Balance, drift, and temporal experiments use the training split of [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli). Temporal probe selection also uses [Princeton WordNet 3.0](https://wordnet.princeton.edu/).
- The CIFAR experiment uses the CIFAR-10 test images and CIFAR-10H human labels from [CIFAR-10H](https://huggingface.co/datasets/MKZuziak/cifar10h).
- The exploratory and held-out [BEIR](https://github.com/beir-cellar/beir) experiments use [SciFact](https://huggingface.co/datasets/BeIR/scifact), [ArguAna](https://huggingface.co/datasets/BeIR/arguana), [SCIDOCS](https://huggingface.co/datasets/BeIR/scidocs), and [FiQA](https://huggingface.co/datasets/BeIR/fiqa).
- The CAR experiment uses the judged-document pool from [TREC CAR v1.5 test200](https://trec-car.cs.unh.edu/datareleases/v1.5-release.html).
