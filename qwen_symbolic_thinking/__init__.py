"""qwen_symbolic_thinking: a Qwen vision-language model taught to think about a picture in writing, the way the rows of
huggingface.co/datasets/AbstractPhil/thought-symbolic-image-captions do.

    from qwen_symbolic_thinking import chain, prompts      # the chain as text: render, parse, score; the prompt forms
    from qwen_symbolic_thinking.data import build_screen   # the screen set from the accepted rows and the seeds
    from qwen_symbolic_thinking.screen import run          # the behaviour screen on a GPU (Colab)
    from qwen_symbolic_thinking.train import run           # the LoRA fine-tune (the chain, or the whole row)
    from qwen_symbolic_thinking.queue import run_queue     # a card working through a queue of runs kept on the Hub
    from qwen_symbolic_thinking.captions import run        # captions and booru tags for a zip of photos (a stock VLM + a tagger)
    from qwen_symbolic_thinking import pose                # body angles from a 3D body fit (SAM 3D Body): hips, chest, head;
                                                           # every person box of a photo (predict_many) and same-person (apart)
    from qwen_symbolic_thinking import absences            # a caption without its "no eyewear" / "no print or text" statements
    from qwen_symbolic_thinking import registry            # every model of the v1 list: its settings, pins, paces, repos, versions
    from qwen_symbolic_thinking import anima_eyes          # InternVL3.5-1B with Anima's own top layers: its build and slot term
    python -m qwen_symbolic_thinking.lines <model> <apache|nc|both> --project-repo <repo>    # a model's v1.2 lane: queue + notebook
    python -m qwen_symbolic_thinking.tools.progress <repo> [<run> ...]                      # where each training stands
    python -m qwen_symbolic_thinking.reads <model> <apache|nc> <bars|text> --project-repo <repo> --out <folder>   # a line's reads
    python -m qwen_symbolic_thinking.training_md <model> --out TRAINING.md                  # how to train the model, for its repo

Weights and results: huggingface.co/AbstractPhil/qwen-symbolic-thinking-image-training."""
import os

__version__ = "0.1.91"

# The CUDA caching allocator grows by expandable segments, so a long batch late in a run does not fail on memory the process
# already holds in fragments (a 4B full fine-tune died at step 1,220 of 2,724 asking for 5 GB with 15 GB reserved but unusable).
# Read when CUDA first allocates, so it is set here, at import, before any model loads; an explicit setting in the environment wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# The project repo (model): text/VLM LoRA training queues, markers, and weights. A runtime points the whole package at another
# repo (a private twin, for training sets built from rows that are not public) by setting QST_REPO before import.
REPO = os.environ.get("QST_REPO") or "AbstractPhil/qwen-symbolic-thinking-image-training"
# The extraction dataset repo: extraction queues, runs/done extraction markers, shards, and assembled Parquets live here
# (repo_type="dataset"), keeping the model repo strictly for text/VLM LoRA training.
EXTRACTION_REPO = os.environ.get("QST_EXTRACTION_REPO") or "AbstractPhil/qwen-thinking-images"
DATASET = "AbstractPhil/thought-symbolic-image-captions"
