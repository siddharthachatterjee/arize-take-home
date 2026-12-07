# Learning When to Ask: Originle + Qwen LoRA/GRPO + Phoenix

**Research question:** Can fine-tuning a small language model improve *when* an agent guesses vs. buys more evidence, under explicit costs?

This package contains **96 curated/template-authored five-clue countries**, 12 preserved from the earlier prototype plus 84 additions. Five clues per country; clues are **not empirically difficulty-calibrated**. Review factual accuracy before claiming publication-level quality. The fifth clue deliberately contains a strong capital-city hint; for a few city-states the answer is effectively revealed at that stage.

## What is and isn't trained

- **Qwen3-0.6B** generates frozen ranked candidate-country beliefs at each of five clue positions. (Optionally use Gemini instead.) All strategies reuse these frozen predictions; the policy never sees the hidden answer or future clues at inference time.
- A **separate Qwen3-0.6B LoRA adapter is optimized with Hugging Face TRL GRPO** to emit `GUESS` or `REVEAL`. This **actually updates Qwen weights**. It is a *single-step contextual decision-policy GRPO*, **not** end-to-end multi-turn episodic RLVR. The one-step verifiable training reward uses known correctness and the next-clue improvement as an approximate value-of-information proxy; the actual game final score is measured in held-out complete rollouts. Distinguish these carefully in the panel.
- The earlier `originle_rl.py` remains included as an additional **PyTorch REINFORCE alternative** if you want a true episodic, lightweight neural network baseline.
- Held-out comparisons use the same country-disjoint split and cached frozen predictions. At present no successful live A100 fine-tuning run has been measured in this environment.

## Colab (recommended for actual Qwen fine-tuning)

1. Open **`Originle_Qwen_GRPO_Phoenix.ipynb`** in Google Colab → Runtime → Change runtime type → A100 or another CUDA GPU.
2. Upload the ZIP in the first code cell. The notebook extracts all source files and the CSV.
3. Run dependency installation. Restart the notebook runtime only if Colab requests it; resume from the directory setup cell.
4. Run `python -m unittest test_pipeline.py -v` to validate the package.
5. Start Phoenix in the notebook via `phoenix serve`; open its dashboard via the Colab port proxy. Trace endpoints point to **Colab-local** `http://127.0.0.1:6006/v1/traces`, not your Mac.
6. Run **Qwen frozen-beliefs + GRPO**. Start with `--limit 24 --steps 5` as a live plumbing test; run the full `--steps 30` only after confirming it works. Using all 96 countries requires ~480 candidate-generation calls with local Qwen, and Qwen responses may be imperfect.
7. The final script writes `results/test_games.json`, `results/summary.csv`, `results/split.json`, and LoRA weights at `results/qwen_grpo/adapter`. Download results, `cache/`, and adapters. If you only want to regenerate saved traces on your Mac, download `results/test_games.json` and run `replay_results.py` locally.

Example Colab command from the extracted project folder:

```bash
python qwen_grpo.py --beliefs qwen --csv countries.csv --steps 30 \
  --phoenix http://127.0.0.1:6006 --out results
```

Alternative (Gemini predictor, Qwen policy; needs GEMINI_API_KEY):

```bash
python qwen_grpo.py --beliefs gemini --model gemini-3.5-flash-lite \
  --rpm 8 --steps 30 --phoenix http://127.0.0.1:6006
```

### Local Mac (Phoenix dashboard + no-model replay)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
phoenix serve                       # leave running in terminal 1
python replay_results.py --results results/test_games.json \
  --endpoint http://localhost:6006 # terminal 2
```

Open `http://localhost:6006` → `originle-qwen-eval` → Traces. These are **replayed traces from saved Colab outcomes**, not original Colab trace events. The summary CSV is accessible without Python or an API key.

### Local NVIDIA CUDA machine (actually fine-tune locally)

A Mac CPU/MPS is **not** the recommended environment for the TRL CUDA/GRPO run. If you have a **local NVIDIA GPU with sufficient VRAM**, install `requirements-colab.txt` plus a suitable matching PyTorch CUDA build (see pytorch.org), then run the same `qwen_grpo.py` commands locally. Start `phoenix serve` in another terminal and use `--phoenix http://localhost:6006`. Do not expect the A100-specific training environment to work unchanged on macOS/MPS.

### Cheap synthetic smoke check

```bash
python qwen_grpo.py --beliefs synthetic --limit 24 --steps 3
```

This **still downloads and fine-tunes Qwen** and is not a CPU-only smoke test. For pure CPU preflight, use `python -m unittest -v test_pipeline.py` (no Qwen downloads). Synthetic beliefs explicitly contain oracle-derived candidates and **must not be used as evidence of performance**.

## Evaluation details / limitations

- 96 country-disjoint examples: currently ~58 train / 19 val / 19 held-out test. Validation rows are reserved, but this version doesn't automatically pick the best GRPO checkpoint using val; its checkpoint count is fixed in advance. Do not claim hyperparameters were selected on validation.
- Guesses cost 1,000; reveals cost 250, 1,250, 2,250, 3,250; start 10,000; final score is remaining points if correct, 0 otherwise.
- The model's decision reward is *not* the same as final game reward. It includes a limited one-step approximation of the value of future information.
- Local Qwen may be too weak at geography; use Gemini beliefs if you need stronger frozen candidates, but rate limits can be a factor.
- Self-reported confidence is uncalibrated. Check for trivial policies that always guess or always reveal.
- `results/summary.csv` is the final held-out comparison; include scores, win rates, and a representative **actual** failed-game trace.
- Phoenix UI runs only as long as its Colab process remains live. Save results externally. A Colab port proxy is not a publicly hosted Phoenix instance.

## Tech references

- https://huggingface.co/docs/trl/grpo_trainer
- https://huggingface.co/Qwen/Qwen3-0.6B
- https://github.com/Arize-ai/phoenix/blob/main/packages/phoenix-otel/README.md
# arize-take-home
