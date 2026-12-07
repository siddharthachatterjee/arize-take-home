# Learning When to Ask: Originle + Qwen LoRA/GRPO + Phoenix

**Research question:** Can fine-tuning a small language model improve *when* an agent guesses vs. buys more evidence, under explicit costs?

This package contains **96 curated/template-authored five-clue countries**, 12 preserved from the earlier prototype plus 84 additions. Five clues per country; clues are **not empirically difficulty-calibrated**. Review factual accuracy before claiming publication-level quality. The fifth clue deliberately contains a strong capital-city hint; for a few city-states the answer is effectively revealed at that stage.

## What is and isn't trained

- **Qwen3-0.6B** generates frozen ranked candidate-country beliefs at each of five clue positions. (Optionally use Gemini instead.) All strategies reuse these frozen predictions; the policy never sees the hidden answer or future clues at inference time.
- A **separate Qwen3-0.6B LoRA adapter is optimized with Hugging Face TRL GRPO** to emit `GUESS` or `REVEAL`. This **actually updates Qwen weights**. It is a *single-step contextual decision-policy GRPO*, **not** end-to-end multi-turn episodic RLVR. The one-step verifiable training reward uses known correctness and the next-clue improvement as an approximate value-of-information proxy; the actual game final score is measured in held-out complete rollouts. Distinguish these carefully in the panel.
- The earlier `originle_rl.py` remains included as an additional **PyTorch REINFORCE alternative** if you want a true episodic, lightweight neural network baseline.
- Held-out comparisons use the same country-disjoint split and cached frozen predictions. At present no successful live A100 fine-tuning run has been measured in this environment.


`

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
