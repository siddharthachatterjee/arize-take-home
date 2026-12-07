# Learning When to Ask: Originle + Qwen LoRA/GRPO + Phoenix
[Presentation](https://docs.google.com/presentation/d/1y2cdojk9WgPsGnPyp2MzcKlgxKRJ31mUJCSfy1xQSQQ/edit?usp=sharing)

Research question: Can fine-tuning a small language model improve *when* an agent guesses vs. buys more evidence, under explicit costs? Looking at tracing and examining results through Phoenix's platform.

## training

- **Qwen3-0.6B** generates frozen ranked candidate-country beliefs at each of five clue positions. (Optionally use Gemini instead.) All strategies reuse these frozen predictions. the policy never sees the hidden answer or future clues at inference time.
- separate Qwen3-0.6B LoRA adapter is optimized with Hugging Face TRL GRPO to emit `GUESS` or `REVEAL`. It is a single-step contextual decision-policy GRPO. The one-step verifiable training reward uses known correctness and the next-clue improvement as an approximate value-of-information proxy; the actual game final score is measured in held-out complete rollouts.
- Held-out comparisons use the same country-disjoint split and cached frozen predictions. 

## Evaluation + observability

- 96 country-disjoint examples: currently 58 train/19 val/ 19 held-out test.
- Guesses cost 1,000; reveals cost 250, 1,250, 2,250, 3,250; start 10,000; final score is remaining points if correct, 0 otherwise.
- The model's decision reward includes a limited one-step approximation of the value of future information.
- `results/summary.csv` is the final held-out comparison includeing scores, win rates, and a representative failed-game trace.

## references

- https://huggingface.co/docs/trl/grpo_trainer
- https://huggingface.co/Qwen/Qwen3-0.6B
- https://github.com/Arize-ai/phoenix/blob/main/packages/phoenix-otel/README.md
# arize-take-home
