from pathlib import Path
import nbformat as nbf
p=Path(__file__).parent
n=nbf.v4.new_notebook()
c=[]
def md(s):c.append(nbf.v4.new_markdown_cell(s))
def code(s):c.append(nbf.v4.new_code_cell(s))
md('''# Learning When to Ask: Qwen LoRA/GRPO × Originle × Phoenix

**Goal:** Can weight-level fine-tuning teach a small Qwen language model to make better `GUESS` vs `REVEAL` decisions?

This is a reproducible **single-step contextual GRPO** policy-training experiment plus **held-out complete Originle game evaluation**. Training reward approximates information value; it is not full multi-turn RLVR. No claimed scores until you run actual experiments. Use an **A100 GPU** runtime.''')
md('## 0 — Upload the project ZIP and enter the directory')
code('''from google.colab import files
from pathlib import Path
import zipfile, os
up = files.upload()
zips = [x for x in up if x.endswith('.zip')]
assert zips, 'Upload originle_qwen_grpo_phoenix.zip'
with zipfile.ZipFile(zips[0]) as z: z.extractall('/content')
os.chdir('/content/originle_qwen_takehome')
print('Working directory:', os.getcwd())
print('CSV present?', Path('countries.csv').exists())''')
md('## 1 — Install dependencies and verify CUDA')
code('''%pip -q install -r requirements-colab.txt''')
code('''import torch
print('Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name())
assert torch.cuda.is_available(), 'Switch Colab runtime to an A100/CUDA GPU before GRPO training.'
!python -m unittest -v test_pipeline.py''')
md('''## 2 — Start Phoenix in Colab

This Phoenix server is **inside Colab**. Its `127.0.0.1` is different from your Mac's. Use the proxy window to inspect traces; the server disappears on runtime reset.''')
code('''import subprocess, time, requests
from google.colab import output
phoenix_log = open('/tmp/originle-phoenix.log','a')
phoenix_proc = subprocess.Popen(['phoenix','serve'], stdout=phoenix_log, stderr=subprocess.STDOUT)
for attempt in range(30):
    try:
        if requests.get('http://127.0.0.1:6006',timeout=2).status_code < 500: break
    except Exception: pass
    time.sleep(2)
else:
    print(open('/tmp/originle-phoenix.log').read()[-3000:])
    raise RuntimeError('Phoenix did not become ready')
print('Phoenix reachable in Colab.')
output.serve_kernel_port_as_window(6006)''')
md('## 3 — Choose frozen beliefs source and run a short end-to-end GPU test\n\n`qwen`: no API key; base Qwen guesses each country from progressively revealed clues. `gemini`: optionally uses Gemini, cached and rate-limited. `synthetic`: oracle-assisted **smoke only**, never use for reported findings. The 24-country run is for debugging the GRPO path; it is not your final study.')
code('''BELIEFS = 'qwen' # choose 'qwen' (default) or 'gemini'
if BELIEFS == 'gemini':
    from getpass import getpass
    try:
        from google.colab import userdata
        os.environ['GEMINI_API_KEY'] = userdata.get('GEMINI_API_KEY') or getpass('Gemini API key: ')
    except Exception:
        os.environ['GEMINI_API_KEY'] = getpass('Gemini API key: ')
print('Beliefs source:', BELIEFS)''')
code('''import subprocess, sys
smoke_cmd = [sys.executable, 'qwen_grpo.py', '--beliefs', BELIEFS,
             '--limit', '24', '--steps', '5', '--phoenix', 'http://127.0.0.1:6006',
             '--out', 'smoke_results']
subprocess.run(smoke_cmd, check=True)''')
md('''## 4 — Run final country-disjoint experiment

**96 countries**, fixed seed, frozen candidate predictions, Qwen base vs Qwen LoRA/GRPO vs four heuristics. Results write to `results/`. This may require substantial model generation; the cache is saved after each country/clue response. If interrupted, rerun the same cell and it resumes cached predictions. Training is a **new** run each time, however.''')
code('''final_cmd = [sys.executable, 'qwen_grpo.py', '--beliefs', BELIEFS,
             '--steps', '30', '--phoenix', 'http://127.0.0.1:6006',
             '--out', 'results']
subprocess.run(final_cmd, check=True)''')
md('## 5 — Inspect held-out metrics and a failure')
code('''import csv, json
from IPython.display import display
import pandas as pd
summary = pd.read_csv('results/summary.csv')
display(summary.sort_values('mean_score',ascending=False))
games = json.load(open('results/test_games.json'))
failures = [g for g in games if g['policy']=='qwen_grpo' and not g['won']]
if failures:
    print('Trained Qwen failure example:', json.dumps(failures[0],indent=2)[:4500])
else:
    print('No trained Qwen failures in the held-out slice.')''')
md('''## 6 — Save the artifacts for your Mac and your panel

Phoenix → Projects → `originle-rl` shows evaluation traces. The exported JSON/CSV gives your reproducible results. Downloading the files below enables Mac replay without a GPU or fresh API calls. The *original Colab Phoenix database/traces* are not automatically synced to the Mac.''')
code('''import shutil
shutil.make_archive('originle_qwen_outputs','zip','results')
files.download('originle_qwen_outputs.zip')
# Optional cache; can be large (but is necessary to reproduce beliefs).
shutil.make_archive('originle_beliefs_cache','zip','cache')
files.download('originle_beliefs_cache.zip')''')
md('''## How to demo locally

On your Mac, extract the saved results alongside `replay_results.py`. Start a local Phoenix server with `phoenix serve`, then run:

```bash
python replay_results.py --results results/test_games.json --endpoint http://localhost:6006
```

Open http://localhost:6006 → `originle-qwen-eval` → Traces. These are **reconstructed replay spans**, not the original training spans. For the real Colab traces, use the Colab dashboard while your runtime is alive.

**Panel caveat:** This GRPO training uses a one-step reward proxy rather than the true end-of-game reward. The held-out game evaluates the actual reward. This distinction is important if asked how the training objective aligns with the test metric.''')
n.cells=c
n.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
nbf.write(n,p/'Originle_Qwen_GRPO_Phoenix.ipynb')
print('wrote',len(c),'cells')
