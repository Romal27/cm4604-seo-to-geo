"""Build notebooks/p2_kaggle.ipynb: Program 2 on Kaggle's free T4 x2.

The notebook is self-contained: it embeds our Program 2 code (src/geo21/*.py and
scripts/p2_d_run.py) as text, downloads E-GEO's public test data from Hugging Face,
builds llama.cpp (pinned commit) with CUDA for the T4 (sm_75), and runs

  GPU 0: rewriter (Llama 3.1 8B)  -> Qwen judge on V2, V3 -> Gemma judge on V2, V3
  GPU 1: Qwen judge on V0, V1, V1q -> Gemma judge on V0, V1, V1q
  then : NLI fact check, analysis, one zip with everything

Every stage resumes from its JSONL file. If the session stops, attach the previous
run's output (Add Input -> Your Work) and run again: finished calls are skipped.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_COMMIT = "8c0ed85"  # tested locally on 16 Dec 2026
FILES = ["src/geo21/text_ranking.py", "src/geo21/egeo.py",
         "src/geo21/prompts_egeo.py", "src/geo21/p2.py", "src/geo21/p2_nli.py",
         "scripts/p2_d_run.py", "scripts/p1_step6_classic_vs_judges.py"]
MODELS = {
    "rewriter": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"),
    "qwen": ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q8_0.gguf"),
    "gemma": ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q6_K.gguf"),
}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def main():
    cells = [md(
        "# CM4604 Group 21, Program 2: does GEO work on free open-weight AI judges?\n\n"
        "Runs on Kaggle's free **GPU T4 x2** with **Internet on**. Costs nothing.\n\n"
        "Click **Save Version > Save & Run All (Commit)**, then close the tab. It runs by itself "
        "(about 8 to 11 hours) and saves `p2_outputs.zip` in the Output tab.")]

    files = {f: (ROOT / f).read_text() for f in FILES}
    cells.append(code(
        "# 1. Write our code (copied from the GitHub repo by scripts/p2_e_make_kaggle_notebook.py)\n"
        "import os, json, pathlib, time\n"
        "T_START = time.time()\n"
        f"FILES = json.loads({json.dumps(json.dumps(files))})\n"
        "W = pathlib.Path('/kaggle/working/geo21')\n"
        "for f, text in FILES.items():\n"
        "    p = W / f; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)\n"
        "(W / 'results/p2/own').mkdir(parents=True, exist_ok=True)\n"
        "print('wrote', len(FILES), 'files')\n"
        "!nvidia-smi --query-gpu=index,name,memory.total --format=csv"))

    cells.append(code(
        "# 2. Resume: copy outputs of an earlier run if one is attached as input\n"
        "import glob, shutil\n"
        "ZIPS = glob.glob('/kaggle/input/**/p2_outputs.zip', recursive=True)\n"
        "RESUMING = bool(ZIPS)\n"
        "for z in ZIPS:\n"
        "    print('resuming from', z); shutil.unpack_archive(z, '/kaggle/working/resume')\n"
        "    for f in glob.glob('/kaggle/working/resume/own/*.jsonl'):\n"
        "        shutil.copy(f, W / 'results/p2/own')\n"
        "!ls -la /kaggle/working/geo21/results/p2/own"))

    cells.append(code(
        "# 3. Python packages and E-GEO's public data (CC-BY-4.0) from Hugging Face\n"
        "!pip -q install PyStemmer huggingface_hub\n"
        "try:  # optional: a free Hugging Face token in Add-ons > Secrets (name HF_TOKEN) avoids download limits\n"
        "    from kaggle_secrets import UserSecretsClient\n"
        "    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN'); print('using HF token')\n"
        "except Exception:\n"
        "    print('no HF token, downloading anonymously')\n"
        "from huggingface_hub import hf_hub_download\n"
        "D = W / 'data/egeo/data'; (D / 'initial_ranking').mkdir(parents=True, exist_ok=True)\n"
        "for f in ['data/test_data.json', 'data/test_selected_products.json'] + [\n"
        "        f'data/initial_ranking/test_initial_ranking_{j}.json' for j in\n"
        "        ['claude', 'deepseek', 'gemini', 'gpt41', 'gpt5', 'llama']]:\n"
        "    p = hf_hub_download('psbagga17/E-GEO', f, repo_type='dataset')\n"
        "    shutil.copy(p, W / 'data/egeo' / f)\n"
        "print(len(json.load(open(D / 'test_data.json'))), 'test queries')"))

    cells.append(code(
        "%%bash\n"
        "# 4. Build llama.cpp with CUDA for the T4 (sm_75). About 25 minutes.\n"
        "set -e\n"
        "cd /tmp\n"
        "if [ ! -x llama.cpp/build/bin/llama-server ]; then\n"
        "  git clone -q https://github.com/ggml-org/llama.cpp\n"
        f"  cd llama.cpp && git checkout -q {LLAMA_COMMIT}\n"
        "  ln -sf /usr/local/nvidia/lib64/libcuda.so /usr/local/cuda/lib64/libcuda.so || true\n"
        "  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF \\\n"
        "        -DCMAKE_PREFIX_PATH=/usr/local/nvidia -DCMAKE_BUILD_TYPE=Release > /dev/null\n"
        "  cmake --build build -j4 --target llama-server 2>&1 | tail -3\n"
        "fi\n"
        "/tmp/llama.cpp/build/bin/llama-server --version"))

    cells.append(code(
        "# 5. Download the three models (free, public GGUF files)\n"
        f"MODELS = {json.dumps(MODELS)}\n"
        "PATHS = {k: hf_hub_download(repo, f, local_dir='/tmp/models') for k, (repo, f) in MODELS.items()}\n"
        "PATHS"))

    cells.append(code(
        "# 6. Helpers to start and stop a model server on one GPU\n"
        "import subprocess, time, requests\n"
        "SRV = '/tmp/llama.cpp/build/bin/llama-server'\n"
        "def start(model, gpu, port, ctx=32768, par=4):\n"
        "    # one shared (unified) KV cache, so a long prompt (the longest is about 20k tokens) fits\n"
        "    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))\n"
        "    log = open(f'/kaggle/working/server_{model}_{gpu}.log', 'w')\n"
        "    p = subprocess.Popen([SRV, '-m', PATHS[model], '--port', str(port), '-ngl', '999',\n"
        "                          '-c', str(ctx), '-np', str(par), '-kvu', '--jinja', '-fa', 'on',\n"
        "                          '-ctk', 'q8_0', '-ctv', 'q8_0'],\n"
        "                         env=env, stdout=log, stderr=subprocess.STDOUT)\n"
        "    for _ in range(600):\n"
        "        try:\n"
        "            if requests.get(f'http://127.0.0.1:{port}/health', timeout=2).json().get('status') == 'ok':\n"
        "                print(model, 'ready on GPU', gpu); return p\n"
        "        except Exception: pass\n"
        "        if p.poll() is not None: break\n"
        "        time.sleep(2)\n"
        "    raise RuntimeError(open(log.name).read()[-3000:])\n"
        "def start_safe(model, gpu, port, ctx=32768, par=4, fallback=16384):\n"
        "    try: return start(model, gpu, port, ctx, par)\n"
        "    except RuntimeError as e:  # not enough GPU memory: smaller shared context\n"
        "        print('retrying with a smaller context:', str(e)[-300:]); return start(model, gpu, port, fallback, par)\n"
        "def stop(p):\n"
        "    p.terminate(); p.wait(60)\n"
        "RUN = f'cd {W} && python scripts/p2_d_run.py'"))

    cells.append(code(
        "# 7. Smoke test: 2 queries through every stage, into a separate folder (skipped when resuming)\n"
        "if RESUMING:\n"
        "    print('resuming an earlier run: smoke test skipped')\n"
        "else:\n"
        "    p0 = start('rewriter', 0, 8080); p1 = start('qwen', 1, 8081)\n"
        "    !{RUN} rewrites --url http://127.0.0.1:8080 --name llama31-8b --n 2 --out /kaggle/working/smoke\n"
        "    !{RUN} judge --url http://127.0.0.1:8081 --name qwen35-9b --n 2 --out /kaggle/working/smoke\n"
        "    stop(p1); p1 = start('gemma', 1, 8081)\n"
        "    !{RUN} judge --url http://127.0.0.1:8081 --name gemma4-12b --n 2 --out /kaggle/working/smoke\n"
        "    stop(p0); stop(p1)\n"
        "    !tail -c 1500 /kaggle/working/smoke/judge_gemma4-12b.jsonl"))

    cells.append(code(
        "# 8. The full run (500 queries). Two GPUs work in parallel; everything resumes.\n"
        "import threading\n"
        "os.environ['P2_DEADLINE'] = str(T_START + 11 * 3600)  # stop cleanly before Kaggle's 12 h limit\n"
        "def lane(steps):\n"
        "    for cmd in steps:\n"
        "        print('>>', cmd, flush=True)\n"
        "        r = subprocess.run(cmd, shell=True)\n"
        "        if r.returncode: print('FAILED', cmd, flush=True)\n"
        "J = lambda name, port, vs: (f'{RUN} judge --url http://127.0.0.1:{port} --name {name} --variants {vs}')\n"
        "# Gemma is the slow judge, so its V1q work is split between the two GPUs.\n"
        "# A call already saved in ANY of a judge's files is skipped, so re-runs only do what is missing.\n"
        "def gpu0():\n"
        "    p = start_safe('rewriter', 0, 8080)\n"
        "    lane([f'{RUN} rewrites --url http://127.0.0.1:8080 --name llama31-8b']); stop(p)\n"
        "    p = start_safe('qwen', 0, 8080); lane([J('qwen35-9b', 8080, 'V2,V3')]); stop(p)\n"
        "    p = start_safe('gemma', 0, 8080)\n"
        "    lane([J('gemma4-12b', 8080, 'V2,V3'), J('gemma4-12b', 8080, 'V1q') + ' --part 0/2']); stop(p)\n"
        "def gpu1():\n"
        "    p = start_safe('qwen', 1, 8081); lane([J('qwen35-9b', 8081, 'V0,V1,V1q')]); stop(p)\n"
        "    p = start_safe('gemma', 1, 8081)\n"
        "    lane([J('gemma4-12b', 8081, 'V0,V1'), J('gemma4-12b', 8081, 'V1q') + ' --part 1/2']); stop(p)\n"
        "t0, t1 = threading.Thread(target=gpu0), threading.Thread(target=gpu1)\n"
        "t0.start(); t1.start(); t0.join(); t1.join()\n"
        "# Retry: the few calls with very long product lists failed with 4 calls sharing the memory.\n"
        "# Each model now gets ONE slot with a large context, and only the missing calls are run.\n"
        "ALL = 'V0,V1,V1q,V2,V3'\n"
        "def retry0():\n"
        "    p = start_safe('qwen', 0, 8080, ctx=65536, par=1, fallback=32768); lane([J('qwen35-9b', 8080, ALL)]); stop(p)\n"
        "def retry1():\n"
        "    p = start_safe('gemma', 1, 8081, ctx=49152, par=1, fallback=32768); lane([J('gemma4-12b', 8081, ALL)]); stop(p)\n"
        "t0, t1 = threading.Thread(target=retry0), threading.Thread(target=retry1)\n"
        "t0.start(); t1.start(); t0.join(); t1.join()"))

    cells.append(code(
        "# 9. Fact check (NLI) and analysis\n"
        "!cd {W} && pip -q install 'transformers>=4.45' sentencepiece\n"
        "!{RUN} nli\n"
        "!{RUN} analyse"))

    cells.append(code(
        "# 10. One zip with everything, shown in the Output tab\n"
        "shutil.make_archive('/kaggle/working/p2_outputs', 'zip', W / 'results/p2')\n"
        "!ls -la /kaggle/working/p2_outputs.zip"))

    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}}}
    out = ROOT / "notebooks/p2_kaggle.ipynb"
    out.parent.mkdir(exist_ok=True)
    json.dump(nb, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
