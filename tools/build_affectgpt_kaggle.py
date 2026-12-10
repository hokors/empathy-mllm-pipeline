"""Builds notebooks/affectgpt_runs_kaggle.ipynb: AffectGPT (Lian et al., 2025) on Kaggle's free 2x T4,
same run folders / prompts / answer format as the Gemini and Qwen runs.
  python tools/build_affectgpt_kaggle.py notebooks/affectgpt_runs_kaggle.ipynb [worker_out.py]"""
import json
import sys

MD, CODE = "markdown", "code"

WORKER = r'''import os, sys, glob, time, csv, io, contextlib, subprocess
from argparse import Namespace

APP = '/tmp/affectgpt/AffectGPT'
CFG = 'mercaptionplus_outputhybird_bestsetup_bestfusion_frame_lz'
EPOCH = 30
MAX_NEW_TOKENS = 400
MAX_LENGTH = 2000          # prompt + answer tokens (AffectGPT's own inference uses 2000)
# AV / TAV prompt layout. Default = AffectGPT's own training layout (multiframe_audio_frame_text):
# merged audio+video token, then audio token, then frame token, then the question.
AV_LAYOUT = os.environ.get('AV_LAYOUT', 'multi_audio_frame')
NEEDED = {'T': [], 'TA': ['audio'], 'TV': ['frame'], 'AV': ['frame', 'audio'], 'TAV': ['frame', 'audio']}


def parts(mode):
    """-> (multi, audio, frame) placeholders used in the prompt for this mode."""
    if mode == 'T':
        return False, False, False
    if mode == 'TA':
        return False, True, False
    if mode == 'TV':
        return False, False, True
    return {'multi_audio_frame': (True, True, True), 'audio_frame': (False, True, True),
            'multi': (True, False, False)}[AV_LAYOUT]


def build_prompt(mode, msg):
    """AffectGPT's template (base_dataset.get_prompt_for_multimodal) with our prompt.txt, word for word, as the
    question. prompt.txt already contains the transcript (T/TA/TV/TAV), so no separate <Subtitle> part."""
    multi, audio, frame = parts(mode)
    p = '###Human: '
    if multi:
        p += 'The audio and video merged info is: <Multi><MultiHere></Multi>. '
    if audio:
        p += 'The audio content is as follows: <Audio><AudioHere></Audio>. '
    if frame:
        p += ('Meanwhile, w' if audio else 'W') + 'e uniformly sample raw frames from the video: <Video><FrameHere></Video>. '
    return p + f'Now, please answer my question based on all the provided information. {msg} ###Assistant: '


def folder_inputs(folder):
    """-> (mode, prompt text, video path or None, audio source or None). TA = .mp3; TV = muted .mp4;
    AV/TAV = .mp4 with sound (its sound track is the audio)."""
    mode = os.path.basename(folder).split('-')[0]
    msg = open(os.path.join(folder, 'prompt.txt'), encoding='utf-8').read().strip()
    mp4 = sorted(glob.glob(os.path.join(folder, '*.mp4')))
    mp3 = sorted(glob.glob(os.path.join(folder, '*.mp3')))
    video = mp4[0] if mp4 and mode in ('TV', 'AV', 'TAV') else None
    audio = mp3[0] if mode == 'TA' else (mp4[0] if mode in ('AV', 'TAV') else None)
    return mode, msg, video, audio


def to_wav(src, dst):
    """16 kHz mono wav with ffmpeg (newer torchaudio can't read mp3/mp4 directly)."""
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-vn', '-ac', '1', '-ar', '16000', dst],
                   check=True)
    return dst


def answered(folder):
    p = os.path.join(folder, 'answer.txt')
    return os.path.exists(p) and bool(open(p, encoding='utf-8').read().strip())


def my_folders(runs, shard, nshards, only=None):
    folders = sorted(d for d in glob.glob(os.path.join(runs, '*-*')) if os.path.isdir(d))
    if only:
        folders = [d for d in folders if os.path.basename(d) in only]
    return [d for k, d in enumerate(folders) if k % nshards == shard]


def load_affectgpt():
    """Same steps as AffectGPT's inference_sample.py, for the frame checkpoint at epoch 30."""
    import torch
    cfg = Config(Namespace(cfg_path=f'train_configs/{CFG}.yaml', options=[f'inference.test_epoch={EPOCH}']))
    model_cfg, inference_cfg = cfg.model_cfg, cfg.inference_cfg
    ckpts = glob.glob(f'output/{CFG}/{CFG}*/checkpoint_{EPOCH:06d}*.pth')
    assert len(ckpts) == 1, f'checkpoint not found: {ckpts}'
    model_cfg.ckpt_3 = ckpts[0]
    model = registry.get_model_class(model_cfg.arch).from_config(model_cfg)
    model = model.to('cuda:0').eval()
    chat = Chat(model, model_cfg, device='cuda:0')
    ds = MER2025OV_Dataset()
    ds.vis_processor, ds.img_processor = BaseProcessor(), BaseProcessor()
    vis_cfg, img_cfg = inference_cfg.get('vis_processor'), inference_cfg.get('img_processor')
    if vis_cfg is not None:
        ds.vis_processor = registry.get_processor_class(vis_cfg.train.name).from_config(vis_cfg.train)
    if img_cfg is not None:
        ds.img_processor = registry.get_processor_class(img_cfg.train.name).from_config(img_cfg.train)
    ds.n_frms = model_cfg.vis_processor.train.n_frms
    return torch, chat, ds, os.path.basename(ckpts[0])


def run_one(torch, chat, ds, folder, tmp):
    mode, msg, video, audio_src = folder_inputs(folder)
    ds.needed_data = NEEDED[mode]
    audio = to_wav(audio_src, os.path.join(tmp, 'clip.wav')) if audio_src else None
    sample = ds.read_frame_face_audio_text(video, None, audio, None)          # file decoding: not timed (as for Qwen)
    prompt = build_prompt(mode, msg)
    n_in = len(chat.to_token_ids(chat.replace_token_for_multimodal(prompt), MAX_LENGTH))
    if n_in + MAX_NEW_TOKENS > MAX_LENGTH:
        raise RuntimeError(f'prompt too long ({n_in} tokens): AffectGPT would cut off its start')
    torch.cuda.synchronize()
    t0 = time.time()                                                          # timed: encoders + generation
    with torch.no_grad():
        a_hid, a_llm = chat.postprocess_audio(sample)
        f_hid, f_llm = chat.postprocess_frame(sample)
        _, m_llm = chat.postprocess_multi(f_hid, a_hid)
        img_list = {'audio': a_llm, 'frame': f_llm, 'face': None, 'image': None, 'multi': m_llm}
        with contextlib.redirect_stdout(io.StringIO()):                       # answer_sample prints the whole prompt
            answer = chat.answer_sample(prompt=prompt, img_list=img_list, num_beams=1, do_sample=False,
                                        temperature=1.0, top_p=1.0, max_new_tokens=MAX_NEW_TOKENS,
                                        max_length=MAX_LENGTH)
    torch.cuda.synchronize()
    secs = time.time() - t0
    n_out = len(chat.tokenizer(answer, add_special_tokens=False).input_ids)
    return answer, secs, n_in, n_out


def main(runs, shard, nshards, only=None):
    torch, chat, ds, ckpt = load_affectgpt()
    print(f'[gpu{shard}] loaded {ckpt}, {torch.cuda.memory_allocated() / 1e9:.1f} GB, AV/TAV layout {AV_LAYOUT}', flush=True)
    open(os.path.join(runs, f'loaded_{shard}'), 'w').close()
    tmp = f'/tmp/affectgpt_tmp_{shard}'
    os.makedirs(tmp, exist_ok=True)
    todo = [d for d in my_folders(runs, shard, nshards, only) if not answered(d)]
    print(f'[gpu{shard}] {len(todo)} to run', flush=True)
    t_start = time.time()
    for i, d in enumerate(todo, 1):
        name = os.path.basename(d)
        try:
            answer, secs, n_in, n_out = run_one(torch, chat, ds, d, tmp)
        except Exception as e:
            with open(os.path.join(runs, f'errors_{shard}.txt'), 'a', encoding='utf-8') as fh:
                fh.write(f'{name}: {type(e).__name__}: {e}\n')
            print(f'[gpu{shard}] [{i}/{len(todo)}] {name}: ERROR {type(e).__name__}: {str(e)[:200]}', flush=True)
            torch.cuda.empty_cache()
            continue
        with open(os.path.join(d, 'answer.txt'), 'w', encoding='utf-8') as fh:
            fh.write(answer.strip() or '(empty reply)')
        tpath = os.path.join(runs, f'timing_{shard}.csv')
        new = not os.path.exists(tpath)
        with open(tpath, 'a', encoding='utf-8', newline='') as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(['chat', 'seconds', 'input_tokens', 'output_tokens', 'gpu', 'av_layout'])
            w.writerow([name, round(secs, 2), n_in, n_out, shard, AV_LAYOUT])
        torch.cuda.empty_cache()
        left = (time.time() - t_start) / i * (len(todo) - i)
        print(f'[gpu{shard}] [{i}/{len(todo)}] {name}: {secs:.1f}s, ~{left / 60:.0f} min left', flush=True)
    print(f'[gpu{shard}] done', flush=True)


if __name__ == '__main__':
    # same imports as AffectGPT's inference_sample.py (they register the model, processors and datasets)
    sys.path.insert(0, APP)
    os.chdir(APP)                                   # config.py uses paths relative to the AffectGPT folder
    import decord
    decord.bridge.set_bridge('torch')
    from my_affectgpt.tasks import *  # noqa: F401,F403
    from my_affectgpt.models import *  # noqa
    from my_affectgpt.runners import *  # noqa
    from my_affectgpt.processors import *  # noqa
    from my_affectgpt.datasets.builders import *  # noqa
    from my_affectgpt.common.config import Config
    from my_affectgpt.common.registry import registry
    from my_affectgpt.conversation.conversation_video import Chat
    from my_affectgpt.datasets.builders.image_text_pair_builder import *  # noqa  (provides MER2025OV_Dataset)
    only = [x for x in sys.argv[4].split(',') if x] if len(sys.argv) > 4 else None
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), only)
'''

CELLS = [
(MD, """# AffectGPT on Kaggle (free 2× T4)

Same clips, prompts, files and answer format as the Gemini and Qwen runs, so all three are scored the same way.

* **Input**: the run folders made by `tools/make_manual_batches.py --batch 1` (365 folders, `T-01` … `TAV-73`, each with
  `prompt.txt` + that mode's media). The `qwen-runs` dataset works too: the prompts are identical.
* **Prompt**: our `prompt.txt`, word for word, placed as the question inside AffectGPT's own prompt template.
* **Media per mode**: T transcript only · TA audio · TV muted video (8 frames) · AV / TAV video frames + its sound
  (+ AffectGPT's merged audio-video token, as in its training layout).
* **Output**: `answer.txt` per folder + `timing.csv` → `tools/collect_manual_answers.py` → `affectgpt.csv`.

**Model**: AffectGPT (Lian et al., ICML 2025), checkpoint `mercaptionplus_outputhybird_bestsetup_bestfusion_frame_lz`,
epoch 30, from Hugging Face `MERChallenge/AffectGPT` (Qwen2.5-7B-Instruct + CLIP ViT-L/14 + chinese-HuBERT-large).
**Settings**: LLM in 4-bit NF4 (fp16 doesn't fit a 16 GB T4), greedy decoding, max 400 new tokens, 8 frames per clip,
one copy of the model per GPU.

**Kaggle settings (right panel)**: Accelerator **GPU T4 x2** · Internet **On** · **Add Input**: your run-folders
dataset (and, only if a run stopped halfway, your earlier `affectgpt_answers.zip`).

Run the cells **in order**. Cell 9 tests all 5 modes; **send Claude a screenshot of it** before the full run."""),

(MD, "## 1. Check the GPUs (should list 2 × Tesla T4)"),
(CODE, "!nvidia-smi --query-gpu=index,name,memory.total --format=csv"),

(MD, """## 2. Copy the run folders into a writable place
Kaggle inputs are read-only. If you attached an earlier `affectgpt_answers.zip`, its answers are put back so finished clips are skipped."""),
(CODE, """import os, glob, shutil, zipfile
RUNS = '/kaggle/working/affectgpt_runs'
if not os.path.isdir(RUNS):
    hits = glob.glob('/kaggle/input/**/T-01/prompt.txt', recursive=True)
    if not hits:  # zip attached without being unpacked
        for z in glob.glob('/kaggle/input/**/*.zip', recursive=True):
            if 'answers' not in os.path.basename(z):
                zipfile.ZipFile(z).extractall('/kaggle/working/_unzipped')
        hits = glob.glob('/kaggle/working/_unzipped/**/T-01/prompt.txt', recursive=True)
    assert hits, 'run folders not found: Add Input -> your run-folders dataset'
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), RUNS)
    for f in ['answer.txt']:  # start clean even if the dataset was made from a finished run
        for d in glob.glob(os.path.join(RUNS, '*-*')):
            open(os.path.join(d, f), 'w').close()
for z in glob.glob('/kaggle/input/**/affectgpt_answers*.zip', recursive=True):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.endswith('answer.txt') and zf.read(n).strip():
                dst = os.path.join(RUNS, *n.split('/')[1:])
                if os.path.isdir(os.path.dirname(dst)):
                    open(dst, 'wb').write(zf.read(n))
            elif os.path.basename(n).startswith('timing') and n.endswith('.csv'):
                open(os.path.join(RUNS, 'timing_prev.csv'), 'wb').write(zf.read(n))
    print('restored answers from', z)
folders = sorted(d for d in glob.glob(os.path.join(RUNS, '*-*')) if os.path.isdir(d))
done = sum(bool(open(os.path.join(d, 'answer.txt'), encoding='utf-8').read().strip()) for d in folders)
print(f'{len(folders)} folders (should be 365), {done} already answered')"""),

(MD, "## 3. Get AffectGPT's code and install its libraries (~3 min; red dependency warnings are normal)"),
(CODE, """WORK = '/tmp/affectgpt'           # /tmp has more disk than /kaggle/working (20 GB cap)
APP = f'{WORK}/AffectGPT'
if not os.path.isdir(APP):
    !git clone -q --depth 1 https://github.com/zeroQiaoba/AffectGPT.git {WORK}
!pip install -q transformers==4.49.0 tokenizers==0.21.0 peft==0.13.2 accelerate bitsandbytes decord omegaconf timm einops iopath webdataset sentencepiece soundfile librosa opencv-python-headless ftfy pytorchvideo"""),

(MD, """## 4. Small compatibility patches (each line should print OK)
AffectGPT was written for torch 2.4 / Python 3.10; Kaggle has newer versions. These change nothing about the model."""),
(CODE, """import re
# (a) load the 7B LLM in 4-bit so it fits a 16 GB T4
p = f'{APP}/my_affectgpt/models/affectgpt.py'
s = open(p, encoding='utf-8').read()
if 'BitsAndBytesConfig' not in s:
    s, n = re.subn(
        r"(AutoModelForCausalLM\\.from_pretrained\\(\\s*config\\.PATH_TO_LLM\\[llama_model_name\\],\\s*torch_dtype=torch\\.float16)(\\s*\\))",
        r"\\1, quantization_config=__import__('transformers').BitsAndBytesConfig(load_in_4bit=True, "
        r"bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16), device_map={'': 0}\\2", s, flags=re.S)
    open(p, 'w', encoding='utf-8').write(s)
print('OK   4-bit LLM' if 'BitsAndBytesConfig' in open(p, encoding='utf-8').read() else 'MISS 4-bit LLM')

# (b) AffectGPT refuses torch versions other than 2.1 / 2.4 in maybe_autocast
p = f'{APP}/my_affectgpt/models/blip2.py'
s = open(p, encoding='utf-8').read().replace("assert 1==0, f'unsupport torch version'",
                                             "return torch.amp.autocast('cuda', dtype=dtype)")
open(p, 'w', encoding='utf-8').write(s)
print('OK   autocast' if "return torch.amp.autocast('cuda', dtype=dtype)" in s else 'MISS autocast')

# (c) pytorchvideo imports a torchvision module that was renamed
import torchvision.transforms as _tvt
shim = os.path.join(os.path.dirname(_tvt.__file__), 'functional_tensor.py')
if not os.path.exists(shim):
    open(shim, 'w').write('import sys\\nfrom torchvision.transforms import _functional_tensor as _m\\nsys.modules[__name__] = _m\\n')
print('OK   torchvision shim')

# (d) the dataset class reads a subtitle file at start-up; an empty one is enough (subtitles come from prompt.txt)
p = f'{WORK}/dataset/mer2025-dataset/subtitle_chieng.csv'
os.makedirs(os.path.dirname(p), exist_ok=True)
if not os.path.exists(p):
    open(p, 'w').write('name,english\\n')
print('OK   subtitle file')

# (e) peft 0.13 reads 8-bit layer settings that newer bitsandbytes no longer has (only matters for 8-bit)
import importlib.util
p = os.path.join(os.path.dirname(importlib.util.find_spec('peft').origin), 'tuners', 'lora', 'bnb.py')
s = open(p, encoding='utf-8').read()
s2 = re.sub(r"target\\.state\\.(\\w+)", r"getattr(target.state, '\\1', None)", s)
s2 = s2.replace('"index": target.index', '"index": getattr(target, "index", None)')
open(p, 'w', encoding='utf-8').write(s2)
print('OK   peft 8-bit fix')"""),

(MD, "## 5. Download the weights once (~22 GB, ~10 min)"),
(CODE, """from huggingface_hub import snapshot_download, hf_hub_download
os.makedirs(f'{APP}/models', exist_ok=True)
snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_dir=f'{APP}/models/Qwen2.5-7B-Instruct',
                  allow_patterns=['*.json', '*.safetensors', '*.txt'])
snapshot_download('openai/clip-vit-large-patch14', local_dir=f'{APP}/models/clip-vit-large-patch14',
                  allow_patterns=['*.json', '*.txt', 'model.safetensors'])
snapshot_download('TencentGameMate/chinese-hubert-large', local_dir=f'{APP}/models/chinese-hubert-large')
CFG = 'mercaptionplus_outputhybird_bestsetup_bestfusion_frame_lz'
print(hf_hub_download('MERChallenge/AffectGPT', f'{CFG}/{CFG}_20250408110/checkpoint_000030_loss_0.751.pth',
                      local_dir=f'{APP}/output'))
!du -sh {APP}/models/* {APP}/output"""),

(MD, "## 6. Write the worker script"),
(CODE, "%%writefile /kaggle/working/affectgpt_worker.py\n" + WORKER),

(MD, "## 7. Import check (installs anything missing; should end with `imports OK`)"),
(CODE, """import subprocess, sys
PIP_NAME = {'cv2': 'opencv-python-headless', 'sklearn': 'scikit-learn', 'whisper': 'openai-whisper', 'yaml': 'pyyaml',
            'PIL': 'pillow', 'skimage': 'scikit-image'}
check = ('import sys, os; sys.path.insert(0, "%s"); os.chdir("%s"); import inference_sample' % (APP, APP))
tried = set()
for attempt in range(12):
    r = subprocess.run([sys.executable, '-c', check], capture_output=True, text=True)
    if r.returncode == 0:
        print('imports OK'); break
    m = re.search(r"No module named '([^']+)'", r.stderr)
    top = m.group(1).split('.')[0] if m else None
    if not m or top in tried:
        print(r.stderr[-3000:]); print('-> send this to Claude'); break
    tried.add(top)
    print('installing missing module:', top)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', PIP_NAME.get(top, top)])"""),

(MD, """## 8. The launcher (just run this cell; it doesn't start anything yet)
One worker per GPU (the second waits until the first has loaded) and prints progress every minute."""),
(CODE, """import time, torch

def launch(only=None, layout='multi_audio_frame'):
    n = max(1, torch.cuda.device_count())
    for f in glob.glob(os.path.join(RUNS, 'loaded_*')):
        os.remove(f)
    procs, logs = [], []
    for g in range(n):
        log = f'/kaggle/working/worker_{g}.log'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED='1', AV_LAYOUT=layout)
        procs.append(subprocess.Popen([sys.executable, '/kaggle/working/affectgpt_worker.py', RUNS, str(g), str(n),
                                       ','.join(only or [])], stdout=open(log, 'w'), stderr=subprocess.STDOUT, env=env))
        logs.append(log)
        while g < n - 1 and not os.path.exists(os.path.join(RUNS, f'loaded_{g}')) and procs[-1].poll() is None:
            time.sleep(5)
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        for log in logs:
            lines = open(log, encoding='utf-8', errors='replace').read().strip().splitlines()
            print(lines[-1] if lines else f'{log}: starting...')
    for log in logs:
        print(f'===== {log} (last lines)')
        print('\\n'.join(open(log, encoding='utf-8', errors='replace').read().splitlines()[-6:]))

def answer(name):
    return open(os.path.join(RUNS, name, 'answer.txt'), encoding='utf-8').read().strip()

def reset(names):
    for n in names:
        open(os.path.join(RUNS, n, 'answer.txt'), 'w').close()

print(torch.cuda.device_count(), 'GPU(s) ready')"""),

(MD, """## 9. TEST all 5 modes on clip 01 (~10 min)
Every answer should look like `[{"clip_id": ..., "label": ..., "main_modality": ..., "explanation": ...}]`.
If AV/TAV come back empty with AffectGPT's own layout, the cell tries the two other layouts by itself and keeps the first
that answers. **Send Claude a screenshot of the whole output.** The test answers are cleared at the end, so the full run
redoes these 5 clips with the final settings."""),
(CODE, """TEST = ['T-01', 'TA-01', 'TV-01', 'AV-01', 'TAV-01']
ok = lambda n: '"label"' in answer(n)
for f in glob.glob(os.path.join(RUNS, 'timing_*.csv')) + glob.glob(os.path.join(RUNS, 'errors_*.txt')):
    os.remove(f)
reset(TEST)
AV_LAYOUT = None
for layout in ['multi_audio_frame', 'audio_frame', 'multi']:
    names = TEST if layout == 'multi_audio_frame' else ['AV-01', 'TAV-01']
    reset(names)
    print(f'\\n########## layout for AV/TAV: {layout}')
    launch(only=names, layout=layout)
    for n in names:
        print(f'\\n===== {n}\\n{answer(n) or "(nothing written: see errors below)"}')
    if ok('AV-01') and ok('TAV-01'):
        AV_LAYOUT = layout
        break
for f in glob.glob(os.path.join(RUNS, 'errors_*.txt')):
    print('\\n=====', os.path.basename(f)); print(open(f, encoding='utf-8').read())
for f in glob.glob(os.path.join(RUNS, 'timing_*.csv')):
    print('\\n=====', os.path.basename(f)); print(open(f, encoding='utf-8').read())
print('\\nT/TA/TV OK:', all(ok(n) for n in ['T-01', 'TA-01', 'TV-01']), '| AV/TAV layout to use:', AV_LAYOUT)
reset(TEST)
for f in glob.glob(os.path.join(RUNS, 'timing_*.csv')) + glob.glob(os.path.join(RUNS, 'errors_*.txt')):
    os.remove(f)"""),

(MD, """## 10. FULL RUN (all 365, roughly 1 h)
Run it in this session after the test (keep the tab open), or use **Save Version → Save & Run All** (it re-runs the test first).
Finished clips are skipped, so if it stops you can just run this cell again."""),
(CODE, """assert AV_LAYOUT, 'Run cell 9 (the test) first; it picks the AV/TAV layout'
print('AV/TAV layout:', AV_LAYOUT)
launch(layout=AV_LAYOUT)"""),

(MD, "## 11. Package the answers → download `affectgpt_answers.zip` from Output → /kaggle/working"),
(CODE, """import csv
folders = sorted(d for d in glob.glob(os.path.join(RUNS, '*-*')) if os.path.isdir(d))
done = sum(bool(open(os.path.join(d, 'answer.txt'), encoding='utf-8').read().strip()) for d in folders)
empty = [os.path.basename(d) for d in folders if open(os.path.join(d, 'answer.txt'), encoding='utf-8').read().strip() == '(empty reply)']
print(f'{done}/{len(folders)} answered; {len(empty)} empty replies {empty[:20]}')
rows = []
for f in sorted(glob.glob(os.path.join(RUNS, 'timing_*.csv'))):
    rows += list(csv.reader(open(f, encoding='utf-8')))[1:]
with open(os.path.join(RUNS, 'timing.csv'), 'w', encoding='utf-8', newline='') as fh:
    w = csv.writer(fh); w.writerow(['chat', 'seconds', 'input_tokens', 'output_tokens', 'gpu', 'av_layout'])
    w.writerows(sorted(rows))
errs = ''.join(open(f, encoding='utf-8').read() for f in sorted(glob.glob(os.path.join(RUNS, 'errors_*.txt'))))
if errs:
    open(os.path.join(RUNS, 'errors.txt'), 'w', encoding='utf-8').write(errs)
    print('errors:\\n' + errs[-2000:])
out = '/kaggle/working/affectgpt_answers.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in folders:
        z.write(os.path.join(d, 'answer.txt'), f'affectgpt_runs/{os.path.basename(d)}/answer.txt')
    for extra in ['run_sheet.csv', 'timing.csv', 'errors.txt']:
        if os.path.exists(os.path.join(RUNS, extra)):
            z.write(os.path.join(RUNS, extra), f'affectgpt_runs/{extra}')
print('saved', out)
os.chdir('/kaggle/working')
from IPython.display import FileLink
FileLink('affectgpt_answers.zip')"""),
]


def build(path):
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
          "cells": []}
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == CODE:
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


EIGHT_BIT = [  # --8bit: same notebook, LLM in 8-bit (LLM.int8) instead of 4-bit NF4, separate answers zip
    ("BitsAndBytesConfig(load_in_4bit=True, \"\n        r\"bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16)",
     "BitsAndBytesConfig(load_in_8bit=True\"\n        r\")"),
    ("4-bit NF4 (fp16 doesn't fit a 16 GB T4)", "8-bit LLM.int8 (fp16 doesn't fit a 16 GB T4)"),
    ("4-bit", "8-bit"),
    ("affectgpt_answers", "affectgpt8bit_answers"),
    ("`affectgpt.csv`", "`affectgpt_8bit.csv`"),
]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--8bit"]
    if "--8bit" in sys.argv:
        for i, (kind, src) in enumerate(CELLS):
            for a, b in EIGHT_BIT:
                src = src.replace(a, b)
            CELLS[i] = (kind, src)
    if len(args) > 1:
        open(args[1], "w", encoding="utf-8").write(WORKER)
    build(args[0])
    print("written", args[0])
