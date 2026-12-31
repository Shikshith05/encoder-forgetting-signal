"""Build shuffled.ipynb without changing the original notebook or its CSVs."""
import ast
import base64
import io
import json
from pathlib import Path
import zipfile

here = Path(__file__).resolve().parent
nb = json.loads((here / "kaggle.ipynb").read_text())
line = next(x for x in nb["cells"][1]["source"] if x.startswith("payload = "))
old = zipfile.ZipFile(io.BytesIO(base64.b64decode(ast.literal_eval(line.split("=", 1)[1].strip()))))
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for name in old.namelist():
        assert (here.parents[1] / name).read_bytes() == old.read(name), name
        z.writestr(name, old.read(name))
    for name in ("shuffled.py", "test_shuffled.py", "all_runs.csv"):
        z.write(here / name, "experiments/seed_test/" + name)

cells = [
    """# ViT-B/32 training order. Internet and two T4 GPUs required.
# To resume, attach just the last shuffled_output as a notebook input.
%pip install -q open_clip_torch==3.3.0 timm==1.0.22 pyarrow""",
    """import base64, io, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
deadline = time.monotonic() + 10.5*3600
root = Path('/tmp/shreyas_order')
work = root / 'experiments/seed_test'
out = Path('/kaggle/working/shuffled_output')
if not out.exists():
    previous = list(Path('/kaggle/input').rglob('shuffled_output'))
    assert len(previous) <= 1
    if previous:
        shutil.copytree(previous[0], out)
out.mkdir(exist_ok=True)
os.environ['SHUFFLED_OUT'] = str(out)
payload = """ + repr(base64.b64encode(buf.getvalue()).decode()) + """
zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))).extractall(root)
def launch(*args):
    subprocess.run([sys.executable, '-B', '-u', *args], cwd=work, check=True)
launch('test_shuffled.py')
def workers(stage):
    launch('shuffled.py', 'prepare', stage)
    procs = [subprocess.Popen([sys.executable, '-B', '-u', 'shuffled.py', stage, str(s), str(deadline)],
             cwd=work, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(s-1))) for s in (1, 2)]
    codes = [p.wait() for p in procs]
    print(stage, 'worker exits', codes, flush=True)
    if any(codes):
        raise RuntimeError(f'{stage} failed: {codes}')""",
    """# No full worker may start before both pilot rows pass validation.
try:
    workers('pilot')
    launch('shuffled.py', 'export')
except Exception as error:
    print('STOP. Pilot did not pass.', error)
else:
    print('PILOT PASS. Starting remaining pairs.', flush=True)
    try:
        workers('full')
    except Exception as error:
        print('Interrupted. Retaining finished pairs for resume.', error)
    finally:
        launch('shuffled.py', 'export')"""
]
for cell, source in zip(nb["cells"], cells, strict=True):
    cell["source"] = source.splitlines(True)
    if not source.startswith("# ViT"):
        compile(source, "<cell>", "exec")
(here / "shuffled.ipynb").write_text(json.dumps(nb))
