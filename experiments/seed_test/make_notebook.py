"""Build a self-contained Kaggle notebook from the local source snapshot."""
import base64
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[2]
payload = io.BytesIO()
with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as z:
    for pattern in [
        "src/*.py", "configs/config.yaml", "experiments/seed_test/*.py",
        "experiments/forgetting_formula/{common_ff,final_test,s2_pairs,s4_params}.py",
        "experiments/forgetting_formula/results/gtsrb_classes.json",
        "experiments/forgetting_profile/{run_profile,method,fetch}.py",
        "experiments/forgetting_profile/confirm/{run_confirm.py,data.py,datasets.json,known_runs.csv,results/runs.csv,results/score.json}",
    ]:
        if "{" in pattern:
            prefix, rest = pattern.split("{")
            names, suffix = rest.split("}")
            paths = [root / (prefix + name + suffix) for name in names.split(",")]
        else:
            paths = sorted(root.glob(pattern))
        for p in paths:
            z.write(p, p.relative_to(root))

code = [
    """# GPU T4 and Internet required. Run pilot first.
# For subsequent versions attach the previous output as input, then set stage to
# 'ece', '1', '2' in turn. Repeat a stage if incomplete.
stage = 'pilot'
%pip install -q open_clip_torch==3.3.0 timm==1.0.22 pyarrow""",
    """import base64, io, os, shutil, subprocess, sys, zipfile
from pathlib import Path
root = Path('/tmp/shreyas')
out = Path('/kaggle/working/seed_test_output')
if not out.exists():
    previous = list(Path('/kaggle/input').rglob('seed_test_output'))
    if len(previous) > 1:
        raise ValueError('Attach only the most recent output')
    if previous:
        shutil.copytree(previous[0], out)
os.environ['SEED_OUT'] = str(out)
payload = """ + repr(base64.b64encode(payload.getvalue()).decode()) + """
zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))).extractall(root)
work = root / 'experiments/seed_test'
def launch(*args):
    subprocess.run([sys.executable, '-B', *args], cwd=work, check=True)
launch('run.py', 'check')
launch('test_seed.py')""",
    "launch('run.py', stage)"
]
cells = [dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=s.splitlines(True)) for s in code]
Path(__file__).with_name("kaggle.ipynb").write_text(json.dumps(dict(cells=cells, nbformat=4, nbformat_minor=4,
    metadata={"kernelspec":dict(name="python3", display_name="Python 3", language="python")})))
