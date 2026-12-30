# Replace the pilot launch cell after attaching the previous Kaggle output.
import time
started = time.monotonic()
launch('run.py', 'ece')
prepare = "import run; run.check_pilot(); [run.get_ready(n) for n in run.rp.NEW + run.rp.KNOWN]"
workers = []
try:
    launch('-c', prepare)
    for s in (1, 2):
        code = f"""import run
run.check_pilot()
run.deadline = {started + 10.5*3600}
run.get_ready = lambda name: None  # both splits already prepared above
try:
    run.execute({s}, False)
except run.Timeout:
    print('Resume seed {s} from this output')
"""
        workers.append(subprocess.Popen([sys.executable, '-B', '-u', '-c', code], cwd=work,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(s-1))))
    print('Seed worker exits', [w.wait() for w in workers])
except subprocess.CalledProcessError as exc:
    print('Preparation failed, preserving partial results', exc)
finally:
    launch('run.py', 'report')
