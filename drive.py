"""python drive.py LIB SECONDS SEED CORE[,CORE..] [routines]: one process per core type, restarts after a crash"""
import json, os, subprocess as sp, sys, threading, time, collections
lib, secs, seed, cores = os.path.abspath(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(',')
only = sys.argv[5] if len(sys.argv) > 5 else ''
here = os.path.dirname(os.path.abspath(__file__)); os.makedirs('out', exist_ok=True)
def work(i, core):
    end = time.time() + secs; start = 0; s = seed + i; crashes = []; lines = []; hung = []
    tr = f'out/trace-{core}-{s}'
    while time.time() < end - 2:
        env = dict(os.environ, START=str(start), TRACE=tr, OPENBLAS_CORETYPE=core.split(':')[0])
        try:
            p = sp.run([os.environ.get('FUZZPY', sys.executable), os.path.join(here, 'fuzz.py'), lib, str(end - time.time()), str(s), only], env=env, stdout=sp.PIPE, stderr=sp.PIPE, text=True, timeout=max(20, end - time.time() + 20))
            rc, o, e = p.returncode, p.stdout, p.stderr
        except sp.TimeoutExpired as x:
            rc, o, e = 'hang', (x.stdout or b'').decode() if isinstance(x.stdout, bytes) else (x.stdout or ''), ''
        lines += o.splitlines()
        if rc == 0: break
        t = open(tr).read().split() if os.path.exists(tr) else []
        if not t: lines.append('START FAILED ' + e[-500:]); break
        crashes.append((t[1], int(t[0]), rc)); start = int(t[0]) + 1
        if 'Traceback' in e and 'violation' not in e: lines.append(e[-1500:]); break
    with open(f'out/{core.replace(":", "_")}-{s}.txt', 'w') as f:
        f.write('\n'.join(lines + [json.dumps(dict(crashes=crashes))]))
    c = collections.Counter(x[0] for x in crashes); ex = {}
    for x in crashes: ex.setdefault(x[0], x[1:])
    print(f'### {core} seed {s} crashes {dict(c)} examples {ex}'); print('\n'.join(l[:420] for l in lines if '"done"' not in l)[:int(os.environ.get('SHOW', 2500))]); print([l for l in lines if '"done"' in l][-1:], flush=True)
ts = [threading.Thread(target=work, args=x) for x in enumerate(cores)]
[t.start() for t in ts]; [t.join() for t in ts]
