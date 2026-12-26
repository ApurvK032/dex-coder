"""Keeps the study from using up a shared machine's memory. Acts only on processes started by this study's
run_study.py: (1) the kernel would kill them before anyone else's; (2) when free memory falls below
FLOOR_GB, the agent script that uses the most is killed, and the agent sees "exit code -9"."""
import os, signal, time
FLOOR_GB, UID, PAGE = 15, os.getuid(), os.sysconf("SC_PAGE_SIZE")

def available():
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) / 2**20

def mine():
    """{pid: (ppid, rss_gb, command)} of this user's processes."""
    out = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.stat(f"/proc/{d}").st_uid != UID: continue
                s = open(f"/proc/{d}/stat").read(); f = s[s.rindex(")") + 2:].split()
                out[int(d)] = (int(f[1]), int(f[21]) * PAGE / 2**30, open(f"/proc/{d}/cmdline").read().replace("\0", " "))
            except (OSError, ValueError): pass
    return out

def tree(ps, root):
    kids = {}
    for p, (pp, _, _) in ps.items(): kids.setdefault(pp, []).append(p)
    todo, seen = [root], []
    while todo:
        p = todo.pop(); seen.append(p); todo += kids.get(p, [])
    return seen

def adj(pid, value):
    try:
        with open(f"/proc/{pid}/oom_score_adj", "r+") as f:
            if int(f.read()) < value: f.seek(0); f.write(str(value))
    except (OSError, ValueError): pass

def scan():
    ps = mine(); scripts = []
    for r in [p for p, (_, _, c) in ps.items() if "scripts/fault_study/run_study.py configs/" in c and "python" in c.split(" ")[0]]:
        for p in tree(ps, r):
            if p not in ps: continue
            boxed = "bwrap" in ps[p][2].split(" ")[0] and "bwrap" not in ps.get(ps[p][0], (0, 0, ""))[2].split(" ")[0]
            if boxed: scripts.append((sum(ps[q][1] for q in tree(ps, p) if q in ps), p, ps[p][0]))
            adj(p, 500)
    for _, p, _ in scripts:
        for q in tree(ps, p): adj(q, 1000)
    return ps, sorted(scripts, reverse=True)

def say(*a): print(time.strftime("%F %T"), *a, flush=True)

say("guard started, free", round(available(), 1), "GB"); last, low = 0, 99
while not os.path.exists("outputs/logs/main.done"):
    free = available(); low = min(low, free)
    if free < FLOOR_GB:
        ps, scripts = scan()
        if scripts and scripts[0][0] > 1:
            gb, pid, parent = scripts[0]
            try: os.kill(pid, signal.SIGKILL)
            except OSError: pass
            run = ps[parent][2].split("--run-id ")[-1].split(" ")[0]
            say(f"KILLED a script of {run}: {gb:.1f} GB, free memory was {free:.1f} GB"); time.sleep(0.5)
    elif time.time() - last > 1:
        scan()
        if int(time.time()) // 300 != int(last) // 300: say(f"free {free:.1f} GB, lowest since last line {low:.1f} GB"); low = 99
        last = time.time()
    time.sleep(0.2)
