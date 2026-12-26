import mujoco, numpy as np
from dexcoder.conditions import make_env
from dexcoder.faults import ARM
from dexcoder.tasks import PRACTICE_SEEDS
rng=np.random.default_rng(0)
def dofs(env): return [env.model.jnt_dofadr[env.model.joint(j).id] for j in env.arm_joints]
runs={}
for kind in ("sort","stack"):
  for fault in ("nominal","fault:weak_elbow","fault:unsupported_elbow"):
    env=make_env(kind,fault); rng=np.random.default_rng(1); D=dofs(env); e=ARM.index("elbow")
    sup=[];res=[];err=[];other=[]
    for seed in (100003,100011,100020):
        env.reset_task(seed); home=np.asarray(env.config.home_arm)
        for k in range(12):
            tgt=home+rng.uniform(-.45,.45,7)
            for _ in range(40):
                _,_,te,tr,_=env.step(np.append(tgt,0.0)); d=env.data
                if te or tr: break
            if te or tr: break
            # settled at a new arm pose: support that reaches each joint = gravcomp + anything we applied
            s=d.qfrc_gravcomp[D]+d.qfrc_applied[D]; g=d.qfrc_gravcomp[D]
            sup.append(s[e]); res.append(g[e]); err.append(abs(d.qpos[env._arm_adr[e]]-env._arm_target[e])); other.append(np.abs(np.delete(s-g,e)).max())
    print(f"{kind:5s} {fault:26s} poses {len(sup):2d} | gravity support needed at elbow, max {np.abs(res).max():.2f} Nm | support given, max {np.abs(sup).max():.3f} Nm | elbow position error mean {np.degrees(np.mean(err)):.2f} max {np.degrees(np.max(err)):.2f} deg | change at the other six joints {np.max(other):.1e}")
# during fast motion: how much support is left between two control steps
env=make_env("sort","fault:unsupported_elbow"); env.reset_task(100003); dof=dofs(env)[ARM.index("elbow")]; left=[]; need=[]
for k in range(300):
    t=np.asarray(env.config.home_arm)+0.5*np.sin(k*0.12+np.arange(7)); _,_,te,tr,_=env.step(np.append(t,0.)); left.append(abs(env.data.qfrc_gravcomp[dof]+env.data.qfrc_applied[dof])); need.append(abs(env.data.qfrc_gravcomp[dof]))
    if te or tr: break
print(f"moving fast, {len(left)} steps: support needed mean {np.mean(need):.2f}, left over at the end of a step mean {np.mean(left):.3f}, max {np.max(left):.3f} Nm")
# same actions twice give the same end state
ends=[]
for _ in range(2):
    env=make_env("sort","fault:unsupported_elbow"); env.reset_task(100003); r=np.random.default_rng(3)
    for k in range(200): env.step(np.append(np.asarray(env.config.home_arm)+r.uniform(-.3,.3,7),r.random()))
    ends.append(env.data.qpos.copy())
print("repeats exactly:", np.array_equal(*ends))
