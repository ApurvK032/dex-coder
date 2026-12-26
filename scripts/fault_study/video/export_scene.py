"""Write what Blender needs to draw a recorded episode: every visible part, its shape, and its exact pose at every recorded step.

    export_scene.py RECORDING.npz OUT.npz        (run with the MuJoCo environment, not Blender's)
"""

import json
import sys

import dexcoder  # noqa: F401
import mujoco
import numpy as np

from dexcoder.tasks import TaskEnv


def main() -> int:
    m = TaskEnv("sort").model
    d = mujoco.MjData(m)
    with np.load(sys.argv[1]) as z:
        qpos, t = z["qpos"], z["t"]
    shown = [g for g in range(m.ngeom) if m.geom_group[g] in (0, 2) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    parts, arrays = [], {}
    for i, g in enumerate(shown):
        body, mat = m.body(m.geom_bodyid[g]).name, m.geom_matid[g]
        part = {"name": m.geom(g).name or m.mesh(m.geom_dataid[g]).name, "body": body, "material": m.mat(mat).name if mat >= 0 else None, "rgba": m.geom_rgba[g].tolist()}
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            arrays[f"vert_{i}"] = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].copy()
            arrays[f"face_{i}"] = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]].copy()
        else:
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            part["half_size"] = m.geom_size[g].tolist()
        parts.append(part)
    pos, rot = np.zeros((len(qpos), len(shown), 3)), np.zeros((len(qpos), len(shown), 9))
    for s, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        pos[s], rot[s] = d.geom_xpos[shown], d.geom_xmat[shown]
    np.savez_compressed(sys.argv[2], parts=json.dumps(parts), pos=pos, rot=rot, t=t, **arrays)
    print(len(shown), "parts,", len(qpos), "steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
