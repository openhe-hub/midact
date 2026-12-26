"""List the suite's tasks and render candidate camera views of one scene (no model involved).
    python look.py OUT_DIR TASK"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import mujoco
from goals import GoalBook
from PIL import Image
from pyrualean.hosts.libero_scene import LiberoScene, libero_pro
out = sys.argv[1]
b = libero_pro()["bench"].get_benchmark("libero_goal")()
for i in range(b.n_tasks):
    print(i, b.get_task(i).name, "|", b.get_task(i).language)
s = LiberoScene("libero_goal", int(sys.argv[2]), 40)
g = GoalBook(s); print(g.goals); print("skipped", g.skipped); print(g.evaluate())
cams = [mujoco.mj_id2name(s.model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(s.model.ncam)]
print(cams, s.model.vis.global_.offwidth, s.model.vis.global_.offheight, "nq", s.model.nq)
for c in cams:
    try:
        Image.fromarray(s.sim.render(width=640, height=480, camera_name=c)[::-1]).save(f"{out}/{c}.png")
    except Exception as e: print(c, e)
