import sys, numpy as np
from motiongen import poses as P
hr = sys.argv[1]
book = P.PoseBook(hr)
for pair in [("stool.loop0","stool.stand"),("bed.edge.loop0","bed.edge.stand"),("chair54.loop0","chair54.stand")]:
    for pid in pair:
        b = book.build(pid) if hasattr(book,'build') else None
        loc, root = b.local, b.root
        p = P.positions(loc, root)
        m = P.measure(loc, root)
        print(pid, "pelvis xz", np.round(root[[0,2]],3), "h", round(float(root[1]),3),
              "LF", np.round(p[P._ix("LeftFoot")],3), "RF", np.round(p[P._ix("RightFoot")],3))
