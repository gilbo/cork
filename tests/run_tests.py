#!/usr/bin/env python3
"""Regression tests for the cork command-line tool.

Generates simple closed meshes (icospheres, boxes, random convex polyhedra),
runs `bin/cork -union/-isct/-diff/-xor` on pairs of them and checks that the
result is a closed, consistently oriented mesh whose volume matches a reference
computed independently (exact convex intersection via scipy for convex pairs).

Usage: python3 tests/run_tests.py [--keep DIR] [-k FILTER] [--seeds N]
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import trimesh
from scipy.spatial import ConvexHull, HalfspaceIntersection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORK = os.path.join(ROOT, "bin", "cork")


# ---------------------------------------------------------------- I/O
def write_off(path, mesh):
    with open(path, "w") as f:
        f.write("OFF\n%d %d 0\n" % (len(mesh.vertices), len(mesh.faces)))
        for v in mesh.vertices:
            f.write("%.17g %.17g %.17g\n" % tuple(v))
        for t in mesh.faces:
            f.write("3 %d %d %d\n" % tuple(t))


def read_off(path):
    with open(path) as f:
        tokens = f.read().split()
    assert tokens[0] == "OFF", "not an OFF file"
    nv, nf = int(tokens[1]), int(tokens[2])
    p = 4
    verts = np.array(tokens[p:p + 3 * nv], dtype=float).reshape(nv, 3)
    p += 3 * nv
    faces = []
    for _ in range(nf):
        k = int(tokens[p])
        faces.append([int(x) for x in tokens[p + 1:p + 1 + k]])
        p += 1 + k
    faces = np.array(faces, dtype=np.int64).reshape(-1, 3)
    return trimesh.Trimesh(verts, faces, process=False)


# ---------------------------------------------------------------- shapes
def icosphere(center, radius, subdiv=3):
    m = trimesh.creation.icosphere(subdivisions=subdiv, radius=radius)
    m.apply_translation(center)
    return m


def box(center, extents, rot=None):
    m = trimesh.creation.box(extents=extents)
    if rot is not None:
        T = np.eye(4)
        T[:3, :3] = rot
        m.apply_transform(T)
    m.apply_translation(center)
    return m


def random_convex(rng, center, scale, n=40):
    pts = rng.normal(size=(n, 3))
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    pts *= scale * rng.uniform(0.7, 1.0, size=(n, 1))
    m = trimesh.convex.convex_hull(pts + center)
    return m


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


# ---------------------------------------------------------------- reference
def halfspaces(mesh):
    h = ConvexHull(mesh.vertices)
    return h.equations  # (n, 4): a.x + b <= 0 inside


def convex_isct_volume(a, b):
    hs = np.vstack([halfspaces(a), halfspaces(b)])
    # interior point: try a point inside both via LP (Chebyshev center)
    from scipy.optimize import linprog
    A = hs[:, :3]
    norms = np.linalg.norm(A, axis=1)
    c = np.zeros(4)
    c[3] = -1
    res = linprog(c, A_ub=np.hstack([A, norms[:, None]]), b_ub=-hs[:, 3],
                  bounds=[(None, None)] * 3 + [(0, None)])
    if not res.success or res.x[3] < 1e-9:
        return 0.0
    hi = HalfspaceIntersection(hs, res.x[:3])
    return ConvexHull(hi.intersections).volume


def reference_volume(op, a, b):
    va, vb = a.volume, b.volume
    vi = convex_isct_volume(a, b)
    return {"union": va + vb - vi,
            "isct": vi,
            "diff": va - vi,
            "xor": va + vb - 2 * vi}[op]


# ---------------------------------------------------------------- checks
def check_result(mesh, expected_volume, rel_tol, allow_nonmanifold=False,
                 abs_tol=0.0):
    problems = []
    if len(mesh.faces) == 0:
        if abs(expected_volume) > max(abs_tol, 1e-9):
            problems.append("empty result, expected volume %.6g" % expected_volume)
        return problems
    # Closed & consistently oriented: for every undirected edge, the number of
    # half-edges a->b equals the number of half-edges b->a.
    e = mesh.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    if (e[:, 0] == e[:, 1]).any():
        problems.append("degenerate triangles with repeated vertices")
    lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
    sign = np.where(e[:, 0] < e[:, 1], 1, -1)
    und, inv = np.unique(np.stack([lo, hi], 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    bal = np.bincount(inv, weights=sign, minlength=len(und))
    cnt = np.bincount(inv, minlength=len(und))
    if (bal != 0).any():
        problems.append("%d unbalanced edges (holes / bad orientation)" % (bal != 0).sum())
    if not allow_nonmanifold and (cnt > 2).any():
        problems.append("%d non-manifold edges" % (cnt > 2).sum())
    vol = mesh.volume
    if abs(vol - expected_volume) > max(rel_tol * abs(expected_volume), abs_tol, 1e-12):
        problems.append("volume %.6g, expected %.6g (rel err %.2e)"
                        % (vol, expected_volume,
                           abs(vol - expected_volume) / max(abs(expected_volume), 1e-12)))
    return problems


# ---------------------------------------------------------------- cases
DEG = "degenerate"   # marker: exact coplanarity etc., cork perturbs


def build_cases(n_seeds):
    cases = []
    r3 = np.eye(3)
    # spheres
    cases.append(("spheres_overlap", None, icosphere([0, 0, 0], 1.0), icosphere([0.7, 0.2, 0.1], 0.9), 1e-7))
    cases.append(("spheres_disjoint", None, icosphere([0, 0, 0], 1.0), icosphere([3, 0, 0], 1.0), 1e-7))
    cases.append(("spheres_nested", None, icosphere([0, 0, 0], 1.0), icosphere([0.1, 0, 0], 0.5), 1e-7))
    cases.append(("spheres_identical_center_diff_res", DEG,
                  icosphere([0, 0, 0], 1.0, 2), icosphere([0, 0, 0], 1.0, 3), 1e-7))
    # boxes, including axis aligned coplanar-face configurations
    cases.append(("boxes_overlap", DEG, box([0, 0, 0], [2, 2, 2]), box([1, 1, 1], [2, 2, 2]), 1e-7))
    cases.append(("boxes_shared_face_plane", DEG, box([0, 0, 0], [2, 2, 2]), box([1, 1, 0], [2, 2, 2]), 1e-7))
    cases.append(("boxes_touching", DEG, box([0, 0, 0], [2, 2, 2]), box([2, 0, 0], [2, 2, 2]), 1e-7))
    cases.append(("boxes_identical", DEG, box([0, 0, 0], [2, 2, 2]), box([0, 0, 0], [2, 2, 2]), 1e-7))
    cases.append(("box_through_box", DEG, box([0, 0, 0], [2, 2, 2]), box([0, 0, 0], [0.5, 0.5, 4]), 1e-7))
    cases.append(("box_rotated", None, box([0, 0, 0], [2, 2, 2]),
                  box([0.5, 0.3, 0.2], [2, 2, 2], trimesh.transformations.rotation_matrix(0.5, [1, 1, 0])[:3, :3]), 1e-7))
    cases.append(("sphere_box", DEG, box([0, 0, 0], [2, 2, 2]), icosphere([1, 1, 1], 1.0), 1e-7))
    # random convex polyhedra / rotated boxes
    for s in range(n_seeds):
        rng = np.random.default_rng(s)
        a = random_convex(rng, [0, 0, 0], 1.0)
        b = random_convex(rng, rng.uniform(-0.8, 0.8, 3), rng.uniform(0.5, 1.2))
        cases.append(("convex_%d" % s, None, a, b, 1e-7))
        a = box(rng.uniform(-0.2, 0.2, 3), rng.uniform(0.5, 2, 3), random_rotation(rng))
        b = box(rng.uniform(-0.5, 0.5, 3), rng.uniform(0.5, 2, 3), random_rotation(rng))
        cases.append(("rbox_%d" % s, None, a, b, 1e-7))
    # heavily degenerate: axis aligned boxes snapped to a coarse grid, so
    # faces are coplanar / edges collinear in many ways
    for s in range(n_seeds):
        rng = np.random.default_rng(1000 + s)
        lo = rng.integers(-2, 1, size=(2, 3)).astype(float)
        hi = lo + rng.integers(1, 4, size=(2, 3))
        a = box((lo[0] + hi[0]) / 2, hi[0] - lo[0])
        b = box((lo[1] + hi[1]) / 2, hi[1] - lo[1])
        cases.append(("gridbox_%d" % s, DEG, a, b, 1e-7))
    return cases


def load_sample(name):
    path = os.path.join(ROOT, "samples", "downloaded", name + ".obj")
    if not os.path.exists(path):
        return None
    m = trimesh.load(path, process=False, force="mesh")
    # drop uv seams so the surface is closed
    return trimesh.Trimesh(m.vertices, m.faces, process=True)


def build_nonconvex_cases():
    """Non-convex pairs; checked via volume identities instead of an exact
    reference: |A|+|B| = |A u B| + |A n B|, |A - B| = |A| - |A n B|,
    |A xor B| = |A u B| - |A n B|."""
    cases = []
    spot, cow = load_sample("spot"), load_sample("cow")
    rng = np.random.default_rng(7)
    if spot is not None:
        b = spot.copy()
        T = np.eye(4)
        T[:3, :3] = random_rotation(rng)
        b.apply_transform(T)
        b.apply_translation([0.3, 0.1, 0.2])
        cases.append(("spot_spot", spot, b, False))
        cases.append(("spot_sphere", spot, icosphere([0.2, 0.3, 0.4], 0.5), False))
    # NOTE: cow.obj itself self-intersects (around the head), so results
    # legitimately keep those non-manifold self-intersection curves.
    if cow is not None:
        cases.append(("cow_box", cow, box([1, 0, 0], [3, 3, 3], random_rotation(rng)), True))
        if spot is not None:
            s2 = spot.copy()
            s2.apply_scale(4.0)
            cases.append(("cow_spot", cow, s2, True))
    return cases


def run_op(op, pa, pb, out, timeout):
    if os.path.exists(out):
        os.remove(out)
    try:
        p = subprocess.run([CORK, "-" + op, pa, pb, out], capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if p.returncode != 0 or not os.path.exists(out):
        msg = (p.stderr or p.stdout).strip().splitlines()
        return None, "rc=%d %s" % (p.returncode, msg[-1] if msg else "")
    return read_off(out), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", help="directory to keep inputs/outputs in")
    ap.add_argument("-k", default="", help="only run cases whose name contains this")
    ap.add_argument("--ops", default="union,isct,diff,xor")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=60)
    args = ap.parse_args()

    workdir = args.keep or tempfile.mkdtemp(prefix="cork_tests_")
    os.makedirs(workdir, exist_ok=True)
    failures = 0
    total = 0
    for name, kind, a, b, tol in build_cases(args.seeds):
        if args.k not in name:
            continue
        pa = os.path.join(workdir, name + "_A.off")
        pb = os.path.join(workdir, name + "_B.off")
        write_off(pa, a)
        write_off(pb, b)
        for op in args.ops.split(","):
            total += 1
            out = os.path.join(workdir, "%s_%s.off" % (name, op))
            if os.path.exists(out):
                os.remove(out)
            try:
                p = subprocess.run([CORK, "-" + op, pa, pb, out], capture_output=True,
                                   text=True, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print("FAIL %-36s %-5s timeout" % (name, op))
                failures += 1
                continue
            if p.returncode != 0 or not os.path.exists(out):
                msg = (p.stderr or p.stdout).strip().splitlines()
                print("FAIL %-36s %-5s rc=%d %s" % (name, op, p.returncode, msg[-1] if msg else ""))
                failures += 1
                continue
            problems = check_result(read_off(out), reference_volume(op, a, b), tol,
                                    allow_nonmanifold=(op == "xor"),
                                    abs_tol=5e-5 if kind == DEG else 0.0)
            if problems:
                failures += 1
                print("FAIL %-36s %-5s %s" % (name, op, "; ".join(problems)))
            else:
                print("ok   %-36s %-5s" % (name, op))
    for name, a, b, self_isct in build_nonconvex_cases():
        if args.k not in name:
            continue
        pa = os.path.join(workdir, name + "_A.off")
        pb = os.path.join(workdir, name + "_B.off")
        write_off(pa, a)
        write_off(pb, b)
        res = {}
        for op in ["union", "isct", "diff", "xor"]:
            total += 1
            m, err = run_op(op, pa, pb, os.path.join(workdir, "%s_%s.off" % (name, op)),
                            args.timeout)
            if err:
                failures += 1
                print("FAIL %-36s %-5s %s" % (name, op, err))
                continue
            # volume is checked through the identities below
            problems = check_result(m, m.volume, 1.0,
                                    allow_nonmanifold=(op == "xor" or self_isct))
            if problems:
                failures += 1
                print("FAIL %-36s %-5s %s" % (name, op, "; ".join(problems)))
            else:
                print("ok   %-36s %-5s volume %.9g" % (name, op, m.volume))
            res[op] = m.volume
        if len(res) == 4:
            va, vb = a.volume, b.volume
            scale = va + vb
            ids = {"|A|+|B| = |AuB|+|AnB|": va + vb - res["union"] - res["isct"],
                   "|A-B| = |A|-|AnB|": va - res["isct"] - res["diff"],
                   "|AxB| = |AuB|-|AnB|": res["union"] - res["isct"] - res["xor"]}
            for desc, d in ids.items():
                total += 1
                if abs(d) > 1e-7 * scale:
                    failures += 1
                    print("FAIL %-36s %s off by %.3g" % (name, desc, d))
                else:
                    print("ok   %-36s %s" % (name, desc))

    if not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
        workdir = "deleted; use --keep DIR to inspect"
    print("\n%d/%d passed (files in %s)" % (total - failures, total, workdir))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
