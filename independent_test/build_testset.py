"""Build the independent test set: unused FFHQ identities + swaps made with a documented tool.

Predefined rules (fixed before any photo is downloaded or looked at)
---------------------------------------------------------------------
Pool       FFHQ indices 60000-69999 (FFHQ's own validation part). None of these indices is used
           by any earlier experiment (checked against feature_head_data_v2/images.csv).
Order      indices sorted by md5("independent-test-v1:<index>") - no manual picking.
Roles      first 2*N_PAIRS indices in that order -> pairs (target = even position, donor = odd
           position); next N_UNRELATED -> unrelated real faces. The pilot = the first 10 pairs.
No replacements: a pair that fails a validity rule is excluded and counted, not replaced.
Real faces = target photos (matched pairs) and unrelated photos. Donor photos are only identity
sources and are not used as real test images.

Exclusion (automatic, recorded per image)
  * FFHQ index already used, or file MD5 equal to any earlier image          -> exclude
  * near-duplicate of any earlier image (16x16 average hash, <= 20/256 bits)  -> exclude
Identity-overlap FLAG (for review; cannot prove two people are different)
  * dlib face descriptor distance < 0.5 to any earlier image (real photos, swaps, synthetic),
    or between a target and its donor, or between different test identities  -> flagged.
    Primary results use unflagged items; a sensitivity analysis includes them.
Swap validity (from make_swaps.py): face found in target and donor, output readable and same
size, face region changed, output landmarks aligned with the target's. Valid but low-quality
swaps are KEPT (difficult examples are part of the test).

Subcommands (run in the facexray env, from the repo root):
  select   - pick indices, download + verify photos, run index/MD5/near-duplicate exclusion
  finalize - after make_swaps.py: identity-overlap flags, final records.csv + manifest (frozen)
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from finetune.prepare_splits import average_hash  # noqa: E402

N_PAIRS, N_UNRELATED, N_PILOT = 200, 100, 10
SEED_TAG = "independent-test-v1"
OUT = ROOT / "independent_test" / "data"
FFHQ_JSON = ROOT / "ffhq_download" / "ffhq-dataset-v2.json"
DLIB_REC_URL = "https://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2"
HASH_THRESHOLD, ID_THRESHOLD = 20, 0.5
FFHQ_TERMS = "FFHQ dataset CC BY-NC-SA 4.0 (NVIDIA); photo under its own Flickr licence (see license column)"


def md5_file(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def ffhq_fetch(J, idx, dest_root):
    spec = J[str(idx)]["image"]
    dst = dest_root / spec["file_path"]
    if dst.exists() and md5_file(dst) == spec["file_md5"]:
        return dst
    fid = re.search(r"id=([\w-]+)", spec["file_url"]).group(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(4):
        subprocess.run(["curl", "-sSL", "--max-time", "180", "-o", str(dst),
                        f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"])
        if dst.exists() and md5_file(dst) == spec["file_md5"]:
            return dst
    raise IOError(f"FFHQ {idx}: download failed checksum verification")


def prior_images():
    """Every image used in earlier experiments (originals + downloaded backgrounds)."""
    files = [p for d in ("baseline_data/real", "baseline_data/face_swapped", "baseline_data/fully_synthetic")
             for p in sorted((ROOT / d).iterdir()) if not p.name.startswith(".")]
    files += sorted((ROOT / "ffhq_download" / "images1024x1024").rglob("*.png"))
    return files


def used_indices():
    ids = set()
    for r in csv.DictReader(open(ROOT / "feature_head_data_v2" / "images.csv")):
        ids.update(int(t) for t in Path(r["image"]).stem.split("_"))
    return ids


def plan():
    J = json.load(open(FFHQ_JSON))
    used = used_indices()
    pool = [i for i in range(60000, 70000) if J[str(i)]["category"] == "validation" and i not in used]
    order = sorted(pool, key=lambda i: hashlib.md5(f"{SEED_TAG}:{i}".encode()).hexdigest())
    rows = []
    for k in range(N_PAIRS):
        t, d = order[2 * k], order[2 * k + 1]
        rows.append(dict(role="target_real", ffhq_index=t, pair_id=k, pilot=k < N_PILOT))
        rows.append(dict(role="donor", ffhq_index=d, pair_id=k, pilot=k < N_PILOT))
    for u in order[2 * N_PAIRS:2 * N_PAIRS + N_UNRELATED]:
        rows.append(dict(role="unrelated_real", ffhq_index=u, pair_id="", pilot=False))
    return J, used, rows


def cmd_select(args):
    J, used, rows = plan()
    if args.pilot_only:
        rows = [r for r in rows if r["pilot"]]
    out_csv = OUT / ("selection_pilot.csv" if args.pilot_only else "selection.csv")
    if out_csv.exists():
        sys.exit(f"{out_csv} exists; delete it to rebuild.")
    dl = OUT / "ffhq"
    prior = prior_images()
    prior_md5 = {md5_file(p) for p in prior}
    prior_hash = np.array([average_hash(p) for p in prior])
    for r in rows:
        meta = J[str(r["ffhq_index"])]
        p = ffhq_fetch(J, r["ffhq_index"], dl)
        h = average_hash(p)
        near = int((prior_hash != h).sum(1).min())
        reasons = []
        if r["ffhq_index"] in used:
            reasons.append("index_used_before")
        if md5_file(p) in prior_md5:
            reasons.append("identical_file_used_before")
        if near <= HASH_THRESHOLD:
            reasons.append(f"near_duplicate_of_earlier_image({near}bits)")
        r.update(file=str(p.relative_to(ROOT)), md5=md5_file(p), ffhq_category=meta["category"],
                 author=meta["metadata"]["author"], license=meta["metadata"]["license"],
                 license_url=meta["metadata"]["license_url"], photo_url=meta["metadata"]["photo_url"],
                 usage_terms=FFHQ_TERMS, min_hash_distance_to_earlier=near,
                 auto_exclusion=";".join(reasons))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} photos downloaded and verified -> {out_csv}; auto-excluded: "
          f"{sum(bool(r['auto_exclusion']) for r in rows)}")


def dlib_descriptor_fn():
    import bz2
    import dlib
    rec_path = OUT / "models" / "dlib_face_recognition_resnet_model_v1.dat"
    if not rec_path.exists():
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = rec_path.with_suffix(".dat.bz2")
        subprocess.run(["curl", "-sSL", "--max-time", "300", "-o", str(tmp), DLIB_REC_URL], check=True)
        rec_path.write_bytes(bz2.decompress(tmp.read_bytes()))
        tmp.unlink()
    det = dlib.get_frontal_face_detector()
    sp = dlib.shape_predictor(str(ROOT / "dlib_model" / "shape_predictor_68_face_landmarks.dat"))
    rec = dlib.face_recognition_model_v1(str(rec_path))

    def describe(path):
        img = np.array(Image.open(path).convert("RGB"))
        faces = det(img, 1)
        if not faces:
            return None
        f = max(faces, key=lambda b: b.width() * b.height())
        return np.array(rec.compute_face_descriptor(img, sp(img, f)))
    return describe


def cmd_finalize(args):
    sel = list(csv.DictReader(open(OUT / "selection.csv")))
    swaps = {r["pair_id"]: r for r in csv.DictReader(open(OUT / "swaps.csv"))}
    if (OUT / "records.csv").exists():
        sys.exit("records.csv exists - the test set is already finalized.")
    describe = dlib_descriptor_fn()
    print("computing face descriptors for earlier images ...")
    prior = [p for p in prior_images()]
    prior_desc = [(str(p.relative_to(ROOT)), describe(p)) for p in prior]
    prior_desc = [(n, d) for n, d in prior_desc if d is not None]
    P = np.stack([d for _, d in prior_desc])

    # identities in the test set: target photos, donor photos, unrelated photos
    test_desc = {r["file"]: describe(ROOT / r["file"]) for r in sel}
    flags = {f: [] for f in test_desc}
    for f, d in test_desc.items():
        if d is None:
            continue
        dist = np.linalg.norm(P - d, axis=1)
        j = int(dist.argmin())
        if dist[j] < ID_THRESHOLD:
            flags[f].append(f"possible_identity_overlap_with_earlier:{prior_desc[j][0]}({dist[j]:.3f})")
    names = [f for f, d in test_desc.items() if d is not None]
    pair_of = {r["file"]: r["pair_id"] for r in sel}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            dd = float(np.linalg.norm(test_desc[names[a]] - test_desc[names[b]]))
            if dd < ID_THRESHOLD:
                same_pair = pair_of[names[a]] != "" and pair_of[names[a]] == pair_of[names[b]]
                tag = "target_and_donor_look_alike" if same_pair else "possible_same_person_within_test"
                flags[names[a]].append(f"{tag}:{names[b]}({dd:.3f})")
                flags[names[b]].append(f"{tag}:{names[a]}({dd:.3f})")

    records = []
    by_pair = {}
    for r in sel:
        by_pair.setdefault(r["pair_id"], {})[r["role"]] = r
    for r in sel:
        if r["role"] == "donor":
            continue
        excl = [r["auto_exclusion"]] if r["auto_exclusion"] else []
        flag = list(flags[r["file"]])
        if r["role"] == "target_real":
            donor = by_pair[r["pair_id"]]["donor"]
            s = swaps.get(r["pair_id"])
            if donor["auto_exclusion"]:
                excl.append("donor_" + donor["auto_exclusion"])
            if s is None or s["valid"] != "True":
                excl.append("swap_invalid:" + (s["invalid_reason"] if s else "missing"))
            flag += ["donor_" + x for x in flags[donor["file"]]]
        if test_desc[r["file"]] is None:
            flag.append("dlib_found_no_face_for_identity_check")
        base = dict(ffhq_index=r["ffhq_index"], pair_id=r["pair_id"], pilot=r["pilot"],
                    exclusion=";".join(excl), identity_flags=";".join(flag),
                    included_primary=not excl and not flag, included_sensitivity=not excl)
        records.append(dict(base, role=r["role"], label=0, file=r["file"], md5=r["md5"], source="FFHQ",
                            author=r["author"], license=r["license"], license_url=r["license_url"],
                            photo_url=r["photo_url"], usage_terms=r["usage_terms"], donor_ffhq_index="",
                            tool=""))
        if r["role"] == "target_real" and swaps.get(r["pair_id"]) and swaps[r["pair_id"]]["valid"] == "True":
            s, donor = swaps[r["pair_id"]], by_pair[r["pair_id"]]["donor"]
            records.append(dict(base, role="swap", label=1, file=s["file"], md5=md5_file(ROOT / s["file"]),
                                source="generated (this project)", author="", license="derived work",
                                license_url="", photo_url="",
                                usage_terms=("generated with InsightFace inswapper_128 (pretrained models: "
                                             "non-commercial research only) from FFHQ target "
                                             f"{r['ffhq_index']} ({r['license']}, {r['author']}) and donor "
                                             f"{donor['ffhq_index']} ({donor['license']}, {donor['author']}); "
                                             "FFHQ CC BY-NC-SA 4.0"),
                                donor_ffhq_index=donor["ffhq_index"], tool=s["tool"]))
    with open(OUT / "records.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    manifest = {r["file"]: r["md5"] for r in records}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    summary = {}
    for r in records:
        k = r["role"]
        summary.setdefault(k, dict(total=0, excluded=0, flagged=0, primary=0))
        summary[k]["total"] += 1
        summary[k]["excluded"] += bool(r["exclusion"])
        summary[k]["flagged"] += bool(r["identity_flags"])
        summary[k]["primary"] += r["included_primary"] is True
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    for r in records:
        if r["identity_flags"] or r["exclusion"]:
            print(f"  {r['role']:14s} {r['file']}: excl={r['exclusion'] or '-'} flags={r['identity_flags'] or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--pilot-only", action="store_true")
    sub.add_parser("finalize")
    args = ap.parse_args()
    {"select": cmd_select, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
