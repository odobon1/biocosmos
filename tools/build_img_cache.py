"""
python -m tools.build_img_cache

Pack each dataset's individual image files into one indexable blob per dataset, so training opens ONE file
instead of one small file per sample. These datasets are 100k+ tiny images, and the loader does one
`Image.open()` per sample per epoch (utils/data.py `__getitem__`); collapsing them into a single offset-indexed
pack removes that per-sample filesystem overhead. This is a win on any filesystem (fewer inodes, less metadata
traffic, better read locality, and one big file is trivially staged to node-local disk), and it is *critical* on
shared parallel filesystems where per-file metadata ops dominate -- see CLUSTER NOTES for the HiPerGator case.

CLUSTER-AGNOSTIC BY DESIGN: image roots come from utils.paths.paths (which switch on
utils.paths.get_cluster()),IMG_CACHE_DIR is derived relative to the project root, and the only cluster-specific step --
Lustre OST striping of the cache dir -- auto-skips when `lfs` is absent. So this runs as-is on PACE or anywhere.

For each dataset in DATASETS this writes, under <project_root>/../../img_cache/<dataset>/:
  - pack.bin    concatenated raw ENCODED image bytes (unchanged jpg/png bytes), in sorted-rfpath order
  - index.pkl   pickle dict {rfpath (str): (offset (int), length (int))}
  - meta.json   provenance (source root, counts, bytes, stripe, format); written LAST as a completion marker

The pack is keyed by rfpath -- the path relative to paths["imgs"][dataset], the SAME key utils/data.py already
uses (index_data[idx]["rfpath"]) -- and holds the images of the dataset's split: the `whole` partition of the
split config/preprocessing/split_gen.yaml names, which every other partition and the `dev` split draw from.
One pack so serves every partition/arm/coord/seed, and an image no split uses is not packed. REBUILD AFTER
REGENERATING A SPLIT: a sample the pack lacks is a training-time KeyError. Random access by rfpath is preserved,
so the existing map-style global shuffle (EpochEncodingDistributedSampler + torch.randperm) keeps working
unchanged once reads are pointed at the pack. Source images are never modified. A build is slow -- it reads
every small source file once (the per-sample cost we are amortizing away) -- and is metadata/IO-bound.

EVERY RUN STARTS FROM SCRATCH: an existing img cache dir is deleted whole -- every dataset's pack, those of
datasets not in DATASETS included -- before anything is packed, so a run leaves exactly the packs of DATASETS.

Do NOT run this while jobs are training from the packs: a job that already staged the old pack keeps working
(deleted inodes persist under its open handle), but one that starts or restages mid-build finds no pack (or can
pair the new pack.bin with an already-loaded old index -- misaligned offsets, loud decode errors). Rebuild
between campaigns.

Reading a sample later (this is what utils/data.py does when hw.use_img_cache is enabled, after staging the
pack to node-local scratch -- see stage_img_cache in utils/data.py; os.pread rather than an mmap so pack
pages never enter process RSS, which SLURM's proc-summed accounting would double-count across workers):
    import io, os, pickle
    from PIL import Image
    index = pickle.load(open(out_dir / "index.pkl", "rb"))
    f = open(out_dir / "pack.bin", "rb")
    off, ln = index[rfpath]
    img = Image.open(io.BytesIO(os.pread(f.fileno(), ln, off))).convert("RGB")

--------------------------------------------------------------------------------------------------------------
CLUSTER NOTES (HiPerGator today; what to check when re-running on PACE or elsewhere)
--------------------------------------------------------------------------------------------------------------
Why packing matters most on HiPerGator: the source images are stored Data-on-MDT (a small file's bytes live on
the metadata server, not the data servers) on a SINGLE MDT, so every per-sample read is a metadata-server RPC
and 100k+/epoch all hit one server -- the dominant cause of the variable per-epoch wall-clock. One packed file
collapses that to a handful of RPCs. As an added Lustre-only optimization, ensure_striped_dir() runs
`lfs setstripe -c STRIPE_COUNT -S STRIPE_SIZE` on the cache dir so the big pack spreads across OSTs instead of
landing on one (the default layout there is itself DoM + single-OST); verified on HPG that files inherit
stripe_count=8, pattern raid0.

Re-running on PACE (or any new cluster): it runs unchanged (striping no-ops when `lfs` is missing), but before
relying on the striping, CHECK:
  1. FS type of the cache + source dirs:  `df -T <dir>`  (+ `lfs df` / `lfs getstripe <a_source_image>` if Lustre).
       - NOT Lustre (e.g. PACE /storage is often GPFS): `lfs` is absent, striping auto-skips, and there is no
         DoM/OST knob -- packing STILL helps (many files -> one file); just ignore the striping paragraph.
       - IS Lustre: keep the striping; `lfs getstripe` a source image to see if it is also DoM (same motivation),
         and set STRIPE_COUNT to that FS's OST count if it differs.
  2. Cache location: IMG_CACHE_DIR defaults to <project_root>/../../img_cache. Confirm that lands somewhere
     sane (on PACE you may prefer shared project storage, e.g. under /storage/ice-shared/cs8903onl).
  3. DATASETS: set to the datasets defined in that cluster's paths["imgs"].
"""

import io
import json
import mmap
import pickle
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from utils.config import get_config_splits
from utils.paths import paths
from utils.utils import load_split


# ----- config ---------------------------------------------------------------------------------------------
DATASETS = ["cub", "leps"]  # datasets to pack; any of: cub, leps
STRIPE_COUNT = 8  # Lustre OST stripe count for the cache dir (ignored on non-Lustre FS, e.g. PACE)
STRIPE_SIZE = "1M"  # Lustre stripe size (ignored on non-Lustre FS)
PROGRESS_EVERY = 5000  # files between progress prints
# ----------------------------------------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]     # <root>/tools/this.py -> <root>
IMG_CACHE_DIR = paths["img_cache"]  # single source of truth shared with the training-side reader (utils/data.py)


def ensure_striped_dir(d: Path) -> None:
    """Create dir d and set a wide OST stripe as its default so files written under it inherit it (Lustre only)."""
    d.mkdir(parents=True, exist_ok=True)
    if shutil.which("lfs") is None:
        print(f"  [stripe] 'lfs' not found -- skipping stripe setup (non-Lustre FS?): {d}")
        return
    res = subprocess.run(["lfs", "setstripe", "-c", str(STRIPE_COUNT), "-S", STRIPE_SIZE, str(d)], check=False)
    if res.returncode == 0:
        print(f"  [stripe] default layout set on {d}  (-c {STRIPE_COUNT} -S {STRIPE_SIZE})")
    else:
        print(f"  [stripe] WARNING lfs setstripe failed (exit {res.returncode}) on {d} -- continuing unstriped")


def pack_dataset(dataset: str, split_name: str, rfpaths: list) -> None:
    if dataset not in paths["imgs"]:
        raise KeyError(f"dataset '{dataset}' not in paths['imgs'] (have: {sorted(paths['imgs'])})")
    img_root = Path(paths["imgs"][dataset])
    if not img_root.is_dir():
        raise FileNotFoundError(f"image root for '{dataset}' does not exist: {img_root}")

    out_dir = IMG_CACHE_DIR / dataset
    pack_path, index_path, meta_path = out_dir / "pack.bin", out_dir / "index.pkl", out_dir / "meta.json"

    print(f"[{dataset}] packing the {len(rfpaths):,} images of split '{split_name}' -> {out_dir}")

    ensure_striped_dir(out_dir)
    index, offset = {}, 0
    t0 = time.time()
    with open(pack_path, "wb", buffering=8 * 1024 * 1024) as out:
        for i, rf in enumerate(rfpaths, 1):
            data = (img_root / rf).read_bytes()
            if not data:
                raise RuntimeError(f"empty/unreadable source image (0 bytes): {img_root / rf}")
            out.write(data)
            index[rf] = (offset, len(data))
            offset += len(data)
            if i % PROGRESS_EVERY == 0 or i == len(rfpaths):
                dt = time.time() - t0 or 1e-9
                print(f"[{dataset}]   {i:,}/{len(rfpaths):,}  {offset / 1e9:.2f} GB  "
                      f"{i / dt:.0f} files/s  {offset / 1e6 / dt:.0f} MB/s")

    with open(index_path, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

    meta = {
        "dataset": dataset,
        "source_img_root": str(img_root),
        "split": split_name,
        "n_images": len(rfpaths),
        "total_bytes": offset,
        "pack_format": "concatenated raw encoded image bytes, sorted-rfpath order",
        "index_format": "pickle dict {rfpath: [offset, length]}",
        "stripe": {"count": STRIPE_COUNT, "size": STRIPE_SIZE},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(meta_path, "w") as f:                    # written LAST -> presence == a complete, valid pack
        json.dump(meta, f, indent=2)

    print(f"[{dataset}] DONE  {len(rfpaths):,} images  {offset / 1e9:.2f} GB  ({time.time() - t0:.0f}s)")
    verify_pack(dataset)


def verify_pack(dataset: str, n_samples: int = 6) -> None:
    """Sanity check: mmap the pack and decode a spread of samples looked up through the index."""
    out_dir = IMG_CACHE_DIR / dataset
    with open(out_dir / "index.pkl", "rb") as f:
        index = pickle.load(f)
    keys = list(index)
    idxs = sorted({0, len(keys) - 1, *[(len(keys) * k) // (n_samples + 1) for k in range(1, n_samples + 1)]})
    with open(out_dir / "pack.bin", "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for j in idxs:
                off, ln = index[keys[j]]
                Image.open(io.BytesIO(mm[off:off + ln])).load()   # force full decode
        finally:
            mm.close()
    print(f"[{dataset}] verified {len(idxs)} samples decode OK")


def main() -> None:
    # cub's source root is cwd-relative (paths["root"] = os.getcwd()); other datasets are absolute. Run from the
    # project root (python -m tools.build_img_cache) so every dataset's img_root resolves.
    assert Path.cwd().resolve() == PROJECT_ROOT, f"run from the project root: {PROJECT_ROOT}"
    print(f"img cache dir: {IMG_CACHE_DIR}")
    # the images to pack, read before the existing cache is deleted: a split that is not there fails here
    split_name = get_config_splits().split
    rfpaths = {
        dataset: sorted({datum["rfpath"] for datum in load_split(dataset, split_name).get_data("whole")})
        for dataset in DATASETS
    }
    if IMG_CACHE_DIR.exists():
        print(f"deleting the existing img cache: {sorted(p.name for p in IMG_CACHE_DIR.iterdir())}")
        shutil.rmtree(IMG_CACHE_DIR)
    ensure_striped_dir(IMG_CACHE_DIR)                 # stripe the root so per-dataset subdirs/files inherit it
    for dataset in DATASETS:
        pack_dataset(dataset, split_name, rfpaths[dataset])
    print("all done.")


if __name__ == "__main__":
    main()
