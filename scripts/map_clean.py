import argparse, cv2 as cv, numpy as np, yaml, pathlib, sys, os

if not os.path.isfile(str(in_yaml)):
    print(f"[ERR] YAML not found: {in_yaml}", file=sys.stderr); sys.exit(2)
if not os.path.isfile(str(in_yaml.with_suffix('.pgm'))):
    print(f"[ERR] PGM not found: {in_yaml.with_suffix('.pgm')}", file=sys.stderr); sys.exit(2)
    
p = argparse.ArgumentParser()
p.add_argument("--in",  dest="in_yaml",  required=True)
p.add_argument("--out", dest="out_yaml", required=True)
p.add_argument("--open", type=int, default=3)
p.add_argument("--close", type=int, default=5)
p.add_argument("--min-area", type=int, default=30)
args = p.parse_args()

in_yaml = pathlib.Path(args.in_yaml)
if not os.path.isfile(str(in_yaml)):
    print(f"[ERR] YAML not found: {in_yaml}", file=sys.stderr); sys.exit(2)
if not os.path.isfile(str(in_yaml.with_suffix('.pgm'))):
    print(f"[ERR] PGM not found: {in_yaml.with_suffix('.pgm')}", file=sys.stderr); sys.exit(2)

with open(in_yaml, 'r') as f:
    meta = yaml.safe_load(f)
img = cv.imread(str(in_yaml.with_suffix('.pgm')), cv.IMREAD_GRAYSCALE)
if img is None:
    print("[ERR] Failed to read PGM image.", file=sys.stderr); sys.exit(3)

free_t = int(float(meta.get('free_thresh', 0.25)) * 255)
occ_t  = int(float(meta.get('occupied_thresh', 0.65)) * 255)

bin_free = (img <= free_t).astype(np.uint8) * 255
bin_occ  = (img >= occ_t).astype(np.uint8) * 255

kopen  = cv.getStructuringElement(cv.MORPH_RECT, (max(1,args.open),  max(1,args.open)))
kclose = cv.getStructuringElement(cv.MORPH_RECT, (max(1,args.close), max(1,args.close)))
bin_occ = cv.morphologyEx(bin_occ,  cv.MORPH_OPEN,  kopen)
bin_occ = cv.morphologyEx(bin_occ,  cv.MORPH_CLOSE, kclose)

n, labels, stats, _ = cv.connectedComponentsWithStats((bin_occ>0).astype(np.uint8), 8)
mask = np.zeros_like(bin_occ)
for i in range(1, n):
    if stats[i, cv.CC_STAT_AREA] >= args.min_area:
        mask[labels == i] = 255
bin_occ = mask

clean = np.full_like(img, 205, np.uint8)  # unknown
clean[bin_free==255] = 254                # free
clean[bin_occ==255]  = 0                  # occupied

out_yaml = pathlib.Path(args.out_yaml)
out_yaml.parent.mkdir(parents=True, exist_ok=True)
if not cv.imwrite(str(out_yaml.with_suffix('.pgm')), clean):
    print("[ERR] Failed to write output PGM.", file=sys.stderr); sys.exit(4)

meta['image'] = out_yaml.with_suffix('.pgm').name
with open(out_yaml, 'w') as f:
    yaml.safe_dump(meta, f)
print("saved:", out_yaml)
