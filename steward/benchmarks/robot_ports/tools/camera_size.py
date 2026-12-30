"""Copy a generated profile with its cameras at another size, ``N`` or ``WxH`` (fovy unchanged)."""
import json, sys
src, dst, size, note = sys.argv[1:5]
sizes = [int(v) for v in size.lower().split("x")]
p = json.load(open(src))
cams = p["cameras"] if isinstance(p["cameras"], list) else list(p["cameras"].values())
for c in cams:
    c["width"], c["height"] = sizes[0], sizes[-1]
    c["sizeSource"] = note
json.dump(p, open(dst, "w"), indent=1)
print(dst, [(c["id"], c["width"], c["height"]) for c in cams])
