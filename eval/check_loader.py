"""Test harness (python allowed here, not in the engine). Compares ferrix `info` output to an independent stdlib parse of the safetensors file."""
import json, struct, subprocess, sys
model = sys.argv[1]
path = f"{model}/model.safetensors"
f = open(path, "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n)); hdr.pop("__metadata__", None)
out = subprocess.run(["scripts/run.sh", "info", model], capture_output=True, text=True, check=True).stdout.splitlines()
assert out[0].split()[0] == str(len(hdr)), (out[0], len(hdr))
bad = 0
for line in out[1:]:
    name, dt, shape, head, tail = line.split(" ", 1)[0], *line.split(" ")[1:2], None, None, None
    name = line.split(" ")[0]; head, tail = line.split(" ")[-2:]
    h = hdr[name]; s, e = h["data_offsets"]
    f.seek(8 + n + s); first = f.read(min(16, e - s))
    f.seek(8 + n + max(s, e - 16)); last = f.read(min(16, e - s))
    if first.hex() != head or last.hex() != tail: bad += 1; print("MISMATCH", name)
print(f"{len(out)-1} tensors checked, {bad} mismatches")
sys.exit(bad != 0)
