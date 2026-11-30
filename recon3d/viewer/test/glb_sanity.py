#!/usr/bin/env python3
"""Hand-written GLB sanity fixture for the recon3d viewer mesh mode.

Writes test/box.glb next to this file: a single quad (2x2 vertices = two
triangles sharing an edge) with POSITION + TEXCOORD_0 + UNSIGNED_SHORT indices
and one pbrMetallicRoughness material (baseColorFactor + doubleSided, no
embedded image — a valid subset of the real out/mesh.glb our pipeline emits).
The GLB is built byte by byte: 12-byte header, JSON chunk (space-padded),
BIN chunk (zero-padded) — no trimesh/pygltflib involved, so the fixture tests
our loader, not a library.

Then the script re-reads the file and verifies the header, chunk framing,
4-byte padding, JSON<->BIN consistency (accessor/bufferView ranges) and the
triangle topology (4 unique verts, 6 indices, shared edge {1,2}).

Run:  recon3d\\.venv\\Scripts\\python.exe recon3d\\viewer\\test\\glb_sanity.py
Prints PASS lines, exit 0. With --b64 it also prints the GLB base64 (used to
embed the same bytes in meshtest.html for file:// testing).
"""
import base64
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "box.glb")

POS = [(-0.5, -0.5, 0.0), (0.5, -0.5, 0.0), (-0.5, 0.5, 0.0), (0.5, 0.5, 0.0)]
UV = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
IDX = [0, 1, 2, 2, 1, 3]  # tris (0,1,2) and (2,1,3) share edge 1-2


def pad4(data: bytes, fill: bytes) -> bytes:
    r = len(data) % 4
    return data + fill * ((4 - r) % 4)


def build():
    pos_b = struct.pack("<%df" % (3 * len(POS)), *[c for v in POS for c in v])
    uv_b = struct.pack("<%df" % (2 * len(UV)), *[c for v in UV for c in v])
    idx_b = struct.pack("<%dH" % len(IDX), *IDX)
    bin_chunk = pos_b + uv_b + idx_b
    assert len(pos_b) == 48 and len(uv_b) == 32 and len(idx_b) == 12
    gltf = {
        "asset": {"version": "2.0", "generator": "glb_sanity.py (hand-written)"},
        "scene": 0,
        "scenes": [{"nodes": [0], "name": "sanity"}],
        "nodes": [{"mesh": 0, "name": "quad"}],
        "meshes": [{
            "name": "quad",
            "primitives": [{
                "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                "indices": 2,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "sanity",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.82, 0.55, 0.32, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85,
            },
        }],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
             "min": [-0.5, -0.5, 0.0], "max": [0.5, 0.5, 0.0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
            {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(uv_b)},
            {"buffer": 0, "byteOffset": len(pos_b) + len(uv_b), "byteLength": len(idx_b)},
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
    }
    json_bytes = pad4(
        json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = pad4(bin_chunk, b"\x00")
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    glb = b"glTF" + struct.pack("<II", 2, total)
    glb += struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes  # 'JSON'
    glb += struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes    # 'BIN\0'
    assert len(glb) == total
    return glb


def verify(glb: bytes):
    def check(name, cond):
        print(("PASS  " if cond else "FAIL  ") + name)
        if not cond:
            sys.exit(1)

    magic, ver, total = struct.unpack("<4sII", glb[:12])
    check("header: magic 'glTF', version 2, total length matches file",
          magic == b"glTF" and ver == 2 and total == len(glb))
    jlen, jtype = struct.unpack("<II", glb[12:20])
    check("json chunk: type 'JSON', length %d is 4-aligned" % jlen,
          jtype == 0x4E4F534A and jlen % 4 == 0)
    g = json.loads(glb[20:20 + jlen].rstrip(b" ").decode("utf-8"))
    blen_off = 20 + jlen
    blen, btype = struct.unpack("<II", glb[blen_off:blen_off + 8])
    bin_b = glb[blen_off + 8:blen_off + 8 + blen]
    check("bin chunk: type 'BIN\\0', length %d is 4-aligned, file ends exactly" % blen,
          btype == 0x004E4942 and blen % 4 == 0
          and blen_off + 8 + blen == len(glb))
    check("json: asset.version == '2.0'", g["asset"]["version"] == "2.0")
    buf_len = g["buffers"][0]["byteLength"]
    check("buffers[0].byteLength <= bin chunk", buf_len <= blen)
    ok = all(0 <= bv["byteOffset"] and bv["byteOffset"] + bv["byteLength"] <= buf_len
             for bv in g["bufferViews"])
    check("every bufferView fits inside buffer[0]", ok)

    def read_acc(a, fmt, ncomp):
        bv = g["bufferViews"][a["bufferView"]]
        sz = struct.calcsize(fmt)
        out = []
        for i in range(a["count"]):
            o = bv["byteOffset"] + i * sz * ncomp
            out.append(struct.unpack("<" + fmt * ncomp, bin_b[o:o + sz * ncomp]))
        return out

    pos = read_acc(g["accessors"][0], "f", 3)
    uv = read_acc(g["accessors"][1], "f", 2)
    idx = [t[0] for t in read_acc(g["accessors"][2], "H", 1)]
    check("accessors decode: 4 positions / 4 uv pairs / 6 indices",
          len(pos) == 4 and len(uv) == 4 and len(idx) == 6)
    check("positions match generator",
          [tuple(round(c, 2) for c in p) for p in pos] == POS)
    check("uvs span the full 0..1 square",
          sorted(uv) == [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)])
    check("two triangles share exactly one edge (verts {1,2})",
          len(set(idx[:3]) & set(idx[3:])) == 2
          and len(set(idx)) == 4
          and max(idx) == 3 and min(idx) == 0)
    mat = g["materials"][0]
    check("material has pbrMetallicRoughness and is doubleSided",
          "pbrMetallicRoughness" in mat and mat.get("doubleSided") is True)
    print("ok, wrote %s (%d bytes)" % (OUT, len(glb)))


if __name__ == "__main__":
    glb = build()
    with open(OUT, "wb") as f:
        f.write(glb)
    verify(glb)
    if "--b64" in sys.argv:
        print("B64-BEGIN")
        print(base64.b64encode(glb).decode("ascii"))
        print("B64-END")
