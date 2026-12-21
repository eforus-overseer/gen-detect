#!/usr/bin/env bash
# Rebuilds the provenance test fixtures in this directory. Idempotent.
# Needs: python3, exiftool, c2patool (0.29+), sips (macOS) for the JPEG base.
# Every file starts from a synthetic 64x64 gradient; no dataset images are used.
set -euo pipefail
cd "$(dirname "$0")"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

python3 - "$TMP" <<'PY'
import struct, sys, zlib, json
tmp = sys.argv[1]
W = H = 64
raw = b"".join(b"\0" + bytes(v for x in range(W) for v in (x * 4, y * 4, 100)) for y in range(H))

def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

IHDR = chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
IDAT = chunk(b"IDAT", zlib.compress(raw, 9))
IEND = chunk(b"IEND", b"")

def png(*extra):  # metadata chunks go right after IHDR
    return b"\x89PNG\r\n\x1a\n" + IHDR + b"".join(extra) + IDAT + IEND

def text(k, v):
    return chunk(b"tEXt", k.encode() + b"\0" + v.encode("latin-1"))

def itxt(k, v):
    return chunk(b"iTXt", k.encode() + b"\0\0\0\0\0" + v.encode("utf-8"))

def exif_make(make):  # little-endian TIFF, one IFD entry: Make (0x010F, ASCII)
    s = make.encode() + b"\0"
    ifd = struct.pack("<H", 1) + struct.pack("<HHII", 0x010F, 2, len(s), 26) + struct.pack("<I", 0)
    return chunk(b"eXIf", b"II*\0" + struct.pack("<I", 8) + ifd + s)

XMP_IPTC = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
            'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
            '</rdf:RDF></x:xmpmeta>')

files = {
    f"{tmp}/plain.png": png(),
    "a1111.png": png(text("parameters", "a cat\nSteps: 20, Sampler: Euler a, Model: sd_xl_base_1.0")),
    "comfy-flux.png": png(text("prompt", json.dumps({"4": {"inputs": {"unet_name": "flux1-dev.safetensors"}}}))),
    "comfy-unknown.png": png(text("prompt", json.dumps({"4": {"inputs": {"ckpt_name": "mystery_v3.safetensors"}}}))),
    "exif-ideogram.png": png(exif_make("Ideogram AI")),
    "xmp-iptc-only.png": png(itxt("XML:com.adobe.xmp", XMP_IPTC)),
    "aigc-label.png": png(text("AIGC", json.dumps({"Label": "1", "ContentProducer": "001191110108MA01TEST00000", "ProduceID": "x"}))),
    "comfy-kolors.png": png(text("prompt", json.dumps({"1": {"class_type": "KolorsCheckpointLoaderSimple", "inputs": {"model": "Kwai-Kolors/Kolors", "text": "a sparkling duckling"}}}))),
    "civitai-kolors.png": png(text("generation_data", json.dumps({"prompt": "twinkling lights, sparkling dress", "models": [{"modelFileName": "kolors_fp16", "baseModel": "Kolors"}]}))),
    "a1111-prompt-trap.png": png(text("parameters", "a sparkling duckling in Imagen style\nSteps: 20, Sampler: Euler a, Model: mystery_v3")),
    "a1111-flux-vae.png": png(text("parameters", "a cat\nSteps: 8, Sampler: Euler, Model: zImage_turbo, VAE: ae.safetensors (flux)")),
    "xmp-composite-only.png": png(itxt("XML:com.adobe.xmp", XMP_IPTC.replace("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia"))),
    "ztxt-many.png": png(*[chunk(b"zTXt", f"c{i}".encode() + b"\0\0" + zlib.compress(b"\0" * (1 << 20), 9)) for i in range(300)]),
    "ztxt-bomb.png": png(chunk(b"zTXt", b"comment\0\0" + zlib.compress(b"\0" * 50_000_000, 9))),
    "xmp-unterminated.png": png(itxt("XML:com.adobe.xmp", '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF Credit="Ideogram')),
}
for name, data in files.items():
    open(name, "wb").write(data)
PY

# JPEG fixtures (exiftool writes EXIF / XMP).
sips -s format jpeg "$TMP/plain.png" --out "$TMP/plain.jpg" >/dev/null
cp "$TMP/plain.jpg" pixel-phone.jpg
exiftool -q -overwrite_original -Make=Google -Model="Pixel 9" -Software="HDR+ 1.0" pixel-phone.jpg
cp "$TMP/plain.jpg" xmp-google-composite.jpg
exiftool -q -overwrite_original -XMP-photoshop:Credit="Edited with Google AI" \
  -XMP-iptcExt:DigitalSourceType=http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia \
  xmp-google-composite.jpg

# Real-photo captions and credits that contain generator-like words: must give no provenance.
cp "$TMP/plain.jpg" exif-caption.jpg
exiftool -q -overwrite_original -Make=Canon -Model="EOS R5" -Artist="Flux Photography Studio" \
  -ImageDescription="Aurora borealis over Tromso; Gemini constellation; The Dalles, Oregon; financial stability" \
  -XMP-dc:Creator="Aurora Smith" -XMP-photoshop:Credit="Imagen: Gemini Observatory" -XMP-xmp:CreatorTool="Aurora HDR 2019" \
  exif-caption.jpg

# C2PA fixtures, signed with c2patool's built-in test certificate (issuer "C2PA Test Signing Cert").
manifest() {  # $1 digitalSourceType suffix, $2 softwareAgent name, $3 claim generator name
  cat <<JSON
{"claim_generator_info":[{"name":"$3","version":"1"}],
 "assertions":[{"label":"c2pa.actions","data":{"actions":[{"action":"c2pa.created",
   "digitalSourceType":"http://cv.iptc.org/newscodes/digitalsourcetype/$1","softwareAgent":{"name":"$2"}}]}}]}
JSON
}
manifest trainedAlgorithmicMedia "DALL-E" "gen-detect test fixture: OpenAI DALL-E" > "$TMP/dalle.json"
manifest digitalCapture "Test Camera" "gen-detect test fixture: camera" > "$TMP/capture.json"
c2patool "$TMP/plain.png" -m "$TMP/dalle.json" -o c2pa-signed-dalle.png -f >/dev/null 2>&1
c2patool "$TMP/plain.png" -m "$TMP/capture.json" -o c2pa-signed-capture.png -f >/dev/null 2>&1
manifest compositeWithTrainedAlgorithmicMedia "Photo Editor" "gen-detect test fixture: editor" > "$TMP/composite.json"
c2patool "$TMP/plain.png" -m "$TMP/composite.json" -o c2pa-signed-composite.png -f >/dev/null 2>&1
# A camera capture later edited with AI in the same manifest: must read as generated + edited, not authentic.
cat > "$TMP/capture-ai.json" <<'JSON'
{"claim_generator_info":[{"name":"gen-detect test fixture: camera + edit","version":"1"}],
 "assertions":[{"label":"c2pa.actions","data":{"actions":[
   {"action":"c2pa.created","digitalSourceType":"http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture","softwareAgent":{"name":"Test Camera"}},
   {"action":"c2pa.edited","digitalSourceType":"http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia","softwareAgent":{"name":"Adobe Firefly"}}]}}]}
JSON
c2patool "$TMP/plain.png" -m "$TMP/capture-ai.json" -o c2pa-capture-plus-ai.png -f >/dev/null 2>&1
# Root of c2patool's built-in test signing cert, for tests that need a *trusted* signer.
c2patool c2pa-signed-capture.png --certs 2>/dev/null | awk '/BEGIN CERTIFICATE/{buf=""} {buf=buf $0 "\n"} /END CERTIFICATE/{last=buf} END{printf "%s", last}' > c2patool-test-root.pem

# Tampered: flip one pixel byte inside IDAT of the signed DALL-E file -> assertion.dataHash.mismatch.
python3 - <<'PY'
import struct, zlib
b = bytearray(open("c2pa-signed-dalle.png", "rb").read())
i = b.find(b"IDAT"); n = struct.unpack(">I", b[i - 4:i])[0]
raw = bytearray(zlib.decompress(bytes(b[i + 4:i + 4 + n]))); raw[10] ^= 0xFF
new = zlib.compress(bytes(raw), 9)
out = b[:i - 4] + struct.pack(">I", len(new)) + b"IDAT" + new + struct.pack(">I", zlib.crc32(b"IDAT" + new) & 0xFFFFFFFF) + b[i + 4 + n + 4:]
open("c2pa-tampered.png", "wb").write(out)
PY
echo "fixtures written to $(pwd)"
