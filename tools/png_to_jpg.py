"""tools/png_to_jpg.py - shrink a prepared model's textures for the repository:
    python3 tools/png_to_jpg.py assets/k_sponza [more folders]
Every textures/*.png without transparency becomes a .jpg (quality 88) and scene.gltf
is rewritten to point at it.  PNGs that really use their alpha channel are kept."""
import json, os, sys
from PIL import Image

for folder in sys.argv[1:]:
    gl = os.path.join(folder, "scene.gltf")
    doc = json.load(open(gl))
    saved = 0
    for img in doc.get("images", []):
        uri = img.get("uri", "")
        if not uri.lower().endswith(".png"):
            continue
        path = os.path.join(folder, uri)
        im = Image.open(path)
        if im.mode in ("RGBA", "LA") and im.getchannel("A").getextrema()[0] < 250:
            continue                                   # real transparency: keep the PNG
        new = uri[:-4] + ".jpg"
        im.convert("RGB").save(os.path.join(folder, new), quality=88)
        saved += os.path.getsize(path) - os.path.getsize(os.path.join(folder, new))
        os.remove(path)
        img["uri"] = new
        img["mimeType"] = "image/jpeg"
    json.dump(doc, open(gl, "w"))
    print(folder, "saved %.1f MB" % (saved / 1e6))
