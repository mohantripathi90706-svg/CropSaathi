"""Build the static edge app from versioned, digest-checked artifacts."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from configs import config as cfg

ROOT = cfg.ROOT
OUT = ROOT / 'dist'
SPEC = json.loads((ROOT / 'mlops/model.json').read_text())
NODE = ROOT / 'node_modules'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(flag, message):
    if not flag:
        raise ValueError(message)


def prepare_model():
    local = Path(os.environ.get("CROPSAATHI_MODEL", cfg.ONNX_PATH))
    if not local.exists():
        if 'CROPSAATHI_MODEL' in os.environ:
            raise FileNotFoundError(local)
        with urllib.request.urlopen(SPEC['url'], timeout=90) as response:
            data = response.read(SPEC['bytes'] + 1)
        check(sha(data) == SPEC['sha256'], "Downloaded model checksum mismatch")
        local.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=local.parent, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, local)
    check(local.stat().st_size == SPEC['bytes'] and sha(local.read_bytes()) == SPEC['sha256'],
          "Model checksum mismatch. Leave original files alone and point CROPSAATHI_MODEL at a verified export.")
    return local


def build():
    model = prepare_model()
    raw = cfg.LABELS_PATH.read_bytes().replace(b'\r\n', b'\n')
    check(sha(raw) == SPEC['labels_sha256'], "Unexpected label order or contents")
    check(len(set(json.loads(raw))) == 15, "Expected 15 labels")
    ort = NODE / 'onnxruntime-web'
    check(json.loads((ort / 'package.json').read_text())['version'] == SPEC['runtime'], "Incorrect ORT")
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / 'web', OUT)
    model_name = f"leaf-{SPEC['sha256'][:12]}.onnx"
    shutil.copyfile(model, OUT / model_name)
    for filename in ('ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'):
        shutil.copyfile(ort / 'dist' / filename, OUT / filename)
    for font in ['dm-sans','fraunces','noto-sans-devanagari']:
        directory = NODE / '@fontsource-variable' / font
        lang = 'devanagari' if font == 'noto-sans-devanagari' else 'latin'
        for style in (['normal','italic'] if font == 'fraunces' else ['normal']):
            shutil.copyfile(directory / 'files' / f'{font}-{lang}-wght-{style}.woff2',
                            OUT / f'{font}-{style}.woff2')
        shutil.copyfile(directory / 'LICENSE', OUT / 'licenses' / f'{font}.txt')
    lucide = NODE / 'lucide-static'
    shutil.copyfile(lucide / 'LICENSE', OUT / 'licenses/lucide.txt')
    markup = (OUT / "index.html").read_text()
    sprite = []
    for icon in sorted(set(re.findall(r'href="#i-([a-z-]+)"', markup))):
        path = (lucide / 'icons' / (icon+'.svg')).read_text().split('<svg',1)[1].split('>',1)[1].split('</svg>')[0]
        sprite.append(f'<symbol id="i-{icon}" viewBox="0 0 24 24">{path}</symbol>')
    (OUT / 'index.html').write_text(markup.replace('<!-- icons -->',''.join(sprite)))
    spec = dict(SPEC, file=model_name, labels=json.loads(raw), resize=cfg.RESIZE, size=cfg.IMG_SIZE,
                mean=cfg.MEAN, std=cfg.STD, input=cfg.INPUT_NAME, output=cfg.OUTPUT_NAME,
                policy=dict(mass=cfg.MIN_CROP_MASS, margin=cfg.MIN_MARGIN, confidence=cfg.MIN_CONFIDENCE))
    (OUT / 'release.json').write_text(json.dumps(spec, indent=2)+'\n')
    files = {p.relative_to(OUT).as_posix(): sha(p.read_bytes())
             for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'sw.js'}
    release = sha(json.dumps(files,sort_keys=True).encode())[:16]
    index = OUT / 'index.html'
    index.write_text(index.read_text().replace('<head>', f'<head>\n  <meta name="crop-release" content="{release}">'))
    files['index.html'] = sha(index.read_bytes())
    sw = OUT / 'sw.js'
    sw.write_text(sw.read_text().replace('__RELEASE__', release).replace('/*ASSETS*/{}', json.dumps(files)))
    files['sw.js'] = sha(sw.read_bytes())
    (OUT / 'checksums.json').write_text(json.dumps(files, indent=2)+'\n')
    print(f"Release {release} | model {SPEC['version']} | {len(files)} files")


if __name__ == "__main__":
    build()
