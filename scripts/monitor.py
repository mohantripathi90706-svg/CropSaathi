"""External synthetic probe. No user images, credentials or browser data."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
TARGET = json.loads((ROOT / 'mlops/production.json').read_text())


def fetch(path):
    url = urllib.parse.urljoin(TARGET['url'],path)
    if not url.startswith(TARGET['url']):
        raise ValueError('Asset outside deployment')
    start = time.perf_counter()
    with urllib.request.urlopen(url,timeout=60) as response:
        if not response.geturl().startswith(TARGET['url']):
            raise ValueError('Unexpected redirect')
        mime = response.headers.get_content_type()
        data = response.read(25_000_000)
    print(f'{path or "/"} {mime} {len(data)} B {(time.perf_counter()-start)*1000:.0f} ms')
    if path.endswith('.mjs') and mime not in {'text/javascript','application/javascript'}:
        raise ValueError(f'Unexpected JS MIME type {mime}')
    if path.endswith('.wasm') and mime != 'application/wasm':
        raise ValueError('WASM MIME type changed')
    return data


def main():
    if b'CropSaathi' not in fetch(''):
        raise ValueError('App shell missing')
    manifest = json.loads(fetch('release.json'))
    if manifest['version'] != TARGET['model_version'] or manifest['sha256'] != TARGET['model_sha256']:
        raise ValueError('Production version drift')
    digests = json.loads(fetch('checksums.json'))
    if digests[manifest['file']] != TARGET['model_sha256']:
        raise ValueError('Unexpected model digest')
    def validate(path):
        if hashlib.sha256(fetch(path)).hexdigest() != digests[path]:
            raise ValueError(f'Broken asset {path}')
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(validate,['app.mjs','worker.mjs','core.mjs','text.mjs','style.css',
            'ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm',
            'img/healthy.jpg','img/blight.jpg','img/rust.jpg','img/farm.webp',manifest['file']]))
    print('Production probe passed')


if __name__=='__main__':
    main()
