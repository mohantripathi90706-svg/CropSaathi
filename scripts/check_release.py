"""Run numerical and routing regressions against the actual packaged model."""
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from PIL import Image
from src.cropsaathi.inference import Predictor, preprocess
from src.cropsaathi.reject import decide
from scripts.build_web import OUT, SPEC, check, sha


def validate():
    manifest = json.loads((OUT / 'release.json').read_text())
    for path, digest in json.loads((OUT / 'checksums.json').read_text()).items():
        check(sha((OUT / path).read_bytes()) == digest, path)
    check(sha((OUT / manifest['file']).read_bytes()) == SPEC['sha256'], 'wrong weights')
    p = Predictor(OUT / manifest['file'])
    check(manifest['labels'] == p.labels, 'label drift')
    check(p.input_name == manifest['input'] and p.session.get_inputs()[0].shape == [1,3,224,224], 'input contract')
    output = p.session.get_outputs()[0]
    check(output.name == manifest['output'] and output.shape == [1,15], 'output contract')
    with tempfile.TemporaryDirectory() as tmp:
        steps = []
        for sample in manifest['samples']:
            path = OUT / 'img' / (sample['image']+'.jpg')
            with Image.open(path) as source:
                data = source.convert('RGBA')
            x = preprocess(path)
            start = time.perf_counter()
            logits = p.session.run(None,{p.input_name:x})[0][0]
            ms = (time.perf_counter()-start)*1000
            probs = p.probabilities(path)
            result = decide(probs,p.labels,sample['crop'])
            check(np.isfinite(logits).all() and np.isclose(probs.sum(),1), 'non-finite')
            check(result['status']=='ok' and result['label']==sample['expected'], 'prediction regression')
            check(decide(probs,p.labels,'rice')['status']=='crop_mismatch', 'mismatch regression')
            steps.append(dict(**sample,width=data.width,height=data.height,logits=logits.tolist(),cpu_ms=round(ms,2)))
            (Path(tmp)/(sample['image']+'.rgba')).write_bytes(data.tobytes())
            x.astype('<f4').tofile(Path(tmp)/(sample['image']+'.f32'))
        rng = np.random.default_rng(9)
        for i,(w,h) in enumerate([(317,451),(451,317),(225,180),(980,1555)]):
            name = 'shape'+str(i)
            rgba = rng.integers(0,256,(h,w,4),dtype='uint8')
            path = Path(tmp)/(name+'.png')
            Image.fromarray(rgba).convert('RGB').save(path)
            rgba.tofile(Path(tmp)/(name+'.rgba'))
            preprocess(path).astype('<f4').tofile(Path(tmp)/(name+'.f32'))
            steps.append(dict(image=name,width=w,height=h))
        (Path(tmp)/'cases.json').write_text(json.dumps(steps))
        subprocess.run(['node','scripts/compare.mjs',tmp],check=True)


if __name__ == '__main__':
    validate()
