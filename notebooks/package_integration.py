"""Yalnız açık dosya listesinden kod teslimi üret; veri/model/dashboard ekleme.

Proje kökünden: python notebooks/package_integration.py
Her çağrı yeni ZIP açar. İş hesapları veya ana karar işaretçileri değiştirilmez.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'notebooks/integration_manifest.json'


def delivery_files(root=ROOT):
    """Whitelist dışına veya kullanıcı verisine taşan teslimi kesin olarak reddet."""
    root=Path(root).resolve()
    manifest=json.loads((root/'notebooks/integration_manifest.json').read_text())
    names=manifest['files']
    if not names or len(names)!=len(set(names)):
        raise ValueError('Teslim dosya listesi boş veya mükerrer.')
    result=[]
    for name in names:
        rel=Path(name)
        allowed=rel.parts and rel.parts[0] in {'notebooks','python_kodlari'}
        if (not allowed or rel.is_absolute() or '..' in rel.parts or
                rel.suffix not in {'.py','.ipynb','.json','.txt','.md','.sql'} or
                {'__pycache__','.ipynb_checkpoints','tests'}.intersection(rel.parts)):
            raise ValueError('Kod teslimi dışında dosya: '+name)
        path=root/rel
        if not path.is_file() or not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError('Teslim dosyası bulunamadı/geçersiz: '+name)
        result.append((name,path))
    return result


def build(root=ROOT):
    root=Path(root).resolve()
    files=delivery_files(root)
    out=root/'outputs/jupyter_entegrasyon'
    out.mkdir(parents=True,exist_ok=True)
    ident=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
    target=out/(ident+'.zip')
    # Kaynaklar hash'lenir; manifest kod sürümünü içerir, veri sürümü icat etmez.
    payloads={name:path.read_bytes() for name,path in files}
    proof={'kind':'code_only_integration','run_id':ident,'data_included':False,
           'models_included':False,'dashboard_included':False,
           'files':{name:hashlib.sha256(data).hexdigest() for name,data in payloads.items()}}
    try:
        with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
            for name,data in sorted(payloads.items()):z.writestr('hedef_jupyter/'+name,data)
            z.writestr('hedef_jupyter/TESLIM_SURUMU.json',json.dumps(proof,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:raise ValueError('ZIP doğrulaması başarısız.')
    except Exception:
        target.unlink(missing_ok=True)
        raise
    (out/(ident+'.json')).write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    return target


if __name__=='__main__':
    print(build())
