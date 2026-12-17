"""Create a local CLI archive from an existing release and Cargo registry."""
from pathlib import Path
import hashlib
import os
import platform
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

exe = 'sensevkoice.exe' if os.name == 'nt' else 'sensevkoice'
target = Path(os.environ.get('CARGO_TARGET_DIR', 'target'))
base = 'SenseVKoice-native-' + platform.system().lower() + '-' + platform.machine().lower()
dest = target / (base + '.zip')
registry = Path(os.environ.get('CARGO_HOME', Path.home()/'.cargo')) / 'registry'
tree = subprocess.check_output(['cargo','tree','--locked','--offline','-p','sensevkoice-cli',
    '--prefix','none','--edges','normal','--format','{p} {l}'],text=True)
records = sorted({line.removesuffix(' (*)') for line in tree.splitlines() if not line.startswith('sensevkoice')})
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=3,strict_timestamps=False) as z:
    z.write(target/'release'/exe,exe)
    for asset in ['LICENSE','README.md','README.zh-CN.md','Cargo.lock','Cargo.toml','rust-toolchain.toml']:
        z.write(asset)
    for f in (path for d in ['docs','tools','crates','bindings','tests','benches'] for path in Path(d).rglob('*') if '__pycache__' not in path.parts):
        if f.is_file():
            z.write(f)
    z.writestr('dependencies.txt','\n'.join(records)+'\n')
    for line in records:
        name,version,lic = line.split(' ',2)
        key = name+'-'+version[1:]
        root = next((registry/'src').glob('*/'+key))
        for f in root.iterdir():
            if f.is_file() and f.name.upper().startswith(('LICENSE','COPYING','NOTICE','COPYRIGHT')):
                z.write(f,'licenses/'+key+'/'+f.name)
        if lic == 'MPL-2.0':
            crate = next((registry/'cache').glob('*/'+key+'.crate'))
            z.write(crate,'sources/'+crate.name)
with ZipFile(dest) as z:
    if z.testzip() is not None:
        raise IOError('archive integrity check failed')
with dest.open('rb') as f:
    print(dest,hashlib.file_digest(f,'sha256').hexdigest())
