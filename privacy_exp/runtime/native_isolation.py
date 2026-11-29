"""Stage only a native role's inputs/model files, then deny peer filesystem access."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import json

from privacy_exp.production.apc_role import isolate


def stage(role,binary,arguments,own):
    own=Path(own);bin_dir=own/'bin';bin_dir.mkdir()
    executable=bin_dir/Path(binary).name;shutil.copyfile(binary,executable);executable.chmod(0o700)
    args=list(map(str,arguments));source=Path(args[1]);lines=[];models=own/'models';models.mkdir()
    for row in source.read_text().splitlines():
        fields=row.split()
        for i in range(1,len(fields)):
            if fields[i]=='-' or not fields[i].startswith('/'):continue
            original=Path(fields[i]);destination=models/(str(len(list(models.iterdir())))+'.bin')
            shutil.copyfile(original,destination);fields[i]=str(destination)
        lines.append(' '.join(fields))
    catalog=own/'catalog.tsv';catalog.write_text('\n'.join(lines)+'\n');args[1]=str(catalog)
    return executable,args


def stage_vm(own,binary,vm,guard,env,*,capture=False):
    own=Path(own);software=Path(tempfile.mkdtemp(prefix='privacy_vm_code_',dir='/dev/shm'))
    (own/'code_staging.json').write_text(json.dumps(dict(private_tmpfs=str(software)))+'\n')
    for source in (binary,vm,guard,Path(vm).parent/'libSPDZ.so'):
        target=software/Path(source).name;shutil.copyfile(source,target);target.chmod(0o700)
        if hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(Path(source).read_bytes()).digest():
            raise RuntimeError('VM_PRIVATE_STAGING_CHANGED_BYTES')
    if capture:
        private=software/'privacy_exp/build/capture/cloud_capture.so';private.parent.mkdir(parents=True)
        shutil.copyfile(env['PRIVACY_VM_CAPTURE_LIBRARY'],private)
        env['PRIVACY_VM_CAPTURE_LIBRARY']=str(private)
    return tuple(software/Path(p).name for p in (binary,vm,guard))


def preexec(own,peer_sentinel,capture_root=None,*,extra_writable=(),extra_readonly=(),require_catalog=True):
    own=Path(own).resolve(strict=True)
    readonly=['/usr','/lib','/lib64','/etc/ld.so.cache','/dev/urandom','/dev/null']
    readonly.extend(Path(p).resolve(strict=True) for p in extra_readonly)
    writable=[own]
    writable.extend(Path(p).resolve(strict=True) for p in extra_writable)
    if capture_root is not None:writable.append(Path(capture_root).resolve(strict=True))
    def enter():
        isolate(readonly,writable)
        # Check the real existing peer path before executing the protocol.
        try:Path(peer_sentinel).read_bytes()
        except PermissionError:pass
        else:raise RuntimeError('NATIVE_CONSUMER_PEER_FILESYSTEM_VISIBLE')
        if require_catalog and not (own/'catalog.tsv').read_bytes():raise RuntimeError('OWN_CATALOG_NOT_READABLE')
    return enter
