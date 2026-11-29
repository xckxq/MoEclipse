"""Fresh local User sharing with three actual-native, role-separated receipts."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import select
import subprocess
import uuid
import shutil
import tempfile

from privacy_exp.runtime.full16_binding import ACK_KIND,FIELDS,ack_bytes
from privacy_exp.runtime.semi2k import HERE,sha


class LocalInputSharing:
    def __init__(self,book,view=None):self.book,self.view=book,view

    def native(self,mode,role,directory,expected,arguments,*,isolation_root=None,output_roots=()):
        binary=HERE/'build/fresh_input/fresh_input'
        build=json.loads((HERE/'reports/fresh_input_build.json').read_bytes())
        for path,digest in build['files'].items():
            if sha(HERE/path)!=digest:raise RuntimeError('input-sharing source/binary changed')
        root=Path(directory);root.mkdir(parents=True,exist_ok=False)
        context=root/'dispatch.ack';key=secrets.token_bytes(32)
        enter=None
        scratch=None
        output_copies=[]
        if isolation_root is not None:
            scratch=Path(tempfile.mkdtemp(prefix='privacy_input_code_',dir='/dev/shm'))
            executable=scratch/'fresh_input';shutil.copyfile(binary,executable);executable.chmod(0o700)
            context=scratch/'dispatch.ack'
            native_arguments=[]
            for i,path in enumerate(arguments):
                local=scratch/f'argument_{i}.bin';native_arguments.append(local)
                if mode=='split' and i>=2:output_copies.append((local,Path(path)))
                else:shutil.copyfile(path,local)
            arguments=native_arguments
            from privacy_exp.production.apc_role import isolate
            def enter():
                isolate(['/usr','/lib','/lib64','/etc/ld.so.cache','/dev/null'],[scratch])
            binary=executable
        process=subprocess.Popen(['/usr/bin/nice','-n','15',str(binary),mode,role],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1,start_new_session=True,preexec_fn=enter)
        try:
            if not select.select([process.stdout],[],[],10)[0]:raise TimeoutError('input helper readiness')
            if process.stdout.readline().strip()!=f'READY {process.pid}':
                process.wait(timeout=5)
                (root/'startup.stderr').write_text(process.stderr.read())
                raise RuntimeError('input helper READY mismatch:'+str(root))
            expected=dict(expected,role=role,pid=process.pid,kernel_sha256=sha(binary),consumer_word_bits=128)
            lines=[ACK_KIND,key.hex()]+[str(expected[k]) for k in FIELDS]
            with os.fdopen(os.open(context,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'w') as out:
                out.write('\n'.join(lines)+'\n')
            count=expected['consumed_records']
            stdout,stderr=process.communicate('\n'.join(map(str,[context,count,*arguments]))+'\n',timeout=20)
            if process.returncode:raise RuntimeError('input helper failed: '+stderr.strip())
            records=[json.loads(line) for line in stdout.splitlines()]
            if len(records)!=1:raise RuntimeError('exactly one native input ACK required')
            receipt=records[0]
            if receipt.get('kind')!=ACK_KIND or any(receipt.get(k)!=v for k,v in expected.items()):
                raise RuntimeError('input helper ACK scope mismatch')
            mac=hmac.new(key,ack_bytes(receipt),hashlib.sha256).hexdigest()
            if not hmac.compare_digest(mac,receipt.get('mac','')):raise RuntimeError('input ACK authentication failed')
            for source,destination in output_copies:
                with source.open('rb') as inp,destination.open('xb') as out:shutil.copyfileobj(inp,out,65536)
            return receipt
        finally:
            if process.poll() is None:process.kill();process.wait() # only this owned isolated helper
            process.stdin.close();process.stdout.close();process.stderr.close()
            context.unlink(missing_ok=True)
            for path in root.glob('dispatch.ack.claimed.*'):path.unlink()
            if scratch is not None:
                if scratch.parent!=Path('/dev/shm') or not scratch.name.startswith('privacy_input_code_'):raise RuntimeError('FOREIGN_INPUT_CODE')
                shutil.rmtree(scratch)

    def split(self,*,pool,request_id,count,clear_input,directory):
        if os.name=='nt':raise RuntimeError('validated WSL native helper required')
        if self.view is not None and self.view.request!=request_id:raise RuntimeError('Cloud view belongs to another request')
        root=Path(directory);root.mkdir(parents=True,exist_ok=False)
        claim=self.book.claim(pool,request_id,count);delivery=uuid.uuid4().hex
        formal=not self.book.fixture_mode
        if formal:
            for role in ('user','cloud','edge'):(root/role).mkdir()
            user=root/'user';mask=user/'user_mask.grant'
            original=Path(clear_input);clear_input=user/'clear.input.bin';shutil.copyfile(original,clear_input)
            cloud=root/'cloud/input.bin';edge=root/'edge/input.bin'
        else:
            mask=root/'user_mask.grant';cloud=root/'cloud.input.bin';edge=root/'edge.input.bin'
        self.book.export(claim['id'],mask)
        common=dict(request_id=request_id,layer=-1,operation_id='initial_input_sharing',
            generation_id=claim['generation'],claim_id=delivery,start=claim['start'],end=claim['end'],consumed_records=count)
        receipts={}
        receipts['user']=self.native('split','user',root/'user/native' if formal else root/'user_native',
            dict(common,material_id=pool,claim_id=claim['id']),[clear_input,mask,cloud,edge],
            isolation_root=root/'user' if formal else None,
            output_roots=[root/'cloud',root/'edge'] if formal else [])
        roles={}
        for role,path in (('cloud',cloud),('edge',edge)):
            own_id=delivery+':'+role+':'+sha(path)
            receipt=self.native('accept',role,root/role/'native' if formal else root/(role+'_native'),
                dict(common,material_id=own_id),[path],isolation_root=root/role if formal else None)
            receipts[role]=receipt
            # No peer hash, token IDs, clear embedding, User mask path or User receipt.
            roles[role]=dict(version=1,request_id=request_id,delivery_id=delivery,role=role,
                own_share_path=str(path),own_share_sha256=sha(path),words=count,
                transport='LOCAL_ROLE_FILE_DELIVERY',native_ack=receipt)
            (root/(role+'.receipt.json')).write_text(json.dumps(roles[role],indent=2)+'\n')
        self.book.commit(claim['id'],receipts)
        if self.view is not None:
            from privacy_exp.runtime.own_observations import cloud_file
            cloud_file(self,-1,'initial_input_sharing','own_input_share',cloud)
            self.view.native_ack(self.view.scope(-1,'initial_input_sharing'),receipts['cloud'])
        mask.unlink() # discard grant only after all authenticated native completions
        if formal:Path(clear_input).unlink()
        return dict(request_id=request_id,delivery_id=delivery,claim_id=claim['id'],roles=roles,
            paired_native_ACK_PASS=True,
            source_origin=self.book.source_origin(claim['id']) if hasattr(self.book,'source_origin') else 'SYNTHETIC_TEST',
            formal_privacy_eligible=False)
