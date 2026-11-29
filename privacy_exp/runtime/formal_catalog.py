"""Use a verified production registry without editing passed legacy readers."""
import re
from privacy_exp.runtime.catalog import MaterialCatalog
from privacy_exp.materials.admission import VerifiedFreshLedger


class VerifiedMaterialCatalog(MaterialCatalog):
    def allocate(self,layer,stage,kind,count,*,qualifier=''):
        if not -1<=layer<=16 or not re.fullmatch('[A-Za-z0-9_.:-]+',stage):raise ValueError('operation scope')
        key=self.pool_key(layer,kind,qualifier);description=self.pools.get(key)
        if not description:raise RuntimeError('missing compatible pool '+key)
        if not isinstance(self.ledger,VerifiedFreshLedger):raise RuntimeError('verified ledger required')
        mid=description['material_id'];generation=description['generation_id']
        record=self.ledger.admission.require(mid,key,generation)
        if record['origin'] in ('SYNTHETIC_TEST','FRESH_COMPONENT_TEST'):
            if not self.fixture_mode:raise RuntimeError('synthetic material forbidden for formal execution')
        elif record['origin']!='FORMAL_FRESH':raise RuntimeError('unaccepted material origin')
        actual=self.ledger.db.execute('SELECT primitive,generation_id,origin FROM materials WHERE id=?',(mid,)).fetchone()
        if not actual or tuple(actual)!=(key,generation,record['origin']):raise RuntimeError('ledger/admission mismatch')
        allocation=self.ledger.allocate(mid,self.request_id,count)
        self.issued.append(dict(layer=layer,stage=stage,kind=kind,qualifier=qualifier,
            material_id=mid,allocation_id=allocation,count=count))
        return allocation
