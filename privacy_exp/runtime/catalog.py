"""Request-bound allocations from an already admitted, identity-bound pool.

This module never generates or admits a material. Formal admission remains
disabled in the frozen Ledger until a verified producer path is delivered.
"""
import json
import re


class MaterialCatalog:
    def __init__(self,ledger,request_id,pools,*,fixture_mode=False):
        if not re.fullmatch(r'[A-Za-z0-9_.:-]+',request_id):raise ValueError('unsafe request identity')
        self.ledger,self.request_id,self.pools=ledger,request_id,pools
        self.fixture_mode=fixture_mode
        self.issued=[]

    @staticmethod
    def pool_key(layer,kind,qualifier=''):
        # Layer-dependent linear correlations must never borrow another layer,
        # expert/projection or static-matrix identity's records.
        if kind in ('APC','W0'):
            if not qualifier:raise ValueError('linear correlation lacks static scope')
            return f'{kind}:L{layer}:{qualifier}'
        return kind

    def allocate(self,layer,stage,kind,count,*,qualifier=''):
        if not -1<=layer<=16 or not re.fullmatch(r'[A-Za-z0-9_.:-]+',stage):raise ValueError('operation scope')
        key=self.pool_key(layer,kind,qualifier)
        description=self.pools.get(key)
        if description is None:raise RuntimeError('missing compatible material pool: '+key)
        material_id=description['material_id'];record=self.ledger.db.execute(
            'SELECT * FROM materials WHERE id=?',(material_id,)).fetchone()
        if record is None:raise RuntimeError('pool material not admitted')
        record=dict(record)
        if record['primitive']!=key or record['generation_id']!=description['generation_id']:
            raise RuntimeError('pool descriptor/actual material identity mismatch')
        if record['origin']=='SYNTHETIC_TEST':
            if not self.fixture_mode:raise RuntimeError('synthetic material forbidden for formal execution')
        else:
            # No mechanism can silently relabel historical/unknown data as new.
            raise RuntimeError('FORMAL_ADMISSION_DISABLED: verified generator receipt required')
        allocation=self.ledger.allocate(material_id,self.request_id,count)
        self.issued.append(dict(layer=layer,stage=stage,kind=kind,qualifier=qualifier,
            material_id=material_id,allocation_id=allocation,count=count))
        return allocation

    def semi2k(self,layer,stage,key,count):
        return self.allocate(layer,stage,'Semi2k_'+key,count)

    def assert_consumed(self):
        for item in self.issued:
            claims=self.ledger.db.execute('SELECT state,start,end FROM claims WHERE allocation_id=?',
                (item['allocation_id'],)).fetchall()
            if len(claims)!=1 or claims[0]['state']!='ACKED' or claims[0]['end']-claims[0]['start']!=item['count']:
                raise RuntimeError('issued allocation lacks one exact paired native completion')

    def report(self):return list(self.issued)
