"""Capture only the Cloud argument/output of a trusted role-separated adapter."""
from pathlib import Path


def cloud_words(bindings,layer,label,kind,values):
    view=getattr(bindings,'view',None)
    if view is None:return
    label+=getattr(bindings,'repeated_observation_scope',{}).get(layer,'')
    scope=view.scope(layer,label);offset=0
    for start in range(0,len(values),4096):
        block=b''.join((int(x)%(1<<128)).to_bytes(16,'little') for x in values[start:start+4096])
        view.append(scope,kind,block,stream='cloud_own_R128',offset=offset);offset+=len(block)


def cloud_file(bindings,layer,label,kind,path):
    view=getattr(bindings,'view',None)
    if view is None:return
    label+=getattr(bindings,'repeated_observation_scope',{}).get(layer,'')
    scope=view.scope(layer,label);offset=0
    with Path(path).open('rb') as source:
        while block:=source.read(65536):
            view.append(scope,kind,block,stream='cloud_own_native_file',offset=offset);offset+=len(block)
