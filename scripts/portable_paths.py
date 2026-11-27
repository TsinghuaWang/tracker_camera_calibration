"""Rebase runtime JSON paths in memory after moving the complete project folder.

Raw files and historical numerical JSON bytes are never rewritten for relocation.
"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def register():
    file=ROOT/'.portable_roots.json'
    roots=json.loads(file.read_text()) if file.exists() else []
    value=str(ROOT)
    if value not in roots:
        roots.append(value);file.write_text(json.dumps(roots,indent=2)+'\n')

def rebase(value):
    file=ROOT/'.portable_roots.json'
    roots=json.loads(file.read_text()) if file.exists() else []
    def visit(v):
        if isinstance(v,str):
            # Handle both slash styles when relocating between operating systems.
            normalized=v.replace('\\','/')
            for root in roots:
                old=root.replace('\\','/').rstrip('/')
                if normalized==old:return str(ROOT)
                if normalized.startswith(old+'/'):return str(ROOT/normalized[len(old)+1:])
            return v
        if isinstance(v,list):return [visit(x) for x in v]
        if isinstance(v,dict):return {visit(k):visit(x) for k,x in v.items()}
        return v
    return visit(value)
