#!/usr/bin/env python3
"""Resolve historical paths, optionally using provenance directory or expected SHA256."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];MAPPING=ROOT/'docs/archive/migrations/2026-11-12-project-layout/path_map.json'
def _sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def resolve_recorded_path(value,expected_sha256=None,recorded_in=None):
 p=Path(value).expanduser();p=p if p.is_absolute() else ROOT/p
 record=json.loads(MAPPING.read_text()) if MAPPING.is_file() else dict(project_root=str(ROOT), prefixes=[])
 try:relative=p.relative_to(ROOT)
 except ValueError:
  try:relative=p.relative_to(Path(record['project_root']))
  except ValueError:return p
 candidates=[]
 def add(path):
  if path not in candidates:candidates.append(path)
 # An archived record should first read its own generation's source, where available.
 if recorded_in:
  source=Path(recorded_in).expanduser();source=source if source.is_absolute() else ROOT/source
  for parent in [source,*source.parents]:
   if parent.parent==ROOT/'log':add(parent/relative);add(parent/'source_snapshot'/relative);break
 add(p)
 for entry in record['prefixes']:
  old=Path(entry['old_path'])
  if relative==old or relative.is_relative_to(old):add(ROOT/entry['new_path']/relative.relative_to(old))
 # Follow successive historical renames, including old -> old-C1, without creating compatibility links.
 for depth in range(6):
  added=False
  for candidate in list(candidates):
   try:rel=candidate.relative_to(ROOT)
   except ValueError:continue
   for entry in record['prefixes']:
    prior=Path(entry['old_path'])
    if rel==prior or rel.is_relative_to(prior):
     nxt=ROOT/entry['new_path']/rel.relative_to(prior)
     if nxt not in candidates:add(nxt);added=True
  if not added:break
 if expected_sha256:
  for archive in sorted((ROOT/'log').glob('*')) if (ROOT/'log').exists() else []:
   if archive.is_dir():add(archive/relative);add(archive/'source_snapshot'/relative)
  for candidate in candidates:
   if candidate.is_file() and _sha(candidate)==expected_sha256:return candidate
  raise FileNotFoundError('No historical source matches the requested SHA256: '+str(value))
 for candidate in candidates:
  if candidate.exists():return candidate
 return candidates[1] if len(candidates)>1 else p

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('old_path');parser.add_argument('--sha256');parser.add_argument('--recorded-in');args=parser.parse_args();p=resolve_recorded_path(args.old_path,args.sha256,args.recorded_in);print(p);return 0 if p.exists() else 2
if __name__=='__main__':raise SystemExit(main())
