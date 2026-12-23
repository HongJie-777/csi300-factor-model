"""Immutable point-of-observation snapshots. Capture after each source refresh.
This timestamps observation, never reclassifies a current value as an old vintage.
"""
from datetime import datetime,timezone
import hashlib
import json
from scripts.pit_statements import RAW,DEST,FIELDS

def archive():
    vault=DEST/'snapshots'
    objects=vault/'objects'
    objects.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc)
    rows=[]
    for k in FIELDS:
        files=sorted((RAW/'fin'/k).glob('*.parquet'))
        assert len(files)==300
        for path in files:
            b=path.read_bytes()
            sha=hashlib.sha256(b).hexdigest()
            file=objects/(sha+'.parquet')
            if not file.exists():
                with file.open('xb') as fp:fp.write(b)
            assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
            rows.append(dict(source=path.relative_to(RAW).as_posix(),sha256=sha,bytes=len(b)))
    sig=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    prior=sorted(vault.glob('*.json'))
    before=json.loads(prior[-1].read_text()) if prior else None
    if before and before['digest']==sig:
        print('Unchanged since',before['observed_utc'],sig)
        return
    old={r['source']:r['sha256'] for r in before['objects']} if before else {}
    delta=[r['source'] for r in rows if r['sha256']!=old.get(r['source'])]
    data=dict(observed_utc=now.isoformat(),digest=sig,changed=delta,objects=rows)
    with (vault/(now.strftime('%Y%m%dT%H%M%S%fZ')+'.json')).open('x') as fp:
        json.dump(data,fp,indent=2)
    print('Snapshot',len(rows),'changed files',len(delta),'bytes',sum(r['bytes'] for r in rows),sig)
if __name__=='__main__':archive()
