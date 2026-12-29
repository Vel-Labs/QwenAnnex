import pty,fcntl,termios,struct,os,subprocess,select,time,json,zipfile,hashlib,shutil
from pathlib import Path
r=Path(__file__).resolve().parent
def session(folder,mode,task):
    before=set(folder.glob('turns-*'));master,slave=pty.openpty()
    fcntl.ioctl(slave,termios.TIOCSWINSZ,struct.pack('HHHH',38,100,0,0))
    proc=subprocess.Popen([str(r/'compiled.command'),'--sessions',str(folder),'--start',mode],stdin=slave,stdout=slave,stderr=slave,env=dict(os.environ,TERM='xterm-256color',LC_ALL='en_US.UTF-8'));os.close(slave)
    buf=bytearray();limit=time.monotonic()+480
    def wait(predicate):
        while not predicate():
            if proc.poll() is not None or time.monotonic()>limit:raise RuntimeError(bytes(buf[-1800:]))
            if select.select([master],[],[],.04)[0]:buf.extend(os.read(master,65536));del buf[:-12000]
    try:
        wait(lambda:b'Choose a direction' in buf)
        log=next(iter(set(folder.glob('turns-*'))-before))
        def rows():return [json.loads(s) for s in log.read_text().splitlines() if s.endswith('}')]
        if task=='create':
            keys='ssddwwa'
            os.write(master,keys.encode())
            wait(lambda:sum(x.get('authority')=='human' for x in rows())==len(keys))
        else:
            os.write(master,b'/finish the level for me\r')
            if task=='interrupt':
                wait(lambda:sum(x.get('authority')=='QwenAuto' for x in rows())>=3)
            else:
                wait(lambda:any(x.get('event')=='auto_stop' for x in rows()))
            os.write(master,b'd')
            wait(lambda:rows()[-1].get('authority')=='human')
        os.write(master,b'k')
        close_limit=time.monotonic()+25
        while proc.poll() is None and time.monotonic()<close_limit:
            if select.select([master],[],[],.05)[0]:
                try:os.read(master,65536)
                except OSError:break
        proc.wait(timeout=5)
        assert proc.returncode==0
        res=rows()
        with zipfile.ZipFile(folder/'checkpoint-card.zip') as z:
            ram=z.read('ram.bin');assert hashlib.sha256(ram[624:1392]).hexdigest()==(res[-1]['output_frame'] if len(res)>1 else res[0]['frame'])
        return dict(first=next(x for x in res if x.get('event')=='start'),last=res[-1],stops=[x for x in res if x.get('event')=='auto_stop'],auto=sum(x.get('authority')=='QwenAuto' for x in res),gs=struct.unpack_from('<I',ram,1464)[0])
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        os.close(master)
def main():
    f=r/'verified-terminal';f.mkdir()
    report={}
    for task in ['create','interrupt','finish']:
        p=f/task;p.mkdir()
        if task!='create':shutil.copy2(f/'create/checkpoint-card.zip',p/'checkpoint-card.zip')
        report[task]=session(p,'cold-replay' if task=='create' else 'resume',task)
        (f/'summary.json').write_text(json.dumps(report,indent=2))
        print(task,report[task]['auto'],report[task]['gs'],flush=True)
    assert report['create']['last']['output_frame']==report['finish']['first']['frame']==report['interrupt']['first']['frame']
    assert report['interrupt']['auto']>=3 and not report['interrupt']['stops']
    assert report['finish']['auto']==722 and report['finish']['gs']==1
    assert report['finish']['stops'][-1]['action']=='done' and report['finish']['last']['authority']=='human'
if __name__=='__main__':main()
