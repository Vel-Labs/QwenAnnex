"""Drive the recorded PDFKit adapter. Navigation belongs to the test harness."""
import subprocess
from pathlib import Path
from PIL import Image
class Reader:
    def __init__(self, binary, pdf, output):
        output.mkdir()
        self.output=output;self.seq=0;self.page=1
        self.process=subprocess.Popen([str(binary),str(pdf),str(output),'.+-'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def show(self,page,size):
        while self.page!=page:
            direction=1 if self.page<page else -1
            self.render("NEXT" if direction==1 else "BACK",64)
            reached=int((self.output/'grade.tsv').read_text().splitlines()[-1].split()[1])
            if reached==self.page:raise ValueError(f'PDF has no page {page}')
            self.page=reached
        return self.render("OBS",size)
    def render(self,command,size):
        self.seq+=1;name=f'v{self.seq:03d}'
        self.process.stdin.write(f'{command} {name} {size}\n');self.process.stdin.flush()
        if self.process.stdout.readline().strip()!='ready':raise RuntimeError('PDFKit failed')
        with Image.open(self.output/(name+'.png')) as image:return image.convert('RGB')
    def close(self):
        self.process.stdin.close()
        if self.process.wait():raise RuntimeError('PDFKit did not exit cleanly')
