import numpy as np
import struct
def decode(data,previous=None):
    canvas=np.zeros((240,320),np.uint8) if previous is None else previous.copy()
    touched=np.zeros(canvas.shape,bool);i=0;windows=[];pal=-1;ended=False;col=0
    if data.startswith(b"DOOMD_FRAME "):i=data.index(b"\n")+1
    while i<len(data):
        if data[i:]==b'\x02' and ended:break
        assert data[i]==1,(i,data[i:i+12]);tag=chr(data[i+1]);i+=2
        if tag=='P':pal=data[i];i+=1
        elif tag=='W':
            x0,x1,y0,y1,flags=struct.unpack_from('<5H',data,i);i+=10;col=x0
            assert 0<=x0<=x1<320 and 0<=y0<=y1<240 and flags==0
            windows.append([x0,x1,y0,y1,flags])
        elif tag=='D':
            n=struct.unpack_from('<H',data,i)[0];i+=2;h=y1-y0+1
            assert n%h==0 and col+n//h<=x1+1
            canvas[y0:y1+1,col:col+n//h]=np.frombuffer(data[i:i+n],np.uint8).reshape(-1,h).T
            touched[y0:y1+1,col:col+n//h]=True;col+=n//h;i+=n
        elif tag=='E':frame=struct.unpack_from('<H',data,i)[0];i+=2;ended=True
        else:raise ValueError(tag)
    assert ended and pal>=0 and data[i:]==b'\x02'
    if previous is None:assert touched.all(),('missing initial display pixels',touched.sum(),windows)
    return canvas,dict(frame=frame,palette=pal,windows=windows,pixels=int(touched.sum()))
