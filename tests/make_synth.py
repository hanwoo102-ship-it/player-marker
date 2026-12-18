import numpy as np, cv2, sys
W,H,N=1280,720,90
out=cv2.VideoWriter(sys.argv[1],cv2.VideoWriter_fourcc(*'mp4v'),30,(W,H))
rng=np.random.default_rng(0)
tex=(rng.random((H,W*2))*25).astype(np.uint8)
for f in range(N):
    pan=int(f*3)
    img=np.zeros((H,W,3),np.uint8); img[:]=(40,120,40)
    img[...,1]=np.clip(img[...,1].astype(int)+tex[:,pan:pan+W],0,255)
    for x in range(-pan%200,W,200): cv2.line(img,(x,0),(x+80,H),(200,230,200),2)
    cv2.ellipse(img,(640-pan,500),(300,90),0,0,360,(220,240,220),2)
    for k,(col,x0,y0,vx) in enumerate([((40,40,220),400,420,4.0),((220,120,30),800,380,-2.0)]):
        x=int(x0+vx*f-pan*0.3); y=int(y0+15*np.sin(f/10+k))
        cv2.rectangle(img,(x-10,y-40),(x+10,y),col,-1)
        cv2.circle(img,(x,y-48),8,(180,200,240),-1)
        cv2.line(img,(x-5,y),(x-8,y+22),(30,30,30),4); cv2.line(img,(x+5,y),(x+8,y+22),(30,30,30),4)
    out.write(img)
out.release()
