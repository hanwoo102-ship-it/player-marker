import sys, time, numpy as np, cv2
sys.path.insert(0, '/home/claude/fm')
from footballmotion.project import Project
from footballmotion.render import compose, export
from footballmotion.graphics.library import TOOLS
p = Project('/tmp/synth.mp4'); p.start, p.end = 0, 89
a = p.add_player('김선수'); p.add_click(a, 0, 400, 372)   # head of red player
b = p.add_player('박선수'); p.add_click(b, 0, 800, 332)
t=time.time(); msg = p.run_tracking(prefer=sys.argv[1] if len(sys.argv)>1 else 'auto'); print('track', msg, round(time.time()-t,1),'s')
for pid in (a,b):
    tr=p.tracks[pid]; print(pid, 'frames', len(tr), 'f0 head', np.round(tr[0]['head']), 'f60 foot', np.round(tr[60]['foot']), 'review', p.review[pid][:8])
# expected red head at f60: x=400+4*60-pan*0.3(pan=180 -> 54)=586, y ~ 420+15sin(6)-48
print('expected red head f60 ~', 400+240-54, round(420+15*np.sin(6)-48))
print('H f60 translation', np.round(p.H[60][:2,2],1), '(expect ~ +180,0)')
for k in TOOLS: p.add_layer(k, [a, b], 5)
for L in p.layers:
    if L['type']=='zone': L['opts']['points']=[[300,450],[600,450],[650,600],[250,600]]
    if L['type']=='profile': L['text']='김선수 | 10 | MF | 수원삼성'
    if L['type'] in ('caption','text'): L['text']='공간 스캔'
    L['end']=80
t=time.time()
for f in (10, 30, 50):
    out, ov = compose(p, f, p.video.frame(f)); cv2.imwrite(f'/tmp/comp_{f}.jpg', cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
print('compose 3 frames', round(time.time()-t,2),'s')
