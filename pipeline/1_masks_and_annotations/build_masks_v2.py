"""Draft corrected hand masks: old MediaPipe masks + hand-drawn polygons (750x600 coords),
same dilation and feather as make_hand_masks.py. Writes only inside hand_masks_v2_candidates/."""
import os,glob,json,numpy as np,cv2
from PIL import Image
W,H=750,600;D=14;F=21;OUT='hand_masks_v2_candidates'
for d in ('masks_v2','labels_v2','review_v2'): os.makedirs(f'{OUT}/{d}',exist_ok=True)
POLY={
'scene2image1_yes.png':[[(266,385),(270,365),(285,352),(300,352),(312,365),(313,375),(305,388),(290,390),(280,398),(268,400)]],
'scene2image2_no.png':[[(268,382),(272,368),(285,356),(298,353),(310,360),(314,372),(305,385),(295,388),(280,395),(270,398)]],
'scene5image1_yes.png':[[(176,402),(186,398),(192,403),(190,418),(182,424),(176,418)]],
'scene6image2_no.png':[[(278,372),(295,364),(315,362),(330,375),(332,392),(322,405),(300,405),(285,395)]],
'scene8image2_no.png':[[(110,599),(125,578),(165,574),(205,572),(240,566),(258,556),(272,556),(280,575),(290,575),(308,566),(313,572),(305,599)]],
'scene12image1_yes.png':[[(190,280),(243,275),(240,292),(225,303),(207,310),(195,315),(190,300)]],
'scene13image1_yes.png':[[(186,425),(192,413),(200,418),(210,424),(211,433),(205,440),(195,440),(186,436)]],
'scene15image1_yes.png':[[(205,392),(212,382),(225,365),(240,352),(262,350),(266,358),(263,378),(255,390),(240,392),(230,398),(208,400)]],
'scene15image2_no.png':[[(215,385),(225,372),(240,358),(250,354),(268,368),(272,372),(265,385),(250,392),(235,392),(218,395)]],
'scene18image1_yes.png':[[(196,452),(198,430),(212,415),(232,400),(243,398),(244,410),(232,425),(220,438),(210,452)],[(258,405),(268,410),(272,420),(270,435),(268,460),(260,478),(250,480),(245,470),(258,440),(258,420)]],
'scene19image1_yes.png':[[(113,599),(118,575),(135,552),(150,540),(165,530),(175,535),(172,550),(162,562),(158,580),(160,599)],[(232,599),(240,585),(252,572),(262,572),(264,585),(262,599)]],
'scene19image2_no.png':[[(128,599),(132,585),(140,565),(165,535),(182,517),(192,514),(200,520),(200,535),(190,552),(178,572),(182,585),(200,588),(235,585),(235,599)]],
'scene20image1_yes.png':[[(268,345),(272,330),(285,324),(300,326),(308,335),(307,345),(296,348),(280,350)]],
'scene20image2_no.png':[[(250,342),(262,322),(282,306),(296,310),(306,328),(304,335),(290,342),(275,345)]],
'scene21image1_yes.png':[[(250,335),(262,328),(285,316),(320,312),(345,318),(365,325),(370,345),(362,368),(350,372),(345,350),(338,338),(300,340),(265,345),(252,343)]],
'scene21image2_no.png':[[(276,325),(285,318),(300,312),(325,308),(345,310),(330,325),(295,335),(290,345),(280,345),(276,338)]],
'scene23image1_yes.png':[[(258,443),(275,428),(292,420),(302,440),(300,462),(292,478),(282,482),(275,478),(268,460)]],
'scene23image2_no.png':[[(258,445),(275,430),(292,420),(300,445),(300,490),(292,498),(283,498),(275,470),(262,458)]]}
MIRROR={n:[(703,292),(712,280),(725,268),(749,260),(749,303),(735,307),(712,307)] for n in ('scene20image1_yes.png','scene20image2_no.png')}
# merged outlines: returns True for pixels of the second hand
SPLIT={'scene14image1_yes.png':lambda x,y:(y>=512)&(x>=232),'scene14image2_no.png':lambda x,y:(y>=512)&(x>=245),
'scene25image1_yes.png':lambda x,y:(y>=370)&(x>=358),'scene25image2_no.png':lambda x,y:(y>=375)&(x>=355),
'scene5image2_no.png':lambda x,y:y>=410-(20/110)*(x-187)}
SPLIT['scene21image2_no.png']=lambda x,y:~((x>=270)&(y<345+(x-290)*0.42))
ATTACH={'scene19image2_no.png','scene21image2_no.png'}   # polygon extends an existing hand
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*D+1,2*D+1))
info={};yy,xx=np.mgrid[0:H,0:W]
for p in sorted(glob.glob('hand_masks/masks/*.png')):
    n=os.path.basename(p);old=cv2.resize(cv2.imread(p,0),(W,H));new=np.zeros((H,W),np.uint8);mir=np.zeros((H,W),np.uint8)
    for poly in POLY.get(n,[]): cv2.fillPoly(new,[np.array(poly,np.int32)],255)
    if n in MIRROR: cv2.fillPoly(mir,[np.array(MIRROR[n],np.int32)],255)
    def soft(m): return cv2.GaussianBlur(cv2.dilate(m,k),(F,F),0)
    mask=np.maximum.reduce([old,soft(new),soft(mir)]);hard=mask>127
    cv2.imwrite(f'{OUT}/masks_v2/{n}',mask)
    # hand instances: old-mask hands + drawn polygons as seeds; each mask pixel goes to its nearest seed
    oh=(old>127).astype(np.uint8);nc,seed=cv2.connectedComponents(oh);seed=seed.astype(np.int32)
    if n in SPLIT:
        b_=SPLIT[n](xx,yy)&(oh>0);seed=np.where(oh>0,1,0).astype(np.int32);seed[b_]=2
    next_id=int(seed.max())+1
    if new.any():
        if n in ATTACH and seed.max()>0:
            d=cv2.dilate(new,np.ones((31,31),np.uint8))>0;i=max(np.unique(seed[seed>0]),key=lambda j:((seed==j)&d).sum());seed[new>0]=i
        else:
            seed[new>0]=next_id;next_id+=1
    mid=None
    if mir.any(): mid=next_id;seed[mir>0]=mid
    ids=[int(i) for i in np.unique(seed) if i>0];dist=[]
    for i in ids: dist.append(cv2.distanceTransform((seed!=i).astype(np.uint8),cv2.DIST_L2,5))
    near=np.array(ids)[np.argmin(np.stack(dist),0)];lab=np.where(hard,near,0).astype(np.uint8)
    mids=[mid] if mid else []
    cv2.imwrite(f'{OUT}/labels_v2/{n}',lab)
    info[n]=dict(hands=[i for i in ids if i not in mids],mirror=mids,changed=bool(n in POLY or n in MIRROR or n in SPLIT))
    v=np.asarray(Image.open(f'data/gwi_originals/{n}').convert('RGB').resize((W,H))).copy()
    for i in ids:
        c,_=cv2.findContours((lab==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);col=(255,0,255) if i in mids else (0,255,0);cv2.drawContours(v,c,-1,col,2)
        ys,xs=np.where(lab==i);cv2.putText(v,('M' if i in mids else str(i)),(int(xs.mean())-8,int(ys.min())+20),0,.8,col,2)
    bar=np.zeros((48,W,3),np.uint8);cv2.putText(bar,n,(10,32),0,.85,(255,255,255),2)
    info[n]['_v']=np.vstack([bar,v])
json.dump({k:{a:b for a,b in v.items() if a!='_v'} for k,v in info.items()},open(f'{OUT}/hands_v2.json','w'),indent=1)
for s in sorted({n.split('image')[0] for n in info},key=lambda s:int(s[5:])):
    a,b=info[f'{s}image1_yes.png']['_v'],info[f'{s}image2_no.png']['_v'];Image.fromarray(np.hstack([a,np.full((a.shape[0],14,3),255,np.uint8),b])).save(f'{OUT}/review_v2/{s}.png')
print('hands per image:',sorted({len(v['hands']) for v in info.values()}),[(n,v['hands'],v['mirror']) for n,v in info.items() if v['mirror']])
print('one-hand images:',[n for n,v in info.items() if len(v['hands'])==1]);print('3+:',[(n,len(v['hands'])) for n,v in info.items() if len(v['hands'])>2])
print('changed:',sum(v['changed'] for v in info.values()))
