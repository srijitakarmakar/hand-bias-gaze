"""Hand-only removal with a matched re-pasted control, from the approved masks (inpaint env, LaMa only).
erased  : LaMa inpaint of (tight hand outline dilated 7 px) + mirror hands; held objects stay.
repaste : erased image with the original hand pasted back through the tight outline (mirror stays removed).
Output: gwi_erasure_v3/{original,repaste,erased}/  (750x600 PNG). Never touches existing folders."""
import os,json,numpy as np,cv2
from PIL import Image
from simple_lama_inpainting import SimpleLama
W,H=750,600;ORIG='data/gwi_originals';C='hand_masks_v2_candidates';OUT='gwi_erasure_v3'
if os.path.exists(OUT):raise SystemExit(f'{OUT} exists; refusing to overwrite')
for d in ('original','repaste','erased','qa'):os.makedirs(f'{OUT}/{d}')
info=json.load(open(f'{C}/hands_v2.json'));lama=SimpleLama();k7=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15));tiles=[];log=[]
for n in sorted(info):
    pil=Image.open(f'{ORIG}/{n}').convert('RGB').resize((W,H));o=np.array(pil)
    hand=cv2.imread(f'{C}/tight_hand/{n}',0)>0;lab=cv2.imread(f'{C}/labels_v2/{n}',0);mir=np.zeros((H,W),bool)
    for m in info[n]['mirror']:mir|=lab==m
    er_m=(cv2.dilate(hand.astype(np.uint8),k7)>0)|(cv2.dilate(mir.astype(np.uint8),k7)>0)
    r=np.array(lama(pil,Image.fromarray(er_m.astype(np.uint8)*255)))[:H,:W];er=o.copy();er[er_m]=r[er_m]
    a=cv2.GaussianBlur(hand.astype(np.float32),(0,0),1.0);a[~(cv2.dilate(hand.astype(np.uint8),np.ones((5,5),np.uint8))>0)]=0;a=a[...,None]
    rp=np.rint(a*o+(1-a)*er).astype(np.uint8)
    for d,im in (('original',o),('repaste',rp),('erased',er)):Image.fromarray(im).save(f'{OUT}/{d}/{n}')
    log.append((n,int(er_m.sum()),int((np.abs(rp.astype(int)-o.astype(int)).sum(2)>0).sum())))
    t=[cv2.resize(x,(250,200),interpolation=cv2.INTER_AREA) for x in (o,rp,er)];tiles.append(np.hstack(t))
for k in range(0,52,13):Image.fromarray(np.vstack(tiles[k:k+13])).save(f'{OUT}/qa/sheet_{k//13+1}.png')
print('done',len(log),'| erase-mask px median',int(np.median([l[1] for l in log])),'| repaste pixels differing from original, median',int(np.median([l[2] for l in log])))
