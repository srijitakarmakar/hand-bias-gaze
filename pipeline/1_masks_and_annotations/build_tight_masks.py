"""SAM outlines for the approved hands: tight hand masks and hand+object masks.
Writes only inside hand_masks_v2_candidates/ (tight_hand/, tight_unit/, review_tight/)."""
import os,json,numpy as np,cv2,torch,pandas as pd
from PIL import Image
from transformers import SamModel,SamProcessor
W,H=750,600;ORIG='data/gwi_originals'
for d in ('tight_hand','tight_unit','review_tight'):os.makedirs(d,exist_ok=True)
bb=pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile');info=json.load(open('hands_v2.json'))
dev='cuda';m=SamModel.from_pretrained('facebook/sam-vit-base').to(dev).eval();pr=SamProcessor.from_pretrained('facebook/sam-vit-base')
def sam(img,box,pts=None):
    kw=dict(input_boxes=[[list(map(float,box))]])
    if pts is not None:kw['input_points']=[[[list(map(float,p)) for p in pts]]]
    i=pr(img,return_tensors='pt',**kw).to(dev)
    with torch.no_grad():o=m(**i,multimask_output=True)
    ms=pr.image_processor.post_process_masks(o.pred_masks.cpu(),i['original_sizes'].cpu(),i['reshaped_input_sizes'].cpu())[0][0].numpy()
    return ms,o.iou_scores[0,0].cpu().numpy()
rows=[];pages={}
for n in sorted(info):
    img=Image.open(f'{ORIG}/{n}').convert('RGB').resize((W,H));o=np.array(img);lab=cv2.imread(f'labels_v2/{n}',0);b=bb.loc[n];pres='image1' in n
    tight=np.zeros((H,W),bool)
    for h in info[n]['hands']:
        L=lab==h;ys,xs=np.where(L);core=cv2.erode(L.astype(np.uint8),np.ones((27,27),np.uint8))>0
        if core.sum()<30:core=cv2.erode(L.astype(np.uint8),np.ones((13,13),np.uint8))>0
        cy,cx=(np.mean(np.where(core)[0]),np.mean(np.where(core)[1])) if core.any() else (ys.mean(),xs.mean())
        ms,sc=sam(img,(xs.min(),ys.min(),xs.max(),ys.max()),[(cx,cy)])
        best=None
        for k in np.argsort(-sc):
            t=ms[k]&L;fr=t.sum()/L.sum()
            if .25<=fr<=.95:best=t;break
        if best is None:best=cv2.erode(L.astype(np.uint8),np.ones((15,15),np.uint8))>0;rows.append((n,h,'fallback_hand'))
        tight|=best
    unit=tight.copy()
    if pres:
        x0,y0=int(b.handObj_TopLeftX),int(b.handObj_TopLeftY);x1,y1=int(x0+b.handObj_Width),int(y0+b.handObj_Height);x0,y0=max(0,x0),max(0,y0);x1,y1=min(W-1,x1),min(H-1,y1)
        ms,sc=sam(img,(x0,y0,x1,y1));Bx=np.zeros((H,W),bool);Bx[y0:y1+1,x0:x1+1]=True;A=Bx.sum();best=None
        for k in np.argsort(-sc):
            t=ms[k]&Bx
            if .08<=t.sum()/A<=.85:best=t;break
        if best is None:rows.append((n,0,'fallback_unit'))
        else:unit|=best
    unit=cv2.morphologyEx(unit.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0;tight=cv2.morphologyEx(tight.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
    cv2.imwrite(f'tight_hand/{n}',tight.astype(np.uint8)*255);cv2.imwrite(f'tight_unit/{n}',unit.astype(np.uint8)*255)
    v=o.copy();c,_=cv2.findContours(unit.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(v,c,-1,(0,255,255),2)
    c,_=cv2.findContours(tight.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(v,c,-1,(0,255,0),1)
    bar=np.zeros((46,W,3),np.uint8);cv2.putText(bar,n,(8,31),0,.8,(255,255,255),2);pages[n]=np.vstack([bar,v])
    print(n,'hand',int(tight.sum()),'unit',int(unit.sum()),flush=True)
for s in sorted({n.split('image')[0] for n in info},key=lambda s:int(s[5:])):
    a,b_=pages[f'{s}image1_yes.png'],pages[f'{s}image2_no.png'];Image.fromarray(np.hstack([a,np.full((a.shape[0],14,3),255,np.uint8),b_])).save(f'review_tight/{s}.png')
print('fallbacks:',rows)
