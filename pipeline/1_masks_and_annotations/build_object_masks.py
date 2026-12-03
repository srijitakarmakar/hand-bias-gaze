"""Held-object masks from hand-placed SAM points. Each inner list is one object (or part);
writes tight_unit/ (hand + object) for the 26 object-present images only."""
import os,json,numpy as np,cv2,torch,pandas as pd
from PIL import Image
from transformers import SamModel,SamProcessor
W,H=750,600;ORIG='data/gwi_originals'
P={1:[[(165,440),(140,490)]],2:[[(184,436),(200,450)]],3:[[(177,356),(217,330)]],4:[[(250,322),(220,290),(280,340)]],5:[[(266,372),(310,350)]],6:[[(250,480),(270,430),(230,540)]],7:[[(216,414),(235,402)]],
8:[[(305,435),(237,452)],[(245,565)]],9:[[(170,322)],[(266,494)]],10:[[(244,376),(292,435)]],11:[[(416,393)],[(416,482)]],12:[[(217,262),(260,265)]],13:[[(210,412)],[(235,505),(265,495)]],14:[[(240,472)]],
15:[[(254,410),(273,419),(190,428)]],16:[[(181,538),(219,516)]],17:[[(319,396),(291,393)]],18:[[(176,522),(228,460),(265,394)]],19:[[(270,405),(235,480)],[(188,577)]],20:[[(283,353),(316,345)]],21:[[(310,383)],[(297,320)]],
22:[[(499,329)],[(472,450)],[(477,520),(506,572)]],23:[[(440,504)]],24:[[(368,375)],[(298,382),(326,365)]],25:[[(339,357)],[(367,386)]],26:[[(214,489)]]}
bb=pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile')
dev='cuda';m=SamModel.from_pretrained('facebook/sam-vit-base').to(dev).eval();pr=SamProcessor.from_pretrained('facebook/sam-vit-base');log=[]
for i,objs in P.items():
    n=f'scene{i}image1_yes.png';img=Image.open(f'{ORIG}/{n}').convert('RGB').resize((W,H));hand=cv2.imread(f'tight_hand/{n}',0)>0;b=bb.loc[n]
    x0,y0=max(0,int(b.handObj_TopLeftX)-50),max(0,int(b.handObj_TopLeftY)-50);x1,y1=min(W,int(b.handObj_TopLeftX+b.handObj_Width)+50),min(H,int(b.handObj_TopLeftY+b.handObj_Height)+50)
    Bx=np.zeros((H,W),bool);Bx[y0:y1,x0:x1]=True;unit=hand.copy();nc,lab=cv2.connectedComponents(hand.astype(np.uint8));neg=[]
    for j in range(1,nc):
        ys,xs=np.where(cv2.erode((lab==j).astype(np.uint8),np.ones((9,9),np.uint8))>0)
        if len(xs):neg.append((float(xs.mean()),float(ys.mean())))
    for pts in objs:
        ip=[[ [float(a),float(c)] for a,c in pts]+[list(q) for q in neg]];lb=[[1]*len(pts)+[0]*len(neg)]
        inp=pr(img,input_points=[ip],input_labels=[lb],return_tensors='pt').to(dev)
        with torch.no_grad():o=m(**inp,multimask_output=True)
        ms=pr.image_processor.post_process_masks(o.pred_masks.cpu(),inp['original_sizes'].cpu(),inp['reshaped_input_sizes'].cpu())[0][0].numpy();sc=o.iou_scores[0,0].cpu().numpy();best=None
        for k in np.argsort(-sc):
            t=ms[k];inb=(t&Bx).sum()/max(1,t.sum());hit=np.mean([t[int(c),int(a)] for a,c in pts])
            if inb>.9 and hit>=.5 and t.sum()<.5*W*H*.35:best=t&Bx;break
        if best is None:
            best=np.zeros((H,W),bool);log.append((n,pts))
            for a,c in pts:cv2.circle(best_:=best.astype(np.uint8),(int(a),int(c)),14,1,-1);best=best_>0
        unit|=best
    unit=cv2.morphologyEx(unit.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
    cv2.imwrite(f'tight_unit/{n}',unit.astype(np.uint8)*255);print(n,'hand',int(hand.sum()),'unit',int(unit.sum()),flush=True)
print('fell back to discs:',log)
