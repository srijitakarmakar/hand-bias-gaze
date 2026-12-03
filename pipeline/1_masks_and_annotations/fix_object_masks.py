"""Redo held-object masks for scenes where point prompts failed, using boxes or a polygon."""
import numpy as np,cv2,torch
from PIL import Image
from transformers import SamModel,SamProcessor
W,H=750,600;ORIG='data/gwi_originals'
F={9:[('b',(160,298,190,348)),('b',(258,483,278,522))],
11:[('p',[(520,393)]),('p',[(530,482)])],
14:[('b',(210,454,258,487))],
15:[('b',(156,400,298,496))],
19:[('poly',[(332,309),(342,312),(226,548),(214,544)]),('p',[(188,577)])],
22:[('b',(456,319,542,342)),('b',(460,440,492,462)),('b',(450,505,537,599))],
23:[('b',(382,478,478,533))]}
dev='cuda';m=SamModel.from_pretrained('facebook/sam-vit-base').to(dev).eval();pr=SamProcessor.from_pretrained('facebook/sam-vit-base')
for i,objs in F.items():
    n=f'scene{i}image1_yes.png';img=Image.open(f'{ORIG}/{n}').convert('RGB').resize((W,H));hand=cv2.imread(f'tight_hand/{n}',0)>0;unit=hand.copy()
    for kind,v in objs:
        if kind=='poly':
            t=np.zeros((H,W),np.uint8);cv2.fillPoly(t,[np.array(v,np.int32)],1);unit|=t>0;continue
        kw=dict(input_boxes=[[list(map(float,v))]]) if kind=='b' else dict(input_points=[[[list(map(float,q)) for q in v]]])
        inp=pr(img,return_tensors='pt',**kw).to(dev)
        with torch.no_grad():o=m(**inp,multimask_output=True)
        ms=pr.image_processor.post_process_masks(o.pred_masks.cpu(),inp['original_sizes'].cpu(),inp['reshaped_input_sizes'].cpu())[0][0].numpy();sc=o.iou_scores[0,0].cpu().numpy()
        if kind=='b':
            B=np.zeros((H,W),bool);B[int(v[1]):int(v[3]),int(v[0]):int(v[2])]=True;A=B.sum();best=None
            for k in np.argsort(-sc):
                t=ms[k]&B
                if .1<=t.sum()/A<=.9 and (ms[k]&~B).sum()<.35*ms[k].sum():best=t;break
            if best is None:best=ms[np.argmax(sc)]&B;print(' low-confidence box',n,v)
        else:
            A=[(k,ms[k].sum()) for k in np.argsort(-sc) if ms[k].sum()<40000];best=ms[A[0][0]] if A else np.zeros((H,W),bool);print(n,'point area',int(best.sum()))
        unit|=best
    unit=cv2.morphologyEx(unit.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
    cv2.imwrite(f'tight_unit/{n}',unit.astype(np.uint8)*255);print(n,'hand',int(hand.sum()),'unit',int(unit.sum()),flush=True)
