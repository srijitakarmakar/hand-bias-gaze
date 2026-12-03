"""Person masks from torchvision Mask R-CNN (COCO person class), choosing the detection
that overlaps the gazer's head, unioned with the tight hand mask. Writes only to person_v2/."""
import os,json,numpy as np,cv2,torch,pandas as pd,torchvision
from PIL import Image
W,H=750,600;ORIG='data/gwi_originals';os.makedirs('person_v2',exist_ok=True)
bb=pd.read_csv('annotations/Bounding_boxes_out.csv').set_index('ImageFile');info=json.load(open('hands_v2.json'))
dev='cuda';w=torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT;m=torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=w).to(dev).eval();tf=w.transforms()
for n in sorted(info):
    img=Image.open(f'{ORIG}/{n}').convert('RGB').resize((W,H));b=bb.loc[n];hand=cv2.imread(f'tight_hand/{n}',0)>0
    x0,y0=int(b.HeadGaze_TopLeftX),int(b.HeadGaze_TopLeftY);x1,y1=int(x0+b.HeadGaze_Width),int(y0+b.HeadGaze_Height);H_=np.zeros((H,W),bool);H_[max(0,y0):y1,max(0,x0):x1]=True
    with torch.no_grad():o=m([tf(img).to(dev)])[0]
    keep=(o['labels']==1)&(o['scores']>.3);ms=o['masks'][keep,0].cpu().numpy()>.5;sc=o['scores'][keep].cpu().numpy();t=np.zeros((H,W),bool);why='none'
    if len(ms):
        ov=[(k&H_).sum()/max(1,H_.sum()) for k in ms];h2=[(k&hand).sum()/max(1,hand.sum()) for k in ms];j=int(np.argmax(np.array(ov)+.5*np.array(h2)));t=ms[j];why=f'{sc[j]:.2f} head{ov[j]:.2f} hand{h2[j]:.2f}'
    t=(t|hand).astype(np.uint8);t=cv2.morphologyEx(t,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    cv2.imwrite(f'person_v2/{n}',t*255);print(n,round(float(t.mean()),3),why,len(ms),flush=True)
