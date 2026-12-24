import json
from pathlib import Path
from dataclasses import dataclass, replace
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch import nn
import joblib
from sklearn.svm import LinearSVC

@dataclass
class Person:
    box: tuple
    occluded: int = 0
    truncated: int = 0
    track_id: str = ''
    difficult: int = 0
    name: str = 'person'


def read(path):
    root = ET.parse(path).getroot()
    people = []
    for obj in root.findall('object'):
        name = obj.findtext('name', '').strip().lower()
        if name not in ('person', 'pedestrian', 'people'):
            raise ValueError(f'{path}: неизвестный класс {name}')
        a,b,c,d = [float(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
        people.append(Person((max(a-1,0), max(b-1,0), c,d),
                             int(obj.findtext('occluded','0')), int(obj.findtext('truncated','0')),
                             obj.findtext('track_id',''), int(obj.findtext('difficult','0'))))
    return people


def validate(people,w,h):
    for p in people:
        a,b,c,d = p.box
        if not (0 <= a < c <= w and 0 <= b < d <= h):
            raise ValueError(f'Некорректная рамка {p.box} в кадре {w}x{h}')


def save(folder,key,mode,image,people):
    h,w = image.shape[:2]
    validate(people,w,h)
    stem = key+'_'+mode
    root = ET.Element('annotation')

    def add(parent,k,v):
        ET.SubElement(parent,k).text = str(v)

    add(root,'filename',stem+'.png')
    add(root,'pair_id',key)
    add(root,'modality',mode)
    size = ET.SubElement(root,'size')
    for k,v in zip(('width','height','depth'),(w,h,3 if mode=='rgb' else 1)):
        add(size,k,v)
    for p in people:
        obj = ET.SubElement(root,'object')
        for k in ('name','truncated','difficult','occluded','track_id'):
            add(obj,k,getattr(p,k))
        box = ET.SubElement(obj,'bndbox')
        a,b,c,d = p.box
        for k,v in zip(('xmin','ymin','xmax','ymax'),(a+1,b+1,c,d)):
            add(box,k,int(v) if float(v).is_integer() else f'{v:.8f}')
    path = folder/(stem+'.xml')
    ET.indent(root)
    ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
    back = read(path)
    validate(back,w,h)
    error = max((np.max(np.abs(np.subtract(p.box,q.box))) for p,q in zip(people,back,strict=True)),default=0.)
    if error > .001 or any(vars(p)|{'box':q.box} != vars(q) for p,q in zip(people,back)):
        raise ValueError(path)
    return back,float(error)

YIQ = np.array([[.299,.587,.114],[.596,-.274,-.322],[.211,-.523,.312]],np.float32)
GEOM = ['rotate','scale','translate','horizontal','vertical','shear','crop']
SPECS = [
 ('GaussianNoise','both','RGB sigma 3..12, IR 1..4'),
 ('Rayleigh','ir','scale 2..10'), ('Exponential','ir','scale 5..15'),
 ('Mean','both','3x3'), ('GaussianBlur','both','sigma 0.8..2.5'),
 ('Median','both','3x3'), ('CLAHE','both','8x8 tiles, clip 2'),
 ('ColorTransfer','rgb','mean lift 5..20, reference std'),
 ('YIQ','rgb','Y +0..40, I,Q x0.4..0.95'), ('GrayBinary','rgb','gray or Otsu'),
 ('RestoreColor','rgb','intensity + local mean 5x5, smooth 3x3'),
 ('Contours','both','Sobel or Prewitt, k 0.3..0.9'),
 ('Patch','both','48..128 px, feather 8 px, alpha 0.35..0.75'),
 ('Geometry','both','±12 deg, scale 0.8..1.2, shift ±10%, H/V, shear ±0.15, crop 75..95%'),
 ('Bilateral','both','radius 3..7, sigma_s and sigma_r 10..50')]


def byte(x):
    return np.clip(np.rint(x),0,255).astype(np.uint8)


def gray(x):
    return x @ YIQ[0] if x.ndim==3 else x


def windows(x,r):
    pad = np.pad(x,[(r,r),(r,r)]+[(0,0)]*(x.ndim-2),'reflect')
    return np.lib.stride_tricks.sliding_window_view(pad,(2*r+1,)*2,axis=(0,1))


def blur(x,s):
    r = int(np.ceil(3*s))
    g = np.exp(-np.arange(-r,r+1,dtype='f')**2/(2*s*s))
    g /= g.sum()
    for axis in (0,1):
        pad = [(0,0)]*x.ndim
        pad[axis] = (r,r)
        x = np.lib.stride_tricks.sliding_window_view(np.pad(x,pad,'reflect'),len(g),axis=axis) @ g
    return x


def bilateral(x,r,s,t):
    result = np.zeros_like(x)
    total = np.zeros_like(x)
    win = windows(x,r)
    for i,j in np.ndindex(2*r+1,2*r+1):
        y = win[...,i,j]
        w = np.exp(-((i-r)**2+(j-r)**2)/(2*s*s)-(x-y)**2/(2*t*t))
        result += w*y
        total += w
    return result/total


def clahe(y):
    a = byte(y)
    h,w = a.shape
    table = np.empty((8,8,256),'f')
    for i,j in np.ndindex(8,8):
        tile = a[i*h//8:(i+1)*h//8,j*w//8:(j+1)*w//8]
        hist = np.minimum(np.bincount(tile.ravel(),minlength=256),max(1,2*tile.size//256))
        table[i,j] = (hist+(tile.size-hist.sum())/256).cumsum()*255/tile.size
    def coords(n):
        pos = np.clip((np.arange(n)+.5)*8/n-.5,0,7)
        k = pos.astype(int)
        return [(k,1-pos+k),(np.minimum(k+1,7),pos-k)]
    return sum(table[i[:,None],j,a]*u[:,None]*v for i,u in coords(h) for j,v in coords(w))


def restore(y,refs):
    def index(z):
        return byte(z).astype(int)//4*16 + byte(windows(z,2).mean((-1,-2)))//16
    ids = np.concatenate([index(gray(x)).ravel() for x in refs])
    colors = np.vstack([x.reshape(-1,3) for x in refs])
    count = np.bincount(ids,minlength=1024)
    lut = np.stack([np.bincount(ids,c,minlength=1024) for c in colors.T],1)/np.maximum(count[:,None],1)
    good = np.flatnonzero(count)
    for k in np.flatnonzero(count==0):
        lut[k] = lut[good[np.argmin((good//16-k//16)**2+(good%16-k%16)**2)]]
    chroma = lut[index(y)]
    chroma -= gray(chroma)[...,None]
    return y[...,None]+windows(chroma,1).mean((-1,-2))


def geometry(rgb,ir,people,rng,kind):
    h,w = ir.shape
    center = np.array([w,h])/2
    A = np.eye(2)
    shift = np.zeros(2)
    if kind=='rotate':
        a = np.deg2rad(rng.uniform(-12,12))
        A = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    elif kind=='scale':
        A *= rng.uniform(.8,1.2)
    elif kind=='translate':
        shift = center*rng.uniform(-.2,.2,2)
    elif kind=='horizontal':
        A[0,0] = -1
    elif kind=='vertical':
        A[1,1] = -1
    elif kind=='shear':
        A[0,1] = rng.uniform(-.15,.15)
    elif kind=='crop':
        A /= rng.uniform(.75,.95)
        shift = center*(A[0,0]-1)*rng.uniform(-1,1,2)
    b = center-A@center+shift
    M = np.column_stack((A,b+A@np.full(2,.5)-.5))
    def warp(x):
        return cv2.warpAffine(x,M,(w,h),flags=cv2.INTER_LINEAR)
    out = []
    for p in people:
        l,t,r,d = p.box
        pts = np.array([[l,t],[l,d],[r,t],[r,d]])@A.T+b
        lo,hi = pts.min(0),pts.max(0)
        left,right = np.maximum(lo,0),np.minimum(hi,[w,h])
        area_ = np.prod(np.maximum(right-left,0))
        visibility = area_/np.prod(hi-lo)
        if area_>=4 and visibility>=.3 and min(right-left)>=1:
            out.append(replace(p,box=tuple(np.r_[left,right]),truncated=int(p.truncated or visibility<.999999)))
    return warp(rgb),warp(ir),out


class Algorithm:
    def __init__(self,n):
        self.n = n
        self.name,self.mode,self.params = SPECS[n-1]

    def describe(self):
        return dict(id=self.n, class_name=self.name, modalities=self.mode, defaults=self.params,
                    probability=1, changes_boxes=self.n==14, deterministic_with_seed=True)

    def apply(self,rgb,ir,people,refs,seed,kind=None):
        rng = np.random.default_rng(seed)
        u = rng.uniform
        n = self.n
        h,w = ir.shape
        if n==14:
            rgb,ir,people = geometry(rgb,ir,people,rng,kind or rng.choice(GEOM))
        elif n==13:
            size = rng.integers(48,min(h,w,128)+1)
            i,j = rng.integers([h-size+1,w-size+1])
            z = np.arange(size)
            edge = np.minimum(z+1,size-z)
            alpha = np.minimum(np.minimum.outer(edge,edge)/8,1)*u(.35,.75)
            rgb,ir = rgb.copy(),ir.copy()
            for a in (rgb,ir):
                patch = a[i:i+size,j:j+size]
                m = alpha if a.ndim==2 else alpha[...,None]
                patch[:] = byte(patch*(1-m)+m*np.minimum(255,patch*u(1.4,2.4)))
        else:
            if self.mode!='ir':
                rgb = byte(self.photo(rgb.astype('f'),refs,rng))
            if self.mode!='rgb':
                ir = byte(self.photo(ir.astype('f'),refs,rng))
        validate(people,w,h)
        return rgb,ir,people

    def photo(self,x,refs,rng):
        n,u = self.n,rng.uniform
        if n==1:
            return x+rng.normal(0,u(3,12) if x.ndim==3 else u(1,4),x.shape)
        if n==2:
            return x+rng.rayleigh(u(2,10),x.shape)
        if n==3:
            return x+rng.exponential(u(5,15),x.shape)
        if n==4:
            return windows(x,1).mean((-1,-2))
        if n==5:
            return blur(x,u(.8,2.5))
        if n==6:
            return np.median(windows(x,1),axis=(-1,-2))
        y = gray(x)
        if n==7:
            delta = clahe(y)-y
            return x+(delta[...,None] if x.ndim==3 else delta)
        if n==8:
            ref = np.vstack([a.reshape(-1,3) for a in refs])
            mu = x.mean((0,1))
            return (x-mu)*ref.std(0)/np.maximum(x.std((0,1)),1)+np.maximum(mu,ref.mean(0))+u(5,20)
        if n==9:
            a = x@YIQ.T
            a[...,0] += u(0,40)
            a[...,1:] *= u(.4,.95,2)
            return a@np.linalg.inv(YIQ).T
        if n==10:
            if rng.integers(2):
                hist = np.bincount(byte(y).ravel(),minlength=256)/y.size
                p = hist.cumsum()
                m = (hist*np.arange(256)).cumsum()
                threshold = np.argmax((m[-1]*p-m)**2/np.maximum(p*(1-p),1e-12))
                y = 255*(byte(y)>threshold)
            return np.repeat(y[...,None],3,2)
        if n==11:
            return restore(y,refs)
        if n==12:
            k = np.outer([1,rng.integers(1,3),1],[-1,0,1]).astype('f')
            a = windows(y,1)
            gx,gy = [(a*f).sum((-1,-2)) for f in (k,k.T)]
            mask = np.minimum(np.hypot(gx,gy)/100,1)
            return x+u(.3,.9)*(x-blur(x,1))*(mask[...,None] if x.ndim==3 else mask)
        return bilateral(x,int(rng.integers(3,8)),u(10,50),u(10,50))

def area(b):
    return np.maximum(b[...,2:]-b[...,:2],0).prod(-1)


def iou(a,b):
    inter = area(np.concatenate((np.maximum(a[...,:2],b[...,:2]),np.minimum(a[...,2:],b[...,2:])),axis=-1))
    return inter/np.maximum(area(a)+area(b)-inter,1e-8)


def grid(h,w):
    boxes = []
    for height in np.unique(np.geomspace(max(12,h//16),h,12).astype(int)):
        width = int(height*.42)
        if width>w:
            continue
        def steps(n,k):
            return np.unique(np.r_[0:n-k:max(2,k//3),n-k])
        x,y = np.meshgrid(steps(w,width),steps(h,height))
        boxes.append(np.stack([x,y,x+width,y+height],-1).reshape(-1,4))
    return np.vstack(boxes)


def crops(rgb,ir,boxes):
    img = np.stack((gray(rgb),ir),-1).astype('f')/255
    return np.stack([cv2.resize(img[t:b,l:r],(16,32),interpolation=cv2.INTER_LINEAR)
                     for l,t,r,b in boxes]).transpose(0,3,1,2).copy()


def hog(x):
    dy,dx = np.gradient(x,axis=(2,3))
    bins = (np.arctan2(dy,dx)*9/np.pi).astype(int)%9
    mag = np.hypot(dx,dy)
    hist = np.stack([(mag*(bins==i)).reshape(len(x),2,8,4,4,4).sum((3,5)) for i in range(9)],-1)
    hist /= np.sqrt((hist**2).sum(-1,keepdims=True)+1e-5)
    return hist.reshape(len(x),-1)


def samples(frames,rng):
    X,Y = [],[]
    for rgb,ir,people in frames:
        boxes = grid(*ir.shape)
        gt = np.array([p.box for p in people]).reshape(-1,4)
        match = iou(boxes[:,None],gt).max(1,initial=0)
        pos = np.flatnonzero(match>=.55)
        neg = np.flatnonzero(match<.2)
        def pick(ids,n):
            return boxes[rng.choice(ids,min(len(ids),n),replace=False)]
        good = np.vstack([np.column_stack([np.floor(gt[:,:2]),np.ceil(gt[:,2:])]).astype(int),pick(pos,16)])
        all_boxes = np.vstack([good,pick(neg,max(24,len(good)*3))])
        if len(all_boxes):
            X.append(crops(rgb,ir,all_boxes))
            Y.extend(np.arange(len(all_boxes))<len(good))
    if len(set(Y))<2:
        raise ValueError('Нужны окна обоих классов. Увеличьте train.')
    return np.vstack(X),np.array(Y,dtype=int)


def fit(frames,epochs,seed):
    torch.manual_seed(seed)
    x,y = samples(frames,np.random.default_rng(seed))
    svm = LinearSVC(C=.1,class_weight='balanced',random_state=seed).fit(hog(x),y)
    net = nn.Sequential(nn.Conv2d(2,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                        nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                        nn.Flatten(),nn.Linear(24*8*4,32),nn.ReLU(),nn.Linear(32,2))
    opt = torch.optim.Adam(net.parameters(),lr=.002)
    loss = nn.CrossEntropyLoss(weight=torch.tensor(1/np.bincount(y),dtype=torch.float32))
    data = torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y).long())
    for _ in range(epochs):
        for batch,target in torch.utils.data.DataLoader(data,batch_size=64,shuffle=True):
            opt.zero_grad()
            loss(net(batch),target).backward()
            opt.step()
    return svm,net.eval()


def suppress(boxes,scores):
    ids = scores.argsort()[::-1][:500]
    out = []
    while len(ids) and len(out)<100:
        i = ids[0]
        out.append((float(scores[i]),boxes[i]))
        ids = ids[1:][iou(boxes[i],boxes[ids[1:]])<.4]
    return out


@torch.no_grad()
def predict(models,rgb,ir):
    svm,net = models
    boxes = grid(*ir.shape)
    s,c = [],[]
    for i in range(0,len(boxes),512):
        x = crops(rgb,ir,boxes[i:i+512])
        s.extend(svm.decision_function(hog(x)))
        c.extend(net(torch.from_numpy(x)).softmax(1)[:,1].numpy())
    return [suppress(boxes,np.array(scores)) for scores in (s,c)]


def metrics(truth,preds):
    gt = [np.array([p.box for p in ps]).reshape(-1,4) for ps in truth]
    total = sum(map(len,gt))
    if not total:
        raise ValueError('В test нет людей')
    order = sorted([(s,i,b) for i,frame in enumerate(preds) for s,b in frame],key=lambda v:-v[0])
    aps = []
    result = {}
    for threshold in np.arange(50,96,5)/100:
        used = [np.zeros(len(g),bool) for g in gt]
        hits = []
        for _,i,b in order:
            overlaps = np.where(used[i],-1,iou(b,gt[i]))
            hit = overlaps.max(initial=0)>=threshold
            if hit:
                used[i][overlaps.argmax()] = True
            hits.append(hit)
        tp = np.cumsum(hits)
        precision = tp/np.arange(1,len(tp)+1)
        aps.append(float(np.mean([precision[tp/total>=r].max(initial=0) for r in np.linspace(0,1,101)])))
        if threshold==.5:
            sizes = area(np.vstack(gt))
            for name,mask in [('person',sizes>0),('small',sizes<32**2),
                              ('medium',(sizes>=32**2)&(sizes<96**2)),('large',sizes>=96**2)]:
                result['recall50_'+name] = float(np.concatenate(used)[mask].mean()) if mask.any() else None
    return dict(result,mAP50=aps[0],mAP50_95=float(np.mean(aps)))

BASE = Path(__file__).resolve().parent
DATA_ROOT  = Path('content/LLVIP')
TRAIN_COUNT = 15
TEST_COUNT  = 4
EPOCHS      = 6
SEED        = 42
OUT_DIR     = None


def load(root,split,count,seed):
    rng = np.random.default_rng(seed)
    def files(folder):
        return {p.stem:p for p in folder.iterdir() if p.suffix.lower() in ('.jpg','.png','.jpeg','.bmp')}
    visible = files(root/'visible'/split)
    infrared = files(root/'infrared'/split)
    xml = {p.stem:p for p in (root/'Annotations').rglob('*.xml')}
    keys = sorted(visible.keys() & infrared.keys() & xml.keys())
    if not keys or len(keys)!=len(visible):
        raise ValueError(f'{split}: найдено {len(keys)} полных пар на {len(visible)} RGB')
    frames = []
    for key in rng.permutation(keys)[:count]:
        rgb = cv2.imdecode(np.fromfile(visible[key],np.uint8),1)[:,:,::-1].copy()
        ir = cv2.imdecode(np.fromfile(infrared[key],np.uint8),0)
        if rgb.shape[:2]!=ir.shape or min(ir.shape)<48:
            raise ValueError(key)
        people = read(xml[key])
        validate(people,*ir.shape[::-1])
        frames.append((str(key),rgb,ir,people))
    return frames


def difficult(rgb,ir,p):
    l,t,r,b = map(int,p.box)
    y = gray(rgb[t:b,l:r])
    z = ir[t:b,l:r]
    return replace(p,difficult=int(p.difficult or (y.mean()<45 and y.std()<12 and z.std()>20)))


def main():
    if TRAIN_COUNT < 1 or TEST_COUNT < 1 or EPOCHS < 1 or SEED < 0:
        raise ValueError('Размеры и число эпох должны быть положительными, seed >= 0')
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f'Не найдена папка с данными: {DATA_ROOT.resolve()}')

    torch.set_num_threads(2)
    out = OUT_DIR or BASE/'results_llvip'
    out.mkdir(exist_ok=True, parents=True)

    def write(name, obj):
        (out/name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, default=str),
            encoding='utf8'
        )

    write('config.json', dict(
        data=str(DATA_ROOT),
        train=TRAIN_COUNT,
        test=TEST_COUNT,
        epochs=EPOCHS,
        seed=SEED,
        source='LLVIP',
    ))
    write('algorithms.json', [Algorithm(n).describe() for n in range(1, 16)])
    (out/'classes.txt').write_text('person\n', encoding='utf8')

    train = load(DATA_ROOT, 'train', TRAIN_COUNT, SEED)
    test  = load(DATA_ROOT, 'test',  TEST_COUNT,  SEED+1)
    if {a[0] for a in train} & {a[0] for a in test}:
        raise ValueError('Пересечение train и test')

    refs = sorted(train, key=lambda a: a[1].mean())[:3]
    reference = [a[1].astype('f') for a in refs]
    write('split.json', {k: [a[0] for a in v] for k, v in [
        ('train', train), ('test', test), ('refs', refs)
    ]})

    manifest = []

    def export(group, key, frame, **info):
        folder = out/group
        folder.mkdir(exist_ok=True)
        rgb, ir, people = frame
        errors = []
        for mode, img, labels in [
            ('rgb', rgb, [difficult(rgb, ir, p) for p in people]),
            ('ir',  ir,  people),
        ]:
            data = img[:, :, ::-1] if mode == 'rgb' else img
            cv2.imencode('.png', data)[1].tofile(folder/f'{key}_{mode}.png')
            back, error = save(folder, key, mode, img, labels)
            errors.append(error)
        manifest.append(dict(group=group, key=key, boxes=len(people),
                             error_px=max(errors), **info))
        return back

    truth    = [a[3] for a in test]
    restored = [export('test', key, (rgb, ir, ps), source=key)
                for key, rgb, ir, ps in test]

    original = [(rgb, ir, ps) for _, rgb, ir, ps in train]
    for key, *frame in train:
        export('original', key, frame, source=key)

    results = {}
    for mode in ('baseline', 'geometry', 'full'):
        print(mode, flush=True)
        frames = original.copy()
        before = removed = 0

        if mode != 'baseline':
            for i in range(max(15, len(train))):
                key, rgb, ir, ps = train[i % len(train)]
                n    = 14 if mode == 'geometry' else i % 15 + 1
                kind = GEOM[(i if mode == 'geometry' else i // 15) % 7] if n == 14 else None
                seed = SEED + 100 + i
                alg  = Algorithm(n)
                frame = alg.apply(rgb, ir, ps, reference, seed, kind)
                before  += len(ps)
                removed += len(ps) - len(frame[2])
                export(mode, f'{key}_{i:05}', frame,
                       source=key, algorithm=n, seed=seed,
                       kind=kind, modalities=alg.mode,
                       discarded=len(ps) - len(frame[2]))
                frames.append(frame)

        write('manifest.json', manifest)
        models = fit(frames, EPOCHS, SEED)
        joblib.dump(models[0], out/f'{mode}_hog.joblib')
        torch.save(models[1].state_dict(), out/f'{mode}_cnn.pt')

        detections = [predict(models, rgb, ir) for _, rgb, ir, _ in test]
        row = dict(discarded=removed, boxes_before=before,
                   discard_rate=removed/max(before, 1))

        for j, name in enumerate(('HOG_SVM', 'CNN')):
            pred = [d[j] for d in detections]
            first, second = [metrics(gt, pred) for gt in (truth, restored)]
            delta = max(abs(first[k] - second[k])
                        for k in first if first[k] is not None)
            row[name] = dict(first, xml_delta=delta)
            if delta > .005:
                raise ValueError('Расхождение метрик после экспорта выше 0.5 п.п.')
            print(name, row[name], flush=True)

        results[mode] = row
        write('metrics.json', results)

    print('LLVIP', out)


if __name__=='__main__':
    main()