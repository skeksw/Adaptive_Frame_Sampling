import csv, json, time, random, zlib, os
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

METHODS = ('Uniform', 'Random', 'Motion', 'Semantic')
COUNTS = (4, 8, 16, 32, 64)
SIZE = 160
SEED = 42
FPS = 4
WINDOW = 32


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def read_frames(path):
    """Central interval of up to 32 s; candidate rate 4 fps."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps < FPS or n <= 0:
            raise ValueError(f'Некорректное видео: {path}')
        start = max(0, int((n - WINDOW * fps) / 2))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames, times = [], []
        next_index = 0
        for i in range(min(n-start, int(WINDOW*fps))):
            if not cap.grab(): break
            if i < next_index: continue
            ok, frame = cap.retrieve()
            if not ok: break
            frame = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            times.append((start+i)/fps)
            next_index = round(len(frames)*fps/FPS)
            if len(frames) >= FPS*WINDOW: break
        if len(frames) < max(COUNTS): raise ValueError(f'Менее 64 кадров-кандидатов: {path}')
        return np.stack(frames), np.array(times)
    finally:
        cap.release()


def motion_scores(frames):
    gray = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (64,64)) for f in frames]).astype(np.float32)
    return np.r_[0., np.abs(np.diff(gray,axis=0)).mean(axis=(1,2))/255.]


def semantic_scores(features):
    unit = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    return np.r_[0., np.clip(1.-(unit[1:]*unit[:-1]).sum(axis=1),0,2)]


def select(method, k, n, seed, scores=None):
    if not 1 <= k <= n: raise ValueError('Недопустимое число кадров')
    if method == 'Uniform': return np.linspace(0,n-1,k,dtype=int)
    if method == 'Random': return np.sort(np.random.default_rng(seed).choice(n,k,replace=False))
    if method not in ('Motion','Semantic') or scores is None: raise ValueError(method)
    # One maximum per temporal interval avoids selecting just one scene.
    return np.array([s[np.argmax(scores[s])] for s in np.array_split(np.arange(n),k)])


class Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.features = base.features
        self.requires_grad_(False)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    @torch.inference_mode()
    def forward(self, frames):
        device = self.mean.device
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(0,3,1,2).float()/255.
        x = (x-self.mean)/self.std
        return self.features(x).mean(dim=(2,3))


def encode(encoder, frames, batch=16):
    return np.concatenate([encoder(frames[i:i+batch]).cpu().numpy() for i in range(0,len(frames),batch)])


class FrameClassifier(nn.Module):
    """Process [batch, frames, 576] in both temporal directions."""
    def __init__(self, num_classes):
        super().__init__()
        self.temporal = nn.GRU(576, 64, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(nn.Dropout(.2), nn.Linear(128, num_classes))

    def forward(self, features):
        _, hidden = self.temporal(features)
        return self.output(torch.cat((hidden[0], hidden[1]), dim=1))


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)


def infer(path, method, k, encoder, classifier, device, seed):
    sync(device)
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    t = time.perf_counter()
    frames, timestamps = read_frames(path)
    if method == 'Semantic':
        all_features = encode(encoder,frames)
        ids = select(method,k,len(frames),seed,semantic_scores(all_features))
        f = all_features[ids]; cnn_count = len(frames)
    else:
        ids = select(method,k,len(frames),seed,motion_scores(frames) if method=='Motion' else None)
        f = encode(encoder,frames[ids]); cnn_count = len(ids)
    with torch.inference_mode():
        probs = classifier(torch.from_numpy(f)[None].to(device)).softmax(1).cpu().numpy()[0]
    sync(device)
    elapsed = (time.perf_counter()-t)*1000
    peak = torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None
    return probs, elapsed, peak, len(frames), cnn_count, timestamps[ids], frames[ids]


def read_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig',newline='') as f: rows = list(csv.DictReader(f))
    if not rows or not {'video_id','path','label'} <= rows[0].keys(): raise ValueError('CSV: нужны video_id,path,label')
    if len({r['video_id'] for r in rows}) != len(rows): raise ValueError('Повторяющиеся video_id: риск утечки данных')
    for r in rows:
        r['path'] = str((path.parent / r['path']).resolve())
    return rows


def train_head(x,y,xv,yv,classes,epochs,device,log):
    seed_all()
    model = FrameClassifier(classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loss_fn = nn.CrossEntropyLoss()
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(x),torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(dataset,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    xv = torch.from_numpy(xv).to(device)
    best,best_state=-1,None
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader:
            optimizer.zero_grad(); loss=loss_fn(model(xb.to(device)),yb.to(device)); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad(): pred=model(xv).argmax(1).cpu().numpy()
        val=precision_recall_fscore_support(yv,pred,labels=np.arange(classes),average='macro',zero_division=0)[2]
        if val>best:
            best=float(val); best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(),best


def run(manifest, output, epochs=20, device_name='auto', pretrained=True, log=print, methods=METHODS, counts=COUNTS, smoke=False):
    if epochs<1: raise ValueError('Эпохи должны быть положительными')
    seed_all(); torch.set_num_threads(min(4,os.cpu_count() or 1))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device_name=='auto' else torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA недоступна')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    rows=read_manifest(manifest);
    (out/'summary.json').unlink(missing_ok=True)
    encoder=Encoder(pretrained).to(device).eval()
    log(f'Устройство: {device}. Извлечение признаков ({len(rows)} видео)...')
    cache=[]; valid=[]
    for i,r in enumerate(rows):
        try: frames,_=read_frames(r['path'])
        except (ValueError,cv2.error) as e: log(f'Пропуск: {e}'); continue
        f=encode(encoder,frames); cache.append((f,motion_scores(frames),semantic_scores(f))); valid.append(r)
        log(f'Подготовлено {i+1}/{len(rows)}: {r["video_id"]} ({len(f)} кандидатов)')
    classes=sorted({r['label'] for r in valid}); y=np.array([classes.index(r['label']) for r in valid],dtype=np.int64)
    if len(classes)<2 or min(np.bincount(y))<10: raise ValueError('Необходимо минимум 10 пригодных видео на каждый из минимум двух классов; рекомендуется 40–100.')
    indices=np.arange(len(y))
    train, rest=train_test_split(indices,test_size=.4,random_state=SEED,stratify=y)
    val,test=train_test_split(rest,test_size=.5,random_state=SEED,stratify=y[rest])
    split={int(i):s for ids,s in [(train,'train'),(val,'validation'),(test,'test')] for i in ids}
    write_csv(out/'split.csv',[dict(**r,split=split[i]) for i,r in enumerate(valid)])
    results=[]; confusions={}; predictions=[]
    # Warm up both backbone and head, excluding initialization from timings.
    encode(encoder,np.zeros((16,SIZE,SIZE,3),dtype=np.uint8))
    for method in methods:
        for k in counts:
            log(f'Обучение: {method}, {k} кадров')
            x=[]
            for i,(f,m,s) in enumerate(cache):
                ids=select(method,k,len(f),zlib.crc32(valid[i]['video_id'].encode())+SEED,m if method=='Motion' else s if method=='Semantic' else None)
                x.append(f[ids])
            x=np.stack(x)
            model,vf=train_head(x[train],y[train],x[val],y[val],len(classes),epochs,device,log)
            torch.save({'architecture':'bigru_v1','head':model.state_dict(),'classes':classes,'method':method,'frames':k,'pretrained':pretrained},out/f'{method}_{k}.pt')
            with torch.inference_mode(): model(torch.zeros((1, *x.shape[1:]),device=device))
            pred=[]; losses=[]; top=[]; timings=[]; peaks=[]; candidates=[]; cnn=[]
            for i in test:
                r=valid[i]; p,ms,mb,n,processed,ts,selected= infer(r['path'],method,k,encoder,model,device,zlib.crc32(r['video_id'].encode())+SEED)
                losses.append(-np.log(max(float(p[y[i]]), 1e-15)))
                pred.append(int(p.argmax())); top.append(int(y[i] in np.argsort(p)[-min(3,len(classes)):])); timings.append(ms); candidates.append(n); cnn.append(processed)
                if mb is not None: peaks.append(mb)
                if i == test[0] and k == 8:
                    # Contact sheet of genuinely selected frames from the same test video.
                    tiles=[]
                    for frame, stamp in zip(selected,ts):
                        tile=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR).copy()
                        cv2.rectangle(tile,(0,SIZE-25),(SIZE,SIZE),(0,0,0),-1)
                        cv2.putText(tile,f'{stamp:.2f} s',(5,SIZE-7),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                        tiles.append(tile)
                    montage=np.vstack([np.hstack(tiles[:4]),np.hstack(tiles[4:])])
                    ok, data=cv2.imencode('.png',montage)
                    if ok: (out/f'frames_{method}.png').write_bytes(data.tobytes())
                predictions.append({'method':method,'frames':k,'video_id':r['video_id'],'actual':r['label'],'predicted':classes[pred[-1]],'confidence':float(p.max()),'true_class_probability':float(p[y[i]]),'timestamps_sec':' '.join(f'{v:.2f}' for v in ts)})
            pr,re,f1,_=precision_recall_fscore_support(y[test],pred,labels=np.arange(len(classes)),average='macro',zero_division=0)
            result={'method':method,'frames':k,'val_f1':vf,'f1':float(f1),'accuracy':float(accuracy_score(y[test],pred)),'precision':float(pr),'recall':float(re),'top3':float(np.mean(top)),'log_loss':float(np.mean(losses)),'latency_ms':float(np.mean(timings)),'latency_p95_ms':float(np.percentile(timings,95)),'gpu_memory_mib':max(peaks) if peaks else None,'candidate_frames':float(np.mean(candidates)),'cnn_frames':float(np.mean(cnn)),'test_videos':len(test)}
            results.append(result); confusions[f'{method}_{k}']=confusion_matrix(y[test],pred,labels=np.arange(len(classes))).tolist()
            write_csv(out/'results.csv',results); write_csv(out/'predictions.csv',predictions)
            log(f'F1={f1:.3f}; Latency={result["latency_ms"]:.1f} мс; CNN={result["cnn_frames"]:.1f}')
    best=max(results,key=lambda r:(r['val_f1'],-r['latency_ms']))
    # Practical recommendation: fastest among configurations within 0.02 validation F1 of best.
    choice=min((r for r in results if r['val_f1']>=best['val_f1']-.02),key=lambda r:(r['latency_ms'],r['cnn_frames']))
    meta={'architecture':'bigru_v1','date':datetime.now().isoformat(timespec='seconds'),'device':str(device),'hardware':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU','pretrained':pretrained,'smoke':smoke,'epochs':epochs,'classes':classes,'train':len(train),'validation':len(val),'test':len(test),'best':best,'choice':choice,'confusions':confusions,'torch':torch.__version__,'opencv':cv2.__version__,'manifest':str(manifest)}
    (out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    from report import plots, make_report
    plots(out,results,meta); make_report(out/'Отчет_по_результатам.docx',out)
    log(f'Готово: {out.resolve()}'); return results


def write_csv(path, rows):
    if not rows: return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
