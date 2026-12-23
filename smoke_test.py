"""Synthetic functional test ONLY: not a HowTo100M quality benchmark."""
from pathlib import Path
import tempfile, cv2, numpy as np, torch
from experiment import FrameClassifier, METHODS, COUNTS, select, motion_scores, semantic_scores, run, write_csv


def main():
    torch.manual_seed(42)
    model = FrameClassifier(3).eval()
    with torch.inference_mode():
        for k in COUNTS:
            frames = torch.randn(2, k, 576)
            logits = model(frames)
            assert logits.shape == (2, 3)
            # Reversal preserves both old temporal averages.
            assert not torch.allclose(logits, model(frames.flip(1)))
            torch.testing.assert_close(logits[:1], model(frames[:1]))
    rng=np.random.default_rng(42)
    for k in COUNTS:
        for method in METHODS:
            s=select(method,k,128,42,rng.random(128))
            assert len(s)==k and np.all(np.diff(s)>0) and s.min()>=0 and s.max()<128
    assert motion_scores(np.zeros((64,32,32,3),np.uint8)).max()==0
    assert np.allclose(semantic_scores(np.ones((64,8),np.float32)),0,atol=1e-6)
    print('PASS: 20 selectors, static motion and constant embeddings',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); rows=[]
        for label in ('horizontal','vertical'):
            for i in range(10):
                path=root/f'{label}_{i}.avi'; writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),4,(80,80)); assert writer.isOpened()
                for t in range(64):
                    frame=np.zeros((80,80,3),np.uint8); pos=(t*3+i*5)%58; xy=(pos,25) if label=='horizontal' else (25,pos)
                    cv2.rectangle(frame,xy,(xy[0]+18,xy[1]+18),(40,160,240),-1); writer.write(frame)
                writer.release(); rows.append({'video_id':path.stem,'path':str(path),'label':label})
        write_csv(root/'manifest.csv',rows)
        out=Path(__file__).resolve().parent/'smoke_results'
        results=run(root/'manifest.csv',out,epochs=1,device_name='cpu',pretrained=False,log=lambda x:print(x,flush=True),smoke=True)
        assert all(np.isfinite(r['log_loss']) and r['log_loss'] >= 0 for r in results)
        assert len(results)==20 and all(r['gpu_memory_mib'] is None for r in results)
        assert all(r['cnn_frames']==64 if r['method']=='Semantic' else r['cnn_frames']==r['frames'] for r in results)
        print('PASS: 20 complete synthetic CPU experiments',flush=True)

if __name__=='__main__': main()
