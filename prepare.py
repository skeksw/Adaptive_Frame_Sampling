"""Build a labelled subset of HowTo100M from its CSV and accessible video files."""
import argparse, csv, random, re, urllib.request
from collections import defaultdict
from pathlib import Path
from experiment import write_csv,read_frames

URL='https://huggingface.co/datasets/aparnaappu/YouTubeHowTo100M/resolve/main/HowTo100M_v1.csv'
ROOT=Path(__file__).resolve().parent
VIDEO_EXTS = {'.mp4', '.avi', '.mkv', '.webm', '.mov', '.m4v', '.3gp', '.ts', '.flv'}

def video_index(folder):
    return {p.stem: p for p in Path(folder).rglob('*')
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS}

def clean_error(error):
    return re.sub(r'\x1b\[[0-9;]*m', '', str(error))

class DownloadLogger:
    def debug(self, msg): pass
    def warning(self, msg): pass
    def error(self, msg): pass


def prepare(root, metadata=None, domain='Sports', nclasses=4, per_class=40, download=False, local=None, log=print):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    if nclasses<2 or per_class<10: raise ValueError('Минимум 2 класса и 10 видео на класс')
    meta=Path(metadata) if metadata else root/'HowTo100M_v1.csv'
    if not meta.exists():
        if metadata: raise FileNotFoundError(meta)
        log('Загрузка CSV HowTo100M (~65 МБ)...')
        tmp=meta.with_suffix('.part'); urllib.request.urlretrieve(URL,tmp); tmp.replace(meta)
    groups=defaultdict(list); seen=set()
    with meta.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if domain.casefold() not in r['category_1'].casefold(): continue
            vid=r['video_id']; label=r['category_2'].strip()
            if not label or vid in seen or not re.fullmatch(r'[A-Za-z0-9_-]{11}',vid): continue
            groups[label].append(vid); seen.add(vid)
    if not groups: raise ValueError('Категории не найдены')
    local_files=video_index(local) if local else {}
    videos=root/'videos'; videos.mkdir(exist_ok=True)
    cached=video_index(videos)
    available={**cached, **local_files}
    # If working with local videos, prioritize classes actually represented on disk.
    def availability(label): return sum(v in available for v in groups[label])
    ordered=sorted(groups,key=lambda c:(availability(c),len(groups[c])),reverse=True)
    rng=random.Random(42); rows=[]; accepted=0
    if download:
        import yt_dlp
    for label in ordered:
        if accepted>=nclasses: break
        ids=groups[label][:]; rng.shuffle(ids)
        ids.sort(key=lambda v: not(v in available))
        bucket=[]; attempted=0
        for vid in ids:
            if len(bucket)>=per_class: break
            path=available.get(vid)
            if path is None or not path.exists():
                if not download: continue
                if attempted>=per_class*8: break
                attempted+=1
                try:
                    # Audio is irrelevant: select a single video stream, without merging.
                    options={
                        'format': 'bv*[ext=mp4][height<=360]/bv*[height<=360]/bv*[height<=480]/bv*',
                        'format_sort': ['res:360', 'vcodec:h264', 'vext:mp4'],
                        'outtmpl': str(videos/f'{vid}.%(ext)s'),
                        'noplaylist': True, 'quiet': True, 'nocolor': True,
                        'logger': DownloadLogger(), 'socket_timeout': 20,
                        'retries': 1, 'max_filesize': 50*1024**2,
                    }
                    with yt_dlp.YoutubeDL(options) as dl:
                        dl.download([f'https://www.youtube.com/watch?v={vid}'])
                except Exception as e:
                    log(f'Недоступно {vid}: {clean_error(e)}'); continue
                path=next((p for p in videos.glob(f'{vid}.*')
                           if p.is_file() and p.suffix.lower() in VIDEO_EXTS), None)
                if path is not None: available[vid]=path
            if path is None or not path.exists(): continue
            try: read_frames(path)
            except Exception as e: log(f'Пропуск {vid}: {e}'); continue
            bucket.append({'video_id':vid,'path':str(path.resolve()),'label':label}); log(f'{label}: {len(bucket)}/{per_class}')
        if len(bucket)<per_class:
            log(f'{label}: недостаточно видео ({len(bucket)}), класс пропущен'); continue
        rows.extend(bucket); accepted+=1
    if accepted<nclasses: raise ValueError(f'Найдено {accepted} из {nclasses} полных классов. Добавьте локальные видео или уменьшите параметры.')
    write_csv(root/'manifest.csv',rows); log(f'Готово: {root / "manifest.csv"} ({len(rows)} видео)')
    return root/'manifest.csv'

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default=str(ROOT/'dataset')); p.add_argument('--metadata'); p.add_argument('--domain',choices=['Sports','Hobbies'],default='Sports'); p.add_argument('--classes',type=int,default=4); p.add_argument('--per-class',type=int,default=40); p.add_argument('--local'); p.add_argument('--download',action='store_true',help='Только доступные видео, на загрузку которых есть разрешение'); a=p.parse_args(); prepare(a.root,a.metadata,a.domain,a.classes,a.per_class,a.download,a.local)
