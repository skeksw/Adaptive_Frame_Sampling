import argparse, queue, threading, traceback, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import os, subprocess, sys
from experiment import run, METHODS, COUNTS
from prepare import prepare

#3

ROOT=Path(__file__).resolve().parent

class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('Adaptive Frame Sampling — лабораторная №2'); self.geometry('1050x780'); self.minsize(850,640)
        self.q=queue.Queue(); self.busy=False
        self.manifest=tk.StringVar(value=str(ROOT/'dataset'/'manifest.csv')); self.out=tk.StringVar(value=str(ROOT/'results')); self.local=tk.StringVar(); self.metadata=tk.StringVar()
        self.domain=tk.StringVar(value='Sports'); self.classes=tk.StringVar(value='4'); self.per=tk.StringVar(value='40'); self.epochs=tk.StringVar(value='20'); self.device=tk.StringVar(value='auto'); self.download=tk.BooleanVar(value=False)
        style=ttk.Style(self); style.theme_use('clam'); style.configure('TButton',padding=6); style.configure('Treeview',rowheight=25)
        main=ttk.Frame(self,padding=16); main.pack(fill='both',expand=True)
        ttk.Label(main,text='Сравнение методов извлечения кадров',font=('Segoe UI',18,'bold')).pack(anchor='w',pady=(0,12))
        data=ttk.LabelFrame(main,text='1. Подготовка HowTo100M',padding=10); data.pack(fill='x')
        def pathrow(parent,title,var,row,folder=False):
            ttk.Label(parent,text=title).grid(row=row,column=0,sticky='w',padx=(0,8),pady=3); ttk.Entry(parent,textvariable=var).grid(row=row,column=1,sticky='ew',pady=3)
            def choose():
                path=filedialog.askdirectory() if folder else filedialog.askopenfilename(filetypes=[('CSV','*.csv'),('Все файлы','*.*')]);
                if path: var.set(path)
            ttk.Button(parent,text='Обзор',command=choose).grid(row=row,column=2,padx=5)
            parent.columnconfigure(1,weight=1)
        pathrow(data,'CSV метаданных (необязательно)',self.metadata,0); pathrow(data,'Локальные видео по ID',self.local,1,True)
        opt=ttk.Frame(data); opt.grid(row=2,column=0,columnspan=3,sticky='w',pady=4)
        ttk.Label(opt,text='Раздел').pack(side='left'); ttk.Combobox(opt,textvariable=self.domain,values=['Sports','Hobbies'],state='readonly',width=10).pack(side='left',padx=6)
        for label,var in [('Классов',self.classes),('Видео на класс',self.per)]: ttk.Label(opt,text=label).pack(side='left',padx=4); ttk.Entry(opt,textvariable=var,width=6).pack(side='left')
        ttk.Checkbutton(data,text='Загружать недостающие видео (только при наличии разрешения)',variable=self.download).grid(row=3,column=0,columnspan=3,sticky='w')
        self.prep=ttk.Button(data,text='Подготовить выборку',command=self.start_prepare); self.prep.grid(row=4,column=0,columnspan=3,sticky='w',pady=4)
        exp=ttk.LabelFrame(main,text='2. Эксперимент',padding=10); exp.pack(fill='x',pady=8)
        pathrow(exp,'Manifest CSV',self.manifest,0); pathrow(exp,'Папка результатов',self.out,1,True)
        opt2=ttk.Frame(exp); opt2.grid(row=2,column=0,columnspan=3,sticky='w')
        ttk.Label(opt2,text='Эпохи').pack(side='left'); ttk.Entry(opt2,textvariable=self.epochs,width=6).pack(side='left',padx=6); ttk.Label(opt2,text='Устройство').pack(side='left'); ttk.Combobox(opt2,textvariable=self.device,values=['auto','cuda','cpu'],state='readonly',width=8).pack(side='left',padx=6)
        self.start=ttk.Button(opt2,text='Запустить все 20 опытов',command=self.start_run); self.start.pack(side='left',padx=8); ttk.Button(opt2,text='Открыть результаты',command=self.open_out).pack(side='left')
        ttk.Label(main,text='Uniform / Random / Motion / Semantic × 4 / 8 / 16 / 32 / 64 кадров').pack(anchor='w')
        columns=('method','frames','f1','log_loss','latency','gpu','cnn'); self.tree=ttk.Treeview(main,columns=columns,show='headings',height=7)
        for c,title in zip(columns,['Метод','Кадры','F1 macro','Log Loss ↓','Latency, мс','GPU, МиБ','CNN-кадры']): self.tree.heading(c,text=title); self.tree.column(c,width=120,anchor='center')
        self.tree.pack(fill='both',expand=True,pady=5)
        self.log=tk.Text(main,height=8,wrap='word',font=('Consolas',10),state='disabled'); self.log.pack(fill='both',expand=True)
        self.after(150,self.poll)
    def emit(self,s): self.q.put(('log',str(s)))
    def worker(self,func):
        if self.busy:return
        self.busy=True; self.prep.config(state='disabled'); self.start.config(state='disabled')
        def target():
            try: self.q.put(('done',func()))
            except Exception: self.q.put(('error',traceback.format_exc()))
        threading.Thread(target=target,daemon=True).start()
    def start_prepare(self):
        try: args=(ROOT/'dataset',self.metadata.get() or None,self.domain.get(),int(self.classes.get()),int(self.per.get()),self.download.get(),self.local.get() or None)
        except ValueError: messagebox.showerror('Ошибка','Проверьте числовые параметры'); return
        self.worker(lambda:('manifest',prepare(*args,log=self.emit)))
    def start_run(self):
        try: args=(self.manifest.get(),self.out.get(),int(self.epochs.get()),self.device.get())
        except ValueError: messagebox.showerror('Ошибка','Укажите число эпох'); return
        self.tree.delete(*self.tree.get_children()); self.worker(lambda:('results',run(*args,log=self.emit)))
    def open_out(self):
        p=Path(self.out.get()); p.mkdir(parents=True,exist_ok=True)
        if sys.platform=='win32': os.startfile(p)
        elif sys.platform=='darwin': subprocess.Popen(['open',str(p)])
        else: subprocess.Popen(['xdg-open',str(p)])
    def append(self,s): self.log.config(state='normal'); self.log.insert('end',s+'\n'); self.log.see('end'); self.log.config(state='disabled')
    def poll(self):
        try:
            while True:
                kind,data=self.q.get_nowait()
                if kind=='log': self.append(data); continue
                self.busy=False; self.prep.config(state='normal'); self.start.config(state='normal')
                if kind=='error': self.append(data); messagebox.showerror('Ошибка',data.splitlines()[-1]); continue
                typ,value=data
                if typ=='manifest': self.manifest.set(str(value))
                else:
                    for r in value: self.tree.insert('', 'end',values=(r['method'],r['frames'],f'{r["f1"]:.3f}',f'{r["log_loss"]:.4f}',f'{r["latency_ms"]:.1f}',f'{r["gpu_memory_mib"]:.1f}' if r['gpu_memory_mib'] is not None else 'Н/Д',f'{r["cnn_frames"]:.1f}'))
                self.append('Операция завершена.')
        except queue.Empty: pass
        self.after(150,self.poll)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--manifest'); parser.add_argument('--out',default=str(ROOT/'results')); parser.add_argument('--epochs',type=int,default=20); parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); a=parser.parse_args()
    if a.manifest: run(a.manifest,a.out,a.epochs,a.device)
    else: App().mainloop()
