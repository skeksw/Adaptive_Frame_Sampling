import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def plots(out,results,meta):
    out=Path(out)
    for key,title,name in [('f1','Macro F1 на тестовой выборке','f1'),('top3','Top-3 Accuracy','top3'),('log_loss','Log Loss на тестовой выборке','log_loss'),('latency_ms','Среднее время обработки видео, мс','latency'),('gpu_memory_mib','Пиковая выделенная GPU-память, МиБ','gpu_memory'),('cnn_frames','Среднее число кадров, обработанных CNN','cnn_frames')]:
        if not any(r.get(key) is not None for r in results) and key == 'log_loss': continue
        fig,ax=plt.subplots(figsize=(7,3.8))
        for method in dict.fromkeys(r['method'] for r in results):
            rs=[r for r in results if r['method']==method and r[key] is not None]
            if rs: ax.plot([r['frames'] for r in rs],[r[key] for r in rs],marker='o',label=method)
        ax.set(xlabel='Количество выбранных кадров',ylabel=title,xticks=[4,8,16,32,64]); ax.grid(alpha=.3)
        if ax.lines: ax.legend(fontsize=8)
        else: ax.text(.5,.5,'GPU недоступна — измерение не выполнено',ha='center',transform=ax.transAxes)
        if meta['smoke']: ax.set_title('Синтетический тест (не HowTo100M)')
        fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=150); plt.close(fig)
    b=meta['choice']; cm=np.array(meta['confusions'][f"{b['method']}_{b['frames']}"])
    fig,ax=plt.subplots(figsize=(7,4.2)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
    ax.set(xticks=range(len(cm)),yticks=range(len(cm)),xticklabels=meta['classes'],yticklabels=meta['classes'],xlabel='Предсказание',ylabel='Истинный класс'); plt.setp(ax.get_xticklabels(),rotation=25,ha='right')
    for i in range(len(cm)):
        for j in range(len(cm)): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=150); plt.close(fig)


def make_report(path, results_dir=None):
    d=Document(); s=d.sections[0]; s.page_width=Cm(21); s.page_height=Cm(29.7); s.left_margin=Cm(3); s.right_margin=Cm(1.5); s.top_margin=Cm(2); s.bottom_margin=Cm(2)
    normal=d.styles['Normal']; normal.font.name='Times New Roman'; normal.font.size=Pt(14); normal.paragraph_format.line_spacing=1.5; normal.paragraph_format.space_after=Pt(0); normal.paragraph_format.first_line_indent=Cm(1.25); normal.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    for name in ['Heading 1','Heading 2']:
        st=d.styles[name]; st.font.name='Times New Roman'; st.font.size=Pt(14); st.font.bold=True; st.font.color.rgb=None; st.paragraph_format.first_line_indent=Cm(0); st.paragraph_format.space_before=Pt(10); st.paragraph_format.space_after=Pt(6)
    footer=s.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER; footer.paragraph_format.first_line_indent=Cm(0); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)
    def p(t): return d.add_paragraph(t)
    def center(t,bold=False):
        a=p(t); a.alignment=WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.first_line_indent=Cm(0); a.runs[0].bold=bold; return a
    def h(t): d.add_heading(t,1)
    def sub(t): d.add_heading(t,2)
    def table(headers,rows):
        t=d.add_table(rows=1,cols=len(headers)); t.style='Table Grid'; t.autofit=True
        for i,v in enumerate(headers): t.rows[0].cells[i].text=str(v)
        for vals in rows:
            row=t.add_row()
            for i,v in enumerate(vals): row.cells[i].text=str(v)
        for ri,row in enumerate(t.rows):
            trpr=row._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
            if ri==0: trpr.append(OxmlElement('w:tblHeader'))
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.first_line_indent=Cm(0); para.paragraph_format.line_spacing=1.0; para.paragraph_format.space_after=Pt(3); para.paragraph_format.space_before=Pt(3)
                    for r in para.runs: r.font.size=Pt(10); r.bold=(ri==0)
        return t
    path = Path(path)
    out = Path(results_dir) if results_dir else path.parent
    def read_csv(name):
        with (out / name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    meta = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    rows = read_csv('results.csv')
    predictions = read_csv('predictions.csv')
    choice = meta['choice']
    selected = next(r for r in rows if r['method'] == choice['method'] and int(r['frames']) == int(choice['frames']))
    def fmt(x, n=3):
        return f'{float(x):.{n}f}' if x not in ('', None) else 'Н/Д'
    # Перестраиваем графики по данным текущего запуска, а не старым PNG.
    numeric = [dict(r, frames=int(r['frames']), **{k: float(r[k]) if r.get(k) not in ('', None) else None for k in ('f1','top3','log_loss','latency_ms','gpu_memory_mib','cnn_frames')}) for r in rows]
    plots(out, numeric, meta)
    h('1 Результаты работы и тестирования системы')
    p(('Синтетический функциональный тест (не HowTo100M). ' if meta['smoke'] else 'Результаты получены на видеовыборке основного эксперимента. ') + f"Устройство: {meta['hardware']}; эпох: {meta['epochs']}; train/val/test: {meta['train']}/{meta['validation']}/{meta['test']}. Классы: {', '.join(meta['classes'])}.")
    sub('1.1 Сравнение конфигураций')
    if meta.get('architecture') == 'bigru_v1':
        p('Для каждого кадра MobileNetV3 извлекает 576 признаков. Двунаправленная GRU обрабатывает их в хронологическом и обратном порядке. Классификатор выдаёт один прогноз на видео.')
    table(['Метод','k','F1 val','F1 test','Acc.','Top-3','мс','GPU МиБ','CNN'], [[r['method'],r['frames'],fmt(r['val_f1']),fmt(r['f1']),fmt(r.get('accuracy')),fmt(r.get('top3')),fmt(r['latency_ms'],1),fmt(r['gpu_memory_mib'],1),fmt(r['cnn_frames'],1)] for r in rows])
    center('Таблица 1 — Сравнение конфигураций')
    p('Accuracy — доля правильных первых прогнозов. Top-3 Accuracy — доля видео, истинный класс которых входит в три наиболее вероятных прогноза. При числе классов не более трёх Top-3 не позволяет различать качество конфигураций.')
    p(f"Рекомендованная конфигурация: {choice['method']}, k = {choice['frames']}. F1 val = {fmt(selected['val_f1'])}; F1 test = {fmt(selected['f1'])}; задержка = {fmt(selected['latency_ms'],1)} мс; Accuracy = {fmt(selected.get('accuracy'))}; Top-3 Accuracy = {fmt(selected.get('top3'))}.")
    if selected.get('accuracy') and selected.get('top3'):
        p(f"Разница между Top-3 и Accuracy составляет {(float(selected['top3'])-float(selected['accuracy']))*100:.2f} процентного пункта.")
    figure = 0
    def picture(name, caption):
        nonlocal figure
        file = out / (name + '.png')
        if file.exists():
            figure += 1
            a = d.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.first_line_indent = Cm(0); a.paragraph_format.keep_with_next = True
            a.add_run().add_picture(str(file), width=Cm(14))
            center(f'Рисунок {figure} — {caption}')
    sub('1.2 Графики результатов')
    for name, caption in [('f1','Зависимость F1 от числа кадров'),('latency','Зависимость задержки от числа кадров'),('gpu_memory','Пиковая память GPU'),('cnn_frames','Число обработанных CNN кадров'),('top3','Зависимость Top-3 Accuracy от числа кадров')]:
        picture(name, caption)
    if selected.get('log_loss'):
        p(f"Log Loss учитывает вероятность истинного класса для каждого видео. Чем меньше значение, тем лучше. Для рекомендованной конфигурации оно равно {fmt(selected['log_loss'], 4)}.")
        picture('log_loss', 'Зависимость Log Loss от числа кадров')
    sub('1.3 Матрица ошибок')
    picture('confusion', f"Матрица ошибок: {choice['method']}, k = {choice['frames']}")
    cm = np.asarray(meta['confusions'][f"{choice['method']}_{choice['frames']}"])
    classes = meta['classes']
    total = int(cm.sum()); correct = int(np.trace(cm))
    p(f'Строки соответствуют истинным классам, столбцы — предсказанным. Правильно классифицировано {correct} из {total} видео; неверно — {total-correct}.')
    pairs = sorted([(int(cm[i,j]), classes[i], classes[j]) for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i,j] > 0], reverse=True)
    for count, actual, predicted in pairs[:3]:
        p(f'Класс {actual} ошибочно отнесён к {predicted}: {count} видео.')
    sub('1.4 Примеры выбранных кадров')
    for method in ('Uniform','Random','Motion','Semantic'):
        picture('frames_'+method, f'{method}: восемь кадров одного тестового ролика')
    sub('1.5 Разбор неправильных классификаций')
    errors = [r for r in predictions if r['method']==choice['method'] and int(r['frames'])==int(choice['frames']) and r['actual']!=r['predicted']]
    notes = {}
    if (out/'error_analysis.csv').exists():
        notes = {r['video_id']: r.get('analysis','') for r in read_csv('error_analysis.csv')}
    if errors:
        examples = errors[:5]
        table(['ID видео','Истинный класс','Прогноз','Вероятность'], [[r['video_id'],r['actual'],r['predicted'],fmt(r.get('confidence'))] for r in examples])
        for i,r in enumerate(examples,1):
            p(f"Пример {i}. Видео {r['video_id']}. Истинный класс: {r['actual']}; прогноз: {r['predicted']}; вероятность прогноза: {fmt(r.get('confidence'))}.")
            if not meta['smoke']:
                p('Видео: https://www.youtube.com/watch?v='+r['video_id'])
            if notes.get(r['video_id']):
                p('Анализ кадров: '+notes[r['video_id']])
            else:
                p('Возможная причина: недостаточно различимых признаков выбранного класса в отобранных кадрах. Это гипотеза; для подтверждения требуется просмотр конкретного видео.')
        if not (out/'error_analysis.csv').exists():
            with (out/'error_analysis.csv').open('w', encoding='utf-8-sig', newline='') as f:
                w=csv.writer(f); w.writerow(['video_id','analysis']); w.writerows([[r['video_id'],''] for r in examples])
    else:
        p('Неправильных классификаций для выбранной конфигурации не обнаружено.')
    path.parent.mkdir(parents=True, exist_ok=True)
    d.save(path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results')
    parser.add_argument('--out', default=None)
    args = parser.parse_args()
    make_report(args.out or Path(args.results)/'Отчет_по_результатам.docx', args.results)
