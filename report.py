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
    for key,title,name in [('f1','Macro F1 на тестовой выборке','f1'),('latency_ms','Среднее время обработки видео, мс','latency'),('gpu_memory_mib','Пиковая выделенная GPU-память, МиБ','gpu_memory'),('cnn_frames','Среднее число кадров, обработанных CNN','cnn_frames')]:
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
    center('Министерство науки и высшего образования Российской Федерации'); center('Санкт-Петербургский государственный технологический институт (технический университет)'); center('Факультет информационных технологий и управления'); center('Кафедра систем автоматизированного проектирования и управления')
    for _ in range(3): p('')
    center('ОТЧЁТ',True); center('по лабораторной работе № 2',True); center('по дисциплине «Искусственный интеллект»'); center('Тема: «Классификация видео с адаптивным выбором кадров (Adaptive Frame Sampling)»',True)
    for _ in range(3): p('')
    a=p('Выполнил: студент группы 433\n________________________\nПроверил: ________________________'); a.alignment=WD_ALIGN_PARAGRAPH.RIGHT; a.paragraph_format.first_line_indent=Cm(0)
    for _ in range(3): p('')
    center('Санкт-Петербург\n2026'); d.add_page_break()
    h('1 Теоретическая база')
    p('Цель работы — получить практические навыки обработки видеопотока и исследовать влияние способа отбора кадров на качество классификации и вычислительные затраты. Требуется сравнить четыре стратегии при числе кадров 4, 8, 16, 32 и 64.')
    p('Видеоклассификация определяет принадлежность видеоролика к одному из заданных классов. В отличие от классификации одиночного изображения она учитывает не только визуальное содержание, но и его изменение во времени. Полная покадровая обработка ресурсоёмка, поэтому часть кадров можно исключить без существенной потери полезной информации.')
    p('HowTo100M — набор обучающих видео, содержащий около 136 млн фрагментов из 1,2 млн исходных роликов и около 23 тыс. видов деятельности [1]. Исходные метаданные включают идентификатор видео, две ступени тематической иерархии и идентификатор задачи [2]. В настоящей реализации основной раздел — Sports and Fitness; классы — значения category_2. Предусмотрен альтернативный раздел Hobbies and Crafts. Метки относятся к ролику целиком и могут не описывать конкретный фрагмент, что создаёт шум разметки.')
    sub('1.1 Стратегии выбора кадров')
    p('Uniform Sampling: k индексов распределяются равномерно от первого до последнего кадра-кандидата. Random Sampling: k различных индексов выбираются случайно без возвращения и сортируются по времени. Случайное зерно зависит от идентификатора ролика и фиксированной константы 42.')
    p('Motion-based Sampling: кадры переводятся в градации серого и уменьшаются до 64 × 64. Оценка движения M(t) — среднее абсолютное изменение интенсивности соседних кадров, делённое на 255. Метод реагирует также на монтаж и движение камеры.')
    p('Semantic Sampling: MobileNetV3 формирует эмбеддинги e(t). Оценка изменения S(t) = 1 − cos(e(t), e(t−1)), где cos — косинусное сходство. Для обоих адаптивных методов первый кадр получает оценку 0, а последовательность делится на k временных интервалов. Из каждого берётся кадр с максимальной оценкой; это сохраняет временное покрытие.')
    h('2 Описание разработанной системы')
    sub('2.1 Подготовка данных')
    p('Модуль prepare.py фильтрует CSV по category_1, группирует записи по category_2 и исключает повторяющиеся video_id. Пользователь выбирает число классов и роликов на класс. Файлы могут быть получены из доступной локальной коллекции с именами, совпадающими с ID, либо загружены из разрешённых источников. Недоступные и некорректные видео пропускаются. Для сравнения используются только полностью сформированные классы.')
    p('Из центрального интервала длительностью не более 32 секунд OpenCV извлекает кадры с частотой примерно 4 кадра/с. Кадры преобразуются в RGB и масштабируются до 160 × 160. Видео с менее чем 64 кандидатами исключаются. Таким образом, число кандидатов составляет 64–128, а число кадров классификатора всегда равно заданному k.')
    p('Выборка стратифицированно разделяется на обучение (60 %), валидацию (20 %) и тестирование (20 %) с фиксированным seed = 42. Один video_id принадлежит только одной части. Для всех 20 конфигураций используются одинаковые разделения; минимум 10 пригодных роликов на класс, рекомендуемое число — 40–100.')
    sub('2.2 Архитектура классификатора')
    p('Визуальный кодировщик — MobileNetV3-Small с предобученными на ImageNet весами [3]. Сеть заморожена. Значения пикселей приводятся к диапазону [0; 1] и нормализуются по средним и стандартным отклонениям ImageNet. После свёрточных слоёв глобальное усреднение формирует вектор из 576 признаков на кадр.')
    p('Для учёта временной составляющей вычисляются средний эмбеддинг и средний модуль разности последовательных выбранных эмбеддингов. Их конкатенация образует 1152 признака. Классификационная голова состоит из линейного слоя на 128 нейронов, ReLU, Dropout (0,2) и выходного линейного слоя размером C, где C — число классов. Softmax преобразует логиты в вероятности на этапе вывода.')
    table(['Этап','Размер данных'],[['Вход','k × 160 × 160 × 3'],['MobileNetV3 + Global Average Pooling','k × 576'],['Среднее и временная разность','1152'],['Linear → ReLU → Dropout','128'],['Linear → Softmax','C']])
    sub('2.3 Обучение и измерения')
    p('Для каждого метода и k обучается отдельная голова с одинаковой архитектурой, оптимизатором AdamW (learning rate 0,001, weight decay 0,0001), размером пакета 32 и функцией CrossEntropyLoss. По умолчанию выполняется 20 эпох. Сохраняются веса с наибольшим macro F1 на валидации. Для ускорения обучения признаки кандидатов вычисляются один раз и переиспользуются; это не включается в замеры вывода.')
    p('Тестовый замер выполняется без кэша: чтение видео, оценивание кандидатов, выбор кадров, кодирование и классификация. Все методы читают общий набор кандидатов; Uniform, Random и Motion кодируют только k кадров, Semantic кодирует все N кандидатов и переиспользует выбранные эмбеддинги. Таким образом, учитывается вычислительная цена семантического отбора. Кодирование выполняется порциями по 16 кадров. GPU синхронизируется перед и после замера; учитывается пиковая выделенная память PyTorch, а не вся память видеокарты.')
    p('Основные метрики: macro F1 — среднее F1 по классам, F1 = 2PR/(P + R); Latency — среднее время обработки одного ролика, мс; GPU Memory — максимум выделенной памяти CUDA, МиБ; число кандидатов и реально обработанных CNN кадров. Дополнительно рассчитываются Accuracy, macro Precision и Recall, Top-3 (при числе классов не более трёх метрика тривиальна), P95 времени и матрица ошибок [4]. На CPU GPU Memory не определена.')
    sub('2.4 Графический интерфейс')
    p('Главное окно позволяет подготовить выборку, выбрать устройство и число эпох, запустить серию опытов и открыть каталог результатов. Обучение выполняется в отдельном потоке, поэтому интерфейс остаётся доступным; сообщения и ошибки передаются в главное окно через очередь.')
    interface=Path(__file__).resolve().parent/'interface.png'
    if interface.exists():
        a=d.add_paragraph(); a.alignment=WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.first_line_indent=Cm(0); a.add_run().add_picture(str(interface),width=Cm(15)); center('Рисунок 1 — Главное окно программы до запуска эксперимента')
    h('3 Результаты работы и тестирования системы')
    meta=None; rows=[]; out=Path(results_dir) if results_dir else None
    if out and (out/'summary.json').exists():
        meta=json.loads((out/'summary.json').read_text(encoding='utf-8')); rows=list(csv.DictReader((out/'results.csv').open(encoding='utf-8-sig')))
    if meta:
        p(('ВНИМАНИЕ: ниже приведён синтетический функциональный тест на CPU с непредобученными весами; это не результаты HowTo100M. ' if meta['smoke'] else 'Результаты получены при запуске программы на указанной пользователем выборке. ') + f"Устройство: {meta['hardware']}; эпох: {meta['epochs']}; train/val/test: {meta['train']}/{meta['validation']}/{meta['test']}. Классы: {', '.join(meta['classes'])}.")
    else:
        p('Реальный эксперимент на HowTo100M необходимо выполнить после получения доступной видеовыборки. В исходной версии отчёта численные значения не приводятся, поскольку видеоданные и GPU не предоставлены. Программа автоматически создаёт заполненный вариант отчёта по завершении 20 опытов.')
    sub('3.1 Сравнение конфигураций')
    def fmt(x,n=3): return f'{float(x):.{n}f}' if x not in ('',None) else 'Н/Д'
    values=[[r['method'],r['frames'],fmt(r['val_f1']),fmt(r['f1']),fmt(r['latency_ms'],1),fmt(r['gpu_memory_mib'],1),fmt(r['cnn_frames'],1)] for r in rows] if rows else [[m,k,'—','—','—','—','—'] for m in ['Uniform','Random','Motion','Semantic'] for k in [4,8,16,32,64]]
    table(['Метод','k','F1 val','F1 test','мс','GPU МиБ','CNN'],values)
    p('Таблица 1 — сравнение методов отбора кадров. Прочерк означает отсутствие измерения, Н/Д — метрика GPU недоступна.')
    sub('3.2 Графики и анализ ошибок')
    if meta:
        for i,(name,caption) in enumerate([('f1','Зависимость F1 от числа кадров'),('latency','Зависимость задержки от числа кадров'),('gpu_memory','Пиковая память GPU'),('cnn_frames','Число обработанных CNN кадров'),('confusion','Матрица ошибок рекомендуемой конфигурации')],2):
            if (out/f'{name}.png').exists():
                a=d.add_paragraph(); a.alignment=WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.first_line_indent=Cm(0); a.add_run().add_picture(str(out/f'{name}.png'),width=Cm(14)); center(f'Рисунок {i} — {caption}')
        for i,method in enumerate(['Uniform','Random','Motion','Semantic'],7):
            sample=out/f'frames_{method}.png'
            if sample.exists():
                a=d.add_paragraph(); a.alignment=WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.first_line_indent=Cm(0); a.add_run().add_picture(str(sample),width=Cm(14)); center(f'Рисунок {i} — {method}: восемь кадров одного тестового ролика')
        choice=meta['choice']; p(f"Рекомендованная конфигурация по правилу допуска 0,02 macro F1 на валидации: {choice['method']}, {choice['frames']} кадров. F1 val = {choice['val_f1']:.3f}; F1 test = {choice['f1']:.3f}; средняя задержка = {choice['latency_ms']:.1f} мс.")
        predictions=list(csv.DictReader((out/'predictions.csv').open(encoding='utf-8-sig'))); errors=[r for r in predictions if r['method']==choice['method'] and int(r['frames'])==choice['frames'] and r['actual']!=r['predicted']]
        if errors: table(['ID видео','Истинный класс','Прогноз','Вероятность'],[[r['video_id'],r['actual'],r['predicted'],fmt(r['confidence'])] for r in errors[:5]])
        else: p('Для рекомендованной конфигурации в данной тестовой выборке неверных прогнозов не обнаружено.')
    else:
        p('После запуска будут построены графики F1, Latency, GPU Memory, числа обработанных кадров и матрица ошибок выбранной конфигурации. Файл predictions.csv содержит истинные и предсказанные метки, вероятность, ID видео и временные отметки отобранных кадров. Это позволяет разобрать конкретные ошибки.')
        p('Проверяемая гипотеза: при увеличении k качество может вырасти с последующим насыщением; время CNN у Uniform, Random и Motion обычно возрастает. Semantic может давать более информативные кадры, однако требует кодирования всех кандидатов даже при малом k. Эти закономерности не являются измеренными результатами.')
    sub('3.3 Проверка программного комплекса')
    p('Контрольный сценарий smoke_test.py проверяет уникальность, диапазон и упорядоченность индексов для всех 20 комбинаций, нулевую оценку для статичных кадров и постоянных эмбеддингов, а также прохождение обучения и вывода на синтетических видео. Для воспроизведения рабочего эксперимента используется графический интерфейс main.py или CLI. Синтетический тест не позволяет судить о качестве на HowTo100M.')
    if not meta:
        smoke_dir=Path(__file__).resolve().parent/'smoke_results'
        if (smoke_dir/'summary.json').exists():
            sm=json.loads((smoke_dir/'summary.json').read_text(encoding='utf-8'))
            rr=list(csv.DictReader((smoke_dir/'results.csv').open(encoding='utf-8-sig')))
            if sm.get('smoke') and len(rr)==20:
                p('Фактически проведён функциональный тест: 20 синтетических роликов с движущимся прямоугольником, два класса (горизонтальное и вертикальное движение), 12/4/4 видео в train/val/test, одна эпоха, CPU, случайные веса кодировщика. Все 20 конфигураций завершились; результаты получены программно, а не рассчитаны вручную. Этот тест проверяет конвейер и не оценивает качество на HowTo100M.')
                table(['Метод (k = 8)','F1 test','Latency, мс','CNN-кадры'],[[r['method'],fmt(r['f1']),fmt(r['latency_ms'],1),fmt(r['cnn_frames'],1)] for r in rr if r['frames']=='8'])
                p('При k = 8 три стратегии обрабатывают CNN восемь кадров, а Semantic — все 64 кандидата. Память GPU в этой среде не измерялась. Малый размер выборки и случайные веса объясняют ограниченную информативность F1.')
                if (smoke_dir/'cnn_frames.png').exists():
                    a=d.add_paragraph(); a.alignment=WD_ALIGN_PARAGRAPH.CENTER; a.paragraph_format.first_line_indent=Cm(0); a.add_run().add_picture(str(smoke_dir/'cnn_frames.png'),width=Cm(14)); center('Рисунок 2 — Число CNN-кадров в синтетическом тесте')
    h('4 Выводы по работе')
    p('Разработан программный комплекс для сравнительного исследования четырёх способов выбора кадров при пяти значениях k. Реализованы извлечение и нормализация кадров, признаки MobileNetV3, временная агрегация, обучение и тестирование классификаторов, сохранение метрик и графиков.')
    if meta and not meta['smoke']:
        p(f"На данной выборке по критерию минимальной задержки среди конфигураций с валидационным F1 не более чем на 0,02 ниже максимума выбран {meta['choice']['method']} с {meta['choice']['frames']} кадрами. Результат ограничен составом выборки, выбранным временным интервалом и аппаратной платформой.")
    else: p('Окончательный вывод о наиболее эффективном методе требует измерений на реальной выборке HowTo100M. Практическим критерием является минимальная задержка среди конфигураций, уступающих лучшему валидационному F1 не более чем на 0,02. Семантический отбор не гарантирует экономию вычислений, так как требует предварительного кодирования кандидатов.')
    h('5 Использованные источники')
    for t in ['1. Miech A. et al. HowTo100M: Learning a Text-Video Embedding by Watching Hundred Million Narrated Video Clips. ICCV, 2019. https://www.di.ens.fr/willow/research/howto100m/','2. HowTo100M: официальный репозиторий и формат метаданных. https://github.com/antoine77340/howto100m','3. Torchvision. MobileNet V3. https://docs.pytorch.org/vision/stable/models/mobilenetv3.html','4. Scikit-learn. Metrics and scoring. https://scikit-learn.org/stable/modules/model_evaluation.html','5. OpenCV. VideoCapture. https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html','6. HowTo100M_v1.csv: зеркало метаданных. https://huggingface.co/datasets/aparnaappu/YouTubeHowTo100M']:
        a=p(t); a.paragraph_format.first_line_indent=Cm(0); a.alignment=WD_ALIGN_PARAGRAPH.LEFT
    d.save(path)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--out',default='Отчет_ЛР2.docx'); p.add_argument('--results'); a=p.parse_args(); make_report(a.out,a.results)
