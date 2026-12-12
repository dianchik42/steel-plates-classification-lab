# Классификация дефектов стали

**Основной файл лабораторной для сдачи — [steel_plates_lab.ipynb](steel_plates_lab.ipynb).**

В Jupyter Notebook перенесены все восемь разделов отчета, исполняемый код подготовки данных и моделей, эксперименты с гиперпараметрами, таблицы метрик, графики и выводы. Ячейки выполнены, их результаты сохранены; изображения встроены в файл.

## Скриншоты TensorBoard

Снимки настоящего TensorBoard опубликованы вместо логов и встроены в ноутбук:

- [Accuracy и loss на обучении и валидации](screenshots/tensorboard/01_learning_curves.jpg).
- [Сравнение validation macro F1 базовой и выбранной сети](screenshots/tensorboard/02_validation_f1.jpg).

## Открытие и выполнение

Используйте Python 3.12 и выполните из корня репозитория:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e . -r requirements-notebook.txt
```

Откройте `steel_plates_lab.ipynb` в Jupyter или VS Code с расширением Jupyter и выберите ядро созданного окружения `.venv`. Сохраненный результат можно просмотреть прямо на GitHub без запуска.

Обычный **Run All** проверяет данные, разбиение, архитектуру и метрики по ранее сохраненным прогнозам. Длительное обучение не повторяется автоматически. Для полного повторного эксперимента измените `RUN_FULL_TRAINING = False` на `True` в последней кодовой ячейке. Новый результат сохраняется в отдельный каталог.

Исходные модули находятся в [src/steel_lab](src/steel_lab), результаты полного эксперимента — в [results/full](results/full). Проверка выполненного ноутбука сохранена в [notebook_verification.json](results/full/notebook_verification.json).
