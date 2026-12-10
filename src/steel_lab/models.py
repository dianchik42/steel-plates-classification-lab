"""Все классические модели и пространства поиска гиперпараметров.

Преобразования находятся внутри Pipeline: на каждом CV-разбиении масштабирование
обучается заново только на тренировочной части. Общие метрики и одни CV-индексы
позволяют сравнивать алгоритмы на одинаковых объектах.

GaussianNB: нормальная модель распределения каждого признака внутри класса.
MultinomialNB: модель неотрицательных величин; непрерывные измерения после MinMax
    используются как учебная аппроксимация, а не как настоящие счетчики событий.
ComplementNB: вариант для неотрицательных данных, использующий остальные классы.
BernoulliNB: каждый признак превращается в «ниже/выше порога»; часть информации
    при этом теряется, что является предметом сравнения.
DecisionTree: рекурсивно делит объекты по порогам признаков; глубина и размер
    листа ограничивают переобучение. Масштабирование не требуется.
LDA: линейные границы при общей ковариационной матрице классов; shrinkage
    стабилизирует оценку при сильно коррелирующих геометрических признаках.
SVM: строит разделяющие границы с максимальным зазором; RBF-ядро позволяет
    моделировать нелинейность. C задает штраф ошибок, gamma — локальность ядра.
kNN: голосование соседей в пространстве масштабированных признаков; число
    соседей регулирует сглаживание, weights — вклад близких объектов.
"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Binarizer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def model_spaces(seed=42, quick=False):
    standard = lambda model: Pipeline([("scale", StandardScaler()), ("model", model)])
    nonnegative = lambda model: Pipeline([
        ("scale", MinMaxScaler(clip=True)), ("model", model)])
    spaces = {
        "GaussianNB": (standard(GaussianNB()), {
            "model__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3]}),
        "MultinomialNB": (nonnegative(MultinomialNB()), {
            "model__alpha": [0.01, 0.1, 1.0, 10.0], "model__fit_prior": [True, False]}),
        "ComplementNB": (nonnegative(ComplementNB()), {
            "model__alpha": [0.01, 0.1, 1.0, 10.0], "model__norm": [False, True]}),
        "BernoulliNB": (Pipeline([
            ("scale", StandardScaler()), ("binary", Binarizer()),
            ("model", BernoulliNB(binarize=None))]), {
            "binary__threshold": [-0.5, 0.0, 0.5],
            "model__alpha": [0.01, 0.1, 1.0, 10.0]}),
        "DecisionTree": (Pipeline([("model", DecisionTreeClassifier(random_state=seed))]), {
            "model__max_depth": [3, 5, 8, 12, None],
            "model__min_samples_leaf": [1, 3, 10],
            "model__criterion": ["gini", "entropy"],
            "model__class_weight": [None, "balanced"]}),
        "LDA": (standard(LinearDiscriminantAnalysis()), [
            {"model__solver": ["svd"]},
            {"model__solver": ["lsqr"], "model__shrinkage": ["auto", 0.1, 0.5, 0.9]},
        ]),
        # probability=True: multiclass ROC-AUC использует суммы вероятностей = 1.
        "SVM": (standard(SVC(probability=True, random_state=seed)), [
            {"model__kernel": ["linear"], "model__C": [0.1, 1, 10],
             "model__class_weight": [None, "balanced"]},
            {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10, 100],
             "model__gamma": ["scale", 0.01, 0.1],
             "model__class_weight": [None, "balanced"]},
        ]),
        "kNN": (standard(KNeighborsClassifier()), {
            "model__n_neighbors": [3, 5, 9, 15, 25],
            "model__weights": ["uniform", "distance"], "model__p": [1, 2]}),
    }
    if quick:
        # Smoke-прогон проверяет весь путь выполнения, но не заменяет полный поиск.
        reduced = {}
        for name, (model, grids) in spaces.items():
            grids = grids if isinstance(grids, list) else [grids]
            reduced[name] = (model, [
                {key: values[:2] for key, values in grid.items()} for grid in grids[:1]])
        return reduced
    return spaces


def dummy_model(seed=42):
    """Базовый уровень: всегда предсказывать самый частый класс."""
    return DummyClassifier(strategy="most_frequent", random_state=seed)
