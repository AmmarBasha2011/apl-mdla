"""مولّد تلقائياً — مكتبة mdla لـ APL.

مكتبة mdla للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية mdla، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

MDLA_FUNCS = {
    "مدلا_قاموس_ميتريكس_ابس_يوكليدين": "mdla.dict_metrics.abs_euclidean",
    "مدلا_قاموس_ميتريكس_بريسيسيون_ريكال": "mdla.dict_metrics.precision_recall",
    "مدلا_قاموس_ميتريكس_بريسيسيون_ريكال_بوينتس": "mdla.dict_metrics.precision_recall_points",
    "مدلا_قاموس_ميتريكس_برينسيبال_انجليس": "mdla.dict_metrics.principal_angles",
    "مدلا_قاموس_ميتريكس_بيتا_ديست": "mdla.dict_metrics.beta_dist",
    "مدلا_قاموس_ميتريكس_بينيت_كاوتشي": "mdla.dict_metrics.binet_cauchy",
    "مدلا_قاموس_ميتريكس_تشوردال": "mdla.dict_metrics.chordal",
    "مدلا_قاموس_ميتريكس_تشوردال_برينسيبال_انجليس": "mdla.dict_metrics.chordal_principal_angles",
    "مدلا_قاموس_ميتريكس_جيوديسيك": "mdla.dict_metrics.geodesic",
    "مدلا_قاموس_ميتريكس_ديتيكتيون_معدل": "mdla.dict_metrics.detection_rate",
    "مدلا_قاموس_ميتريكس_فروبينيوس": "mdla.dict_metrics.frobenius",
    "مدلا_قاموس_ميتريكس_فوبيني_ستودي": "mdla.dict_metrics.fubini_study",
    "مدلا_قاموس_ميتريكس_هاوسدورف": "mdla.dict_metrics.hausdorff",
    "مدلا_قاموس_ميتريكس_يمد": "mdla.dict_metrics.emd",
    "مدلا_قاموس_ميتريكس_يوكليدين": "mdla.dict_metrics.euclidean",
    "مدلا_مدلا_اري_3_د": "mdla.mdla.array3d",
    "مدلا_مدلا_جد": "mdla.mdla.find",
    "مدلا_مدلا_ريكونستروكت_فروم_كود": "mdla.mdla.reconstruct_from_code",
    "مدلا_مدلا_سبارس_مولتيفاريات_كودير": "mdla.mdla.SparseMultivariateCoder",
    "مدلا_مدلا_سبارس_مولتيفاريات_كودير_فيت": "mdla.mdla.SparseMultivariateCoder.fit",
    "مدلا_مدلا_مولتيفاريات_سبارس_ينكود": "mdla.mdla.multivariate_sparse_encode",
    "مدلا_مدلا_مولتيفاريات_قاموس_ليرنينج": "mdla.mdla.MultivariateDictLearning",
    "مدلا_مدلا_مولتيفاريات_قاموس_ليرنينج_2": "mdla.mdla.multivariate_dict_learning",
    "مدلا_مدلا_مولتيفاريات_قاموس_ليرنينج_فيت": "mdla.mdla.MultivariateDictLearning.fit",
    "مدلا_مدلا_مولتيفاريات_قاموس_ليرنينج_ونلين": "mdla.mdla.multivariate_dict_learning_online",
    "مدلا_مدلا_مولتيفاريات_قاموس_ميكسين": "mdla.mdla.MultivariateDictMixin",
    "مدلا_مدلا_مولتيفاريات_قاموس_ميكسين_ترانسفورم": "mdla.mdla.MultivariateDictMixin.transform",
    "مدلا_مدلا_ميني_باتش_مولتيفاريات_قاموس_ليرنينج": "mdla.mdla.MiniBatchMultivariateDictLearning",
    "مدلا_مدلا_ميني_باتش_مولتيفاريات_قاموس_ليرنينج_بارتيال_فيت": "mdla.mdla.MiniBatchMultivariateDictLearning.partial_fit",
    "مدلا_مدلا_ميني_باتش_مولتيفاريات_قاموس_ليرنينج_ضبط_بارتيال_فيت_ريكويست": "mdla.mdla.MiniBatchMultivariateDictLearning.set_partial_fit_request",
    "مدلا_مدلا_ميني_باتش_مولتيفاريات_قاموس_ليرنينج_فيت": "mdla.mdla.MiniBatchMultivariateDictLearning.fit",
}

MDLA_CONSTS = {
}

IMPORT_MODULES = ['mdla', 'mdla.dict_metrics', 'mdla.mdla']
IMPORT_CHECK = r"(?<![\w.])(?:mdla)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

MDLA_HELP = [
    "# mdla - مكتبة mdla للغة APL",
]

_MDLA_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _mdla_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in MDLA_CONSTS:
        return MDLA_CONSTS[word]
    if word in MDLA_FUNCS:
        return MDLA_FUNCS[word] + (open_paren or "")
    return match.group(0)


def MDLA_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _MDLA_TOKEN.sub(_mdla_replace, text)
