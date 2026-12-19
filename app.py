import re
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from data_handler import get_default_data, validate_inputs, compare_methods
from decision_matrix import calculate_decision_matrix
from topsis_method import calculate_topsis
from assets.illustration import balance_scale_svg  # noqa: F401  (source of assets/illustration.svg)

st.set_page_config(page_title="DSS Universal Decision Support System", layout="wide")

_CSS_FILE = Path(__file__).parent / "assets" / "dss_theme.css"
_ILLUSTRATION_FILE = Path(__file__).parent / "assets" / "illustration.png"
_ILLUSTRATION_STEP4 = Path(__file__).parent / "assets" / "illustration_step4.png"
_ILLUSTRATION_FALLBACK = Path(__file__).parent / "assets" / "illustration.svg"
_WAVE_FILE = Path(__file__).parent / "assets" / "wave.svg"

def _image_fill_kwargs():
    """الـwidth argument اللي بيخلي st.image ياخد عرض العمود.

    Streamlit 1.38 بياخد use_column_width، ومن 1.49 بقى width="stretch" والوسيط
    القديم بقى بيتجاهله ويطبع تحذير. بنختار الشكل المناسب للنسخة المتسطبة.
    """
    try:
        parts = tuple(int(p) for p in st.__version__.split(".")[:2])
    except Exception:
        parts = (1, 38)
    if parts >= (1, 49):
        return {"width": "stretch"}
    return {"use_column_width": True}


_IMAGE_FILL = _image_fill_kwargs()

STEP_LABELS = [
    "Problem Definition",
    "Alternatives & Criteria",
    "Criteria Weights",
    "Decision Analysis",
    "Results & Recommendation",
]
TOTAL_STEPS = len(STEP_LABELS)
METHOD_OPTIONS = ["Both Methods + Comparison", "Decision Matrix Only", "TOPSIS Only"]

# صفحة 4: نصوص الموك-أب بترتيبه، والقيمة اللي بتتخزن هي نفس مفتاح الطريقة القديم
METHOD_LABELS = ["Decision Matrix Only", "TOPSIS Only", "Both Methods"]
METHOD_LABEL_TO_MODE = {
    "Decision Matrix Only": "Decision Matrix Only",
    "TOPSIS Only": "TOPSIS Only",
    "Both Methods": "Both Methods + Comparison",
}
METHOD_MODE_TO_LABEL = {v: k for k, v in METHOD_LABEL_TO_MODE.items()}


# ---------- دوال مساعدة ----------

def _reset_state():
    """يرجّع كل حاجة للوضع الافتراضي: البيانات والأوزان والأنواع والنصوص والنتائج."""
    comp, desc, df_def, w_def, t_def = get_default_data()
    st.session_state.company_name = comp
    st.session_state.problem_desc = desc
    st.session_state.df = df_def
    st.session_state.weights = w_def
    st.session_state.criteria_types = t_def
    # نمسح حالة الودجات، وإلا القيمة القديمة تغلب القيمة الافتراضية
    st.session_state["company_name_input"] = comp
    st.session_state["problem_desc_input"] = desc
    st.session_state["new_crit_name"] = ""
    # كل مفاتيح الودجت اللي بتحمل بيانات بتتمسح، وإلا القيمة القديمة تغلب الافتراضية
    for k in [k for k in list(st.session_state.keys())
              if str(k).startswith(("cell_", "w_", "t_", "d3_", "alt_name_"))]:
        st.session_state.pop(k, None)
    st.session_state.pop("crit_to_remove", None)
    for k in ("show_add_alt", "show_add_crit", "new_alt_name", "new_crit_desc", "edit_crit",
              "edit_crit_name", "edit_crit_type", "edit_crit_desc", "crit_desc"):
        st.session_state.pop(k, None)
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)
    st.session_state.pop("results", None)
    st.session_state.pop("results_sig", None)
    # جولة جديدة للجدول: الخانات بتتعمل من جديد وتظهر القيم الافتراضية فورًا
    st.session_state.data_epoch = int(st.session_state.get("data_epoch", 0)) + 1


def _cell_key(i, name):
    """مفتاح خانة في جدول البيانات، وفيه رقم جولة الإعادة.

    Reset بيرفع الرقم ده، فخانات الجدول بتتعمل من أول وجديد بالقيم الافتراضية.
    من غير كده المتصفح بيفضل يبعت القيمة القديمة اللي المستخدم كتبها، والخانة
    تفضل ظاهرة بقيمة مش موجودة في البيانات نفسها.
    """
    return f"cell_{i}_{name}__e{int(st.session_state.get('data_epoch', 0))}"


def _table_from_editor():
    """آخر نسخة من الجدول زي ما المستخدم عدّلها (بنحفظها في آخر كل تشغيل)."""
    edited = st.session_state.get("edited_df")
    if isinstance(edited, pd.DataFrame):
        return edited.copy()
    return st.session_state.df.copy()


def _live_weights(columns):
    """الأوزان الحالية زي ما هي على الشاشة (المستخدم ممكن يكون غيّرها)."""
    out = {}
    for c in columns:
        key = "w_" + c
        if key in st.session_state:
            out[c] = float(st.session_state[key])
        else:
            out[c] = float(st.session_state.weights.get(c, 0.0))
    return out


def _live_types(columns):
    """أنواع المعايير الحالية زي ما هي على الشاشة."""
    out = {}
    for c in columns:
        key = "t_" + c
        out[c] = st.session_state.get(key, st.session_state.criteria_types.get(c, "cost"))
    return out


def _renormalize(weights):
    """يعيد توزيع الأوزان بعد حذف معيار بحيث مجموعها 1.00 بالضبط، ويرجّع سطر توضيحي."""
    names = list(weights.keys())
    n = len(names)
    if n == 0:
        return {}, ""
    total = float(sum(weights.values()))
    if total <= 0:
        scaled = {c: 1.0 / n for c in names}
        why = "the remaining weights were all zero, so they were split equally"
    else:
        scaled = {c: weights[c] / total for c in names}
        why = f"the remaining weights summed to {total:.2f}"
    rounded = {c: round(scaled[c], 2) for c in names}
    diff = round(1.0 - sum(rounded.values()), 2)
    if abs(diff) >= 0.005:
        biggest = max(names, key=lambda c: rounded[c])
        rounded[biggest] = round(rounded[biggest] + diff, 2)
    detail = ", ".join(f"{c} {rounded[c]:.2f}" for c in names)
    return rounded, f"Weights were re-scaled to total 1.00 ({why}): {detail}."


def _inputs_signature(df, weights, criteria_types, method=None):
    """بصمة المدخلات اللي بتأثر على الأرقام، عشان نعرف إذا النتائج بقت قديمة."""
    alts = tuple(str(a) for a in df["Alternative"])
    cols = tuple(str(c) for c in df.columns)
    numeric = df.drop(columns=["Alternative"]).apply(pd.to_numeric, errors="coerce").round(6)
    values = tuple(tuple(row) for row in numeric.values.tolist())
    w = tuple(sorted((str(k), round(float(v), 6)) for k, v in weights.items()))
    t = tuple(sorted((str(k), str(v)) for k, v in criteria_types.items()))
    return (alts, cols, values, w, t, str(method))


def _current_signature():
    """بصمة المدخلات الحالية زي ما هي في الـsession state."""
    table = _table_from_editor()
    cols = [c for c in table.columns if c != "Alternative"]
    return _inputs_signature(
        table,
        _live_weights(cols),
        _live_types(cols),
        st.session_state.get("method", METHOD_OPTIONS[0]),
    )


def _best_label(out):
    """اسم الأفضل، ولو فيه تعادل في القمة نكتب الاتنين."""
    top = out.get("top_alternatives") or [out.get("best_alternative", "")]
    if len(top) > 1:
        return " & ".join(str(x) for x in top)
    return str(top[0])


def _on_add_criterion():
    """زر إضافة معيار: بيتنفذ قبل ما الصفحة تترسم، فالتعديلات اللي في الجدول بتفضل موجودة."""
    base_df = _table_from_editor()
    clean_name = (st.session_state.get("new_crit_name") or "").strip()
    existing = [str(c) for c in base_df.columns]
    if not clean_name:
        st.session_state.notice = ("warning", "Type a name for the new criterion first.")
        return
    if clean_name.lower() == "alternative":
        st.session_state.notice = ("warning", "'Alternative' is reserved for the company column. Please choose another name.")
        return
    if clean_name.lower() in [c.lower() for c in existing]:
        st.session_state.notice = ("warning", f"A criterion called '{clean_name}' already exists.")
        return
    crit_cols_now = [c for c in existing if c != "Alternative"]
    w_now = _live_weights(crit_cols_now)
    t_now = _live_types(crit_cols_now)
    base_df[clean_name] = 1.0
    w_now[clean_name] = 0.0
    t_now[clean_name] = st.session_state.get("new_crit_type", "benefit")
    st.session_state.df = base_df
    st.session_state.weights = w_now
    st.session_state.criteria_types = t_now
    st.session_state["new_crit_name"] = ""
    st.session_state.pop("data_editor_table", None)
    st.session_state.notice = ("info", f"Criterion '{clean_name}' added with weight 0.00. Set its weight so the total stays 1.00.")


def _on_remove_criterion():
    """زر حذف معيار: بيعيد توزيع الأوزان على المعايير الباقية عشان مجموعها يفضل 1.00."""
    current = [c for c in st.session_state.df.columns if c != "Alternative"]
    crit = st.session_state.get("crit_to_remove")
    if crit not in current:
        crit = current[0]
    if len(current) <= 2:
        st.session_state.notice = ("warning", "At least 2 criteria are required.")
        return
    base_df = _table_from_editor()
    keep = [c for c in current if c != crit]
    w_new, note = _renormalize(_live_weights(keep))
    t_now = _live_types(keep)
    st.session_state.df = base_df.drop(columns=[crit])
    st.session_state.weights = w_new
    st.session_state.criteria_types = t_now
    for c, w in w_new.items():
        st.session_state["w_" + c] = w
    st.session_state["crit_to_remove"] = keep[0]
    st.session_state.pop("data_editor_table", None)
    st.session_state.notice = ("info", f"Criterion '{crit}' removed. " + note)


def _on_reset():
    """زر الرجوع للافتراضي: بيمسح حالة الودجات كلها قبل ما الصفحة تترسم."""
    _reset_state()
    st.session_state.notice = ("info", "Everything is back to the default data.")


# ---------- الهيدر والثيم ----------

_LOGO_SVG = """
<svg width="38" height="30" viewBox="0 0 40 32" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <defs>
    <linearGradient id="dssLogoGrad" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#0d9488"/>
      <stop offset="55%" stop-color="#2fd4c4"/>
      <stop offset="100%" stop-color="#6ff2e3"/>
    </linearGradient>
  </defs>
  <rect x="1" y="19" width="9" height="12" rx="3.2" fill="url(#dssLogoGrad)"/>
  <rect x="14" y="12" width="9" height="19" rx="3.2" fill="url(#dssLogoGrad)"/>
  <rect x="27" y="2" width="9" height="29" rx="3.2" fill="url(#dssLogoGrad)"/>
</svg>
"""

_ICON_BUILDING = """
<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M6 22V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v18Z" />
  <path d="M6 12H4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2" />
  <path d="M18 9h2a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-2" />
  <path d="M10 6h4" />
  <path d="M10 10h4" />
  <path d="M10 14h4" />
  <path d="M10 18h4" />
</svg>
"""

_ICON_TARGET = """
<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="10" />
  <circle cx="12" cy="12" r="6" />
  <circle cx="12" cy="12" r="2" />
</svg>
"""

_ICON_DOC = """
<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z" />
  <path d="M14 2v4a2 2 0 0 0 2 2h4" />
  <path d="M10 9H8" />
  <path d="M16 13H8" />
  <path d="M16 17H8" />
</svg>
"""


def _goto_step(step):
    """التنقل بين الخطوات: أي خطوة في أي وقت، من غير أي ترتيب إجباري."""
    st.session_state.current_step = max(1, min(TOTAL_STEPS, int(step)))


@st.cache_data(show_spinner=False)
def _theme_parts():
    """يقسّم الـCSS: قواعد عامة + قواعد كل صفحة لوحدها.

    كل قاعدة مقيّدة بصفحة (body:has(.dss-sN-flag)) بتتحقن في صفحتها بس، وبنشيل
    البادئة لأن وجودها في الصفحة بقى مضمون بالتحقين نفسه. النتيجة على الشاشة
    مطابقة تمامًا، لكن المتصفح بيشتغل على عدد قواعد أقل في كل إعادة رسم.
    """
    css = _CSS_FILE.read_text(encoding="utf-8")
    # تقسيم على الأقواس من المستوى الأعلى بس، مع تجاهل الأقواس اللي جوه التعليقات
    parts, depth, start, i, in_comment = [], 0, 0, 0, False
    while i < len(css):
        if in_comment:
            if css.startswith("*/", i):
                in_comment = False
                i += 2
                continue
            i += 1
            continue
        if css.startswith("/*", i):
            in_comment = True
            i += 2
            continue
        ch = css[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                parts.append(css[start:i + 1])
                start = i + 1
        i += 1
    if start < len(css):
        parts.append(css[start:])
    def split_list(sel):
        """يقسّم قائمة المحدِّدات على الفواصل من المستوى الأعلى بس."""
        items, depth, cur = [], 0, ""
        for ch in sel:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "," and depth == 0:
                items.append(cur)
                cur = ""
            else:
                cur += ch
        if cur.strip():
            items.append(cur)
        return [x.strip() for x in items]

    out = []
    for part in parts:
        if "{" not in part:
            out.append((0, part))
            continue
        sel, body = part.split("{", 1)
        comment = ""
        while sel.lstrip().startswith("/*"):
            stripped = sel.lstrip()
            end = stripped.find("*/")
            if end == -1:
                break
            comment += stripped[:end + 2]
            sel = stripped[end + 2:]
        buckets = {0: [], 2: [], 3: [], 4: [], 5: []}
        for one in split_list(sel):
            flags = [n for n in (2, 3, 4, 5) if (".dss-s%d-flag" % n) in one]
            if len(flags) == 1:
                # نفس التخصيص بالظبط (body + كلاس) بمحدِّد دايما بيتحقق، عشان
                # ترتيب الأفضلية في الcascade ما يتغيّرش
                buckets[flags[0]].append(
                    one.replace("body:has(.dss-s%d-flag)" % flags[0], "body:not(.dss-nope)"))
            else:
                buckets[0].append(one)
        for page in (0, 2, 3, 4, 5):
            if not buckets[page]:
                continue
            text = (comment if page == 0 else "") + ", ".join(buckets[page]) + "{" + body
            out.append((page, text))
    return out


def _inject_theme():
    """يحقن قواعد الصفحة الحالية فقط، ويكتب علامة الوضع الحالي."""
    # الترتيب زي الملف الأصلي بالظبط: بنشيل قواعد الصفحات التانية بس
    step = int(st.session_state.get("current_step", 1))
    css = "".join(text for page, text in _theme_parts() if page in (0, step))
    try:
        wave = _WAVE_FILE.read_text(encoding="utf-8")
        wave_html = f'<div class="dss-wave" aria-hidden="true">{wave}</div>'
    except Exception:
        wave_html = ""
    st.markdown(f"<style>{css}</style>{wave_html}", unsafe_allow_html=True)
    # الوضع الداكن ثابت: مفيش زرار تبديل، فمفيش علامة لايت بتتحقن خالص
    st.markdown('<span class="dss-theme-flag dss-dark"></span>', unsafe_allow_html=True)


def _render_header():
    """شريط الهيدر: اللوجو واسم DSS والخط الفاصل والعنوان. مفيش أي كنترولز على اليمين."""
    col_brand = st.columns(1)[0]
    with col_brand:
        st.markdown(
            '<div class="dss-brand">'
            + _LOGO_SVG
            + '<span class="dss-brand-name">DSS</span>'
            + '<span class="dss-brand-divider"></span>'
            + '<span class="dss-brand-sub">Decision Support System</span>'
            + '<span class="dss-header-flag"></span>'
            + "</div>",
            unsafe_allow_html=True,
        )


def _render_stepper():
    """شريط الخمس خطوات: أزرار حقيقية بتنقلك لأي خطوة في أي وقت."""
    current = int(st.session_state.get("current_step", 1))
    row = st.columns(TOTAL_STEPS, gap="small")
    for i, col in enumerate(row, start=1):
        with col:
            st.button(
                str(i),
                key=f"step_btn_{i}",
                on_click=_goto_step,
                args=(i,),
                help=STEP_LABELS[i - 1],
                type="primary" if i == current else "secondary",
            )
            state = "is-active" if i == current else ("is-done" if i < current else "")
            st.markdown(
                f'<div class="dss-step-label {state}">{i}. {STEP_LABELS[i - 1]}</div>',
                unsafe_allow_html=True,
            )
            if i == TOTAL_STEPS:
                st.markdown('<span class="dss-stepper-flag"></span>', unsafe_allow_html=True)


def _on_method_change():
    """اختيار الطريقة: الراديو بيكتب في method_label، وإحنا بنحفظه في method."""
    label = st.session_state.get("method_label")
    st.session_state.method = METHOD_LABEL_TO_MODE.get(label, METHOD_OPTIONS[0])


def _request_run():
    """زر Run Analysis بيسجّل الطلب؛ الحساب نفسه بيحصل في جسم الخطوة قبل التنقل."""
    st.session_state.s4_run = True


def _step_footer(back=True, forward=None, forward_label="Continue", calc=False, run=False):
    """أزرار التنقل تحت كل خطوة: رجوع وتالي (تسهيلات مش شروط)."""
    cols = st.columns([1, 1, 1.2])
    with cols[0]:
        st.markdown('<span class="dss-footer-flag dss-arrow-back"></span>', unsafe_allow_html=True)
        if back:
            st.button("Back", key=f"back_{st.session_state.current_step}", on_click=_goto_step,
                      args=(st.session_state.current_step - 1,), use_container_width=True)
    with cols[2]:
        st.markdown('<span class="dss-arrow-fwd"></span>', unsafe_allow_html=True)
        if run:
            st.markdown('<span class="dss-run-flag"></span>', unsafe_allow_html=True)
            st.button(forward_label, key="s4_run_btn", on_click=_request_run,
                      use_container_width=True, type="primary")
        elif forward is not None:
            st.button(forward_label, key=f"next_{st.session_state.current_step}", on_click=_goto_step,
                      args=(forward,), use_container_width=True,
                      type="secondary" if calc else "primary")


def _notice_box():
    """رسالة قصيرة من آخر زر اتضغط (زي سبب رفض إضافة معيار أو إعادة توزيع الأوزان)."""
    notice = st.session_state.pop("notice", None)
    if notice:
        level, text = notice
        if level == "warning":
            st.warning(text)
        else:
            st.info(text)


# ---------- صورة الخطوة 1 ----------

def _render_hero_art():
    """صورة الخطوة 1: الـPNG الشفاف اللي متقطّع من تصميمه.

    لو الملف مش موجود أو بايظ، بنرجع لرسمة الـSVG القديمة بدل ما الصفحة تقف.
    """
    for path in (_ILLUSTRATION_FILE, _ILLUSTRATION_FALLBACK):
        try:
            if path.is_file() and path.stat().st_size > 0:
                st.image(str(path), **_IMAGE_FILL)
                return
        except Exception:
            continue
    st.markdown('<div class="dss-hero-art-missing"></div>', unsafe_allow_html=True)


# ---------- الخطوة 1: تعريف المشكلة ----------

def _render_step1():
    left, right = st.columns([1, 2.05], gap="large")
    with left:
        st.markdown('<span class="dss-hero-flag"></span>', unsafe_allow_html=True)
        _render_hero_art()
        st.markdown(
            '<div class="dss-hero-title">Make <span class="dss-accent-text">Better Decisions</span></div>'
            '<p class="dss-hero-sub">A systematic approach to evaluate alternatives and select the best option '
            "based on multiple criteria.</p>",
            unsafe_allow_html=True,
        )
    with right:
        with st.container(border=True):
            st.markdown('<span class="dss-card-flag"></span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dss-card-head">'
                '<div class="dss-card-icon">' + _ICON_DOC + "</div>"
                '<div class="dss-card-headtext">'
                '<h2 class="dss-card-title">Define Your <span class="dss-accent-text">Decision Problem</span></h2>'
                '<p class="dss-card-sub">Start by providing basic information about the decision you want to make. '
                "This will help structure the analysis and keep your results well-organized.</p>"
                "</div></div>",
                unsafe_allow_html=True,
            )
            st.markdown('<hr class="dss-rule"/>', unsafe_allow_html=True)

            st.markdown('<div class="dss-field-label">' + _ICON_BUILDING + "<span>Organization / Company Name</span></div>",
                        unsafe_allow_html=True)
            company_name = st.text_input(
                "Organization / Company Name",
                value=st.session_state.company_name,
                key="company_name_input",
                label_visibility="collapsed",
                placeholder="e.g., ABC Company, Ministry of Health, University, etc.",
            )

            st.markdown('<div class="dss-field-label">' + _ICON_TARGET + "<span>Decision Problem Description</span></div>",
                        unsafe_allow_html=True)
            problem_desc = st.text_area(
                "Decision Problem Description",
                value=st.session_state.problem_desc,
                height=86,
                key="problem_desc_input",
                label_visibility="collapsed",
                placeholder="Clearly describe the decision problem you want to solve.",
            )
            st.session_state.company_name = company_name
            st.session_state.problem_desc = problem_desc
            _step_footer(back=False, forward=2)


# ---------- الخطوة 2: البدائل والمعايير (مبنية على الموك-أب بتاع المستخدم) ----------

_ICON_LAYERS = """
<svg viewBox="0 0 24 24" width="44" height="44" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z" />
  <path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65" />
  <path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65" />
</svg>
"""

_ICON_SCALES = """
<svg viewBox="0 0 24 24" width="40" height="40" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z" />
  <path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z" />
  <path d="M7 21h10" />
  <path d="M12 3v18" />
  <path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2" />
</svg>
"""

_ICON_CLIPBOARD = """
<svg viewBox="0 0 24 24" width="40" height="40" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <rect width="8" height="4" x="8" y="2" rx="1" ry="1" />
  <path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2" />
  <path d="M12 11h4" />
  <path d="M12 16h4" />
  <path d="M8 11h.01" />
  <path d="M8 16h.01" />
</svg>
"""

_ICON_GRID = """
<svg viewBox="0 0 24 24" width="40" height="40" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M9 3H5a2 2 0 0 0-2 2v4m6-6h10a2 2 0 0 1 2 2v4M9 3v18m0 0h10a2 2 0 0 0 2-2V9M9 21H5a2 2 0 0 1-2-2V9m0 0h18" />
</svg>
"""

_ICON_USERS = """
<svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
  <circle cx="9" cy="7" r="4" />
  <path d="M22 21v-2a4 4 0 0 0-3-3.87" />
  <path d="M16 3.13a4 4 0 0 1 0 7.75" />
</svg>
"""

_ICON_CRIT = """
<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="10" />
  <circle cx="12" cy="12" r="1" />
</svg>
"""

# ---- per-criterion glyphs -------------------------------------------------
# One table: (lucide name, svg body copied verbatim from lucide-static v1.94.0, keywords).
# Checked top to bottom, first match wins, so a specific word can be put above a general one.
# A name that matches nothing gets the neutral circle-dot, never a guess.
_CRIT_ICON_TABLE = [
    ("banknote", '<rect width="20" height="12" x="2" y="6" rx="2" /><circle cx="12" cy="12" r="2" /><path d="M6 12h.01M18 12h.01" />', ["cost", "price", "fee", "budget", "expense", "spend", "tariff", "invoice", "capital", "cheap"]),
    ("clock", '<circle cx="12" cy="12" r="10" /><path d="M12 6v6l4 2" />', ["time", "delivery", "lead", "duration", "deadline", "schedule", "turnaround", "days", "hours", "eta", "fast", "quick", "delay"]),
    ("star", '<path d="M11.525 2.295a.53.53 0 0 1 .95 0l2.31 4.679a2.12 2.12 0 0 0 1.595 1.16l5.166.756a.53.53 0 0 1 .294.904l-3.736 3.638a2.12 2.12 0 0 0-.611 1.878l.882 5.14a.53.53 0 0 1-.771.56l-4.618-2.428a2.12 2.12 0 0 0-1.973 0L6.396 21.01a.53.53 0 0 1-.77-.56l.881-5.139a2.12 2.12 0 0 0-.611-1.879L2.16 9.795a.53.53 0 0 1 .294-.906l5.165-.755a2.12 2.12 0 0 0 1.597-1.16z" />', ["quality", "rating", "score", "grade", "satisfaction", "review", "excellence", "star"]),
    ("triangle-alert", '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3" /><path d="M12 9v4" /><path d="M12 17h.01" />', ["risk", "hazard", "danger", "threat", "uncertainty", "volatility", "exposure"]),
    ("map-pin", '<path d="M20 10c0 4.993-5.539 10.193-7.399 11.799a1 1 0 0 1-1.202 0C9.539 20.193 4 14.993 4 10a8 8 0 0 1 16 0" /><circle cx="12" cy="10" r="3" />', ["coverage", "location", "distance", "region", "area", "zone", "reach", "geography", "country", "city"]),
    ("weight", '<circle cx="12" cy="5" r="3" /><path d="M6.5 8a2 2 0 0 0-1.905 1.46L2.1 18.5A2 2 0 0 0 4 21h16a2 2 0 0 0 1.925-2.54L19.4 9.5A2 2 0 0 0 17.48 8Z" />', ["weight", "mass", "load", "kg", "kilo", "ton", "heavy"]),
    ("hash", '<line x1="4" x2="20" y1="9" y2="9" /><line x1="4" x2="20" y1="15" y2="15" /><line x1="10" x2="8" y1="3" y2="21" /><line x1="16" x2="14" y1="3" y2="21" />', ["quantity", "qty", "count", "units", "pieces", "volume", "capacity", "stock"]),
    ("gauge", '<path d="m12 14 4-4" /><path d="M3.34 19a10 10 0 1 1 17.32 0" />', ["performance", "efficiency", "throughput", "productivity", "output", "yield", "speed", "utilization"]),
    ("headset", '<path d="M3 11h3a2 2 0 0 1 2 2v3a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2zm0 0a9 9 0 1 1 18 0m0 0v5a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2z" /><path d="M21 16v2a4 4 0 0 1-4 4h-5" />', ["support", "service", "help", "assistance", "maintenance", "response", "after-sales", "care"]),
    ("shield-check", '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z" /><path d="m9 12 2 2 4-4" />', ["safety", "security", "protection", "secure", "reliability", "trust"]),
    ("file-check", '<path d="M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z" /><path d="M14 2v5a1 1 0 0 0 1 1h5" /><path d="m9 15 2 2 4-4" />', ["certificate", "certification", "compliance", "warranty", "contract", "license", "document", "doc", "audit"]),
    ("circle-dot", '<circle cx="12" cy="12" r="1" /><circle cx="12" cy="12" r="10" />', []),
]


def _crit_icon_body(name):
    """اختيار شكل المعيار من اسمه: أول تطابق يفوز، وإلا الدائرة المحايدة."""
    text = str(name or "").strip().lower()
    for _icon, body, words in _CRIT_ICON_TABLE:
        for word in words:
            if re.search(r"(?<![a-z])" + re.escape(word), text):
                return body
    return _CRIT_ICON_TABLE[-1][1]


def _crit_icon_svg(name):
    """أيقونة المعيار جوه التايل الملوّن؛ نفس المقاس والوزن لكل الصفحة."""
    return (
        '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        + _crit_icon_body(name) + "</svg>"
    )

# أوصاف المعايير: سطر واحد، وصف لما المعيار بيقيسه فعلاً، من غير كلام دعائي
_CRIT_DESC_DEFAULTS = {
    "cost": "Total cost per option.",
    "delivery time": "Days from order to delivery.",
    "service quality": "Service quality score.",
    "risk level": "Risk score; higher is riskier.",
    "coverage & tracking": "Coverage and tracking score.",
}


def _crit_desc(name):
    """وصف المعيار: اللي المستخدم كتبه، وإلا وصف افتراضي قصير."""
    stored = st.session_state.get("crit_desc") or {}
    if name in stored:
        return stored[name]
    key = str(name).strip().lower()
    for needle, text in _CRIT_DESC_DEFAULTS.items():
        if needle in key:
            return text
    return "Value entered for each alternative."


def _set_crit_desc(name, text):
    stored = dict(st.session_state.get("crit_desc") or {})
    stored[name] = text
    st.session_state.crit_desc = stored


def _clear_alt_inputs():
    """بيمسح خانات أسماء البدائل، عشان الأسماء ما تتلخبطش بعد إضافة أو حذف صف."""


def _toggle_add_alt():
    st.session_state.show_add_alt = not bool(st.session_state.get("show_add_alt", False))


def _toggle_add_crit():
    st.session_state.show_add_crit = not bool(st.session_state.get("show_add_crit", False))


def _on_add_alternative():
    """زر إضافة بديل: بيضيف صف جديد بقيم صفر، وبيفضل باقي الجدول زي ما هو."""
    name = (st.session_state.get("new_alt_name") or "").strip()
    df = st.session_state.df.copy()
    existing = [str(a) for a in df["Alternative"]]
    if not name:
        st.session_state.notice = ("warning", "Type a name for the new alternative first.")
        return
    if name.lower() in [a.lower() for a in existing]:
        st.session_state.notice = ("warning", f"An alternative called '{name}' already exists.")
        return
    row = {c: 0.0 for c in df.columns if c != "Alternative"}
    row["Alternative"] = name
    df = pd.concat([df, pd.DataFrame([row])[list(df.columns)]], ignore_index=True)
    st.session_state.df = df
    st.session_state["new_alt_name"] = ""
    st.session_state.show_add_alt = False
    _clear_alt_inputs()
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)
    st.session_state.notice = ("info", f"Alternative '{name}' added. Fill in its values in the table below.")


def _on_delete_alternative(name):
    """زر حذف بديل: بيشيل الصف، ولو فاضل بديل واحد بس بنرفض."""
    df = st.session_state.df.copy()
    names = [str(a) for a in df["Alternative"]]
    if len(names) <= 1:
        st.session_state.notice = ("warning", "At least one alternative is required.")
        return
    if name not in names:
        return
    st.session_state.df = df[df["Alternative"].astype(str) != name].reset_index(drop=True)
    _clear_alt_inputs()
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)
    st.session_state.notice = ("info", f"Alternative '{name}' removed.")


def _on_rename_alt(idx):
    """إعادة تسمية بديل من خانته في القائمة."""
    key = f"alt_name_{idx}"
    new = (st.session_state.get(key) or "").strip()
    df = st.session_state.df.copy()
    if idx >= len(df):
        return
    old = str(df.iat[idx, df.columns.get_loc("Alternative")])
    if not new:
        st.session_state[key] = old
        st.session_state.notice = ("warning", "An alternative name cannot be empty.")
        return
    if new == old:
        return
    if new.lower() in [str(a).lower() for a in df["Alternative"] if str(a) != old]:
        st.session_state[key] = old
        st.session_state.notice = ("warning", f"An alternative called '{new}' already exists.")
        return
    df.iat[idx, df.columns.get_loc("Alternative")] = new
    st.session_state.df = df
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)


def _on_delete_criterion(name):
    """حذف معيار: نفس منطق الزرار القديم، بس بالاسم مباشرة من صف القائمة."""
    current = [c for c in st.session_state.df.columns if c != "Alternative"]
    if name not in current:
        return
    if len(current) <= 2:
        st.session_state.notice = ("warning", "At least 2 criteria are required.")
        return
    keep = [c for c in current if c != name]
    w_new, note = _renormalize(_live_weights(keep))
    t_now = _live_types(keep)
    st.session_state.df = st.session_state.df.drop(columns=[name])
    st.session_state.weights = w_new
    st.session_state.criteria_types = t_now
    for c, w in w_new.items():
        st.session_state["w_" + c] = w
    stored = dict(st.session_state.get("crit_desc") or {})
    stored.pop(name, None)
    st.session_state.crit_desc = stored
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)
    st.session_state.notice = ("info", f"Criterion '{name}' removed. " + note)


def _on_add_criterion_s2():
    """إضافة معيار من زر + Add Criterion، مع وصفه ونوعه."""
    base_df = st.session_state.df.copy()
    clean_name = (st.session_state.get("new_crit_name") or "").strip()
    existing = [str(c) for c in base_df.columns]
    if not clean_name:
        st.session_state.notice = ("warning", "Type a name for the new criterion first.")
        return
    if clean_name.lower() == "alternative":
        st.session_state.notice = ("warning", "'Alternative' is reserved for the company column. Please choose another name.")
        return
    if clean_name.lower() in [c.lower() for c in existing]:
        st.session_state.notice = ("warning", f"A criterion called '{clean_name}' already exists.")
        return
    crit_cols_now = [c for c in existing if c != "Alternative"]
    w_now = _live_weights(crit_cols_now)
    t_now = _live_types(crit_cols_now)
    base_df[clean_name] = 1.0
    w_now[clean_name] = 0.0
    t_now[clean_name] = st.session_state.get("new_crit_type", "benefit")
    st.session_state.df = base_df
    st.session_state.weights = w_now
    st.session_state.criteria_types = t_now
    _set_crit_desc(clean_name, (st.session_state.get("new_crit_desc") or "").strip() or _crit_desc(clean_name))
    st.session_state["new_crit_name"] = ""
    st.session_state["new_crit_desc"] = ""
    st.session_state.show_add_crit = False
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)
    st.session_state.notice = ("info", f"Criterion '{clean_name}' added with weight 0.00. Set its weight so the total stays 1.00.")


def _start_edit_crit(name):
    st.session_state.edit_crit = name


def _cancel_edit_crit():
    st.session_state.edit_crit = None


def _on_save_crit_edit(old):
    """حفظ تعديل معيار: الاسم والنوع والوصف."""
    new_name = (st.session_state.get("edit_crit_name") or "").strip()
    new_type = st.session_state.get("edit_crit_type", _live_types([old]).get(old, "cost"))
    new_desc = (st.session_state.get("edit_crit_desc") or "").strip()
    df = st.session_state.df.copy()
    cols = [str(c) for c in df.columns]
    if not new_name:
        st.session_state.notice = ("warning", "A criterion name cannot be empty.")
        return
    if new_name.lower() == "alternative":
        st.session_state.notice = ("warning", "'Alternative' is reserved for the company column. Please choose another name.")
        return
    if new_name != old and new_name.lower() in [c.lower() for c in cols if c != old]:
        st.session_state.notice = ("warning", f"A criterion called '{new_name}' already exists.")
        return
    w_now = _live_weights([c for c in cols if c != "Alternative"])
    t_now = _live_types([c for c in cols if c != "Alternative"])
    if new_name != old:
        df = df.rename(columns={old: new_name})
        if old in w_now:
            w_now[new_name] = w_now.pop(old)
        if old in t_now:
            t_now[new_name] = t_now.pop(old)
        stored = dict(st.session_state.get("crit_desc") or {})
        if old in stored:
            stored[new_name] = stored.pop(old)
        st.session_state.crit_desc = stored
        for prefix in ("w_", "t_"):
            st.session_state.pop(prefix + old, None)
        st.session_state["w_" + new_name] = float(w_now.get(new_name, 0.0))
    t_now[new_name] = new_type
    st.session_state.df = df
    st.session_state.weights = w_now
    st.session_state.criteria_types = t_now
    st.session_state["t_" + new_name] = new_type
    _set_crit_desc(new_name, new_desc or _crit_desc(new_name))
    st.session_state.edit_crit = None
    st.session_state.pop("data_editor_table", None)
    st.session_state.pop("edited_df", None)
    st.session_state.notice = ("info", f"Criterion '{new_name}' updated.")


def _s2_card_head(icon, title, subtitle=None):
    """عنوان الكارت وأيقونته على خط واحد، والوصف تحته في نفس البلوك (مفيش تراكب)."""
    sub = ('<p class="dss-s2-sub">' + subtitle + "</p>") if subtitle else ""
    return ('<div class="dss-s2-head"><span class="dss-s2-icon">' + icon + "</span>"
            '<div class="dss-s2-title">' + title + "</div></div>" + sub)


def _short_label(name):
    """اسم العمود في الجدول من غير الوحدة بين قوسين (زي الموك أب)."""
    import re as _re
    s = _re.sub(r"\s*\([^)]*\)\s*$", "", str(name)).strip()
    return s or str(name)


def _chip(kind):
    """شيب النوع: Cost بالتيل، وBenefit بالأزرق."""
    kind = "cost" if str(kind).lower() == "cost" else "benefit"
    return f'<span class="dss-chip dss-chip-{kind}">{kind.capitalize()}</span>'


def _render_step2():
    # بلوك عنوان الصفحة
    st.markdown(
        '<span class="dss-s2-flag"></span>'
        '<div class="dss-pagehead">'
        '<div class="dss-pagehead-icon">' + _ICON_LAYERS + "</div>"
        '<div><div class="dss-pagehead-title">Alternatives &amp; <span class="dss-accent-text">Criteria</span></div>'
        '<p class="dss-pagehead-sub">Define your alternatives and criteria, then enter the decision data.</p></div>'
        "</div>"
        '<hr class="dss-pagehead-rule"/>',
        unsafe_allow_html=True,
    )
    _notice_box()

    alts = [str(a) for a in st.session_state.df["Alternative"].tolist()]
    crit_cols = [c for c in st.session_state.df.columns if c != "Alternative"]
    types_now = _live_types(crit_cols)

    left, right = st.columns([500, 702], gap="large")

    # ---------- كارت البدائل ----------
    with left:
        with st.container(border=True):
            st.markdown('<span class="dss-card-flag"></span>', unsafe_allow_html=True)
            hc1, hc2 = st.columns([5.0, 1.7], vertical_alignment="center")
            with hc1:
                st.markdown(_s2_card_head(_ICON_SCALES, "Alternatives"), unsafe_allow_html=True)
            with hc2:
                st.markdown('<span class="dss-ibtn-add"></span>', unsafe_allow_html=True)
                st.button("Add Alternative", key="add_alt_btn", on_click=_toggle_add_alt)
            st.markdown('<p class="dss-s2-sub dss-s2-sub-line">Add or manage the alternatives you want to compare.</p>',
                        unsafe_allow_html=True)
            if st.session_state.get("show_add_alt"):
                ac1, ac2 = st.columns([3.1, 1.1], vertical_alignment="bottom")
                with ac1:
                    st.text_input("New alternative name", key="new_alt_name",
                                  label_visibility="collapsed", placeholder="Alternative name")
                with ac2:
                    st.button("Add", key="add_alt_ok", type="primary", on_click=_on_add_alternative)
            for i, alt in enumerate(alts):
                rc1, rc2, rc3 = st.columns([0.9, 6.1, 0.9], gap="small", vertical_alignment="center")
                with rc1:
                    st.markdown('<span class="dss-alt-row"></span><span class="dss-alt-row-icon">'
                                + _ICON_USERS + "</span>", unsafe_allow_html=True)
                with rc2:
                    st.text_input(f"Alternative {i + 1}", value=alt, key=f"alt_name_{i}",
                                  label_visibility="collapsed", on_change=_on_rename_alt, args=(i,))
                with rc3:
                    st.markdown('<span class="dss-ibtn-del"></span>', unsafe_allow_html=True)
                    st.button("\u200b", key=f"del_alt_{i}", on_click=_on_delete_alternative,
                              args=(alt,), help=f"Delete {alt}")

    # ---------- كارت المعايير ----------
    with right:
        with st.container(border=True):
            st.markdown('<span class="dss-card-flag"></span>', unsafe_allow_html=True)
            hc1, hc2 = st.columns([5.0, 1.7], vertical_alignment="center")
            with hc1:
                st.markdown(_s2_card_head(_ICON_CLIPBOARD, "Criteria"), unsafe_allow_html=True)
            with hc2:
                st.markdown('<span class="dss-ibtn-add"></span>', unsafe_allow_html=True)
                st.button("Add Criterion", key="add_crit_btn", on_click=_toggle_add_crit)
            st.markdown('<p class="dss-s2-sub dss-s2-sub-line">Add or manage the criteria for your decision.</p>',
                        unsafe_allow_html=True)
            if st.session_state.get("show_add_crit"):
                nc1, nc2 = st.columns([2.6, 1], vertical_alignment="bottom")
                with nc1:
                    st.text_input("New criterion name", key="new_crit_name",
                                  label_visibility="collapsed", placeholder="Criterion name")
                with nc2:
                    st.selectbox("New criterion type", ["cost", "benefit"], key="new_crit_type",
                                 label_visibility="collapsed")
                nd1, nd2 = st.columns([3.6, 1], vertical_alignment="bottom")
                with nd1:
                    st.text_input("New criterion description", key="new_crit_desc",
                                  label_visibility="collapsed", placeholder="One line: what it measures")
                with nd2:
                    st.button("Add", key="add_crit_ok", type="primary", on_click=_on_add_criterion_s2)
            hd1, hd2, hd3, hd4, hd5 = st.columns([2.75, 0.85, 2.5, 0.3, 0.3], gap="small")
            with hd1:
                st.markdown('<div class="dss-crit-head">Criterion Name</div>', unsafe_allow_html=True)
            with hd2:
                st.markdown('<div class="dss-crit-head">Type</div>', unsafe_allow_html=True)
            with hd3:
                st.markdown('<div class="dss-crit-head">Description</div>', unsafe_allow_html=True)
            for name in crit_cols:
                r1, r2, r3, r4, r5 = st.columns([2.75, 0.85, 2.5, 0.3, 0.3], gap="small",
                                                vertical_alignment="center")
                with r1:
                    tile = "dss-crit-tile-cost" if str(types_now.get(name, "cost")).lower() == "cost" else "dss-crit-tile-benefit"
                    st.markdown('<span class="dss-crit-row"></span><span class="dss-crit-name">'
                                '<span class="dss-crit-tile ' + tile + '">' + _crit_icon_svg(name) + "</span>"
                                "<span>" + str(name) + "</span></span>",
                                unsafe_allow_html=True)
                with r2:
                    st.markdown(_chip(types_now.get(name, "cost")), unsafe_allow_html=True)
                with r3:
                    st.markdown('<div class="dss-crit-desc">' + _crit_desc(name) + "</div>",
                                unsafe_allow_html=True)
                with r4:
                    st.markdown('<span class="dss-ibtn-edit"></span>', unsafe_allow_html=True)
                    st.button("\u200b", key=f"edit_crit_{name}", on_click=_start_edit_crit,
                              args=(name,), help=f"Edit {name}")
                with r5:
                    st.markdown('<span class="dss-ibtn-del"></span>', unsafe_allow_html=True)
                    st.button("\u200b", key=f"del_crit_{name}", on_click=_on_delete_criterion,
                              args=(name,), help=f"Delete {name}")
            if st.session_state.get("edit_crit"):
                target = st.session_state.edit_crit
                st.markdown('<hr class="dss-rule"/>', unsafe_allow_html=True)
                st.markdown(f'<div class="dss-edit-head">Edit criterion</div>', unsafe_allow_html=True)
                with st.form("crit_edit_form", clear_on_submit=False):
                    fc1, fc2 = st.columns([2.6, 1], vertical_alignment="bottom")
                    with fc1:
                        st.text_input("Criterion name", value=str(target), key="edit_crit_name")
                    with fc2:
                        st.selectbox("Type", ["cost", "benefit"], key="edit_crit_type",
                                     index=0 if str(types_now.get(target, "cost")).lower() == "cost" else 1)
                    st.text_input("Description", value=_crit_desc(target), key="edit_crit_desc")
                    fs1, fs2 = st.columns([1, 1])
                    with fs1:
                        st.form_submit_button("Save changes", type="primary", on_click=_on_save_crit_edit,
                                              args=(target,), use_container_width=True)
                    with fs2:
                        st.form_submit_button("Cancel", on_click=_cancel_edit_crit, use_container_width=True)

    # ---------- كارت بيانات القرار ----------
    with st.container(border=True):
        st.markdown('<span class="dss-card-flag"></span>', unsafe_allow_html=True)
        dc1, dc2 = st.columns([5.4, 1.3], vertical_alignment="center")
        with dc1:
            st.markdown(_s2_card_head(_ICON_GRID, "Decision Data",
                                      "Enter the values for each alternative based on the criteria."),
                        unsafe_allow_html=True)
        with dc2:
            st.markdown('<span class="dss-ibtn-reset"></span>', unsafe_allow_html=True)
            st.button("Reset Table", key="reset_table", on_click=_on_reset)
        # الجدول: HTML حقيقي بمُدخلات أصلية بدل كانفس st.data_editor
        df_now = st.session_state.df
        ratios = [1.18] + [1.0] * len(crit_cols)
        hcols = st.columns(ratios, gap="small", vertical_alignment="center")
        with hcols[0]:
            st.markdown('<span class="dss-thead"></span>'
                        '<div class="dss-th dss-th-left">Alternative</div>', unsafe_allow_html=True)
        for jj, name in enumerate(crit_cols):
            better = "\u2193" if str(types_now.get(name, "cost")).lower() == "cost" else "\u2191"
            with hcols[jj + 1]:
                short = _short_label(name)
                st.markdown(f'<div class="dss-th">{short} <span class="dss-th-arrow">{better}</span></div>',
                            unsafe_allow_html=True)
        for i, alt in enumerate(alts):
            rcols = st.columns(ratios, gap="small", vertical_alignment="center")
            with rcols[0]:
                st.markdown('<span class="dss-trow"></span>'
                            f'<div class="dss-td-name">{alt}</div>', unsafe_allow_html=True)
            for jj, name in enumerate(crit_cols):
                with rcols[jj + 1]:
                    st.number_input(name, value=float(df_now.iloc[i][name]), key=_cell_key(i, name),
                                    label_visibility="collapsed", step=1.0, format="%g")
        tbl = df_now.copy()
        for i, alt in enumerate(alts):
            for name in crit_cols:
                v = st.session_state.get(_cell_key(i, name))
                if v is not None:
                    tbl.at[i, name] = float(v)
        st.session_state["edited_df"] = tbl

    # ---------- فوتر الصفحة ----------
    f1, f2, f3 = st.columns([1, 1, 1])
    with f1:
        st.markdown('<span class="dss-s2-footer dss-arrow-back"></span>', unsafe_allow_html=True)
        st.button("Back", key="back_2", on_click=_goto_step, args=(1,))
    with f3:
        st.markdown('<span class="dss-s2-footer-right dss-arrow-fwd"></span>', unsafe_allow_html=True)
        st.button("Continue", key="next_2", on_click=_goto_step, args=(3,), type="primary")


# ---------- الخطوة 3: أوزان المعايير ----------

_ICON_SLIDERS = """
<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M10 5H3" /><path d="M12 19H3" /><path d="M14 3v4" /><path d="M16 17v4" />
  <path d="M21 12h-9" /><path d="M21 19h-5" /><path d="M21 5h-7" /><path d="M8 10v4" /><path d="M8 12H3" />
</svg>
"""

_ICON_INFO = """
<svg viewBox="0 0 24 24" width="20" height="20" fill="none" aria-hidden="true">
  <defs>
    <mask id="dss-i-mask">
      <rect width="24" height="24" fill="black" />
      <circle cx="12" cy="12" r="11" fill="white" />
      <rect x="10.5" y="10.3" width="3" height="7.4" rx="1.5" fill="black" />
      <circle cx="12" cy="7.2" r="1.7" fill="black" />
    </mask>
  </defs>
  <rect width="24" height="24" fill="currentColor" mask="url(#dss-i-mask)" />
</svg>
"""

_ICON_BULB = """
<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor"
     stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5" />
  <path d="M9 18h6" stroke-width="3.4" /><path d="M10 21.6h4" stroke-width="3.4" />
</svg>
"""

_ICON_CHECK = """
<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="10" /><path d="m16 9-5.5 5.5L8 12" />
</svg>
"""


def _render_step3():
    """الخطوة 3 على موك-أب المستخدم: رسمة شمال، وكارت فيه جدول أوزان + شريط المجموع + شريط النصيحة."""
    table = _table_from_editor()
    criteria_cols = [c for c in table.columns if c != "Alternative"]

    left, right = st.columns([1, 2.445], gap="medium")
    with left:
        st.markdown('<span class="dss-s3-flag"></span>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<span class="dss-s3-panel"></span>', unsafe_allow_html=True)
            _render_hero_art()
            st.markdown(
                '<div class="dss-hero-title">Set Criteria <span class="dss-accent-text">Weights</span></div>'
                '<p class="dss-hero-sub">Assign importance weights to each criterion based on its relative significance.</p>',
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            st.markdown('<span class="dss-s3-card dss-card-flag"></span>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dss-card-head dss-s3-head">'
                '<div class="dss-s3-headicon">' + _ICON_SLIDERS + "</div>"
                '<div class="dss-card-headtext">'
                '<div class="dss-card-title">Criteria <span class="dss-accent-text">Weights</span></div>'
                '<p class="dss-card-sub">Specify the importance weight for each criterion. '
                "The weights must sum up to 100%.</p></div></div>",
                unsafe_allow_html=True,
            )

            weights = {}
            criteria_types = {}
            W = [235, 90, 140, 213]
            heads = st.columns(W, gap="small")
            for col, label in zip(heads, ["Criterion", "Type", "Weight (0-1)", "Description"]):
                with col:
                    st.markdown(f'<div class="dss-s3-th">{label}</div>', unsafe_allow_html=True)

            descs = dict(st.session_state.get("crit_desc") or {})
            for name in criteria_cols:
                c1, c2, c3, c4 = st.columns(W, gap="small", vertical_alignment="center")
                with c1:
                    st.markdown(
                        '<div class="dss-s3-crit"><span class="dss-s3-glyph">' + _crit_icon_svg(name) + "</span>"
                        "<span>" + str(name) + "</span></div>",
                        unsafe_allow_html=True,
                    )
                with c2:
                    default_t = st.session_state.criteria_types.get(name, "cost")
                    criteria_types[name] = st.selectbox(
                        "Type",
                        options=["cost", "benefit"],
                        index=0 if default_t == "cost" else 1,
                        format_func=lambda x: "Cost" if x == "cost" else "Benefit",
                        key=f"t3_{name}",
                        label_visibility="collapsed",
                    )
                with c3:
                    weights[name] = st.number_input(
                        "Weight",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(st.session_state.weights.get(name, 0.0)),
                        step=0.05,
                        format="%.2f",
                        key=f"w3_{name}",
                        label_visibility="collapsed",
                    )
                with c4:
                    typed = st.text_input(
                        "Description",
                        value=descs.get(name, ""),
                        key=f"d3_{name}",
                        label_visibility="collapsed",
                        placeholder="Optional note",
                    )
                    if typed.strip():
                        descs[name] = typed.strip()

            st.session_state["crit_desc"] = descs
            st.session_state.weights = dict(weights)
            st.session_state.criteria_types = dict(criteria_types)

            total_w = sum(weights.values())
            ok = abs(total_w - 1.0) <= 0.001
            st.markdown(
                '<div class="dss-s3-total' + ("" if ok else " is-off") + '">'
                '<span class="dss-s3-totalicon">' + _ICON_INFO + "</span>"
                '<span class="dss-s3-totaltext">Total Weight: <b>' + f"{total_w * 100:.0f}%" + "</b></span>"
                '<span class="dss-s3-totalcheck">' + (_ICON_CHECK if ok else "") + "</span></div>",
                unsafe_allow_html=True,
            )
            zero_w = [str(c) for c, w in weights.items() if abs(float(w)) < 1e-9]
            if zero_w:
                st.markdown(
                    '<p class="dss-card-sub">' + ", ".join(zero_w)
                    + (" has" if len(zero_w) == 1 else " have")
                    + " weight 0.00, so " + ("it does" if len(zero_w) == 1 else "they do")
                    + " not affect the scores.</p>",
                    unsafe_allow_html=True,
                )
            st.markdown('<div class="dss-s3-gap"></div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="dss-s3-tip"><span class="dss-s3-tipicon">' + _ICON_BULB + "</span>"
                '<div><div class="dss-s3-tiptitle">Tip</div>'
                '<div class="dss-s3-tiptext">Make sure the weights add up to 100% for a balanced analysis.</div>'
                "</div></div>",
                unsafe_allow_html=True,
            )

    _step_footer(forward=4)


# ---------- الخطوة 4: تطبيق الطرق ----------

def _plotly_template():
    """قالب الرسم البياني حسب الوضع الحالي (دارك/لايت)."""
    return "plotly_dark" if st.session_state.dark_mode else "plotly_white"


def _style_fig(fig):
    """يضبط ألوان الرسم البياني صراحةً حسب الوضع الحالي، فتتبدّل مع زر الثيم."""
    if st.session_state.dark_mode:
        # matches the card the chart sits in, so no darker rectangle shows around the plot
        paper, plot, font = "#0C1A29", "#122338", "#F4F7FB"
        grid = "rgba(41, 68, 92, 0.55)"
    else:
        paper, plot, font = "#FFFFFF", "#F6FAFD", "#0B1A29"
        grid = "rgba(211, 224, 234, 0.95)"
    axis = dict(
        gridcolor=grid,
        linecolor=grid,
        zerolinecolor=grid,
        tickfont=dict(color=font),
        title_font=dict(color=font),
    )
    fig.update_layout(
        paper_bgcolor=paper,
        plot_bgcolor=plot,
        # the figure must know the app font, otherwise Plotly measures its text with
        # the fallback metrics while the CSS renders Poppins, and the legend box comes
        # out too narrow for its own labels
        font=dict(color=font, family="Poppins, Outfit, 'Segoe UI', system-ui, sans-serif"),
        title_font=dict(color=font),
        xaxis=axis,
        yaxis=axis,
        legend=dict(font=dict(color=font), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_coloraxes(colorbar=dict(tickfont=dict(color=font), title=dict(font=dict(color=font))))
    return fig


def _render_step4():
    """الخطوة 4 على موك-أب المستخدم: بانل شمال (رسمة + عنوان)، وكارت يمين فيه 3 صفوف اختيار + صف خيارات متقدمة."""
    table = _table_from_editor()
    criteria_cols = [c for c in table.columns if c != "Alternative"]
    weights = _live_weights(criteria_cols)
    criteria_types = _live_types(criteria_cols)

    current_mode = st.session_state.get("method", METHOD_OPTIONS[0])
    current_label = METHOD_MODE_TO_LABEL.get(current_mode, METHOD_LABELS[2])

    left, right = st.columns([392, 838], gap="small")
    with left:
        st.markdown('<span class="dss-s4-flag"></span>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<span class="dss-s4-panel"></span>', unsafe_allow_html=True)
            if _ILLUSTRATION_STEP4.is_file():
                st.image(str(_ILLUSTRATION_STEP4), **_IMAGE_FILL)
            st.markdown(
                '<div class="dss-hero-title dss-s4-title">Choose Your '
                '<span class="dss-accent-text">Analysis</span> Method</div>'
                '<p class="dss-hero-sub dss-s4-sub">Select the analysis method you want to use '
                "for evaluating the alternatives.</p>",
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            st.markdown('<span class="dss-s4-card dss-card-flag"></span>', unsafe_allow_html=True)
            # الاختيار بيتخزن في مفتاح عادي (method) من الـon_change، والراديو
            # بيترسم على نفس الاختيار ده كل مرة. من غير كده الودجت بتفقد قيمتها
            # لما نروح لصفحة 5 ونرجع، وترجع لأول خيار لوحدها.
            st.radio(
                "Select Method:",
                options=METHOD_LABELS,
                index=METHOD_LABELS.index(current_label),
                key="method_label",
                label_visibility="collapsed",
                on_change=_on_method_change,
            )
            selected_mode = st.session_state.get("method", METHOD_OPTIONS[0])

    if st.session_state.pop("s4_run", False):
        signature = _inputs_signature(table, weights, criteria_types, selected_mode)
        already_current = (
            st.session_state.get("results") is not None
            and st.session_state.get("results_sig") == signature
        )
        if already_current:
            # نفس المدخلات بالظبط: النتائج بتفضل زي ما هي، مش بنعيد الحساب
            st.session_state.results_cleared = False
            _goto_step(5)
            st.rerun()
        else:
            is_valid, error_list = validate_inputs(
                table, weights, criteria_types, check_topsis=(selected_mode != "Decision Matrix Only")
            )
            if not is_valid:
                st.session_state.pop("results", None)
                st.session_state.pop("results_sig", None)
                st.session_state.results_cleared = False
                for err in error_list:
                    st.error(err)
            else:
                dm_out = calculate_decision_matrix(table, weights, criteria_types)
                tp_out = calculate_topsis(table, weights, criteria_types)
                comp_out = compare_methods(dm_out, tp_out)
                st.session_state.results = {"dm": dm_out, "tp": tp_out, "comp": comp_out,
                                            "mode": selected_mode}
                st.session_state.results_sig = signature
                st.session_state.results_cleared = False
                _goto_step(5)
                st.rerun()

    _step_footer(forward=5, forward_label="Run Analysis", run=True)


# ---------- الخطوة 5: النتائج والتوصية ----------

_ILLUSTRATION_TROPHY = Path(__file__).parent / "assets" / "illustration_trophy.png"


def _p5_colors():
    """لون لكل طريقة، من نفس بالِت التطبيق، بيتغيّر مع الثيم. ثابت على الصفحة كلها."""
    if st.session_state.dark_mode:
        return "#22C7D9", "#8B5CF6"
    return "#1596A6", "#6D3FE0"


_ICON_SHIELD = """
<svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor"
     stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 22s8-3.6 8-10V5l-8-3-8 3v7c0 6.4 8 10 8 10Z" />
  <path d="m9 12 2 2 4-4" />
</svg>
"""

_ICON_TREND = """
<svg viewBox="0 0 24 24" width="30" height="30" fill="none" stroke="currentColor"
     stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M3 17l6-6 4 4 7-7" />
  <path d="M14 8h6v6" />
</svg>
"""

_ICON_WARN = """
<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="10" /><path d="M12 8v5" /><path d="M12 16.5h.01" />
</svg>
"""

# القاعدة اللي الشارة بتتحسب بيها، وبتتطبع تحت الرقم زي ما هي
_P5_PLOT_CONFIG = {"displayModeBar": False}

_P5_BADGE_RULE = ("Rule: gap 0.05 or more = Decisive, 0.02 to 0.05 = Moderate, "
                  "under 0.02 = Close.")


def _p5_badge(gap):
    """الشارة والصنف محسوبين من الفرق نفسه، فأي بيانات جديدة بتعيد تصنيف نفسها."""
    if gap >= 0.05:
        return "Decisive", "is-strong"
    if gap >= 0.02:
        return "Moderate", "is-mid"
    return "Close", "is-close"


def _p5_gap(order, score_col):
    """فرق المركز الأول عن التاني في نفس الطريقة، 4 أرقام."""
    scores = order[score_col].astype(float).tolist()
    return round(scores[0] - scores[1], 4), scores[0], scores[1]


def _p5_decision(dm_df, tp_df, comp_df, mode):
    """كل حاجة على الصفحة بتتحسب هنا: التوصية، سببها، الطريقة الحاكمة، الفرق، الشارة، والجملة."""
    dm_order = dm_df.sort_values("DM_Rank", kind="mergesort")
    tp_order = tp_df.sort_values("TOPSIS_Rank", kind="mergesort")

    if mode == "Both Methods + Comparison":
        d = comp_df.copy()
        d["Combined"] = d["DM_Rank"].astype(int) + d["TOPSIS_Rank"].astype(int)
        d = d.sort_values(["Combined", "TOPSIS_Rank", "DM_Rank"], kind="mergesort")
        win = d.iloc[0]
        name = str(win["Alternative"])
        dm_rank, tp_rank = int(win["DM_Rank"]), int(win["TOPSIS_Rank"])
        why = (f"{name} has the best combined rank: {dm_rank} in the Decision Matrix "
               f"and {tp_rank} in TOPSIS.")
        badge_text = "Final Recommendation"
        # الطريقة الحاكمة: اللي التوصية طلعت فيها الأولى. لو الأولى في الاتنين،
        # TOPSIS هي الحاكمة لأن ترتيبها هو اللي بيفصل في التعادل.
        deciding = "dm" if (dm_rank == 1 and tp_rank != 1) else "tp"
        agree = bool(comp_df.attrs.get("agreement", True)) if hasattr(comp_df, "attrs") else True
    elif mode == "Decision Matrix Only":
        win = dm_order.iloc[0]
        name = str(win["Alternative"])
        why = f"{name} ranks first in the Decision Matrix on this analysis."
        badge_text = "Decision Matrix Recommendation"
        deciding = "dm"
        agree = None
    else:
        win = tp_order.iloc[0]
        name = str(win["Alternative"])
        why = f"{name} ranks first in TOPSIS on this analysis."
        badge_text = "TOPSIS Recommendation"
        deciding = "tp"
        agree = None

    if deciding == "dm":
        order, score_col = dm_order, "DM_Score"
        score_label, method_name = "Decision Matrix Score", "Decision Matrix"
    else:
        order, score_col = tp_order, "TOPSIS_Score"
        score_label, method_name = "TOPSIS Score", "TOPSIS"

    gap, first, second = _p5_gap(order, score_col)
    badge, badge_cls = _p5_badge(gap)
    score = float(win[score_col])

    # جملة الاتفاق/الاختلاف (بتتحط تحت الكارت) وجملة الفرقين (بتتحط في خانة Key Insight)
    if mode == "Both Methods + Comparison":
        dm_top = str(dm_order.iloc[0]["Alternative"])
        tp_top = str(tp_order.iloc[0]["Alternative"])
        if dm_top == tp_top:
            agree_sentence = (f"Both methods put {dm_top} first, so the combined rank "
                              f"agrees with the two rankings.")
        else:
            agree_sentence = (f"The two methods disagree: {dm_top} tops the Decision Matrix "
                              f"while {tp_top} tops TOPSIS, so the combined rank decides.")
        dm_gap, _, _ = _p5_gap(dm_order, "DM_Score")
        tp_gap, _, _ = _p5_gap(tp_order, "TOPSIS_Score")
        insight = (f"The Decision Matrix separates its top two by {dm_gap:.4f}; "
                   f"TOPSIS separates them by {tp_gap:.4f}.")
    else:
        vals = order[score_col].astype(float)
        span = round(float(vals.max()) - float(vals.min()), 4)
        agree_sentence = ""
        insight = (f"Second place is {gap:.4f} behind the leader, and the whole field "
                   f"spans {span:.4f}.")

    return {
        "name": name, "why": why, "badge_text": badge_text,
        "score_label": score_label, "score": score, "method_name": method_name,
        "gap": gap, "badge": badge, "badge_cls": badge_cls,
        "agree": agree, "agree_sentence": agree_sentence, "insight": insight,
    }


def _p5_slot(icon, label, value, extra=""):
    """خانة في الشريط العلوي: أيقونة + عنوان + قيمة، مفيش خانة فاضية."""
    return ('<div class="dss-p5-slot">'
            '<span class="dss-p5-sloticon">' + icon + "</span>"
            '<div class="dss-p5-slotbody">'
            '<div class="dss-p5-slotlabel">' + label + "</div>"
            '<div class="dss-p5-slotvalue">' + value + "</div>"
            + extra +
            "</div></div>")


def _p5_table(df, cols):
    """جدول HTML بسيط: cols = [(اسم العمود, العنوان, عدد الأرقام أو None)]."""
    head = "".join("<th>" + h + "</th>" for _, h, _ in cols)
    body = []
    for _, row in df.iterrows():
        cells = []
        for key, hdr, dec in cols:
            val = row[key]
            if dec is None:
                cells.append("<td>" + str(val) + "</td>")
            elif dec == 0 and "rank" in str(hdr).lower():
                cells.append('<td class="num"><span class="dss-p5-rank">'
                             + f"{int(val)}" + "</span></td>")
            else:
                cells.append('<td class="num">' + f"{float(val):.{dec}f}" + "</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return ('<table class="dss-p5-table"><thead><tr>' + head + "</tr></thead><tbody>"
            + "".join(body) + "</tbody></table>")


def _p5_matrix(df):
    """جدول مصفوفة (المطبَّعة أو الموزونة) بأعمدته زي ما هي."""
    cols = [(c, str(c), 4 if pd.api.types.is_float_dtype(df[c]) else None) for c in df.columns]
    return _p5_table(df, cols)


def _p5_rank_chart(df, score_col, rank_col, colour, title):
    """رسم ترتيب طريقة واحدة: لون واحد لكل الأعمدة، والقيمة مطبوعة فوق كل عمود."""
    d = df.sort_values(rank_col, kind="mergesort")
    vals = d[score_col].astype(float).tolist()
    fig = go.Figure(
        go.Bar(
            x=[str(a) for a in d["Alternative"]],
            y=vals,
            marker_color=colour,
            marker_line_width=0,
            text=[f"{v:.4f}" for v in vals],
            textposition="outside",
            textangle=0,
            textfont=dict(size=10),
            cliponaxis=False,
            hovertemplate="%{x}<br>" + title + ": %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        height=450,
        showlegend=False,
        margin=dict(l=6, r=26, t=46, b=6),
        bargap=0.46,
        yaxis=dict(range=[0, 0.8], title=None, tickformat=".1f"),
        xaxis=dict(title=None, tickfont=dict(size=9), tickangle=0, automargin=True,
                   range=[-0.5, len(vals) - 0.5]),
        template=_plotly_template(),
    )
    return _style_fig(fig)


def _view_order(df, mode):
    """ترتيب العرض الواحد: الجدول والرسم بياخدوا نفس المفتاح في كل وضع.

    Both = الترتيب المجمّع، DM Only = ترتيب الماتريكس، TOPSIS Only = ترتيب توبسيس.
    """
    d = df.copy()
    if mode == "Both Methods + Comparison":
        d["_Combined"] = d["DM_Rank"].astype(int) + d["TOPSIS_Rank"].astype(int)
        d = d.sort_values(["_Combined", "TOPSIS_Rank", "DM_Rank"], kind="mergesort")
        return d.drop(columns=["_Combined"])
    if mode == "Decision Matrix Only":
        return d.sort_values("DM_Rank", kind="mergesort")
    return d.sort_values("TOPSIS_Rank", kind="mergesort")


def _p5_compare_chart(comp_df, dm_colour, tp_colour):
    """الرسم الثالث: الطريقتين جنب بعض لكل بديل، مرتّب بالترتيب المجمّع."""
    d = comp_df  # جاي مرتّب من _view_order، ونفس الترتيب اللي الجدول فوقه بيستخدمه
    fig = go.Figure()
    for label, col, colour in (("Decision Matrix", "DM_Score", dm_colour),
                               ("TOPSIS", "TOPSIS_Score", tp_colour)):
        vals = d[col].astype(float).tolist()
        fig.add_bar(
            name=label,
            x=[str(a) for a in d["Alternative"]],
            y=vals,
            marker_color=colour,
            marker_line_width=0,
            text=[f"{v:.4f}" for v in vals],
            textposition="outside",
            textangle=0,
            textfont=dict(size=10),
            cliponaxis=False,
            hovertemplate="%{x}<br>" + label + ": %{y:.4f}<extra></extra>",
        )
    fig.update_layout(
        barmode="group",
        height=440,
        margin=dict(l=6, r=26, t=34, b=6),
        bargap=0.34,
        bargroupgap=0.08,
        yaxis=dict(range=[0, 0.8], title=None, tickformat=".1f"),
        xaxis=dict(title=None, tickfont=dict(size=9), tickangle=0, automargin=True,
                   range=[-0.5, len(d) - 0.5]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        template=_plotly_template(),
    )
    return _style_fig(fig)


def _p5_footer():
    """فوتر الصفحة: رجوع + Complete Analysis."""
    cols = st.columns([1, 1, 1.2])
    with cols[0]:
        st.markdown('<span class="dss-footer-flag dss-arrow-back"></span>', unsafe_allow_html=True)
        st.button("Back", key="back_5", on_click=_goto_step, args=(4,), use_container_width=True)
    with cols[2]:
        st.markdown('<span class="dss-arrow-fwd"></span>', unsafe_allow_html=True)
        st.button("Complete Analysis", key="s5_done", on_click=_on_complete_analysis,
                  use_container_width=True, type="primary")


def _on_complete_analysis():
    st.session_state.notice = (
        "info",
        "The analysis is complete. Every step is saved; go back to any step to change an input "
        "and run the analysis again.",
    )


def _render_step5():
    results = st.session_state.get("results")
    if results is not None and st.session_state.get("results_sig") != _current_signature():
        st.session_state.pop("results", None)
        st.session_state.pop("results_sig", None)
        st.session_state.results_cleared = True
        results = None

    st.markdown('<span class="dss-s5-flag"></span>', unsafe_allow_html=True)

    # صف عنوان الصفحة زي باقي الصفحات: أيقونة + العنوان + اسم الجهة
    company = (st.session_state.get("company_name") or "").strip()
    st.markdown(
        '<div class="dss-pagehead">'
        '<div class="dss-pagehead-icon">' + _ICON_CLIPBOARD + "</div>"
        '<div><div class="dss-pagehead-title">Results &amp; <span class="dss-accent-text">Recommendation</span>'
        + ('<span class="dss-p5-co">' + company + "</span>" if company else "") +
        "</div></div></div>"
        '<hr class="dss-pagehead-rule"/>',
        unsafe_allow_html=True,
    )

    if results is None:
        with st.container(border=True):
            st.markdown('<span class="dss-card-flag"></span>', unsafe_allow_html=True)
            if st.session_state.get("results_cleared"):
                title = "Results were cleared"
                body = ("Inputs changed since the last calculation, so the old results were cleared. "
                        "Press Run Analysis again to refresh them.")
            else:
                title = "No results yet"
                body = ("Choose a method on the Decision Analysis step and press Run Analysis "
                        "to see the ranking, the recommendation and the charts.")
            st.markdown(
                '<div class="dss-empty">'
                '<div class="dss-empty-icon">' + _ICON_TARGET + "</div>"
                f'<div class="dss-empty-title">{title}</div>'
                f'<div class="dss-empty-body">{body}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        _step_footer(back=True, forward=4, forward_label="Go to Decision Analysis")
        return

    dm_out = results["dm"]
    tp_out = results["tp"]
    comp_out = results["comp"]
    mode = results.get("mode") or st.session_state.get("method", METHOD_OPTIONS[0])
    both = mode == "Both Methods + Comparison"
    show_tp = mode != "Decision Matrix Only"
    dm_colour, tp_colour = _p5_colors()

    dm_df = dm_out["results_df"]
    tp_df = tp_out["results_df"]
    comp_df = comp_out["comparison_df"].copy()
    comp_df.attrs["agreement"] = bool(comp_out.get("agreement"))
    dec = _p5_decision(dm_df, tp_df, comp_df, mode)

    if not both:
        st.markdown('<span class="dss-p5-single"></span>', unsafe_allow_html=True)

    left, right = st.columns([333, 903], gap="small")

    # ---- العمود الشمال: كارت التوصية ----
    with left:
        with st.container(border=True):
            st.markdown('<span class="dss-p5-card dss-card-flag"></span>', unsafe_allow_html=True)
            if _ILLUSTRATION_TROPHY.is_file():
                st.image(str(_ILLUSTRATION_TROPHY), width=262)
            st.markdown(
                '<div class="dss-p5-recard"><div class="dss-p5-badgetag">' + _ICON_CHECK +
                "<span>" + dec["badge_text"] + "</span></div></div>",
                unsafe_allow_html=True,
            )
            st.markdown('<div class="dss-p5-name">' + dec["name"] + "</div>",
                        unsafe_allow_html=True)
            st.markdown('<p class="dss-p5-why">' + dec["why"] + "</p>",
                        unsafe_allow_html=True)
            st.markdown(
                '<div class="dss-p5-scorerow">'
                '<span class="dss-p5-scorelabel">' + dec["score_label"] + "</span>"
                '<span class="dss-p5-scorevalue">' + f'{dec["score"]:.4f}' + "</span>"
                "</div>",
                unsafe_allow_html=True,
            )
            if both:
                st.markdown(
                    '<div class="dss-p5-whyc"></div>'
                    '<div class="dss-p5-insightbox">'
                    '<span class="dss-p5-insighticon">' + _ICON_INFO + "</span>"
                    '<div><div class="dss-p5-insightlabel">Why this recommendation</div>'
                    '<div class="dss-p5-insighttext">' + dec["agree_sentence"] + "</div></div></div>",
                    unsafe_allow_html=True,
                )

    # ---- العمود اليمين: الشريط، الرسومات، النتائج التفصيلية ----
    with right:
        with st.container(border=True):
            st.markdown('<span class="dss-p5-strip dss-card-flag"></span>', unsafe_allow_html=True)
            adv_value = ('<span class="dss-p5-adv">' + f'{dec["gap"]:.4f}' + "</span>"
                         '<span class="dss-p5-badge ' + dec["badge_cls"] + '">' + dec["badge"] + "</span>")
            adv_extra = ('<div class="dss-p5-rule">' + dec["method_name"] +
                         " first minus second. " + _P5_BADGE_RULE + "</div>")
            if both:
                agree_txt = "Full Agreement" if dec["agree"] else "Different Top Choice"
                agree_cls = "is-ok" if dec["agree"] else "is-warn"
                agree_val = ('<span class="dss-p5-agree ' + agree_cls + '">' + agree_txt + "</span>")
                slots = (
                    _p5_slot(_ICON_SCALES, "Methods Agreement", agree_val)
                    + _p5_slot(_ICON_SHIELD, "Advantage over next option", adv_value, adv_extra)
                    + _p5_slot(_ICON_BULB, "Key Insight", dec["insight"])
                )
            else:
                slots = (
                    _p5_slot(_ICON_TREND, "Advantage over next option", adv_value, adv_extra)
                    + _p5_slot(_ICON_BULB, "Key Insight", dec["insight"])
                )
            st.markdown('<div class="dss-p5-striprow">' + slots + "</div>", unsafe_allow_html=True)

        if both:
            c1, c2 = st.columns(2, gap="small")
            with c1:
                with st.container(border=True):
                    st.markdown('<span class="dss-p5-chart dss-card-flag"></span>', unsafe_allow_html=True)
                    st.plotly_chart(
                        _p5_rank_chart(dm_df, "DM_Score", "DM_Rank", dm_colour, "Decision Matrix Ranking"),
                        use_container_width=True, theme=None, config=_P5_PLOT_CONFIG,
                    )
            with c2:
                with st.container(border=True):
                    st.markdown('<span class="dss-p5-chart dss-card-flag"></span>', unsafe_allow_html=True)
                    st.plotly_chart(
                        _p5_rank_chart(tp_df, "TOPSIS_Score", "TOPSIS_Rank", tp_colour, "TOPSIS Ranking"),
                        use_container_width=True, theme=None, config=_P5_PLOT_CONFIG,
                    )
        else:
            with st.container(border=True):
                st.markdown('<span class="dss-p5-chart dss-card-flag"></span>', unsafe_allow_html=True)
                if show_tp:
                    st.plotly_chart(
                        _p5_rank_chart(tp_df, "TOPSIS_Score", "TOPSIS_Rank", tp_colour, "TOPSIS Ranking"),
                        use_container_width=True, theme=None, config=_P5_PLOT_CONFIG,
                    )
                else:
                    st.plotly_chart(
                        _p5_rank_chart(dm_df, "DM_Score", "DM_Rank", dm_colour, "Decision Matrix Ranking"),
                        use_container_width=True, theme=None, config=_P5_PLOT_CONFIG,
                    )

    with st.container(border=True):
        st.markdown('<span class="dss-p5-res dss-card-flag"></span>', unsafe_allow_html=True)
        st.markdown(
            '<div class="dss-p5-reshead">'
            '<span class="dss-p5-resicon">' + _ICON_CLIPBOARD + "</span>"
            '<span class="dss-p5-restitle">Detailed Results</span></div>',
            unsafe_allow_html=True,
        )
        if both:
            tab_comp, tab_dm, tab_tp = st.tabs(["Comparison", "Decision Matrix", "TOPSIS"])
            with tab_comp:
                comp_view = _view_order(comp_df, mode)
                st.markdown(
                    _p5_table(comp_view, [
                        ("Alternative", "Alternative", None),
                        ("DM_Score", "Decision Matrix Score", 4),
                        ("TOPSIS_Score", "TOPSIS Score", 4),
                        ("DM_Rank", "DM Rank", 0),
                        ("TOPSIS_Rank", "TOPSIS Rank", 0),
                    ]),
                    unsafe_allow_html=True,
                )
                st.plotly_chart(_p5_compare_chart(comp_view, dm_colour, tp_colour),
                                use_container_width=True, theme=None, config=_P5_PLOT_CONFIG)
            with tab_dm:
                st.markdown(
                    _p5_table(dm_df.sort_values("DM_Rank", kind="mergesort"), [
                        ("Alternative", "Alternative", None),
                        ("DM_Score", "Decision Matrix Score", 4),
                        ("DM_Rank", "Rank", 0),
                    ]),
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="dss-p5-stephead">Step by Step</div>', unsafe_allow_html=True)
                st.markdown('<div class="dss-p5-steplabel">Normalized Matrix</div>', unsafe_allow_html=True)
                st.markdown(_p5_matrix(dm_out["normalized_df"]), unsafe_allow_html=True)
                st.markdown('<div class="dss-p5-steplabel">Weighted Matrix</div>', unsafe_allow_html=True)
                st.markdown(_p5_matrix(dm_out["weighted_df"]), unsafe_allow_html=True)
            with tab_tp:
                st.markdown(
                    _p5_table(tp_df.sort_values("TOPSIS_Rank", kind="mergesort"), [
                        ("Alternative", "Alternative", None),
                        ("TOPSIS_Score", "TOPSIS Score", 4),
                        ("TOPSIS_Rank", "Rank", 0),
                    ]),
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="dss-p5-stephead">Step by Step</div>', unsafe_allow_html=True)
                st.markdown('<div class="dss-p5-steplabel">Ideal Best (A+) and Ideal Worst (A-)</div>',
                            unsafe_allow_html=True)
                st.markdown(_p5_matrix(tp_out["ideal_df"]), unsafe_allow_html=True)
                st.markdown('<div class="dss-p5-steplabel">Vector Normalized Matrix</div>', unsafe_allow_html=True)
                st.markdown(_p5_matrix(tp_out["normalized_df"]), unsafe_allow_html=True)
                st.markdown('<div class="dss-p5-steplabel">Weighted Matrix</div>', unsafe_allow_html=True)
                st.markdown(_p5_matrix(tp_out["weighted_df"]), unsafe_allow_html=True)
        else:
            tab_res, tab_step = st.tabs(["Results", "Step by Step"])
            with tab_res:
                if show_tp:
                    st.markdown(
                        _p5_table(tp_df.sort_values("TOPSIS_Rank", kind="mergesort"), [
                            ("Alternative", "Alternative", None),
                            ("TOPSIS_Score", "TOPSIS Score", 4),
                            ("TOPSIS_Rank", "Rank", 0),
                        ]),
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        _p5_table(dm_df.sort_values("DM_Rank", kind="mergesort"), [
                            ("Alternative", "Alternative", None),
                            ("DM_Score", "Decision Matrix Score", 4),
                            ("DM_Rank", "Rank", 0),
                        ]),
                        unsafe_allow_html=True,
                    )
            with tab_step:
                if show_tp:
                    st.markdown('<div class="dss-p5-steplabel">Ideal Best (A+) and Ideal Worst (A-)</div>',
                                unsafe_allow_html=True)
                    st.markdown(_p5_matrix(tp_out["ideal_df"]), unsafe_allow_html=True)
                    st.markdown('<div class="dss-p5-steplabel">Vector Normalized Matrix</div>',
                                unsafe_allow_html=True)
                    st.markdown(_p5_matrix(tp_out["normalized_df"]), unsafe_allow_html=True)
                    st.markdown('<div class="dss-p5-steplabel">Weighted Matrix</div>', unsafe_allow_html=True)
                    st.markdown(_p5_matrix(tp_out["weighted_df"]), unsafe_allow_html=True)
                else:
                    st.markdown('<div class="dss-p5-steplabel">Normalized Matrix</div>', unsafe_allow_html=True)
                    st.markdown(_p5_matrix(dm_out["normalized_df"]), unsafe_allow_html=True)
                    st.markdown('<div class="dss-p5-steplabel">Weighted Matrix</div>', unsafe_allow_html=True)
                    st.markdown(_p5_matrix(dm_out["weighted_df"]), unsafe_allow_html=True)

    _notice_box()
    _p5_footer()


# ---------- التشغيل ----------

if "initialized" not in st.session_state:
    comp, desc, df_def, w_def, t_def = get_default_data()
    st.session_state.company_name = comp
    st.session_state.problem_desc = desc
    st.session_state.df = df_def
    st.session_state.weights = w_def
    st.session_state.criteria_types = t_def
    st.session_state.initialized = True

_defaults = {
    # الوضع الداكن ثابت بعد شيل زرار التبديل
    "dark_mode": True,
    "current_step": 1,
    "method": METHOD_OPTIONS[0],
    "method_mode": METHOD_OPTIONS[0],
    "results_cleared": False,
}
for _key, _value in _defaults.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value

_inject_theme()
_render_header()
_render_stepper()

_step = int(st.session_state.get("current_step", 1))
if _step == 1:
    _render_step1()
elif _step == 2:
    _render_step2()
elif _step == 3:
    _render_step3()
elif _step == 4:
    _render_step4()
else:
    _render_step5()