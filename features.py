#!/usr/bin/env python3
"""
features.py — извлечение стилометрических признаков
===================================================

Вход:  data/human/  и  data/ai/  (ИСХОДНЫЕ файлы .txt)
Выход: features.csv             (таблица «строки = тексты, столбцы = признаки»)
       features_summary.csv     (сравнение средних Human vs AI по каждому признаку,
                                 отсортировано по силе различия; последний столбец —
                                 description — расшифровка маркера)
       + печать сравнения в консоль (читаемая форма)

Расшифровки признаков берутся из markers_dictionary.json (data dictionary):
{короткое имя: описание на английском, 3–8 слов}.

Признаки (все на 1000 слов, где нужно — для сопоставимости текстов разной длины):

  Лексика:      ttr, hapax_ratio, word_len_mean, long_words_ratio
  Служебные:    freq_the, freq_and, freq_of, freq_to, freq_a, freq_in,
                freq_that, freq_is, freq_was, freq_it, freq_for, freq_on,
                freq_with, freq_as, freq_by, freq_not, freq_but, freq_from,
                freq_have, freq_this, freq_or, freq_i, freq_you, freq_we
  Синтаксис:    sent_len_mean, sent_len_std, paragraph_len_mean
  Морфология:   vbn_per_1000, vbg_per_1000, adj_ratio, adv_ratio,
                adv_ly_ratio, pronoun_ratio, modal_ratio, contraction_ratio
  Пунктуация:   punct_comma, punct_semicolon, punct_colon, punct_em_dash,
                punct_quotes, punct_parentheses  (на 1000 слов)
  Читабельность: flesch_reading_ease, flesch_kincaid_grade  (если есть textstat)
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

# Гарантируем корректный вывод кириллицы и юникод-символов на Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

try:
    import nltk
    from nltk import pos_tag
except ImportError:
    sys.exit("Ошибка: установите NLTK  ->  pip install nltk")

try:
    import pandas as pd
except ImportError:
    sys.exit("Ошибка: установите pandas  ->  pip install pandas")

# textstat — опционально (читабельность)
try:
    import textstat
    HAS_TEXTSTAT = True
except ImportError:
    HAS_TEXTSTAT = False
    print("⚠ textstat не установлен — колонки читабельности будут пропущены.\n"
          "  Установите:  pip install textstat\n", file=sys.stderr)

# Переиспользуем функции очистки из preprocess.py
from preprocess import read_text, split_sentences, clean_sentence, tokenize

# ────────────────────────────────────────────────────────────────────
# 1.  Конфигурация
# ────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent / "data"
INPUT_DIRS = {"human": DATA_DIR / "human", "ai": DATA_DIR / "ai"}

# Классический стилометрический набор служебных слов (Mosteller-Wallace и т.п.)
FUNCTION_WORDS = [
    "the", "and", "of", "to", "a", "in", "that", "is", "was", "it",
    "for", "on", "with", "as", "by", "not", "but", "from", "have",
    "this", "or", "i", "you", "we",
]

# ════════════════════════════════════════════════════════════════════
# 2.  Проверка ресурсов NLTK
# ════════════════════════════════════════════════════════════════════

def ensure_nltk_resources():
    """Скачивает модели NLTK, если их ещё нет."""
    for resource, name in [
        ("taggers/averaged_perceptron_tagger_eng",
         "averaged_perceptron_tagger_eng"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            print(f"  Скачиваю ресурс NLTK: {name} ...")
            nltk.download(name)


# ════════════════════════════════════════════════════════════════════
# 3.  Вычисление признаков для одного текста
# ════════════════════════════════════════════════════════════════════

def _std(values: list[float]) -> float:
    """Стандартное отклонение (по генеральной совокупности, ddof=0)."""
    if not values:
        return 0.0
    m = sum(values) / len(values)
    return (sum((v - m) ** 2 for v in values) / len(values)) ** 0.5


def compute_features(label: str, path: Path) -> dict:
    """
    Считает все признаки для одного текста.
    Возвращает словарь {имя_признака: значение}.
    """
    raw = read_text(path)

    # ── Токены из очищенного текста ──
    sentences = split_sentences(raw)
    all_tokens = []
    sent_lengths = []                      # число слов в каждом предложении
    for sent in sentences:
        clean = clean_sentence(sent)
        toks = tokenize(clean)
        if toks:
            sent_lengths.append(len(toks))
            all_tokens.extend(toks)

    n = len(all_tokens)                    # всего слов
    if n == 0:
        return {"filename": path.name, "label": label, "tokens_total": 0}

    # ── Частотный словарь ──
    freq = Counter(all_tokens)

    # ── POS-разметка (части речи) ──
    tagged = pos_tag(all_tokens)

# ── Лексические признаки ──
    types = len(freq)                      # число уникальных слов
    hapax = sum(1 for w, c in freq.items() if c == 1)
    word_lens = [len(w) for w in all_tokens]
    long_words = sum(1 for w in all_tokens if len(w) > 6)

    # ── Морфологические признаки (по POS-тегам Penn Treebank) ──
    vbn = sum(1 for _, t in tagged if t == "VBN")          # past participle
    vbg = sum(1 for _, t in tagged if t == "VBG")          # present participle
    adj = sum(1 for _, t in tagged if t.startswith("JJ"))  # прилагательные
    adv = sum(1 for _, t in tagged if t == "RB")           # наречия
    adv_ly = sum(1 for w, t in tagged if t == "RB" and w.endswith("ly"))
    pron = sum(1 for _, t in tagged if t in ("PRP", "PRP$"))
    modal = sum(1 for _, t in tagged if t == "MD")

    # ── Контракции (don't, it's, I've ...) ──
    contraction_re = re.compile(r"^[a-z]+'[a-z]+$")
    contractions = sum(1 for w in all_tokens if contraction_re.match(w))

    # ── Пунктуация (считаем по ИСХОДНОМУ тексту) ──
    def count_punct(pattern: re.Pattern) -> int:
        return len(pattern.findall(raw))

    p_comma   = count_punct(re.compile(r","))
    p_semic   = count_punct(re.compile(r";"))
    p_colon   = count_punct(re.compile(r":"))
    p_dash    = count_punct(re.compile(r"[\u2014\u2013]| - "))   # — – или « - »
    p_quote   = count_punct(re.compile(r'["\u201c\u201d\u00ab\u00bb]'))
    p_parenth = count_punct(re.compile(r"[()\[\]]"))

    # ── Абзацы ──
    paragraphs = [p for p in raw.split("\n") if p.strip()]
    par_len = 0.0
    if paragraphs:
        par_lens = [len(re.findall(r"[a-zA-Z']+", p)) for p in paragraphs]
        par_len = sum(par_lens) / len(par_lens)

    # ── Собираем словарь признаков ──
    feats = {
        "filename": path.name,
        "label": label,
        "tokens_total": n,

        # лексика
        "ttr": types / n,
        "hapax_ratio": hapax / n,
        "word_len_mean": sum(word_lens) / n,
        "long_words_ratio": long_words / n,

        # синтаксис
        "sent_len_mean": sum(sent_lengths) / len(sent_lengths),
        "sent_len_std": _std(sent_lengths),
        "paragraph_len_mean": par_len,

        # морфология
        "vbn_per_1000": vbn / n * 1000,
        "vbg_per_1000": vbg / n * 1000,
        "adj_ratio": adj / n,
        "adv_ratio": adv / n,
        "adv_ly_ratio": adv_ly / n,
        "pronoun_ratio": pron / n,
        "modal_ratio": modal / n,
        "contraction_ratio": contractions / n,

        # пунктуация (на 1000 слов)
        "punct_comma": p_comma / n * 1000,
        "punct_semicolon": p_semic / n * 1000,
        "punct_colon": p_colon / n * 1000,
        "punct_em_dash": p_dash / n * 1000,
        "punct_quotes": p_quote / n * 1000,
        "punct_parentheses": p_parenth / n * 1000,
    }

    # служебные слова (на 1000 слов)
    for w in FUNCTION_WORDS:
        feats[f"freq_{w}"] = freq.get(w, 0) / n * 1000

    # читабельность (если доступен textstat)
    if HAS_TEXTSTAT:
        feats["flesch_reading_ease"] = textstat.flesch_reading_ease(raw)
        feats["flesch_kincaid_grade"] = textstat.flesch_kincaid_grade(raw)

    return feats

# ════════════════════════════════════════════════════════════════════
# 3a. Словарь расшифровок маркеров (data dictionary / codebook)
# ════════════════════════════════════════════════════════════════════

def load_markers_dictionary() -> dict:
    """
    Читает markers_dictionary.json (рядом со скриптом):
    {короткое имя признака: расшифровка 3–8 слов на английском}.
    Если файла нет — возвращает пустой словарь, работа продолжается.
    """
    path = Path(__file__).parent / "markers_dictionary.json"
    if not path.exists():
        print(f"  ⚠  Не найден {path.name} — столбец description будет пустым.",
              file=sys.stderr)
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # битый JSON не должен ронять пайплайн
        print(f"  ⚠  Ошибка чтения {path.name}: {e}", file=sys.stderr)
        return {}


def add_descriptions(summary: "pd.DataFrame", markers: dict) -> "pd.DataFrame":
    """
    Добавляет столбец description (последний) в таблицу сравнения.
    Проверяет, что у каждого признака есть расшифровка.
    """
    feat_cols = list(summary.index)
    missing = [c for c in feat_cols if c not in markers]
    if missing:
        print(f"  ⚠  Нет расшифровок в словаре для признаков: "
              f"{', '.join(missing)}", file=sys.stderr)
    summary["description"] = [markers.get(c, "") for c in feat_cols]
    return summary


# ════════════════════════════════════════════════════════════════════
# 4.  Главная функция
# ════════════════════════════════════════════════════════════════════

def main():
    print("=" * 64)
    print("  features.py — извлечение стилометрических признаков")
    print("=" * 64)

    ensure_nltk_resources()

    rows = []
    for label in ("human", "ai"):
        src_dir = INPUT_DIRS[label]
        if not src_dir.exists():
            print(f"  ⚠  Папка {src_dir} не найдена, пропускаю.")
            continue
        files = sorted(src_dir.glob("*.txt"))
        print(f"\n  [{label}] Обрабатываю {len(files)} файлов...")
        for f in files:
            feats = compute_features(label, f)
            rows.append(feats)
            print(f"    ✓ {f.name:30s}  {feats['tokens_total']:4d} слов")

    if not rows:
        print("  Нет данных! Положите .txt файлы в data/human и data/ai.")
        return

    # ── features.csv: таблица «текст × признаки» ──
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "features.csv", index=False, encoding="utf-8-sig")
    print(f"\n  ✔ features.csv сохранён "
          f"({len(df)} текстов × {df.shape[1]} столбцов)")

    # ── features_summary.csv: сравнение средних по группам ──
    feat_cols = [c for c in df.columns if c not in ("filename", "label", "tokens_total")]
    means = df.groupby("label")[feat_cols].mean().T   # строки = признаки
    summary = pd.DataFrame({
        "human_mean": means.get("human", 0.0),
        "ai_mean": means.get("ai", 0.0),
    })
    summary["difference"] = summary["human_mean"] - summary["ai_mean"]
    summary["abs_difference"] = summary["difference"].abs()
    summary = summary.sort_values("abs_difference", ascending=False)

    # ── Расшифровки маркеров (последний столбец) ──
    markers = load_markers_dictionary()
    summary = add_descriptions(summary, markers)
    summary.to_csv(DATA_DIR / "features_summary.csv",
                   index_label="feature", encoding="utf-8-sig")

    # ── Читаемая печать в консоль ──
    print("\n" + "=" * 64)
    print("  СРАВНЕНИЕ СРЕДНИХ  (Human vs AI)")
    print("  Положительная разность → признак выше у людей,")
    print("  отрицательная          → признак выше у ИИ.")
    print("  Отсортировано по силе различия.")
    print("=" * 64)
    print(f"{'Признак':<26}{'Human':>10}{'AI':>10}{'Разность':>12}  Расшифровка")
    print("-" * 78)
    for feat, row in summary.iterrows():
        if row["abs_difference"] == 0:
            continue
        print(f"{feat:<26}{row['human_mean']:>10.4f}"
              f"{row['ai_mean']:>10.4f}{row['difference']:>12.4f}  "
              f"{row['description']}")
    print("-" * 78)
    print("  Полная версия: features_summary.csv")
    print("=" * 64)


if __name__ == "__main__":
    main()
