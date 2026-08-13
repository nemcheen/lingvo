#!/usr/bin/env python3
"""
preprocess.py — очистка англоязычных текстов
=============================================

Вход:  data/human/  (файлы .txt, написанные людьми)
       data/ai/     (файлы .txt, сгенерированные нейросетью)
Выход: data/clean_human/  (очищенные копии)
       data/clean_ai/     (очищенные копии)

Что делает на каждый текст:
  1. Читает файл (UTF-8, с fallback на cp1251)
  2. Удаляет пустые строки — чтобы не мешали split-предложений
  3. Разбивает на предложения по . ! ? \n
  4. Приводит к нижнему регистру
  5. Удаляет пунктуацию (кроме апострофа для контракций)
  6. Токенизирует (разбивает на слова)
  7. Сохраняет очищенный текст в соответствующую clean-папку
  8. Выводит краткую статистику в консоль
"""

import os
import re
import sys
from pathlib import Path

# Гарантируем корректный вывод кириллицы и юникод-символов на Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


# ────────────────────────────────────────────────────────────────────
# 1.  Конфигурация
# ────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent / "data"

INPUT_DIRS = {
    "human": DATA_DIR / "human",
    "ai":    DATA_DIR / "ai",
}

OUTPUT_DIRS = {
    "human": DATA_DIR / "clean_human",
    "ai":    DATA_DIR / "clean_ai",
}

# ════════════════════════════════════════════════════════════════════
# 2.  Вспомогательные функции
# ════════════════════════════════════════════════════════════════════


def read_text(path: Path) -> str:
    """
    Прочитать файл.
    Сначала пробуем UTF-8; если не получается — cp1251 (Windows-1251).
    """
    for enc in ("utf-8", "cp1251"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    # Если ни одна кодировка не подошла — читаем с ignore-ошибками
    print(f"  ⚠  Не удалось прочитать {path.name} в UTF-8/cp1251, "
          f"читаю с игнорированием ошибок.", file=sys.stderr)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_sentences(text: str) -> list[str]:
    """
    Разделить текст на предложения.
    Разделители: . ! ? перевод строки.
    """
    # Нормализуем переводы строк: CRLF → LF
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Разбиваем по . ! ? и \n — но сохраняем многоточия и аббревиатуры как есть
    raw = re.split(r'(?<=[.!?])\s+|\n+', text)
    # Убираем пустые «предложения» и строки-мусор
    return [s.strip() for s in raw if s.strip()]


def clean_sentence(sent: str) -> str:
    """
    Привести предложение к нижнему регистру, удалить пунктуацию
    (но сохранить апостроф для контракций вроде don't, it's).
    """
    sent = sent.lower()
    # Оставляем буквы, пробелы и апостроф; всё остальное → пробел
    sent = re.sub(r"[^a-z' ]+", " ", sent)
    # Схлопываем множественные пробелы
    sent = re.sub(r"\s+", " ", sent).strip()
    return sent


def tokenize(sent: str) -> list[str]:
    """Разбить предложение на слова."""
    # Убираем одиночные апострофы (которые не часть слова)
    # оставляем только апострофы внутри слов (don't, it's, o'clock)
    sent = re.sub(r"(?<![a-z])'(?![a-z])", "", sent)
    return sent.split()


def process_file(src_path: Path, dst_path: Path) -> dict:
    """
    Прочитать, очистить, сохранить один файл.
    Возвращает словарь со статистикой.
    """
    # ── Шаг 1: чтение ──
    raw = read_text(src_path)

    # ── Шаг 2: разбиение на предложения ──
    raw_sentences = split_sentences(raw)

    # ── Шаг 3: очистка каждого предложения ──
    cleaned_sentences = []
    all_tokens = []
    for sent in raw_sentences:
        clean = clean_sentence(sent)
        if not clean:
            continue
        tokens = tokenize(clean)
        if not tokens:
            continue
        cleaned_sentences.append(" ".join(tokens))
        all_tokens.extend(tokens)

    # ── Шаг 4: сохранение очищенного текста ──
    cleaned_text = "\n".join(cleaned_sentences)
    dst_path.write_text(cleaned_text, encoding="utf-8")

    # ── Статистика ──
    return {
        "filename": src_path.name,
        "raw_chars": len(raw),
        "sentences": len(cleaned_sentences),
        "tokens": len(all_tokens),
    }


# ════════════════════════════════════════════════════════════════════
# 3.  Главная функция
# ════════════════════════════════════════════════════════════════════


def main():
    print("=" * 60)
    print("  preprocess.py — очистка текстов")
    print("=" * 60)

    totals = {"human": {"files": 0, "tokens": 0, "sentences": 0},
              "ai":    {"files": 0, "tokens": 0, "sentences": 0}}

    for label in ("human", "ai"):
        src_dir = INPUT_DIRS[label]
        dst_dir = OUTPUT_DIRS[label]

        if not src_dir.exists():
            print(f"\n  ⚠  Папка {src_dir} не найдена, пропускаю.")
            continue

        # Убедимся, что выходная папка существует
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Собираем все .txt файлы
        txt_files = sorted(src_dir.glob("*.txt"))
        print(f"\n  [{label}] Найдено файлов: {len(txt_files)}")

        for src_path in txt_files:
            dst_path = dst_dir / src_path.name
            stats = process_file(src_path, dst_path)
            totals[label]["files"] += 1
            totals[label]["tokens"] += stats["tokens"]
            totals[label]["sentences"] += stats["sentences"]
            print(f"    ✓ {src_path.name:30s}  "
                  f"{stats['sentences']:3d} предложений, "
                  f"{stats['tokens']:4d} слов")

    # ── Итог ──
    print("\n" + "=" * 60)
    print("  ИТОГО:")
    print(f"  Human: {totals['human']['files']} файлов, "
          f"{totals['human']['sentences']} предложений, "
          f"{totals['human']['tokens']} слов")
    print(f"  AI:    {totals['ai']['files']} файлов, "
          f"{totals['ai']['sentences']} предложений, "
          f"{totals['ai']['tokens']} слов")
    print("=" * 60)


if __name__ == "__main__":
    main()