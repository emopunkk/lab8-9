import os
import string
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

def ensure_nltk_resources() -> None:
    # перевірка та завантаження необхідних корпусів і словників NLTK
    resources = [
        ("corpora/gutenberg", "gutenberg"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4")
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

def plot_top_words(top_words: list[tuple[str, int]], title: str, color: str, output_path: str) -> None:
    # побудова та збереження стовпчастої діаграми 10 найбільш уживаних слів
    words = [item[0] for item in top_words]
    counts = [item[1] for item in top_words]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(words, counts, color=color, edgecolor="black", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("Слово / токен")
    ax.set_ylabel("Кількість входжень")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom"
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Діаграму збережено у файл: {output_path}")
    plt.show()

def main() -> None:
    plt.style.use("ggplot")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_chart_path = os.path.join(script_dir, "chesterton_top10_raw.png")
    clean_chart_path = os.path.join(script_dir, "chesterton_top10_cleaned.png")
    try:
        ensure_nltk_resources()
    except Exception as err:
        print(f"Помилка завантаження ресурсів NLTK (перевірте підключення до Інтернету): {err}")
        return
    # Цілеспрямований пошук і завантаження тексту за варіантом 9 (chesterton-ball.txt)
    text_name = "chesterton-ball.txt"
    if text_name not in gutenberg.fileids():
        print(f"Помилка: файл '{text_name}' (варіант 9) не знайдено в корпусі Project Gutenberg.")
        return
    print(f"Знайдено та завантажено текст за варіантом 9: '{text_name}'")
    raw_text = gutenberg.raw(text_name)
    tokens = word_tokenize(raw_text)
    words_only = [word.lower() for word in tokens if word.isalpha()]
    # 1. Визначення та порівняння загальної і унікальної кількості слів у тексті
    total_tokens = len(tokens)
    unique_tokens = len(set(tokens))
    total_words = len(words_only)
    unique_words = len(set(words_only))
    unique_ratio = (unique_words / total_words) * 100
    avg_repeats = total_words / unique_words
    print(f"\nАналіз тексту '{text_name}':")
    print(f"Загальна кількість токенів (зі знаками пунктуації): {total_tokens}")
    print(f"Кількість унікальних токенів: {unique_tokens}")
    print(f"Загальна кількість слів (без пунктуації): {total_words}")
    print(f"Кількість унікальних слів (без урахування регістру): {unique_words}")
    print(
        f"Порівняння: унікальні слова становлять {unique_ratio:.2f}% від усіх слів "
        f"(різниця — {total_words - unique_words} повторюваних слів; "
        f"у середньому кожне унікальне слово трапляється {avg_repeats:.2f} раза)."
    )
    # 2. Визначення 10 найбільш уживаних слів (токенів) у початковому тексті та діаграма
    fdist_raw = FreqDist(tokens)
    top_ten_raw = fdist_raw.most_common(10)
    print("\n10 найбільш уживаних токенів у початковому тексті:")
    for word, count in top_ten_raw:
        print(f"{word}: {count}")
    plot_top_words(
        top_ten_raw,
        f"Топ-10 найбільш уживаних токенів у '{text_name}' (до очищення)",
        "#1f77b4",
        raw_chart_path
    )
    # 3. Видалення стоп-слів і пунктуації, повторний пошук топ-10 та діаграма
    stop_words = set(stopwords.words("english"))
    without_stop_words = [word for word in tokens if word.lower() not in stop_words]
    print("\nПриклад токенів після видалення стоп-слів (перші 20):")
    print(without_stop_words[:20])
    table = str.maketrans("", "", string.punctuation)
    stripped = [word.translate(table).lower() for word in without_stop_words]
    stripped = [word for word in stripped if word.isalpha()]
    fdist_clean = FreqDist(stripped)
    top_ten_clean = fdist_clean.most_common(10)
    print("\n10 найбільш уживаних слів після видалення стоп-слів та пунктуації:")
    for word, count in top_ten_clean:
        print(f"{word}: {count}")
    plot_top_words(
        top_ten_clean,
        f"Топ-10 найбільш уживаних слів у '{text_name}' (без стоп-слів і пунктуації)",
        "#2ca02c",
        clean_chart_path
    )
    # 4. Лематизація слів та визначення 10 найбільш уживаних слів після оброблення
    lemmatizer = WordNetLemmatizer()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in stripped]
    fdist_lemma = FreqDist(lemmatized_words)
    top_ten_lemma = fdist_lemma.most_common(10)
    print("\n10 найбільш уживаних слів після лематизації (WordNetLemmatizer):")
    for word, count in top_ten_lemma:
        print(f"{word}: {count}")


if __name__ == "__main__":
    main()
    input("\nНатисніть Enter, щоб закрити програму...")