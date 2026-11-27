import os
import matplotlib.pyplot as plt
import pandas as pd

def resolve_path(filename: str) -> str:
    # визначення повного шляху до файлу відносно поточної директорії або каталогу скрипту
    if os.path.isabs(filename) or os.path.exists(filename):
        return os.path.abspath(filename)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, filename)

def get_input_csv_path(default_filename: str) -> str:
    # перевірка наявності вхідного CSV-файлу з можливістю вказати свій шлях
    target_name = default_filename
    while True:
        full_path = resolve_path(target_name)
        if os.path.isfile(full_path):
            return full_path
        user_input = input(
            f'Файл "{full_path}" не знайдено.\n'
            "Введіть свій шлях до файлу або додайте файл у папку та натисніть Enter: "
        ).strip().strip('"')
        if user_input:
            target_name = user_input

def load_cycling_dataframe(filepath: str) -> pd.DataFrame:
    # визначення роздільника й кодування та завантаження даних велодоріжок у DataFrame
    for enc in ("utf-8", "latin1"):
        try:
            with open(filepath, mode="r", encoding=enc) as file:
                header_line = file.readline()
            sep = ";" if header_line.count(";") > header_line.count(",") else ","
            df = pd.read_csv(filepath, sep=sep, encoding=enc)
            if df.shape[1] > 2:
                unnamed_cols = [col for col in df.columns if str(col).startswith("Unnamed:")]
                if unnamed_cols:
                    df = df.drop(columns=unnamed_cols)
                return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Не вдалося коректно розпізнати структуру або кодування CSV-файлу.")

def main() -> None:
    plt.style.use("ggplot")
    plt.rcParams["figure.figsize"] = (12, 5)
    input_csv = get_input_csv_path("comptagevelo2011.csv")
    base_dir = os.path.dirname(input_csv)
    chart_file = os.path.join(base_dir, "cycling_2011_monthly_dynamics.png")
    try:
        df = load_cycling_dataframe(input_csv)
        print(f"Файл успішно завантажено: {input_csv}")
    except Exception as err:
        print(f"Помилка завантаження файлу: {err}")
        return
    # Перетворення стовпця Date у формат datetime та виділення року і місяця
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).copy()
    selected_year = int(df["Date"].dt.year.mode()[0])
    df = df[df["Date"].dt.year == selected_year].copy()
    df["Month"] = df["Date"].dt.month
    # Первинний аналіз отриманого DataFrame
    print(f"\nПерші 5 рядків DataFrame (рік {selected_year}):")
    print(df.head())
    print("\nІнформація про структуру DataFrame:")
    print(df.info())
    print("\nОписова статистика:")
    print(df.describe())
    # Визначення списку стовпців велодоріжок та обчислення загальної кількості велосипедистів за рік
    bike_columns = [col for col in df.columns if col not in ("Date", "Month")]
    for col in bike_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    totals_by_path = df[bike_columns].sum().sort_values(ascending=False)
    total_cyclists = int(totals_by_path.sum())
    print(f"\nЗагальна кількість велосипедистів за {selected_year} рік по кожній велодоріжці:")
    print(totals_by_path.astype("int64"))
    print(f"\nСумарна кількість велосипедистів за {selected_year} рік для всіх велодоріжок: {total_cyclists}")
    # Визначення найбільш популярного місяця для трьох обраних велодоріжок
    month_names = {
        1: "Січень", 2: "Лютий", 3: "Березень", 4: "Квітень",
        5: "Травень", 6: "Червень", 7: "Липень", 8: "Серпень",
        9: "Вересень", 10: "Жовтень", 11: "Листопад", 12: "Грудень"
    }
    preferred_paths = ["Berri1", "Maisonneuve_2", "Rachel / Papineau"]
    selected_paths = [path for path in preferred_paths if path in bike_columns]
    if len(selected_paths) < 3:
        selected_paths = bike_columns[:3]
    monthly_three = df.groupby("Month")[selected_paths].sum()
    print(f"\nКількість велосипедистів за місяцями для трьох обраних велодоріжок ({', '.join(selected_paths)}):")
    print(monthly_three.astype("int64"))
    print("\nНайбільш популярний місяць для кожної з трьох велодоріжок:")
    for path in selected_paths:
        best_month = int(monthly_three[path].idxmax())
        best_count = int(monthly_three[path].max())
        print(f"{path}: {month_names[best_month]} ({best_month}-й місяць) — {best_count} велосипедистів")
    # Групування даних за місяцями та аналіз динаміки використання однієї з велодоріжок
    target_path = selected_paths[0]
    monthly_dynamics = (
        df.groupby("Month")[target_path]
        .agg(
            Total="sum",
            Mean="mean",
            Max="max",
            Min="min",
            Days="count"
        )
        .round(2)
    )
    monthly_dynamics["Total"] = monthly_dynamics["Total"].astype("int64")
    monthly_dynamics["Max"] = monthly_dynamics["Max"].astype("int64")
    monthly_dynamics["Min"] = monthly_dynamics["Min"].astype("int64")
    print(f"\nДинаміка використання велодоріжки '{target_path}' за місяцями ({selected_year} рік):")
    print(monthly_dynamics)
    # Побудова графіка динаміки використання обраної велодоріжки за місяцями
    fig, ax = plt.subplots()
    months_labels = [month_names[m] for m in monthly_dynamics.index]
    ax.plot(months_labels, monthly_dynamics["Total"], marker="o", linewidth=2, color="#1f77b4")
    ax.set_title(f"Динаміка використання велодоріжки {target_path} за місяцями ({selected_year} рік)")
    ax.set_xlabel("Місяць")
    ax.set_ylabel("Кількість велосипедистів")
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(chart_file, dpi=150)
    print(f"\nГрафік динаміки збережено у файл: {chart_file}")
    plt.show()

if __name__ == "__main__":
    main()
    input("\nНатисніть Enter, щоб закрити програму...")