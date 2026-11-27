import os
import time
import pandas as pd
import requests

def resolve_path(filename: str) -> str:
    # визначення повного шляху до файлу відносно поточної директорії або каталогу скрипту
    if os.path.isabs(filename) or os.path.exists(filename):
        return os.path.abspath(filename)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, filename)

def get_input_csv_path(default_filename: str) -> str:
    # перевірка наявності вхідного CSV-файлу з можливістю вказати свій шлях або повторити спробу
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

def fetch_worldbank_indicator(country: str, indicator: str, years: str, retries: int = 4) -> dict[int, float]:
    # отримання додаткового показника зі Світового банку із затримкою та повтором при помилці 429
    url = (
        f"https://api.worldbank.org/v2/country/{country}/"  
        f"indicator/{indicator}?date={years}&format=json&per_page=100"
    )
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PythonDataAnalysis/1.0"} #додав, бо без цього отримував код 403
    for attempt in range(1, retries + 1):
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code == 429:
            wait_sec = attempt * 3
            print(f"Сервер API тимчасово обмежив запити (429). Повторна спроба через {wait_sec} с...")
            time.sleep(wait_sec)
            continue
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
            raise ValueError(f"Некоректна структура відповіді API для показника {indicator}.")
        return {
            int(item["date"]): float(item["value"])
            for item in payload[1]
            if item.get("value") is not None
        }
    raise RuntimeError(f"Перевищено ліміт запитів (429) для показника {indicator}. Спробуйте через 1 хвилину.")

def get_decade_label(year: int) -> str:
    # визначення десятиліття для подальшого групування даних
    decade_start = (year // 10) * 10
    return f"{decade_start}-ті"

def main() -> None:
    input_csv = get_input_csv_path("ukraine_population.csv")
    base_dir = os.path.dirname(input_csv)
    extended_csv = os.path.join(base_dir, "ukraine_population_extended.csv")
    analysis_csv = os.path.join(base_dir, "ukraine_population_analysis.csv")
    #Завантаження даних із CSV-файлу
    try:
        df = pd.read_csv(input_csv)
        print(f"Файл успішно завантажено: {input_csv}")
    except Exception as err:
        print(f"Помилка під час читання CSV-файлу: {err}")
        return
    # Доповнення набору даних двома додатковими показниками Світового банку (1991–2019)
    try:
        urban_pop = fetch_worldbank_indicator("ua", "SP.URB.TOTL", "1991:2019")
        time.sleep(1.5)
        gdp_per_capita = fetch_worldbank_indicator("ua", "NY.GDP.PCAP.CD", "1991:2019")
        df["Urban_population"] = df["Year"].astype(int).map(urban_pop)
        df["GDP_per_capita"] = df["Year"].astype(int).map(gdp_per_capita)
        df.to_csv(extended_csv, index=False, encoding="utf-8")
        print(f"Доповнений набір даних збережено у файл: {extended_csv}")
    except (requests.exceptions.RequestException, ValueError, KeyError, RuntimeError) as err:
        if os.path.isfile(extended_csv):
            print(f"Попередження API ({err}). Використовується збережений файл: {extended_csv}")
            df = pd.read_csv(extended_csv)
        else:
            print(f"Помилка завантаження додаткових показників з API: {err}")
            return
    # Виведення початкового DataFrame
    print("\nПочаткові дані:")
    print(df)
    # Базовий аналіз даних
    print("\nПерші 3 рядки DataFrame:")
    print(df.head(3))
    print("\nТипи даних до перетворення:")
    print(df.dtypes)
    print("\nРозмір DataFrame:")
    print(df.shape)
    print("\nОписова статистика:")
    print(df.describe())
    # Попереднє оброблення даних: зміна типів даних у стовпцях
    df["Country"] = df["Country"].astype("string")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("int64")
    df["Population, total"] = pd.to_numeric(df["Population, total"], errors="coerce").astype("int64")
    df["Urban_population"] = pd.to_numeric(df["Urban_population"], errors="coerce").astype("int64")
    df["GDP_per_capita"] = pd.to_numeric(df["GDP_per_capita"], errors="coerce").round(2)
    print("\nТипи даних після перетворення:")
    print(df.dtypes)
    # Додавання нового розрахункового стовпця та періоду
    df["Urban_share_%"] = ((df["Urban_population"] / df["Population, total"]) * 100).round(2)
    df["Decade"] = df["Year"].apply(get_decade_label)
    print("\nDataFrame з новими показниками:")
    print(df)
    # Фільтрація даних
    filtered_df = df[df["Population, total"] > 48_000_000].copy()
    print("\nРезультат фільтрації (Population, total > 48 000 000):")
    print(filtered_df)
    # Сортування даних за показником ВВП на душу населення у порядку спадання
    sorted_df = df.sort_values(by="GDP_per_capita", ascending=False).copy()
    print("\nРезультат сортування (за спаданням GDP_per_capita):")
    print(sorted_df)
    # Групування та агрегація даних за десятиліттями
    grouped_df = (
        df.groupby("Decade", as_index=False)
        .agg(
            Years_count=("Year", "count"),
            Mean_Population=("Population, total", "mean"),
            Min_Population=("Population, total", "min"),
            Max_Population=("Population, total", "max"),
            Mean_Urban_Share=("Urban_share_%", "mean"),
            Mean_GDP_per_capita=("GDP_per_capita", "mean")
        )
        .round(2)
    )
    print("\nРезультат групування та агрегації за десятиліттями:")
    print(grouped_df)
    # Визначення кількості унікальних значень у вибраних стовпцях
    print(f"\nКількість унікальних значень у стовпці 'Decade': {df['Decade'].nunique()}")
    print(f"Кількість унікальних значень у стовпці 'Country': {df['Country'].nunique()}")
    # Збереження результатів виконаного аналізу у новий CSV-файл
    grouped_df.to_csv(analysis_csv, index=False, encoding="utf-8")
    print(f"\nРезультати аналізу успішно збережено у файл: {analysis_csv}")

if __name__ == "__main__":
    main()
    input("\nНатисніть Enter, щоб закрити програму...")