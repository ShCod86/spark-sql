#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Анализ заболеваемости COVID-19 с помощью Apache Spark (DataFrame API).

Задание (Spark SQL / DataFrame API):
  1. 15 стран с наибольшим процентом переболевших на 31.03.2021
     (iso_code, страна, процент переболевших).
  2. Top-10 стран с максимальным зафиксированным количеством новых случаев
     за последнюю неделю марта 2021 (25.03.2021 - 31.03.2021), по убыванию
     (число, страна, кол-во новых случаев).
  3. Изменение количества новых случаев относительно предыдущего дня
     в России за последнюю неделю марта 2021
     (число, вчера, сегодня, дельта).

"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Служебные (агрегированные) строки датасета OWID: мир, континенты, EU и т.п.
# Это не страны, поэтому в рейтинги они попадать не должны.
# OWID_KOS (Косово) — реальная территория, её оставляем.
AGGREGATE_LOCATIONS = [
    "World",
    "Europe",
    "European Union",
    "Asia",
    "North America",
    "South America",
    "Africa",
    "Oceania",
    "International",
]

LAST_DAY = "2021-03-31"        # на эту дату считаем процент переболевших
WEEK_START = "2021-03-25"      # последняя неделя марта 2021
WEEK_END = "2021-03-31"
COUNTRY = "Russia"


# --------------------------------------------------------------------------- #
# Инфраструктура
# --------------------------------------------------------------------------- #
def build_session(app_name: str = "covid19-spark-analysis") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def load_covid(spark: SparkSession, path: str) -> DataFrame:
    """Читает исходный CSV и приводит типы колонок к удобным для анализа."""
    raw = spark.read.csv(path, header=True, inferSchema=False)

    df = raw.select(
        F.col("iso_code").alias("iso_code"),
        F.trim(F.col("location")).alias("country"),
        F.to_date(F.col("date"), "yyyy-MM-dd").alias("date"),
        F.col("total_cases").cast("double").cast("long").alias("total_cases"),
        F.col("new_cases").cast("double").cast("long").alias("new_cases"),
        F.col("population").cast("double").alias("population"),
    )

    # Отбрасываем пустые строки и агрегаты по миру/континентам.
    return df.filter(
        F.col("date").isNotNull()
        & F.col("country").isNotNull()
        & (F.trim(F.col("country")) != "")
        & ~F.col("country").isin(AGGREGATE_LOCATIONS)
    )


def save_single_csv(df: DataFrame, path: str) -> None:
    """Сохраняет результат одним CSV-файлом (со заголовком)."""
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)

    tmp_dir = os.path.join(out_dir, "_tmp_spark_" + os.path.basename(path))
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)

    df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp_dir)

    part_file = next(f for f in os.listdir(tmp_dir) if f.startswith("part-"))
    shutil.move(os.path.join(tmp_dir, part_file), path)
    shutil.rmtree(tmp_dir)
    print(f"  -> сохранено: {path}")


# --------------------------------------------------------------------------- #
# Задача 1. Top-15 стран по проценту переболевших на 31.03.2021
# --------------------------------------------------------------------------- #
def task1_top15_share(df: DataFrame) -> DataFrame:
    """
    Процент переболевших = (всего случаев / население) * 100
    на дату 31.03.2021.
    """
    return (
        df.filter(F.col("date") == F.to_date(F.lit(LAST_DAY)))
        .filter(
            F.col("total_cases").isNotNull()
            & F.col("population").isNotNull()
            & (F.col("population") > 0)
        )
        .withColumn(
            "infected_percent",
            F.round(F.col("total_cases") / F.col("population") * 100, 2),
        )
        .select("iso_code", F.col("country"), F.col("infected_percent"))
        .orderBy(F.col("infected_percent").desc(), F.col("country").asc())
        .limit(15)
    )


# --------------------------------------------------------------------------- #
# Задача 2. Top-10 стран по максимуму новых случаев за неделю 25-31.03.2021
# --------------------------------------------------------------------------- #
def task2_top10_week(df: DataFrame) -> DataFrame:
    """
    Для каждой страны берём день недели 25-31.03.2021, в который было
    зафиксировано максимальное суточное число новых случаев, и оставляем
    top-10 стран по этому значению.
    """
    week = (
        df.filter(
            (F.col("date") >= F.to_date(F.lit(WEEK_START)))
            & (F.col("date") <= F.to_date(F.lit(WEEK_END)))
            & F.col("new_cases").isNotNull()
        )
    )

    # на случай дублей: максимум по значению, при равенстве — более ранняя дата
    window = Window.partitionBy("iso_code").orderBy(
        F.col("new_cases").desc(), F.col("date").asc()
    )

    return (
        week.withColumn("rn", F.row_number().over(window))
        .filter(F.col("rn") == 1)
        .select(
            F.col("date").alias("date"),
            F.col("country"),
            F.col("new_cases"),
        )
        .orderBy(F.col("new_cases").desc(), F.col("country").asc())
        .limit(10)
    )


# --------------------------------------------------------------------------- #
# Задача 3. Изменение новых случаев по дням в России за неделю
# --------------------------------------------------------------------------- #
def task3_daily_delta(df: DataFrame, country: str = COUNTRY) -> DataFrame:
    """
    За последнюю неделю марта 2021 для страны считаем: значение за вчера,
    за сегодня и их разницу. Окно строится по всей истории страны, поэтому
    для первого дня недели "вчера" берётся из 24.03.2021.
    """
    history = df.filter(
        (F.col("country") == F.lit(country)) & F.col("new_cases").isNotNull()
    )

    window = Window.orderBy("date")

    return (
        history.withColumn("new_cases_yesterday", F.lag("new_cases", 1).over(window))
        .filter(
            (F.col("date") >= F.to_date(F.lit(WEEK_START)))
            & (F.col("date") <= F.to_date(F.lit(WEEK_END)))
        )
        .select(
            F.col("date").alias("date"),
            F.col("new_cases_yesterday"),
            F.col("new_cases").alias("new_cases_today"),
            (F.col("new_cases") - F.col("new_cases_yesterday")).alias("delta"),
        )
        .orderBy("date")
    )


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="covid-data.csv", help="путь к исходному CSV")
    parser.add_argument("--output", default="output", help="каталог для результатов")
    args = parser.parse_args(argv)

    if not os.path.exists(args.data):
        print(f"Файл с данными не найден: {args.data}", file=sys.stderr)
        return 2

    spark = build_session()
    spark.sparkContext.setLogLevel("ERROR")

    covid = load_covid(spark, args.data).cache()
    print(f"Строк после загрузки и очистки: {covid.count()}")

    print("=" * 78)
    print("Задача 1. Top-15 стран по проценту переболевших на", LAST_DAY)
    print("=" * 78)
    q1 = task1_top15_share(covid)
    q1.show(15, truncate=False)

    print("=" * 78)
    print(f"Задача 2. Top-10 стран по новым случаям за {WEEK_START} - {WEEK_END}")
    print("=" * 78)
    q2 = task2_top10_week(covid)
    q2.show(10, truncate=False)

    print("=" * 78)
    print(f"Задача 3. Динамика новых случаев в {COUNTRY} за {WEEK_START} - {WEEK_END}")
    print("=" * 78)
    q3 = task3_daily_delta(covid)
    q3.show(10, truncate=False)

    save_single_csv(q1, os.path.join(args.output, "q1_top15_infected_share.csv"))
    save_single_csv(q2, os.path.join(args.output, "q2_top10_week_new_cases.csv"))
    save_single_csv(q3, os.path.join(args.output, "q3_russia_daily_delta.csv"))

    spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
