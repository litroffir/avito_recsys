"""Временные срезы и признаки, доступные на момент расчёта выдачи."""

import polars as pl

HOUR = 3_600_000_000  # Все временные смещения в данных заданы в микросекундах.
DAY = 24 * HOUR
GROUP = ["microcat_id", "region_id"]
USER_GROUP = ["user_id", *GROUP]
PAIR = ["user_id", "item_id"]
VIEW = pl.col("kind") == "view"
MESSAGE = pl.col("kind") == "first_text_message"


def historical_queries(history, catalog, cutoff):
    """Последний просмотр в каждой группе за 6 часов и контакты за следующие сутки."""
    targets = (
        history.filter(MESSAGE & pl.col("ts").is_between(cutoff, cutoff + DAY, closed="left"))
        .select(*USER_GROUP, "item_id")
        .unique()
        .collect()
    )
    # Будущее определяет только выборку для оценки и разметку. Сам просмотр
    # выбираем по времени, при совпадении времени берём меньший item_id.
    queries = (
        history.filter(VIEW & pl.col("ts").is_between(cutoff - 6 * HOUR, cutoff, closed="left"))
        .join(targets.lazy(), on=USER_GROUP, how="semi")
        .sort(["ts", "item_id"], descending=[True, False])
        .group_by(USER_GROUP)
        .agg(pl.col("item_id").first().alias("anchor"))
        .join(catalog.select(anchor="item_id", loc="location_id"), on="anchor", how="left")
        .sort(["user_id", "anchor"])
        .collect()
        .with_row_index("q", 1)
    )
    return queries, targets


def test_queries(past, catalog):
    """Расширенный набор содержит также все запросы основной выборки."""
    queries = (
        pl.scan_parquet("data/requests_extra.parquet")
        .select("request_id", "user_id", anchor="anchor_item_id")
        .join(catalog.select(*GROUP, anchor="item_id", loc="location_id"), on="anchor", how="left")
        .sort("request_id")
        .collect()
        .with_row_index("q", 1)
    )
    missing = queries.filter(pl.col("region_id").is_null()).select(item_id="anchor")
    if missing.height:
        # Для отсутствующего в каталоге anchor восстанавливаем группу из истории.
        fallback = (
            past.join(missing.lazy(), on="item_id", how="semi")
            .group_by("item_id")
            .agg(pl.col(GROUP).sort_by("ts").last())
            .collect()
            .rename({"item_id": "anchor"})
        )
        queries = queries.update(fallback, on="anchor").sort("q")
    return queries


def personal_stats(past, queries, cutoff):
    # Контакт по объявлению исключает его даже при смене региона или категории.
    return (
        past.join(queries.lazy().select("user_id"), on="user_id", how="semi")
        .group_by(PAIR)
        .agg(
            views=VIEW.sum(),
            fav=(pl.col("kind") == "favorite").sum(),
            hours=(cutoff - pl.col("ts").max()) / HOUR,
            contacted=MESSAGE.any(),
        )
        .collect(engine="streaming")
    )


def item_stats(past, catalog, queries, cutoff):
    recent = pl.col("ts") >= cutoff - 7 * DAY
    stats = (
        past.group_by("item_id")
        .agg(pop=(recent & VIEW).sum(), messages=(recent & MESSAGE).sum())
        .collect(engine="streaming")
    )
    # Нет дат публикации. В прошлых срезах допускаем лишь уже встречавшиеся
    # объявления. На тесте оставляем и новые объявления из текущего каталога.
    return (
        catalog.join(queries.lazy().select(GROUP), on=GROUP, how="semi")
        .join(stats.lazy(), on="item_id", how="inner" if cutoff < 0 else "left")
        .with_columns(pl.col("pop", "messages").fill_null(0))
        .collect()
    )


def snapshot(cutoff):
    """Собрать запросы, историю пар, статистику объявлений и разметку среза."""
    history = pl.scan_parquet("data/history.parquet").rename(
        {"event_type": "kind", "event_time_offset_us": "ts"}
    )
    past = history.filter(pl.col("ts") < cutoff)
    catalog = pl.scan_parquet("data/catalog.parquet")
    if cutoff == 0:
        queries = test_queries(past, catalog)
    else:
        queries, targets = historical_queries(history, catalog, cutoff)

    personal = personal_stats(past, queries, cutoff)
    truth = None
    if cutoff < 0:
        truth = (
            queries.join(targets, on=USER_GROUP)
            .filter(pl.col("item_id") != pl.col("anchor"))
            .join(personal.filter("contacted"), on=PAIR, how="anti")
            .select("q", "item_id")
        )
        # Запросы без цели исключаем до генерации. Промахи генератора останутся.
        queries = queries.join(truth, on="q", how="semi").sort("q")

    items = item_stats(past, catalog, queries, cutoff)
    return queries, personal, items, truth
