"""Clean the raw energy table, check its quality, and save it as Parquet."""

from energysim.data import (
    PROCESSED_PATH,
    SOURCES,
    check_quality,
    clean,
    latest_complete_year,
    load_raw,
    world_totals,
)


def main() -> None:
    raw = load_raw()
    energy = clean(raw)
    report = check_quality(energy, world_totals(raw))

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    energy.to_parquet(PROCESSED_PATH, index=False)

    year = latest_complete_year(energy)
    print(f"Saved {PROCESSED_PATH}")
    print(
        f"  {report.countries} countries, {report.first_year}-{report.last_year}, "
        f"{report.rows:,} country-years\n"
    )

    print("Data quality")
    print(
        f"  Sources add up to the total (within 2%): {report.rows_mix_adds_up:,} of "
        f"{report.rows_with_full_mix:,} rows with a full mix ({report.mix_adds_up_share():.0%})"
    )
    if year in report.coverage:
        print(f"  Countries cover {report.coverage[year]:.1%} of world energy in {year}")
    print()

    top = energy[energy["year"] == year].nlargest(10, "total")
    world_total = energy.loc[energy["year"] == year, "total"].sum()
    print(f"Top 10 energy users in {year} (TWh, share of listed countries)")
    for _, row in top.iterrows():
        mix = row[SOURCES].fillna(0)
        biggest = mix.idxmax() if mix.sum() > 0 else "unknown"
        print(
            f"  {row['country']:<16} {row['total']:>9,.0f}  {row['total'] / world_total:>5.1%}"
            f"   biggest source: {biggest}"
        )


if __name__ == "__main__":
    main()
