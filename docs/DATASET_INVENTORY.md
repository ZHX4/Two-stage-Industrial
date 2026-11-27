# DATASET_INVENTORY

Rule: "VERIFIED" means a file was opened by the coding environment in this session. Everything else is UNVERIFIED. Raw data is read-only and kept outside Git.

## Summary
| Archive | Role | Status |
|---|---|---|
| ml-1m.zip | Primary development dataset | **VERIFIED** (attached upload; a duplicate upload is byte-identical) |
| ml-100k.zip | Smoke-test dataset | UNVERIFIED (not attached) |
| ml-10m.zip, ml-20m.zip, ml-25m.zip, ml-32m.zip | Scaling benchmarks | UNVERIFIED |
| ml-latest-small.zip, ml-latest.zip | Exploratory only; changing snapshots, record download date + version | UNVERIFIED |
| ml_belief_2024.zip, ml_belief_2024_data_release_2.zip | Candidate extension datasets; do NOT assume MovieLens-compatible | UNVERIFIED |
| Amazon Reviews (one category, TBD) | Future extension | not chosen/downloaded |
| RetailRocket (Kaggle) | Future extension (implicit events) | not downloaded |
| MovieLens 1B synthetic | Synthetic, out of scope | not listed locally |

## ml-1m (verified facts)
- Archive: 5,917,549 bytes; SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`; `unzip -t` reports no errors. Contents: `README`, `ratings.dat`, `movies.dat`, `users.dat`.
- Files (bytes): ratings.dat 24,594,131; movies.dat 171,308; users.dat 134,368.
- Format: `::` delimiter, no header. `ratings.dat` = UserID::MovieID::Rating::Timestamp. `movies.dat` = MovieID::Title::Genres (pipe-separated). `users.dat` = UserID::Gender::Age::Occupation::Zip-code.
- **Encoding:** `movies.dat` is NOT valid UTF-8 (first invalid byte at offset 3114); read as ISO-8859-1. Others are ASCII.
- Counts (exact): 1,000,209 ratings; 6,040 users; 3,706 rated movies; 3,883 movies in `movies.dat`, so **177 catalogue movies have no ratings**; 6,040 rows in `users.dat`.
- IDs: user IDs 1..6040 are contiguous (this corrects the earlier note that raw IDs are not contiguous; that is true for movies only). Movie IDs range 1..3952 and are non-contiguous (3,883 of 3,952 used; 3,706 rated). A mapping layer is required.
- Ratings: whole stars 1–5; counts 1★ 56,174; 2★ 107,557; 3★ 261,197; 4★ 348,971; 5★ 226,310; fraction ≥4 = 57.52%. No nulls, no duplicate (user, movie) pairs. Every user has ≥20 ratings.
- Timestamps: Unix seconds, 956,703,932 (2000-04-25) to 1,046,454,590 (2003-02-28).
- Referential integrity: every rated movie is in `movies.dat`; every rating user is in `users.dat`.
- Zip codes: 662 start with `0`; 81 are not 5 digits (e.g. non-numeric postal codes), so they are read as strings.
- License (README): research use; no endorsement claims; must cite Harper & Konstan 2015 (TiiS 5(4), DOI 10.1145/2827872); no redistribution; no commercial use without permission.

## Expected differences for other versions (INFERENCE from documentation memory, to be verified from each README)
100K uses tab-separated `u.data` with integer ratings; 10M uses `::` files; 20M/25M/32M use headered CSV with half-star ratings, tags and genome files. Each gets its own adapter after its README is read.
