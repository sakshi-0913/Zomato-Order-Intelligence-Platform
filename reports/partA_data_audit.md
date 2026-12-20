# Part A - Data Cleaning Audit

| Cleaning Step | Rows Remaining | distance_km | prep_time_min | rider_load | weather |
|---|---:|---:|---:|---:|---:|
| Raw data before cleaning | 12400 | 493 | 376 | 376 | 0 |
| Step 1 - Remove duplicates | 12000 | 480 | 360 | 360 | 0 |
| Step 2 - Standardize strings | 12000 | 480 | 360 | 360 | 240 |
| Step 3 - Convert data types | 12000 | 480 | 360 | 360 | 240 |
| Step 4 - Remove impossible records | 11960 | 479 | 360 | 359 | 239 |


## Imputation

| Dataset | Rows | Missing Cells After Imputation |
|---|---:|---:|
| Training | 9568 | 0 |
| Testing | 2392 | 0 |
