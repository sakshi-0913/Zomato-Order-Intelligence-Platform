# Linear Design Matrix Rank Check

- Dataset: data/train.csv
- Rows: 9568
- Feature columns: 30
- Columns including intercept: 31
- Matrix rank: 31
- Full column rank: True

The intercept column was explicitly added before calculating
the matrix rank. Linear preprocessing used OneHotEncoder with
drop='first' and handle_unknown='ignore'.
