import pandas as pd
from pathlib import Path
from output_guard import protect_output

test_cases = [
    "Contact customer at rahul@gmail.com",
    "Call support at 9876543210",
    "Card number: 1234567812345678",
    "Email me at test.user@example.com or call 9123456780",
    "Visit https://zomato.com for support",
    "Visit https://example.com for more information",
    "Visit https://google.com and https://zomato.com",
    "Your order is confirmed. Contact help@zomato.com",
]

records = []

for original in test_cases:
    protected = protect_output(original)

    records.append({"original_text": original, "protected_text": protected})

df = pd.DataFrame(records)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

output_path = REPORTS / "partD_output_guard_results.csv"
df.to_csv(output_path, index=False)

print("\nOUTPUT GUARD TEST RESULTS")
print(df.to_string(index=False))
print("\nSaved:", output_path)
