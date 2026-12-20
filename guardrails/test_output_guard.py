
import pandas as pd
from pathlib import Path
from output_guard import protect_output

test_cases = [
    ("Contact customer at rahul@gmail.com", "[EMAIL REDACTED]"),
    ("Call support at 9876543210", "[PHONE REDACTED]"),
    ("Card number: 1234567812345678", "[CARD REDACTED]"),
    ("Email me at test.user@example.com or call 9123456780",
     "[EMAIL REDACTED]"),
    ("Visit https://zomato.com for support", "https://zomato.com"),
    ("Visit https://example.com for more information", "[LINK REMOVED]"),
    ("Visit https://google.com and https://zomato.com",
     "[LINK REMOVED]"),
    ("Your order is confirmed. Contact help@zomato.com",
     "[EMAIL REDACTED]"),
]

records = []

for original, expected in test_cases:
    protected = protect_output(original)

    passed = expected in protected

    records.append({
        "original_text": original,
        "protected_text": protected,
        "expected_check": expected,
        "status": "PASS" if passed else "FAIL"
    })

df = pd.DataFrame(records)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

output_path = REPORTS / "partD_output_guard_results.csv"
df.to_csv(output_path, index=False)

print("\nOUTPUT GUARD TEST RESULTS")
print(df.to_string(index=False))

print("\nPassed:", (df["status"] == "PASS").sum())
print("Failed:", (df["status"] == "FAIL").sum())

print("\nSaved:", output_path)
