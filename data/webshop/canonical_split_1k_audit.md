# WebShop 1,000-Product Canonical Zero-Leak Split Audit (`canonical_split_1k_seed0.json`)

- **Offline Gate Verdict: **PASS****
- **Products / Total Synthetic Goals**: `1000` / `6910`
- **Test Split**: `500` goals (`128` unique ASINs)
- **Dev Split** (used for RL `test_freq`): `200` goals (`83` unique ASINs)
- **Train Split** (used for RL rollouts): `6206` goals (`402` unique ASINs)
- **Dropped Exact/Option Duplicates**: `4` goals
- **Verified Overlaps**:
  - `test ∩ train` instruction overlap: **`0 / 500 (0.0%)`**
  - `test ∩ train` `(ASIN, goal_options)` overlap: **`0 / 500 (0.0%)`**
  - `test ∩ dev` instruction & `(ASIN, goal_options)` overlap: **`0 / 500 (0.0%)`**
  - `dev ∩ train` instruction & `(ASIN, goal_options)` overlap: **`0 / 200 (0.0%)`**
- **SFT ASIN-Disjoint Pool (`ASIN not in test`)**: `865` goals across `281` ASINs (`ASIN not in test∪dev`: `679` goals across `267` ASINs)
