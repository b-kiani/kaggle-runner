# Datasets: audit findings and decisions (audit run 2026-10-22, kernel kr-data-audit)

All numbers below come from `results/data-audit/run/kaggle_output/audit/*.json`.

## CICIoT2023 (Neto et al., *Sensors* 23(13):5941, 2023) — consumer / smart-home IoT — USED
- Kaggle: madhavmalhotra/unb-cic-iot-dataset (169 CSV parts), 46 features + label, 34 classes.
- 46,686,579 rows; no NaN/inf; **39.8% exact duplicate rows** (28,098,546 unique vectors on all 46
  features); **no label conflicts**.
- Per-class duplicate rates up to 74.9% (DDoS-ICMP_Flood), 73.5% (RSTFIN), 65.1% (DDoS-TCP); benign,
  web attacks and DDoS-UDP essentially unique.
- **`IAT` is a capture-time artefact**: values ≈ 8.29e7–8.38e7 or ≈ 1.66e8 with narrow, class-specific
  ranges (e.g. DoS-TCP 8.293e7–8.296e7; DoS-UDP 8.300e7–8.303e7); a single-feature decision tree reaches
  macro-F1 0.861 over 34 classes. Next best single feature: Tot size 0.241. → **drop IAT**.
- `Number`/`Weight` (window-size related) are not shortcuts (single-feature macro-F1 0.028) → keep.
- Rare classes (unique vectors): Uploading_Attack 1,252; Recon-PingSweep 2,260; Backdoor_Malware 3,218;
  XSS 3,846; SqlInjection 5,245; CommandInjection 5,409; BrowserHijacking 5,859; DictionaryBruteForce 13,064.

## CICIoMT2024 (Dadkhah et al., *Internet of Things* 28, 2024) — healthcare IoMT — USED
- Kaggle: outstandard09/ciciomt2024 (official Wi-Fi/MQTT train/test CSVs, one file per attack capture);
  39 features (no flow_duration/Srate/Drate/urg_count/Magnitue/Radius/Covariance/Weight; adds
  Time_To_Live, IGMP); 19 classes (benign + 18 attacks; numbered capture files merged, e.g. ICMP1..8).
- Train 6,987,390 rows (51 files): 59.8% duplicates; **134,808 vectors with conflicting labels covering
  2,838,877 rows** (DoS vs DDoS variants of the same flood give identical window features).
- Test 2,175,604 rows (21 files): 46.2% duplicates; 40,446 conflicted vectors.
- **49.1% of official test rows have a feature vector that also occurs in the training files**
  (leakage in the official split). NaN 110/52 rows, inf 30,387/55,068 rows (train/test).
- IAT is not a shortcut here (single-feature macro-F1 0.066); dropped for a uniform protocol with
  CICIoT2023 (same extractor) and for the cross-dataset experiment.
- Protocol: official train files → train/val/cal-A/cal-B(src); official test files (minus any vector
  seen in train) → cal-B/test. Conflicted vectors removed.

## Edge-IIoTset (Ferrag et al., IEEE Access 10, 2022) — industrial IoT — USED
- Kaggle: dhoogla/edgeiiotset v2 (curated Parquet; identifiers/timestamps/ports/payload removed by the
  curator; ML-ready view 14,168,745 rows, 46 features, 15 classes; metadata view with `source_*`).
- Remaining session identifiers act as shortcuts: single-feature macro-F1 tcp.ack 0.461, tcp.seq 0.440,
  tcp.ack_raw 0.218 (consistent with Kim 2026, "Beyond Shortcuts", who also flags empty-value spellings).
- Only 0.64% duplicates while identifiers are present (identifiers make rows unique).
- → drop tcp.ack, tcp.ack_raw, tcp.seq, tcp.checksum, udp.stream, icmp.checksum, icmp.seq_le,
  dns.qry.name (303,573 strings), mbtcp.trans_id, http.tls_port; canonicalise missing-value spellings
  in categorical fields ("0", "0.0", "0x00000000", "" → one token). Duplicate rate after removal is
  computed in prep.
- Classes: Normal 7.53M; DDoS_UDP 3.20M; DDoS_TCP 2.02M; Password 0.93M; DDoS_HTTP 145k;
  Vulnerability_scanner 142k; DDoS_ICMP 65.5k; SQL_injection 44.6k; Uploading 26.9k; Backdoor 23.2k;
  Port_Scanning 20.0k; XSS 12.1k; Ransomware 9.0k; MITM 367; OS_Fingerprinting 140.

## CIC IIoT 2025 "DataSense" (Firouzi et al., *Electronics* 14:4095, 2025) — USED (replaces Edge-IIoTset)
- Kaggle mirror: baderbotaiban/cic-iiot-2025-datasense-csv-mirror; per-device time windows (1–10 s),
  94 columns (network + sensor-log statistics, device name/MAC, timestamps, list-valued IP/port sets);
  labels at 2/8/61/84 granularities.
- 1-s windows: 227,191 rows, 35.1% duplicates, but **31 conflicted vectors cover 79,157 rows (35%)** —
  scenario-level labelling marks windows of untargeted devices as attacks (label noise).
- Decision: excluded from the main benchmark (label noise would dominate any comparison); may be used
  as a supplementary benign-dominant check.

## CIC IoT-DIAD 2024 (Rabbani et al., IEEE IoT-J 2024) — NOT USED
- Same 105-device testbed and 33 attacks as CICIoT2023 but CICFlowMeter flows (83 features) per
  capture file (enables capture-disjoint splits); 126 files, 14.25 GB. Redundant with CICIoT2023 for
  this study's scope.


## Update 2026-10-22 (prep + viability check)
- Edge-IIoTset collapses once session identifiers are removed: 14,168,745 packets → 103,875 unique
  vectors (99.27% duplicates); 373 conflicted vectors cover 9,873,069 packets (69.7%); unique
  unambiguous vectors per class: Normal 101,973; Vulnerability_scanner 998; DDoS_HTTP 212;
  SQL_injection 169; MITM 117; XSS 18; Password 10; Uploading 3; Backdoor 1; DDoS_TCP 1;
  DDoS_UDP/DDoS_ICMP/Port_Scanning/Ransomware/OS_Fingerprinting 0. → excluded.
- CIC IIoT 2025 viability (kernel kr-candidates3): after removing device identifiers, timestamps and
  list-valued fields (71 numeric features kept) and 22 conflicted vectors (79,131 idle-window rows):
  8-category RF macro-F1 0.965 (vector-disjoint random split) / 0.969 (temporal split within scenario);
  XGB 0.965 / 0.970; all classes ≥ 0.94. 61-class (port-specific) labels: RF 0.77 — port variants are not
  identifiable without port fields → use technique level (port suffix merged): 33 techniques + benign.
- Chosen protocol for CIC IIoT 2025: temporal pools — within each scenario the earliest 65% of windows
  form the train pool (train/val/cal-A/cal-B-src) and the latest 35% the test pool (cal-B/test, random
  50/50); test vectors seen in the train pool removed.
- CICIoT2023 after IAT removal: 27,789,519 unique vectors (40.5% duplicate rows), 48,574 conflicted
  vectors (991,233 rows) dropped; capped at 300k unique per class → 6,054,595 vectors written.
- CICIoMT2024 after IAT removal: train pool 6,957,003 rows → 1,761,500 unique (74.7% duplicates);
  82,714 conflicted vectors covering 4,314,527 rows (62%) dropped (DoS vs DDoS ambiguity) → 1,678,786
  kept (1,517,366 after cap). Test pool (after removing 49% leaked rows): 855,777 rows → 715,586 kept.
