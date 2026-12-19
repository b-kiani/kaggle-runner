# Revision 1 (IoT-4746968)

- `revise.py` + `edit_lib.py` + `renumber.py`: apply the revision to the submitted Word file (unpacked XML), producing a
  highlighted version (yellow = revised, cyan = pending numbers / author checks) and a clean version; `build.sh` runs it.
- `letters/`: point-by-point responses to Reviewers 1–3 (docx built with docx-js).
- Numbers from the published runs: `analysis/revision_existing.py` → `analysis/revision/*.csv`.
- New runs: `tools/make_revision.py` → experiments `r-*`, `rc-cost`, `rp-protocol`, `toniot-all`.
