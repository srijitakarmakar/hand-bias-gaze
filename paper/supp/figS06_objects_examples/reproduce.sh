#!/bin/bash
# Re-run the unmodified generating script against this folder's data/ (outputs -> output/).
cd "$(dirname "$0")"
python ../../_build/reproduce.py . code/make_supp_objects_examples.py scene7image2_no.png 500
