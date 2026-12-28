#!/bin/bash
# bash run_all.sh results    recompute every number, table, and figure from the stored spectra (about 5 minutes)
# bash run_all.sh simulate   run the simulations as well (about 2.5 hours on two processor cores)
# Finished cases in out/ and out2/ are kept. Move these two folders away to simulate everything again.
set -e
cd "$(dirname "$0")"
mkdir -p work results figures
case "$1" in
results) [ -d out ] || python3 unpack_spectra.py ;;
simulate)
    python3 run_walk_stand.py walk stand
    python3 run_controls.py walkM walkcal standcal bodyM smallM left small body
    python3 run_hip_coupling.py
    python3 run_step_times.py ;;
*) echo "usage: bash run_all.sh results|simulate"; exit 1 ;;
esac
for s in score_all group_bandwidth result_gap result_sensitivity result_detection result_conditions result_bandwidth \
    result_hip_loss false_peaks result_step_times check_step_times theory_spectra theory_all_cases published_checks \
    plate_check check_person_frequencies other_numbers tables figures; do
    echo "== $s"
    python3 $s.py > results/$s.txt
done
echo "All done. Printed output is in results/, figures are in figures/."
