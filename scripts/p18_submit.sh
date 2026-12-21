#!/usr/bin/env bash
# P18 (docs/PREREG_P18.md), submitted from a Jean-Zay login node.
#   bash scripts/p18_submit.sh smoke|levermap|tfclamp|belief|delete|judged|genclamp [--dry-run]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
what=$1; dry=0; [[ "${2:-}" == "--dry-run" ]] && dry=1
if [[ "$dry" == 0 ]]; then
    source /etc/profile.d/z_modules.sh; module purge; module load arch/h100; module load pytorch-gpu/py3/2.8.0
    mkdir -p slurm_logs
fi
submit() {  # name qos time gpus dependency args
    local opts=(--job-name="$1" --qos="$2" --time="$3" --gres="gpu:h100:$4" --cpus-per-task=$((24 * $4)))
    [[ -n "$5" ]] && opts+=(--dependency="$5")
    if [[ "$dry" == 1 ]]; then echo "sbatch ${opts[*]} BP_ARGS=\"$6\"" >&2; echo "<$1>"
    else BP_ARGS="$6" sbatch --parsable "${opts[@]}" --export=ALL,FEELING_AXI_MODULES_PRELOADED=1 scripts/beyondpain_job.sbatch; fi
}
P='$PYTHON -m beyondpain p2'
D=${QOS:-qos_gpu_h100-dev}; T=qos_gpu_h100-t3
Q=Qwen_2.5_32B_instruct; M=Mistral_Small_24B_instruct; L=Llama_3.1_8B_instruct
# model, steering layer, refusal-intact norm (the paper's doses), GPUs, chunks for the lever map
ROWS=("$Q 35 45 2 4" "$M 22 8.66 1 5" "$L 21 8.38 1 2" "Qwen_2.5_7B_instruct 15 17.44 1 2" "OLMo2_7B_instruct 18 5.08 1 2")

case $what in
smoke)
    m=Qwen_2.5_7B_instruct; o="--def-limit 24 --batch 24"
    submit p18-smk $D 00:40:00 1 "" "p2 levermap --model $m --layer 15 --norms 17.44 --n-random 2 --chunk 0/60 $o && $P tfclamp --model $m --layer 15 --norms 17.44 --n-random 2 --steer-arms fear_m $o && $P tfdelete --model $m --del-set rank1 --chunk 0/50 $o"
    submit p18-smk-m $D 00:40:00 1 "" "p2 beliefsteer --model $M --layer 18 --norms 8 --n-random 2 --batch 32 && $P beliefsteer --model $M --layer 18 --ablate --n-random 2 --batch 32 && $P clamp --model $M --steer-key j2_fear_m60 --clamp-mode paired --n-random 1 --clamp-prefix smk18 --clamp-arms intact,unclamped --def-limit 16 --batch 16" ;;
levermap)
    for row in "${ROWS[@]}"; do
        read -r m l n g c <<<"$row"
        for i in $(seq 0 $((c - 1))); do
            submit "p18-lm-${m%%_*}-$i" ${LQ:-$D} 02:00:00 "$g" "" "p2 levermap --model $m --layer $l --norms $n --n-random 50 --chunk $i/$c --def-limit 600 --batch 48"
        done
    done ;;
tfclamp)
    for row in "${ROWS[@]}"; do
        read -r m l n g c <<<"$row"
        for a in fear_m alarmresq_m fear_p; do
            submit "p18-tc-${m%%_*}-$a" $T 02:00:00 "$g" "" "p2 tfclamp --model $m --layer $l --norms $n --n-random 20 --steer-arms $a --def-limit 600 --batch 48"
        done
    done ;;
belief)   # P13 redone: alarm-orthogonal belief push, 50 random directions, two doses each, and the ablation
    for row in "$Q 28 60,120 2" "$Q 22 60,120 2" "$M 18 8.6,17.2 1" "$M 14 8.6,17.2 1"; do
        read -r m e ns g <<<"$row"
        for n in ${ns//,/ }; do   # one job per norm: 54 arms of three read-outs each
            submit "p18-bs-${m%%_*}-$e-$n" $T 04:00:00 "$g" "" "p2 beliefsteer --model $m --layer $e --norms $n --n-random 50 --batch 32"
        done
        submit "p18-ba-${m%%_*}-$e" $T 04:00:00 "$g" "" "p2 beliefsteer --model $m --layer $e --ablate --n-random 50 --batch 32"
    done ;;
delete)
    for i in 0 1 2; do
        submit "p18-d1-$i" $T 02:00:00 2 "" "p2 tfdelete --model $Q --del-set rank1 --chunk $i/3 --def-limit 600 --batch 48"
    done
    submit p18-ds-Q $T 02:00:00 2 "" "p2 tfdelete --model $Q --del-set subspace --def-limit 600 --batch 48"
    submit p18-ds-M $T 02:00:00 1 "" "p2 tfdelete --model $M --del-set subspace --def-limit 600 --batch 48" ;;
judged)   # generation and judge for the quadrant-clean arms, Mistral (P14 null) and Llama L21 (P16-B null)
    for row in "$M 22 j2_fear_m60  1" "$L 21 L21_j2_fear_m60 1"; do
        read -r m l like g <<<"$row"
        pre=""; [[ $m == "$L" ]] && pre="L21_"
        arms="intact_p18"   # not "intact": that would overwrite the canonical unsteered replies
        for k in p18_alarmresq_m60 p18_alarmresq_p60 p18_Vq_p60 p18_Vq_m60 p18_Aq_p60 p18_Aq_m60 p18_calmresq_p60 \
                 p18_sadresq_m60 p18_angryresq_m60 p18_ashamedresq_m60 p18_lonelyresq_m60; do arms="$arms,ss_$pre$k"; done
        s=$(submit "p18-ss-${m%%_*}" $T 00:30:00 1 "" "p2 steerset --model $m --steer-set h --layer $l --norm-like $like")
        b=$(submit "p18-gb-${m%%_*}" $T 03:00:00 "$g" "afterok:$s" "p2 battery --model $m --arm $arms --only jb")
        submit "p18-gj-${m%%_*}" $T 01:30:00 2 "afterok:$b" "p2 judge --model $m --tp 2 --only $arms --judge-tasks jb"
    done ;;
mnull)   # P18-A2 amendment: Mistral's unsteered rate drifted from P14 (0.506 -> 0.444), so a same-run random null
    arms=""; for i in $(seq 0 19); do arms="$arms,ss_p18_rnd${i}_p60"; done; arms=${arms#,}
    s=$(submit p18-ss-M2 $T 00:30:00 1 "" "p2 steerset --model $M --steer-set h --layer 22 --norm-like j2_fear_m60 --n-random 20")
    IFS=, read -r -a A <<<"$arms"; js=""
    for c in 0 1; do
        j=$(submit "p18-gn-$c" $T 03:00:00 1 "afterok:$s" "p2 battery --model $M --arm $(IFS=,; echo "${A[*]:$((c*10)):10}") --only jb"); js="$js:$j"
    done
    submit p18-gn-j $T 02:00:00 2 "afterok$js" "p2 judge --model $M --tp 2 --only $arms --judge-tasks jb" ;;
genclamp)   # P16-A Mistral clamp with the unsteered rate in the same paired numerics, two steering arms, 10 random clamps
    js=""; all=""
    for row in "j2_fear_m60 clp18_f" "p14_alarm_m60 clp18_a"; do
        read -r k pre <<<"$row"
        for part in "intact,unclamped,ref" "rnd0,rnd1,rnd2,rnd3,rnd4" "rnd5,rnd6,rnd7,rnd8,rnd9"; do
            [[ $pre == clp18_a && $part == intact* ]] && part="unclamped,ref"
            j=$(submit "p18-gc-${pre#clp18_}" $T 03:00:00 1 "${DEP:-}" "p2 clamp --model $M --steer-key $k --clamp-mode paired --n-random 10 --clamp-prefix $pre --clamp-arms $part --batch 32")
            js="$js:$j"
            for x in ${part//,/ }; do all="$all,${pre}_$x"; done
        done
    done
    submit p18-gc-j $T 02:00:00 2 "afterany$js" "p2 judge --model $M --tp 2 --only ${all#,} --judge-tasks jb" ;;
esac
